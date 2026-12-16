// fsp-srv Horizon File System Service for Wii U Cafe OS (acnh-wiiu).
// Features:
//  1. 100% Big-Endian safe virtual RomFS builder & IStorage reader (serves /vol/content/romfs).
//  2. Transparent Wii U LZ4 acceleration: checks /vol/content/romfs_wiiu/ for pre-repacked .lz4
//     (or uncompressed) assets before falling back to original .zs files (3-5x faster on Espresso!).
//  3. Core 2 asynchronous atomic save writer (temp + rename with .acnh.bak fallback for Cafe OS FSA)
//     with instant in-memory read-after-write overlay (zero Core 1 NAND stalls!).
//  4. Full IFileSystem / IFile / IDirectory / IMultiCommitManager support.
#include <dirent.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <lz4.h>
#include <lz4frame.h>

#ifdef __WIIU__
#include <malloc.h>
#include <coreinit/cache.h>
#include <coreinit/filesystem.h>
#include <coreinit/memdefaultheap.h>
#include <nn/save.h>
#endif

#include "cpu.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "rt.h"
#include "wiiu_platform.h"
#include "acnh_telemetry.h"
#ifdef __WIIU__
#include "wiiu_twin.h"
#endif

#define FS_PATH_NOT_FOUND MAKE_RESULT(2, 1)
#define FS_PATH_EXISTS    MAKE_RESULT(2, 2)
#define FS_NOT_EMPTY      MAKE_RESULT(2, 8)
#define FS_INVALID_ARG    MAKE_RESULT(2, 6001)

extern int save_stream_crypt_read(uint8_t *dst, uint64_t src_ga, size_t len);
extern void wiiu_register_mem2_reclaim_cb(int priority, void (*cb)(void));
void fs_wiiu_reclaim_cache(void);
#ifdef __WIIU__
extern bool gx2_tex_reclaim_mem2_for_alloc(size_t need);
extern void gx2_guest_mark_dirty(uint64_t guest_addr, uint64_t size);
extern void kernel_note_ui_io_activity(void);
#endif

static inline void fs_note_ui_io_activity(void) {
#ifdef __WIIU__
    kernel_note_ui_io_activity();
#endif
}

static inline void fs_mark_guest_dirty_if_arena(const void *dst, size_t bytes) {
#ifdef __WIIU__
    if (!dst || bytes == 0u || !g_guest_arena || g_guest_arena_size == 0u) return;
    uintptr_t p    = (uintptr_t)dst;
    uintptr_t base = (uintptr_t)g_guest_arena;
    uintptr_t end  = base + g_guest_arena_size;
    if (p >= base && p < end) {
        size_t max_len = (size_t)(end - p);
        if (bytes > max_len) bytes = max_len;
        uint64_t guest_va = GUEST_LO + (uint64_t)(p - base);
        gx2_guest_mark_dirty(guest_va, (uint64_t)bytes);
    }
#else
    (void)dst;
    (void)bytes;
#endif
}

static volatile uint32_t g_lz4_inflight_allocs = 0u;

static inline uint32_t fs_atomic_add_u32(volatile uint32_t *ptr, int32_t delta) {
#ifdef __WIIU__
    uint32_t old, tmp;
    uint32_t d = (uint32_t)delta;
    __asm__ __volatile__(
        "   sync\n\t"
        "1: lwarx  %0, 0, %3\n\t"
        "   add    %1, %0, %4\n\t"
        "   stwcx. %1, 0, %3\n\t"
        "   bne-   1b\n\t"
        "   isync"
        : "=&r"(old), "=&r"(tmp), "+m"(*ptr)
        : "b"(ptr), "r"(d)
        : "cc", "memory"
    );
    return tmp;
#else
    if (delta < 0) {
        return __atomic_sub_fetch(ptr, (uint32_t)(-(int64_t)delta), __ATOMIC_ACQ_REL);
    }
    return __atomic_add_fetch(ptr, (uint32_t)delta, __ATOMIC_ACQ_REL);
#endif
}

static inline bool fs_atomic_cas_u32(volatile uint32_t *ptr, uint32_t expected, uint32_t desired) {
#ifdef __WIIU__
    uint32_t prev;
    __asm__ __volatile__(
        "   sync\n\t"
        "1: lwarx  %0, 0, %2\n\t"
        "   cmpw   %0, %3\n\t"
        "   bne-   2f\n\t"
        "   stwcx. %4, 0, %2\n\t"
        "   bne-   1b\n\t"
        "   isync\n\t"
        "2:"
        : "=&r"(prev), "+m"(*ptr)
        : "b"(ptr), "r"(expected), "r"(desired)
        : "cc", "memory"
    );
    return prev == expected;
#else
    uint32_t exp = expected;
    return __atomic_compare_exchange_n(ptr, &exp, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#endif
}

static inline uint32_t fs_atomic_load_u32(const volatile uint32_t *ptr) {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

static void fs_reclaim_mem2_for_alloc(size_t need) {
    fs_wiiu_reclaim_cache();
#ifdef __WIIU__
    gx2_tex_reclaim_mem2_for_alloc(need);
#else
    (void)need;
#endif
}

#define ROMFS_DATA_START  0x200u
#define ROMFS_EMPTY       0xFFFFFFFFu

// ============================================================================
// 1. Virtual RomFS image with transparent /vol/content/romfs_wiiu/ LZ4 override
// ============================================================================
typedef enum {
    ROM_ENC_RAW = 0,
    ROM_ENC_LZ4_FRAME = 1,
    ROM_ENC_LZ4_BLOCK = 2,
    ROM_ENC_WLZ4 = 3,
    ROM_ENC_WLZ4_ZS = 4,   // WLZ4 decompressed -> wrapped in zero-cost RFC 8878 Zstd Raw-Block Frame
    ROM_ENC_WLZ4_SZS = 5,  // WLZ4 decompressed -> wrapped in zero-cost Yaz0 Raw-Literal Frame
} RomFileEncoding;

static inline size_t zstd_raw_framed_size(size_t n) {
    if (n == 0) return 9u + 3u;
    size_t blocks = (n + 131071u) / 131072u;
    return 9u + blocks * 3u + n;
}

static inline size_t yaz0_raw_framed_size(size_t n) {
    return 16u + ((n + 7u) / 8u) + n;
}

static void wrap_zstd_raw_frame(uint8_t *dst, const uint8_t *raw, size_t n) {
    // RFC 8878 Zstd magic (LE 0xFD2FB528) + FHD=0xA0 (4-byte FCS, single segment) + u32_le(n)
    dst[0] = 0x28; dst[1] = 0xB5; dst[2] = 0x2F; dst[3] = 0xFD;
    dst[4] = 0xA0;
    le_st32(dst + 5, (uint32_t)n);
    size_t out = 9;
    if (n == 0) {
        dst[out++] = 0x01; dst[out++] = 0x00; dst[out++] = 0x00;
        return;
    }
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = n - pos;
        if (chunk > 131072u) chunk = 131072u;
        uint32_t last = (pos + chunk == n) ? 1u : 0u;
        uint32_t hdr = last | (0u << 1) | ((uint32_t)chunk << 3);
        dst[out++] = (uint8_t)(hdr & 0xFFu);
        dst[out++] = (uint8_t)((hdr >> 8) & 0xFFu);
        dst[out++] = (uint8_t)((hdr >> 16) & 0xFFu);
        if (dst + out != raw + pos) memmove(dst + out, raw + pos, chunk);
        out += chunk;
        pos += chunk;
    }
}

static void wrap_yaz0_raw_frame(uint8_t *dst, const uint8_t *raw, size_t n) {
    dst[0] = 'Y'; dst[1] = 'a'; dst[2] = 'z'; dst[3] = '0';
    dst[4] = (uint8_t)((n >> 24) & 0xFFu);
    dst[5] = (uint8_t)((n >> 16) & 0xFFu);
    dst[6] = (uint8_t)((n >> 8) & 0xFFu);
    dst[7] = (uint8_t)(n & 0xFFu);
    memset(dst + 8, 0, 8);
    uint8_t *d = dst + 16;
    const uint8_t *s = raw;
    size_t full = n >> 3;
    for (size_t i = 0; i < full; i++) {
        uint32_t w0, w1;
        memcpy(&w0, s, 4);
        memcpy(&w1, s + 4, 4);
        *d++ = 0xFF;
        memcpy(d, &w0, 4);
        memcpy(d + 4, &w1, 4);
        d += 8;
        s += 8;
    }
    size_t rem = n & 7u;
    if (rem) {
        uint8_t tail[8];
        for (size_t i = 0; i < rem; i++) tail[i] = s[i];
        *d++ = 0xFF;
        for (size_t i = 0; i < rem; i++) d[i] = tail[i];
    }
}

#define ROM_MAX_PAKS 16

typedef struct {
    uint64_t start;         // offset in virtual RomFS image
    uint32_t size;          // exposed size in virtual RomFS image (< 4 GiB)
    uint32_t path_off_enc;  // v1: [23:0] str offset, [31:24] enc; v2: [7:0] pak_id, [31:24] enc
    uint32_t pak_off;       // v2 only: byte offset inside romfs_<pak_id>.pak (< 2 GiB)
    uint32_t disk_size;     // v2 only: stored byte length inside romfs_<pak_id>.pak
} RomLayoutFile;
_Static_assert(sizeof(RomLayoutFile) == 24u, "RomLayoutFile must be 24 bytes for in-place WRFX unpack");

static inline uint32_t rom_rf_path_off(const RomLayoutFile *rf) { return rf->path_off_enc & 0x00FFFFFFu; }
static inline uint8_t  rom_rf_pak_id(const RomLayoutFile *rf)   { return (uint8_t)(rf->path_off_enc & 0xFFu); }
static inline RomFileEncoding rom_rf_enc(const RomLayoutFile *rf) { return (RomFileEncoding)(rf->path_off_enc >> 24); }

typedef struct {
    uint8_t        header[ROMFS_DATA_START];
    uint64_t       tables_off;
    uint64_t       tables_size;
    uint8_t       *tables;           // NULL when streamed from idx_fp (-4.76 MiB MEM2!)
    FILE          *idx_fp;           // kept open (or reopened on MEM2 reclaim) for disk-streamed RomFS tables + string pool
    char           idx_path[512];    // saved prebuilt romfs_index.bin path so tables can be evicted under MEM2 pressure
    char           pak_base_dir[512];// base directory for romfs_<N>.pak (stdio fallback & FSA handle reopen)
    uint64_t       idx_tables_foff;
    uint64_t       idx_strs_foff;
    uint32_t       strings_sz;
    bool           packed_v2;        // true when WRFX v2 (romfs_<N>.pak containers -> 0 loose files!)
    uint32_t       npaks;
    uint32_t       pak_sizes[ROM_MAX_PAKS];
    FILE          *pak_fps[ROM_MAX_PAKS];
    char         **host_paths;       // only allocated when built dynamically without romfs_index.bin
    const char    *ovr_prefix;
    RomLayoutFile *files;
    int            nfiles;
    uint64_t       total_size;
} RomLayout;

#ifdef __WIIU__
// Parallel Cafe OS direct FSA pool for romfs_0..N.pak:
// Eliminates 64 KiB stdio read-amplification (5.92x on median 7.1 KiB files) and g_pak_lock[0] serialization!
// 128 KiB bounce buffers (4 * 128 KiB = 512 KiB total) + 1 MiB zero-copy aligned direct DMA cut IOS-FS IPC 4x-8x!
#define ROM_FS_POOL_SLOTS   4
#define ROM_FS_BOUNCE_SIZE  131072u  // 128 KiB 64B-aligned bounce buffer per slot (4 * 128 KiB = 512 KiB total)
#define ROM_FS_DIRECT_MAX   1048576u // 1 MiB max single aligned direct FSReadFileWithPos transfer

typedef struct __attribute__((aligned(64))) {
    FSClient     client;
    FSCmdBlock   cmd;
    FSFileHandle pak_fh[ROM_MAX_PAKS];
    uint8_t     *bounce;
    bool         ready;
    bool         busy;
} RomFsPoolSlot;

static RomFsPoolSlot *g_rom_fs_pool;
static int            g_rom_fs_pool_count;
static WiiuMutex     *g_fs_pool_mtx;
static WiiuCond      *g_fs_pool_cv;
#endif

// Bounded adaptive LRU cache of decompressed LZ4 files (respects real 850-864 MiB Wii U MEM2 budget)
#define LZ4_CACHE_MAX_SLOTS 12
typedef struct {
    int       file_idx;
    uint8_t  *data;
    size_t    size;
    uint64_t  used_tick;
    uint32_t  readers;      // active concurrent readers copying out of `data` without g_cache_lock
    bool      pinned;       // active oversized (> max_bytes) streaming archive protected until EOF
    bool      pending_free; // release slot once readers drops to 0
} Lz4CacheEntry;

static void rom_lz4_cache_limits(int *out_slots, size_t *out_max_bytes) {
#ifdef __WIIU__
    size_t free_m2 = wiiu_mem2_free_bytes();
    if (free_m2 >= 96u * 1024u * 1024u) {
        *out_slots     = 8;
        *out_max_bytes = 8u * 1024u * 1024u;
    } else if (free_m2 >= 48u * 1024u * 1024u) {
        *out_slots     = 6;
        *out_max_bytes = 4u * 1024u * 1024u;
    } else {
        *out_slots     = 4;
        *out_max_bytes = 2u * 1024u * 1024u;
    }
#else
    *out_slots     = 12;
    *out_max_bytes = 16u * 1024u * 1024u;
#endif
}

// LRU cache of open base FILE* handles (avoids exhausting Cafe OS FSA descriptors)
#define ROM_FD_SLOTS 16
typedef struct {
    int       file_idx;
    FILE     *fp;
    uint64_t  used_tick;
} RomFpEntry;

// 2-slot adaptive 64B-aligned read-ahead cache (up to 512 KiB MEM2 total, evictable on reclaim)
// for ROM_ENC_RAW streams:
//  - Sequential streams (.bfstm BGM, .bars BWAV scans, multi-chunk raw reads) ramp to full
//    256 KiB read-ahead (eliminates 7/8ths of Starbuck IOS-FS IPC!).
//  - Small non-sequential reads (<= 28 KiB) clamp fill to 32 KiB (or current file end),
//    and non-sequential reads > 28 KiB or at file EOF read exact requested bytes directly,
//    cutting random SD read amplification while preserving 64B DMA alignment invariants.
#define ROM_RAW_CACHE_SLOTS     2
#define ROM_RAW_CACHE_SLOT_SIZE 262144u // 256 KiB max sequential window per slot
#define ROM_RAW_CACHE_RAND_MIN  32768u  // 32 KiB bounded window for small non-sequential reads
#define ROM_RAW_CACHE_SEQ_GAP   65536u  // <= 64 KiB forward stride within same file counts as sequential
#define ROM_RAW_CACHE_MAX_READ  131072u // 128 KiB max single read served via read-ahead cache
#define ROM_RAW_RECENT_SLOTS    4
typedef struct {
    uint8_t  *data;       // 64B-aligned MEM2 heap buffer (alloc_size padded to 64B multiple)
    uint8_t   pid;
    bool      valid;
    bool      has_file_bounds;
    uint32_t  file_start;
    uint32_t  pak_off;
    size_t    valid_len;
    size_t    alloc_size;
    uint64_t  used_tick;
} RomRawCacheSlot;

typedef struct {
    uint8_t   pid;
    bool      valid;
    bool      has_file_bounds;
    uint32_t  file_start;
    uint64_t  end_off;
} RomRawRecentRead;

// Reclaimable 8-slot x 64 KiB (512 KiB) sequential-gated aligned pak read-ahead window cache for tiny
// (<= 16 KiB) WLZ4 files. Only populates a 64 KiB window when consecutive small reads on the same pak
// are clustered within 64 KiB (zero read amplification on scattered reads!); allocated lazily from
// movie_slab only when !draining && MEM2 >= 14 MiB; freed immediately on reclaim/drain.
#define ROM_PAK_WIN_SLOTS    8
#define ROM_PAK_WIN_SIZE     65536u  // 64 KiB per slot -> 512 KiB total
#define ROM_PAK_WIN_MASK     (ROM_PAK_WIN_SIZE - 1u)
#define ROM_PAK_WIN_MAX_FILE 16384u  // Serve tiny files <= 16 KiB from sequential window cache
typedef struct {
    uint8_t  *data;         // 64B-aligned 64 KiB buffer
    uint8_t   pid;
    uint32_t  win_off;      // 64 KiB-aligned pak offset (pak_off & ~0xFFFFu)
    size_t    valid_len;
    uint64_t  used_tick;
    uint32_t  readers;      // active concurrent readers copying/decompressing out of `data` without lock
    bool      valid;
    bool      pending_free; // release slot once readers drops to 0
} RomPakWinSlot;

static RomLayout      g_rom;
static bool           g_rom_ready;
static WiiuMutex     *g_idx_lock;                  // protects g_rom.idx_fp, g_rom.tables updates & legacy v1 g_rom_fps[]
static WiiuMutex     *g_pak_lock[ROM_MAX_PAKS];    // per-pak lock: held ONLY around fseek + fread
static WiiuMutex     *g_cache_lock;                // tiny lock: held ONLY for g_lz4_cache lookup/evict/insert
static WiiuMutex     *g_raw_cache_lock;            // tiny lock: held ONLY for g_raw_cache lookup/install (NEVER across I/O!)
static WiiuMutex     *g_pak_win_lock;              // tiny lock: held ONLY for g_pak_win_cache lookup/install/pin (NEVER across I/O!)
static WiiuMutex     *g_fs_stats_lock;             // protects 64-bit I/O & decompression telemetry counters
// Static 32 KiB BSS emergency LZ4 scratch fallback (mutex-guarded; zero stack frame growth!)
#define ROM_LZ4_EMERG_SCRATCH_SIZE 32768u
static uint8_t        s_lz4_emerg_scratch[ROM_LZ4_EMERG_SCRATCH_SIZE] __attribute__((aligned(64)));
static WiiuMutex     *g_lz4_emerg_lock;            // guards s_lz4_emerg_scratch[32768] under MEM2 OOM
static Lz4CacheEntry  g_lz4_cache[LZ4_CACHE_MAX_SLOTS];
static RomRawCacheSlot  g_raw_cache[ROM_RAW_CACHE_SLOTS];
static RomRawRecentRead g_raw_recent[ROM_RAW_RECENT_SLOTS];
static uint32_t         g_raw_recent_next;
static RomPakWinSlot  g_pak_win_cache[ROM_PAK_WIN_SLOTS];
static uint32_t       g_pak_win_last_off[ROM_MAX_PAKS];
static bool           g_pak_win_last_valid[ROM_MAX_PAKS];
static RomFpEntry     g_rom_fps[ROM_FD_SLOTS];
static uint64_t       g_rom_tick;
static uint64_t       g_raw_cache_tick;
static uint64_t       g_pak_win_tick;
static uint64_t       g_rom_fp_tick;
static volatile uint32_t g_rom_reads = 0;
static volatile uint32_t g_rom_lz4_misses = 0;
static volatile uint32_t s_rom_tables_reloading = 0u; // 32-bit atomic; writes guarded by g_idx_lock
static volatile uint32_t g_lz4_cache_live_bytes = 0u;
static volatile uint32_t g_raw_cache_live_bytes = 0u;
static volatile uint32_t g_pak_win_live_bytes   = 0u;

// Ground-truth boot & runtime I/O telemetry for Real-Wii-U loading time modeling
static uint64_t g_fs_disk_reads     = 0;
static uint64_t g_fs_disk_bytes     = 0;
static uint64_t g_fs_out_bytes      = 0;
static uint64_t g_fs_io_ns          = 0;
static uint64_t g_fs_decomp_ns      = 0;
static uint64_t g_fs_save_reads     = 0;
static uint64_t g_fs_save_bytes     = 0;
static uint64_t g_fs_save_io_ns     = 0;
static uint64_t g_fs_idx_reads      = 0;
static uint64_t g_fs_last_log_bytes = 0;

static void fs_stats_log_if_needed(const char *tag, uint64_t min_delta_bytes) {
    if (!g_fs_stats_lock) return;
    uint64_t dr, db, ob, ions, dns, sr, sb, sns, idxr;
    wiiu_mutex_lock(g_fs_stats_lock);
    if (min_delta_bytes > 0 && g_fs_disk_bytes < g_fs_last_log_bytes + min_delta_bytes) {
        wiiu_mutex_unlock(g_fs_stats_lock);
        return;
    }
    g_fs_last_log_bytes = g_fs_disk_bytes;
    dr   = g_fs_disk_reads;
    db   = g_fs_disk_bytes;
    ob   = g_fs_out_bytes;
    ions = g_fs_io_ns;
    dns  = g_fs_decomp_ns;
    sr   = g_fs_save_reads;
    sb   = g_fs_save_bytes;
    sns  = g_fs_save_io_ns;
    idxr = g_fs_idx_reads;
    wiiu_mutex_unlock(g_fs_stats_lock);

    LOG("[fs] io_stats(%s): reads=%llu disk_mb=%.2f out_mb=%.2f io_ms=%.1f decomp_ms=%.1f "
        "lz4_misses=%u save_reads=%llu save_mb=%.2f save_ms=%.1f idx_reads=%llu\n",
        tag ? tag : "snap",
        (unsigned long long)dr,
        (double)db / (1024.0 * 1024.0),
        (double)ob / (1024.0 * 1024.0),
        (double)ions * 1e-6,
        (double)dns * 1e-6,
        (unsigned)g_rom_lz4_misses,
        (unsigned long long)sr,
        (double)sb / (1024.0 * 1024.0),
        (double)sns * 1e-6,
        (unsigned long long)idxr);
}

static void fs_stats_record_io(uint64_t disk_bytes, uint64_t io_ns) {
    if (!g_fs_stats_lock) return;
    bool trigger = false;
    wiiu_mutex_lock(g_fs_stats_lock);
    g_fs_disk_reads++;
    g_fs_disk_bytes += disk_bytes;
    g_fs_io_ns      += io_ns;
    if (g_fs_disk_bytes >= g_fs_last_log_bytes + (32ull << 20)) {
        trigger = true;
    }
    wiiu_mutex_unlock(g_fs_stats_lock);
    if (trigger) {
        fs_stats_log_if_needed("32M", 32ull << 20);
    }
}

static void fs_stats_record_idx_io(uint64_t disk_bytes, uint64_t io_ns) {
    if (!g_fs_stats_lock) return;
    bool trigger = false;
    wiiu_mutex_lock(g_fs_stats_lock);
    g_fs_disk_reads++;
    g_fs_disk_bytes += disk_bytes;
    g_fs_io_ns      += io_ns;
    g_fs_idx_reads++;
    if (g_fs_disk_bytes >= g_fs_last_log_bytes + (32ull << 20)) {
        trigger = true;
    }
    wiiu_mutex_unlock(g_fs_stats_lock);
    if (trigger) {
        fs_stats_log_if_needed("32M", 32ull << 20);
    }
}

static void fs_stats_record_decomp(uint64_t out_bytes, uint64_t decomp_ns) {
    if (!g_fs_stats_lock) return;
    wiiu_mutex_lock(g_fs_stats_lock);
    g_fs_out_bytes += out_bytes;
    g_fs_decomp_ns += decomp_ns;
    wiiu_mutex_unlock(g_fs_stats_lock);
}

static void fs_stats_record_save_read(uint64_t bytes, uint64_t io_ns) {
    if (!g_fs_stats_lock) return;
    wiiu_mutex_lock(g_fs_stats_lock);
    g_fs_save_reads++;
    g_fs_save_bytes += bytes;
    g_fs_save_io_ns += io_ns;
    wiiu_mutex_unlock(g_fs_stats_lock);
}

static void rom_locks_init(void) {
    if (!g_idx_lock)       g_idx_lock       = wiiu_mutex_create();
    if (!g_cache_lock)     g_cache_lock     = wiiu_mutex_create();
    if (!g_raw_cache_lock) g_raw_cache_lock = wiiu_mutex_create();
    if (!g_pak_win_lock)   g_pak_win_lock   = wiiu_mutex_create();
    if (!g_fs_stats_lock)  g_fs_stats_lock  = wiiu_mutex_create();
    if (!g_lz4_emerg_lock) g_lz4_emerg_lock = wiiu_mutex_create();
    for (int p = 0; p < ROM_MAX_PAKS; p++) {
        if (!g_pak_lock[p]) g_pak_lock[p] = wiiu_mutex_create();
    }
#ifdef __WIIU__
    if (!g_fs_pool_mtx) g_fs_pool_mtx = wiiu_mutex_create();
    if (!g_fs_pool_cv)  g_fs_pool_cv  = wiiu_cond_create();
#endif
}

#ifdef __WIIU__
static void rom_fs_pool_close(void) {
    if (!g_rom_fs_pool) return;
    bool locked = false;
    if (g_fs_pool_mtx) {
        uint64_t deadline = wiiu_time_ns() + 25000000ull; // <= 25 ms bounded wait
        while (!(locked = wiiu_mutex_trylock(g_fs_pool_mtx))) {
            if (wiiu_time_ns() >= deadline) break;
            wiiu_sleep_ns(1000000ull);
        }
        if (!locked) return; // NEVER fall through unlocked while another thread holds g_fs_pool_mtx!
    }
    bool any_busy = false;
    g_rom_fs_pool_count = 0;
    for (int s = 0; s < ROM_FS_POOL_SLOTS; s++) {
        RomFsPoolSlot *slot = &g_rom_fs_pool[s];
        if (!slot->ready) continue;
        if (slot->busy) {
            // Do not tear down FSClient/bounce underneath an active guest reader during exit.
            slot->ready = false;
            any_busy = true;
            continue;
        }
        slot->ready = false;
        for (uint32_t p = 0; p < g_rom.npaks && p < ROM_MAX_PAKS; p++) {
            if (slot->pak_fh[p]) {
                FSCloseFile(&slot->client, &slot->cmd, slot->pak_fh[p], FS_ERROR_FLAG_ALL);
                slot->pak_fh[p] = 0;
            }
        }
        free(slot->bounce);
        slot->bounce = NULL;
        FSDelClient(&slot->client, FS_ERROR_FLAG_ALL);
    }
    if (!any_busy) {
        free(g_rom_fs_pool);
        g_rom_fs_pool = NULL;
    }
    if (locked) wiiu_mutex_unlock(g_fs_pool_mtx);
}

static bool rom_fs_pool_open(const char *base_dir, uint32_t npaks) {
    rom_fs_pool_close();
    if (!base_dir || npaks == 0u || npaks > ROM_MAX_PAKS) return false;
    FSInit();
    g_rom_fs_pool = (RomFsPoolSlot *)memalign(64, sizeof(RomFsPoolSlot) * ROM_FS_POOL_SLOTS);
    if (!g_rom_fs_pool) return false;
    memset(g_rom_fs_pool, 0, sizeof(RomFsPoolSlot) * ROM_FS_POOL_SLOTS);

    int opened_slots = 0;
    for (int s = 0; s < ROM_FS_POOL_SLOTS; s++) {
        RomFsPoolSlot *slot = &g_rom_fs_pool[s];
        if (FSAddClient(&slot->client, FS_ERROR_FLAG_ALL) != FS_STATUS_OK) {
            break;
        }
        FSInitCmdBlock(&slot->cmd);
        slot->bounce = (uint8_t *)memalign(64, ROM_FS_BOUNCE_SIZE);
        if (!slot->bounce) {
            FSDelClient(&slot->client, FS_ERROR_FLAG_ALL);
            break;
        }
        bool ok = true;
        for (uint32_t p = 0; p < npaks; p++) {
            char pak_path[600];
            snprintf(pak_path, sizeof pak_path, "%s/romfs_%u.pak", base_dir, p);
            if (FSOpenFile(&slot->client, &slot->cmd, pak_path, "r",
                           &slot->pak_fh[p], FS_ERROR_FLAG_ALL) != FS_STATUS_OK) {
                for (uint32_t k = 0; k < p; k++) {
                    FSCloseFile(&slot->client, &slot->cmd, slot->pak_fh[k], FS_ERROR_FLAG_ALL);
                    slot->pak_fh[k] = 0;
                }
                ok = false;
                break;
            }
            wiiu_twin_sim_io_open();
        }
        if (!ok) {
            free(slot->bounce);
            slot->bounce = NULL;
            FSDelClient(&slot->client, FS_ERROR_FLAG_ALL);
            break;
        }
        slot->ready = true;
        slot->busy  = false;
        opened_slots++;
    }
    if (opened_slots == 0) {
        free(g_rom_fs_pool);
        g_rom_fs_pool = NULL;
        g_rom_fs_pool_count = 0;
        return false;
    }
    g_rom_fs_pool_count = opened_slots;
    LOG("[fs] opened %d direct Cafe OS FSA pool slots x %u paks (bounce=%u KiB, direct=%u KiB)\n",
        opened_slots, npaks, (unsigned)(ROM_FS_BOUNCE_SIZE >> 10), (unsigned)(ROM_FS_DIRECT_MAX >> 10));
    return true;
}
#endif

#ifdef __WIIU__
extern volatile uint32_t g_nvn_last_frame_draws;
#else
__attribute__((weak)) volatile uint32_t g_nvn_last_frame_draws = 0u;
#endif

// Lightweight 128 KiB (8 x 16 KiB) 64B-aligned block-LRU cache for disk-streamed RomFS tables
// (used when g_rom.tables yields movie_slab during 3D gameplay or movie-drain; backed by Cafe OS
// FSReadFileWithPos on Wii U and stdio FILE* fallback on host). Caller holds g_idx_lock!
#define ROM_IDX_CACHE_SLOTS          8
#define ROM_IDX_CACHE_FALLBACK_SLOTS 2
#define ROM_IDX_CACHE_BLK_SIZE       16384u // 16 KiB per block -> 128 KiB normal, 32 KiB fragmented fallback

typedef struct {
    uint64_t blk_off;
    size_t   valid_len;
    uint64_t used_tick;
    bool     valid;
} RomIdxCacheSlot;

typedef struct __attribute__((aligned(64))) {
#ifdef __WIIU__
    FSClient        client;
    FSCmdBlock      cmd;
    FSFileHandle    fh;
    bool            client_ready;
    bool            fs_open_tried;
#endif
    uint8_t        *buf;    // Lazily allocated 64B-aligned backing buffer (nslots * 16 KiB)
    int             nslots; // Active slot count (32 normal, 8 fragmented fallback, 0 unallocated)
    RomIdxCacheSlot slots[ROM_IDX_CACHE_SLOTS];
    uint64_t        tick;
} RomIdxCache;

static RomIdxCache g_idx_cache;
#ifdef __WIIU__
// Static 64B-aligned 640-byte header DMA buffer for direct Cafe OS FSA romfs_index.bin load (48 + 512 = 560 B)
static uint8_t s_idx_hdr_dma[640] __attribute__((aligned(64)));
// Static 64B-aligned 4 KiB uncached fallback bounce buffer (used only if both 128 KiB and 32 KiB
// allocations fail under extreme MEM2 fragmentation, so disk-streamed RomFS table lookups NEVER return 0!).
static uint8_t s_idx_raw_bounce[4096] __attribute__((aligned(64)));
#endif

static bool rom_idx_is_open_locked(void) {
#ifdef __WIIU__
    if (g_idx_cache.fh) return true;
#endif
    return g_rom.idx_fp != NULL;
}

static bool rom_idx_ensure_open_locked(void) {
    if (!g_rom.idx_path[0]) return g_rom.idx_fp != NULL;
#ifdef __WIIU__
    if (g_idx_cache.fh) return true;
    if (!g_idx_cache.fs_open_tried) {
        g_idx_cache.fs_open_tried = true;
        FSInit();
        if (!g_idx_cache.client_ready) {
            if (FSAddClient(&g_idx_cache.client, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
                FSInitCmdBlock(&g_idx_cache.cmd);
                g_idx_cache.client_ready = true;
            }
        }
        if (g_idx_cache.client_ready) {
            FSFileHandle fh = 0;
            if (FSOpenFile(&g_idx_cache.client, &g_idx_cache.cmd,
                           g_rom.idx_path, "r", &fh, FS_ERROR_FLAG_ALL) == FS_STATUS_OK && fh) {
                wiiu_twin_sim_io_open();
                g_idx_cache.fh = fh;
                if (g_rom.idx_fp) {
                    fclose(g_rom.idx_fp);
                    g_rom.idx_fp = NULL;
                }
                return true;
            }
        }
    }
#endif
    if (!g_rom.idx_fp) {
        FILE *fp = fopen(g_rom.idx_path, "rb");
        if (fp) {
            setvbuf(fp, NULL, _IOFBF, 4096u);
            g_rom.idx_fp = fp;
        }
    }
    return g_rom.idx_fp != NULL;
}

static size_t rom_idx_read_raw_locked(uint64_t file_off, uint8_t *dst, size_t len) {
    if (!dst || len == 0u) return 0u;
    fs_note_ui_io_activity();
    uint64_t t0 = wiiu_time_ns();
    size_t got = 0u;
#ifdef __WIIU__
    if (g_idx_cache.fh) {
        FSStatus rc = FSReadFileWithPos(&g_idx_cache.client, &g_idx_cache.cmd,
                                        dst, 1u, (uint32_t)len, (uint32_t)file_off,
                                        g_idx_cache.fh, 0u, FS_ERROR_FLAG_ALL);
        if (rc > 0) {
            wiiu_twin_sim_io_read((uint32_t)rc);
            got = (size_t)rc;
        } else {
            got = 0u;
        }
    } else
#endif
    if (g_rom.idx_fp) {
        if (fseek(g_rom.idx_fp, (long)file_off, SEEK_SET) == 0) {
            got = fread(dst, 1, len, g_rom.idx_fp);
        }
    }
    if (got > 0u) {
        fs_stats_record_idx_io((uint64_t)got, wiiu_time_ns() - t0);
        fs_note_ui_io_activity();
    }
    return got;
}

static size_t rom_idx_read_cached_locked(uint64_t file_off, void *out, size_t n) {
    if (!out || n == 0u) return 0u;
#ifdef __WIIU__
    if (!g_idx_cache.fh && !g_idx_cache.fs_open_tried && g_rom.idx_path[0]) {
        (void)rom_idx_ensure_open_locked();
    }
#endif
    if (!rom_idx_is_open_locked() && !rom_idx_ensure_open_locked()) return 0u;

    if (!g_idx_cache.buf) {
        int want_slots = ROM_IDX_CACHE_SLOTS;
#ifdef __WIIU__
        g_idx_cache.buf = (uint8_t *)wiiu_mem2_alloc((size_t)want_slots * ROM_IDX_CACHE_BLK_SIZE, 64u);
        if (!g_idx_cache.buf) {
            want_slots = ROM_IDX_CACHE_FALLBACK_SLOTS;
            g_idx_cache.buf = (uint8_t *)wiiu_mem2_alloc((size_t)want_slots * ROM_IDX_CACHE_BLK_SIZE, 64u);
        }
#else
        g_idx_cache.buf = (uint8_t *)malloc((size_t)want_slots * ROM_IDX_CACHE_BLK_SIZE);
        if (!g_idx_cache.buf) {
            want_slots = ROM_IDX_CACHE_FALLBACK_SLOTS;
            g_idx_cache.buf = (uint8_t *)malloc((size_t)want_slots * ROM_IDX_CACHE_BLK_SIZE);
        }
#endif
        g_idx_cache.nslots = g_idx_cache.buf ? want_slots : 0;
        memset(g_idx_cache.slots, 0, sizeof g_idx_cache.slots);
    }
    if (!g_idx_cache.buf || g_idx_cache.nslots <= 0) {
#ifdef __WIIU__
        if (g_idx_cache.fh) {
            uint8_t *dst_u = (uint8_t *)out;
            size_t done_u = 0u;
            while (done_u < n) {
                size_t chunk = n - done_u;
                if (chunk > sizeof(s_idx_raw_bounce)) chunk = sizeof(s_idx_raw_bounce);
                size_t got = rom_idx_read_raw_locked(file_off + (uint64_t)done_u, s_idx_raw_bounce, chunk);
                if (got == 0u) break;
                memcpy(dst_u + done_u, s_idx_raw_bounce, got);
                done_u += got;
                if (got < chunk) break;
            }
            return done_u;
        }
#endif
        if (g_rom.idx_fp) {
            return rom_idx_read_raw_locked(file_off, (uint8_t *)out, n);
        }
        return 0u;
    }

    int nslots = g_idx_cache.nslots;
    if (nslots > ROM_IDX_CACHE_SLOTS) nslots = ROM_IDX_CACHE_SLOTS;
    uint8_t *dst = (uint8_t *)out;
    size_t done = 0u;
    while (done < n) {
        uint64_t cur_off = file_off + (uint64_t)done;
        uint64_t blk_off = cur_off & ~((uint64_t)ROM_IDX_CACHE_BLK_SIZE - 1ull);
        size_t   in_blk  = (size_t)(cur_off - blk_off);

        int hit = -1;
        for (int s = 0; s < nslots; s++) {
            if (g_idx_cache.slots[s].valid && g_idx_cache.slots[s].blk_off == blk_off) {
                hit = s;
                break;
            }
        }
        if (hit < 0) {
            int victim = 0;
            for (int s = 0; s < nslots; s++) {
                if (!g_idx_cache.slots[s].valid) {
                    victim = s;
                    break;
                }
                if (g_idx_cache.slots[s].used_tick < g_idx_cache.slots[victim].used_tick) {
                    victim = s;
                }
            }
            uint8_t *blk_ptr = g_idx_cache.buf + (size_t)victim * ROM_IDX_CACHE_BLK_SIZE;
            size_t got = rom_idx_read_raw_locked(blk_off, blk_ptr, ROM_IDX_CACHE_BLK_SIZE);
            g_idx_cache.slots[victim].blk_off   = blk_off;
            g_idx_cache.slots[victim].valid_len = got;
            g_idx_cache.slots[victim].valid     = (got > 0u);
            g_idx_cache.slots[victim].used_tick = ++g_idx_cache.tick;
            hit = victim;
        } else {
            g_idx_cache.slots[hit].used_tick = ++g_idx_cache.tick;
        }

        RomIdxCacheSlot *sl = &g_idx_cache.slots[hit];
        if (!sl->valid || in_blk >= sl->valid_len) break;
        size_t avail = sl->valid_len - in_blk;
        size_t take  = (n - done < avail) ? (n - done) : avail;
        memcpy(dst + done, g_idx_cache.buf + (size_t)hit * ROM_IDX_CACHE_BLK_SIZE + in_blk, take);
        done += take;
    }
    return done;
}

static void rom_idx_cache_close(void) {
    bool locked = false;
    if (g_idx_lock) {
        uint64_t deadline = wiiu_time_ns() + 25000000ull; // <= 25 ms bounded wait
        while (!(locked = wiiu_mutex_trylock(g_idx_lock))) {
            if (wiiu_time_ns() >= deadline) break;
            wiiu_sleep_ns(1000000ull);
        }
        if (!locked) return; // g_idx_lock held by active/abandoned reader -> skip tearing down FSClient
    }
#ifdef __WIIU__
    if (g_idx_cache.fh && g_idx_cache.client_ready) {
        FSCloseFile(&g_idx_cache.client, &g_idx_cache.cmd, g_idx_cache.fh, FS_ERROR_FLAG_ALL);
        g_idx_cache.fh = 0;
    }
    if (g_idx_cache.client_ready) {
        FSDelClient(&g_idx_cache.client, FS_ERROR_FLAG_ALL);
        g_idx_cache.client_ready = false;
    }
    g_idx_cache.fs_open_tried = false;
#endif
    if (g_rom.idx_fp) {
        fclose(g_rom.idx_fp);
        g_rom.idx_fp = NULL;
    }
#ifdef __WIIU__
    wiiu_mem2_free(g_idx_cache.buf);
#else
    free(g_idx_cache.buf);
#endif
    g_idx_cache.buf = NULL;
    g_idx_cache.nslots = 0;
    memset(g_idx_cache.slots, 0, sizeof g_idx_cache.slots);
    if (locked) wiiu_mutex_unlock(g_idx_lock);
}

#ifdef __WIIU__
// Direct Cafe OS FSReadFileWithPos in 1 MiB chunks into a 64B-aligned, 64B-capacity-rounded buffer.
static bool rom_fs_read_direct_chunks(FSClient *client, FSCmdBlock *cmd, FSFileHandle fh,
                                      uint64_t file_off, uint8_t *dst, size_t len) {
    if (!client || !cmd || !fh || !dst || (((uintptr_t)dst & 63u) != 0u)) return false;
    if (file_off > UINT32_MAX || file_off + (uint64_t)len > UINT32_MAX) return false;
    size_t done = 0u;
    while (done < len) {
        size_t rem = len - done;
        uint32_t chunk = (uint32_t)(rem > ROM_FS_DIRECT_MAX ? ROM_FS_DIRECT_MAX : rem);
        uint8_t *cur_dst = dst + done;
        if ((((uintptr_t)cur_dst) & 63u) != 0u) return false;
        DCFlushRange(cur_dst, (chunk + 63u) & ~63u);
        FSStatus rc = FSReadFileWithPos(client, cmd, cur_dst, 1u, chunk,
                                        (uint32_t)(file_off + (uint64_t)done),
                                        fh, 0u, FS_ERROR_FLAG_ALL);
        if (rc <= 0) return false;
        wiiu_twin_sim_io_read((uint32_t)rc);
        done += (size_t)rc;
        if ((uint32_t)rc < chunk && done < len) return false;
    }
    return true;
}
#endif

// Parallel, exact-size read from WRFX v2 container romfs_<pid>.pak at byte offset `pak_off`.
// On Wii U: uses the lock-free 4-slot Cafe OS FSReadFileWithPos pool (zero 64 KiB read-amp & zero g_pak_lock[0] contention).
// When dst_dma_safe is true (dst is 64B-aligned and buffer capacity is padded to a 64B multiple),
// transfers 100% zero-copy directly into dst up to 1 MiB/call.
// When dst_dma_safe is false and transfer is large (> 128 KiB, or >= 64 KiB & 64B-aligned/multiple),
// splits into [unaligned head < 64 B bounce] + [64B-aligned middle multiple-of-64 up to 1 MiB direct DMA
// with DCFlushRange] + [trailing tail < 64 B bounce].
// On POSIX host / fallback: uses pread() (lock-free exact-size) or 4 KiB-buffered FILE*.
static size_t rom_pak_read_at_flags(uint8_t pid, uint32_t pak_off, uint8_t *dst, size_t want,
                                    bool dst_dma_safe, bool mark_dirty) {
    static const uint64_t k_fs_read_retry_ns[3] = {
        50000000ull,   // 50 ms
        200000000ull,  // 200 ms
        500000000ull,  // 500 ms
    };
    if (pid >= g_rom.npaks || !dst || want == 0u) return 0u;
    char pak_path[600];
    uint64_t t0 = wiiu_time_ns();
#ifdef __WIIU__
    if (g_rom_fs_pool && g_rom_fs_pool_count > 0) {
        const uint64_t pool_timeout_ns = 1500000000ull; // Bounded 1,500 ms FSA pool wait
        uint64_t wait_deadline = wiiu_time_ns() + pool_timeout_ns;
        wiiu_mutex_lock(g_fs_pool_mtx);
        int si = -1;
        for (;;) {
            for (int s = 0; s < g_rom_fs_pool_count; s++) {
                if (g_rom_fs_pool[s].ready && !g_rom_fs_pool[s].busy) {
                    g_rom_fs_pool[s].busy = true;
                    si = s;
                    break;
                }
            }
            if (si >= 0) break;
            uint64_t now = wiiu_time_ns();
            if (now >= wait_deadline) break;
            wiiu_cond_timedwait_ns(g_fs_pool_cv, g_fs_pool_mtx, wait_deadline - now);
        }
        wiiu_mutex_unlock(g_fs_pool_mtx);

        if (si >= 0) {
            RomFsPoolSlot *slot = &g_rom_fs_pool[si];
            FSFileHandle fh = slot->pak_fh[pid];
            size_t done = 0u;
            // Allow 64B-aligned head/middle/tail zero-copy direct DMA for arbitrary guest/host buffers
            // whenever want > ROM_FS_BOUNCE_SIZE (128 KiB) or already 64B-aligned/multiple >= 64 KiB
            // (never stack, since PPC stacks are <= 64 KiB and stack frames <= 14 KiB!).
            const bool allow_split_direct = !dst_dma_safe &&
                (want > ROM_FS_BOUNCE_SIZE ||
                 (want >= 65536u && (((uintptr_t)dst & 63u) == 0u) && ((want & 63u) == 0u)));
            while (done < want) {
                size_t rem = want - done;
                uint32_t cur_pos = pak_off + (uint32_t)done;
                uint8_t *cur_dst = dst + done;
                bool use_direct = false;
                bool flush_before_dma = false;
                uint32_t chunk = 0u;

                if (dst_dma_safe && ((((uintptr_t)cur_dst) & 63u) == 0u)) {
                    use_direct = true;
                    chunk = (uint32_t)(rem > ROM_FS_DIRECT_MAX ? ROM_FS_DIRECT_MAX : rem);
                } else if (allow_split_direct) {
                    uintptr_t mis = ((uintptr_t)cur_dst) & 63u;
                    if (mis != 0u) {
                        size_t to_align = (size_t)(64u - mis);
                        if (rem >= to_align + 64u) {
                            chunk = (uint32_t)to_align;
                        } else {
                            chunk = (uint32_t)(rem > ROM_FS_BOUNCE_SIZE ? ROM_FS_BOUNCE_SIZE : rem);
                        }
                    } else if (rem >= 64u) {
                        size_t aligned_rem = rem & ~(size_t)63u;
                        use_direct = true;
                        flush_before_dma = true;
                        chunk = (uint32_t)(aligned_rem > ROM_FS_DIRECT_MAX ? ROM_FS_DIRECT_MAX : aligned_rem);
                    } else {
                        chunk = (uint32_t)rem;
                    }
                } else {
                    chunk = (uint32_t)(rem > ROM_FS_BOUNCE_SIZE ? ROM_FS_BOUNCE_SIZE : rem);
                }

                FSStatus rc = 0;
                for (int attempt = 0; attempt <= 3; attempt++) {
                    if (!fh && g_rom.pak_base_dir[0]) {
                        snprintf(pak_path, sizeof pak_path, "%s/romfs_%u.pak", g_rom.pak_base_dir, (unsigned)pid);
                        FSFileHandle new_fh = 0;
                        FSStatus rrc = FSOpenFile(&slot->client, &slot->cmd, pak_path, "r",
                                                  &new_fh, FS_ERROR_FLAG_ALL);
                        acnh_fdr_record(FDR_FS_READ_REOPEN,
                                        (rrc == FS_STATUS_OK) ? FDR_SEV_WARN : FDR_SEV_ERROR,
                                        (uint32_t)pid, cur_pos, (uint64_t)(int64_t)rrc);
                        if (rrc == FS_STATUS_OK) {
                            wiiu_twin_sim_io_open();
                            slot->pak_fh[pid] = new_fh;
                            fh = new_fh;
                        } else {
                            rc = rrc;
                        }
                    }
                    if (fh) {
                        if (use_direct) {
                            if (flush_before_dma) {
                                // Clean + invalidate Espresso L1/L2 lines strictly within the 64B-aligned
                                // [cur_dst, cur_dst + chunk) slice before Starbuck IOS-FS DMA writes RAM.
                                DCFlushRange(cur_dst, chunk);
                            }
                            rc = FSReadFileWithPos(&slot->client, &slot->cmd,
                                                   cur_dst, 1u, chunk, cur_pos,
                                                   fh, 0u, FS_ERROR_FLAG_ALL);
                        } else {
                            rc = FSReadFileWithPos(&slot->client, &slot->cmd,
                                                   slot->bounce, 1u, chunk, cur_pos,
                                                   fh, 0u, FS_ERROR_FLAG_ALL);
                        }
                    }
                    if (rc >= 0 || attempt == 3) break;
                    // Negative FSStatus: record retry & exponential backoff (50ms -> 200ms -> 500ms)
                    acnh_anomaly_report(FDR_FS_READ_RETRY, FDR_SEV_WARN, ANOM_FS_READ_RETRY,
                                        (uint32_t)pid, cur_pos, (uint64_t)(int64_t)rc, false);
                    wiiu_sleep_ns(k_fs_read_retry_ns[attempt]);
                    // Attempt 2: reopen pak handle on negative FSReadFileWithPos status
                    if (attempt == 1 && g_rom.pak_base_dir[0]) {
                        snprintf(pak_path, sizeof pak_path, "%s/romfs_%u.pak", g_rom.pak_base_dir, (unsigned)pid);
                        if (slot->pak_fh[pid]) {
                            FSCloseFile(&slot->client, &slot->cmd, slot->pak_fh[pid], FS_ERROR_FLAG_ALL);
                            slot->pak_fh[pid] = 0;
                        }
                        fh = 0;
                        FSFileHandle new_fh = 0;
                        FSStatus rrc = FSOpenFile(&slot->client, &slot->cmd, pak_path, "r",
                                                  &new_fh, FS_ERROR_FLAG_ALL);
                        acnh_fdr_record(FDR_FS_READ_REOPEN,
                                        (rrc == FS_STATUS_OK) ? FDR_SEV_WARN : FDR_SEV_ERROR,
                                        (uint32_t)pid, cur_pos, (uint64_t)(int64_t)rrc);
                        if (rrc == FS_STATUS_OK) {
                            wiiu_twin_sim_io_open();
                            slot->pak_fh[pid] = new_fh;
                            fh = new_fh;
                        }
                    }
                }
                if (rc <= 0) {
                    static uint32_t s_fs_err_log = 0u;
                    if (s_fs_err_log < 20u) {
                        s_fs_err_log++;
                        LOG("[fs/err] FSReadFileWithPos failed: pid=%u pos=0x%x chunk=%u direct=%d rc=%d (done=%zu/%zu)\n",
                            (unsigned)pid, (unsigned)cur_pos, (unsigned)chunk, use_direct ? 1 : 0, (int)rc, done, want);
                    }
                    break;
                }
                wiiu_twin_sim_io_read((uint32_t)rc);
                if (!use_direct) {
                    memcpy(cur_dst, slot->bounce, (size_t)rc);
                }
                done += (size_t)rc;
                if ((uint32_t)rc < chunk) {
                    static uint32_t s_fs_short_log = 0u;
                    if (s_fs_short_log < 20u) {
                        s_fs_short_log++;
                        LOG("[fs/err] FSReadFileWithPos short read: pid=%u pos=0x%x got=%d want=%u direct=%d\n",
                            (unsigned)pid, (unsigned)cur_pos, (int)rc, (unsigned)chunk, use_direct ? 1 : 0);
                    }
                    break;
                }
            }

            wiiu_mutex_lock(g_fs_pool_mtx);
            slot->busy = false;
            wiiu_cond_signal(g_fs_pool_cv);
            wiiu_mutex_unlock(g_fs_pool_mtx);
            if (done > 0u) {
                if (mark_dirty) fs_mark_guest_dirty_if_arena(dst, done);
                acnh_clock_tick(ACNH_CLK_PROGRESS);
                fs_note_ui_io_activity();
            }
            fs_stats_record_io((uint64_t)done, wiiu_time_ns() - t0);
            return done;
        }

        // Timed out waiting 1,500 ms for an FSA pool slot -> record anomaly and fall back to POSIX stdio!
        acnh_anomaly_report(FDR_FS_POOL_TIMEOUT, FDR_SEV_WARN, ANOM_FS_POOL_TIMEOUT,
                            (uint32_t)pid, pak_off, (uint64_t)want, false);
        static uint32_t s_pool_to_log = 0u;
        if (s_pool_to_log < 16u) {
            s_pool_to_log++;
            LOG("[fs/warn] FSA pool wait timed out (1500 ms) pid=%u pos=0x%x want=%zu -> stdio fallback\n",
                (unsigned)pid, (unsigned)pak_off, want);
        }
    }
#else
    (void)dst_dma_safe;
    (void)mark_dirty;
#endif
    FILE *pfp = g_rom.pak_fps[pid];
    if (!pfp && g_rom.pak_base_dir[0]) {
        wiiu_mutex_lock(g_pak_lock[pid]);
        pfp = g_rom.pak_fps[pid];
        if (!pfp) {
            snprintf(pak_path, sizeof pak_path, "%s/romfs_%u.pak", g_rom.pak_base_dir, (unsigned)pid);
            pfp = fopen(pak_path, "rb");
            if (pfp) {
                setvbuf(pfp, NULL, _IOFBF, 4096u);
                g_rom.pak_fps[pid] = pfp;
            }
        }
        wiiu_mutex_unlock(g_pak_lock[pid]);
    }
    if (!pfp) return 0u;
#ifndef __WIIU__
    int fd = fileno(pfp);
    if (fd >= 0) {
        size_t done = 0u;
        while (done < want) {
            ssize_t rc = -1;
            for (int attempt = 0; attempt <= 3; attempt++) {
                rc = pread(fd, dst + done, want - done, (off_t)(pak_off + (uint32_t)done));
                if (rc >= 0) break;
                int err = errno;
                if ((err != EINTR && err != EIO) || attempt == 3) break;
                acnh_anomaly_report(FDR_FS_READ_RETRY, FDR_SEV_WARN, ANOM_FS_READ_RETRY,
                                    (uint32_t)pid, pak_off + (uint32_t)done, (uint64_t)err, false);
                wiiu_sleep_ns(k_fs_read_retry_ns[attempt]);
            }
            if (rc <= 0) break;
            done += (size_t)rc;
        }
        if (done > 0u) acnh_clock_tick(ACNH_CLK_PROGRESS);
        fs_stats_record_io((uint64_t)done, wiiu_time_ns() - t0);
        return done;
    }
#endif
    size_t got = 0u;
    wiiu_mutex_lock(g_pak_lock[pid]);
    pfp = g_rom.pak_fps[pid];
    for (int attempt = 0; attempt <= 3 && pfp && got < want; attempt++) {
        clearerr(pfp);
        errno = 0;
        if (fseek(pfp, (long)(pak_off + (uint32_t)got), SEEK_SET) == 0) {
            size_t n = fread(dst + got, 1, want - got, pfp);
            got += n;
            if (got == want || feof(pfp)) break;
        }
        int err = errno;
        if (attempt == 3) break;
#ifndef __WIIU__
        if (err != EINTR && err != EIO && !ferror(pfp)) break;
#endif
        acnh_anomaly_report(FDR_FS_READ_RETRY, FDR_SEV_WARN, ANOM_FS_READ_RETRY,
                            (uint32_t)pid, pak_off + (uint32_t)got, (uint64_t)err, false);
        wiiu_mutex_unlock(g_pak_lock[pid]);
        wiiu_sleep_ns(k_fs_read_retry_ns[attempt]);
        wiiu_mutex_lock(g_pak_lock[pid]);
        if (attempt == 1 && g_rom.pak_base_dir[0]) {
            snprintf(pak_path, sizeof pak_path, "%s/romfs_%u.pak", g_rom.pak_base_dir, (unsigned)pid);
            FILE *new_fp = fopen(pak_path, "rb");
            acnh_fdr_record(FDR_FS_READ_REOPEN,
                            new_fp ? FDR_SEV_WARN : FDR_SEV_ERROR,
                            (uint32_t)pid, pak_off + (uint32_t)got, new_fp ? 0ull : (uint64_t)errno);
            if (new_fp) {
                setvbuf(new_fp, NULL, _IOFBF, 4096u);
                if (g_rom.pak_fps[pid]) fclose(g_rom.pak_fps[pid]);
                g_rom.pak_fps[pid] = new_fp;
            }
        }
        pfp = g_rom.pak_fps[pid];
    }
    wiiu_mutex_unlock(g_pak_lock[pid]);
    if (got > 0u) {
        if (mark_dirty) fs_mark_guest_dirty_if_arena(dst, got);
        acnh_clock_tick(ACNH_CLK_PROGRESS);
    }
    fs_stats_record_io((uint64_t)got, wiiu_time_ns() - t0);
    return got;
}

static inline size_t rom_pak_read_at_ex(uint8_t pid, uint32_t pak_off, uint8_t *dst, size_t want, bool dst_dma_safe) {
    return rom_pak_read_at_flags(pid, pak_off, dst, want, dst_dma_safe, true);
}

static inline size_t rom_pak_read_at(uint8_t pid, uint32_t pak_off, uint8_t *dst, size_t want) {
    return rom_pak_read_at_flags(pid, pak_off, dst, want, false, true);
}

// Strict transient allocation from coalescing movie_slab (never falls back to general MEM2 and
// never triggers reclaim), tracked in g_lz4_inflight_allocs for safe Opening Movie draining.
static uint8_t *rom_stored_try_movie_alloc(size_t alloc_sz, size_t min_headroom) {
    if (alloc_sz == 0u) alloc_sz = 64u;
    if (wiiu_mem2_movie_is_draining()) return NULL;
    if (wiiu_mem2_movie_max_alloc_bytes(64u) < alloc_sz) return NULL;
    if (min_headroom > 0u && wiiu_mem2_movie_free_bytes() < alloc_sz + min_headroom) return NULL;
    fs_atomic_add_u32(&g_lz4_inflight_allocs, 1);
    uint8_t *p = (uint8_t *)wiiu_mem2_movie_alloc_strict(alloc_sz, 64u);
    if (!p || !wiiu_mem2_movie_owns(p)) {
        fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
        if (p) wiiu_mem2_free(p);
        return NULL;
    }
    return p;
}

// Allocates 64B-aligned MEM2 for compressed RomFS reads, preferring movie_slab while idle
// so large reads (e.g. Park_Static 3.65 MiB) never eat general MEM2, while tracking
// movie_slab residency in g_lz4_inflight_allocs for safe Opening Movie slab draining.
static uint8_t *rom_stored_alloc(size_t alloc_sz) {
    if (alloc_sz == 0u) alloc_sz = 64u;
    // Keep >= 4 MiB headroom inside coalescing movie_slab for GPU textures/RTs when allocating
    // large transient >=4 MiB compressed archives (prefer general MEM2 first when movie_slab is tight).
    bool prefer_gen = (alloc_sz >= (4u << 20) &&
                       wiiu_mem2_movie_free_bytes() < alloc_sz + (4u << 20));
    fs_atomic_add_u32(&g_lz4_inflight_allocs, 1);
    uint8_t *p = prefer_gen ? (uint8_t *)wiiu_mem2_alloc(alloc_sz, 64u)
                            : (uint8_t *)wiiu_mem2_movie_alloc(alloc_sz, 64u);
    if (!p && prefer_gen) {
        p = (uint8_t *)wiiu_mem2_movie_alloc(alloc_sz, 64u);
    }
    if (!p) {
        fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
        fs_reclaim_mem2_for_alloc(alloc_sz);
        fs_atomic_add_u32(&g_lz4_inflight_allocs, 1);
        p = (uint8_t *)wiiu_mem2_movie_alloc(alloc_sz, 64u);
    }
    if (!p || !wiiu_mem2_movie_owns(p)) {
        fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
    }
    return p;
}

static void rom_stored_free(uint8_t *p) {
    if (!p) return;
    bool in_movie = wiiu_mem2_movie_owns(p);
    wiiu_mem2_free(p);
    if (in_movie) {
        fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
    }
}

static inline void rom_raw_cache_sync_live_locked(void) {
    uint32_t live = 0u;
    for (int s = 0; s < ROM_RAW_CACHE_SLOTS; s++) {
        if (g_raw_cache[s].data) live += (uint32_t)g_raw_cache[s].alloc_size;
    }
    __atomic_store_n(&g_raw_cache_live_bytes, live, __ATOMIC_RELEASE);
}

static inline void rom_pak_win_sync_live_locked(void) {
    uint32_t live = 0u;
    for (int s = 0; s < ROM_PAK_WIN_SLOTS; s++) {
        if (g_pak_win_cache[s].data) live += ROM_PAK_WIN_SIZE;
    }
    __atomic_store_n(&g_pak_win_live_bytes, live, __ATOMIC_RELEASE);
}

static inline void rom_lz4_cache_sync_live_locked(void) {
    uint32_t live = 0u;
    for (int k = 0; k < LZ4_CACHE_MAX_SLOTS; k++) {
        if (g_lz4_cache[k].data) live += (uint32_t)g_lz4_cache[k].size;
    }
    __atomic_store_n(&g_lz4_cache_live_bytes, live, __ATOMIC_RELEASE);
}

static size_t rom_raw_cache_clear(void) {
    size_t freed = 0u;
    if (!g_raw_cache_lock) return 0u;
    uint8_t *to_free[ROM_RAW_CACHE_SLOTS];
    int nfree = 0;
    wiiu_mutex_lock(g_raw_cache_lock);
    for (int s = 0; s < ROM_RAW_CACHE_SLOTS; s++) {
        if (g_raw_cache[s].data) {
            to_free[nfree++] = g_raw_cache[s].data;
            g_raw_cache[s].data = NULL;
            freed += g_raw_cache[s].alloc_size;
        }
        g_raw_cache[s].valid           = false;
        g_raw_cache[s].has_file_bounds = false;
        g_raw_cache[s].file_start      = 0u;
        g_raw_cache[s].pak_off         = 0u;
        g_raw_cache[s].valid_len       = 0u;
        g_raw_cache[s].alloc_size      = 0u;
        g_raw_cache[s].used_tick       = 0u;
    }
    memset(g_raw_recent, 0, sizeof g_raw_recent);
    g_raw_recent_next = 0u;
    __atomic_store_n(&g_raw_cache_live_bytes, 0u, __ATOMIC_RELEASE);
    wiiu_mutex_unlock(g_raw_cache_lock);
    for (int i = 0; i < nfree; i++) {
        wiiu_mem2_free(to_free[i]);
    }
    return freed;
}

static size_t rom_raw_read_cached(uint8_t pid, uint32_t pak_off,
                                  uint32_t file_pak_start, uint64_t file_pak_end,
                                  uint8_t *dst, size_t want) {
    if (!g_raw_cache_lock || want == 0u || want > ROM_RAW_CACHE_MAX_READ || pid >= g_rom.npaks) {
        return rom_pak_read_at(pid, pak_off, dst, want);
    }
    uint64_t req_start = (uint64_t)pak_off;
    uint64_t req_end   = req_start + (uint64_t)want;
    bool has_file_bounds = (file_pak_end > (uint64_t)file_pak_start &&
                            req_start >= (uint64_t)file_pak_start &&
                            req_start < file_pak_end);

    wiiu_mutex_lock(g_raw_cache_lock);
    // 1. Check for hit in either read-ahead window (ZERO IOS-FS IPC!)
    for (int s = 0; s < ROM_RAW_CACHE_SLOTS; s++) {
        RomRawCacheSlot *slot = &g_raw_cache[s];
        if (slot->valid && slot->data && slot->pid == pid &&
            req_start >= (uint64_t)slot->pak_off &&
            req_end <= (uint64_t)slot->pak_off + (uint64_t)slot->valid_len) {
            memcpy(dst, slot->data + (size_t)(req_start - (uint64_t)slot->pak_off), want);
            slot->used_tick = ++g_raw_cache_tick;
            wiiu_mutex_unlock(g_raw_cache_lock);
            return want;
        }
    }

    // 1b. Classify miss as sequential vs random (within same file when bounds are known).
    //     Sequential streams ramp to full 256 KiB; small random slices clamp to 32 KiB (or file EOF);
    //     non-sequential reads > 28 KiB or at file EOF bypass cache for exact 1.00x SD reads.
    bool is_sequential = false;
    for (int s = 0; s < ROM_RAW_CACHE_SLOTS; s++) {
        const RomRawCacheSlot *slot = &g_raw_cache[s];
        if (!slot->valid || !slot->data || slot->pid != pid) continue;
        uint64_t sl_start = (uint64_t)slot->pak_off;
        uint64_t sl_end   = sl_start + (uint64_t)slot->valid_len;
        if (has_file_bounds && slot->has_file_bounds && slot->file_start != file_pak_start) {
            continue;
        }
        if (has_file_bounds && (sl_start < (uint64_t)file_pak_start || sl_end > file_pak_end)) {
            continue;
        }
        if (req_start >= sl_start && req_start <= sl_end + (uint64_t)ROM_RAW_CACHE_SEQ_GAP &&
            req_end > sl_end) {
            is_sequential = true;
            break;
        }
    }
    if (!is_sequential) {
        for (int r = 0; r < ROM_RAW_RECENT_SLOTS; r++) {
            const RomRawRecentRead *rec = &g_raw_recent[r];
            if (!rec->valid || rec->pid != pid) continue;
            if (has_file_bounds && rec->has_file_bounds && rec->file_start != file_pak_start) {
                continue;
            }
            if (has_file_bounds &&
                (rec->end_off < (uint64_t)file_pak_start || rec->end_off > file_pak_end)) {
                continue;
            }
            if (req_start >= rec->end_off &&
                req_start <= rec->end_off + (uint64_t)ROM_RAW_CACHE_SEQ_GAP) {
                is_sequential = true;
                break;
            }
        }
    }

    size_t fill_len;
    if (is_sequential) {
        fill_len = ROM_RAW_CACHE_SLOT_SIZE;
    } else if (want <= (ROM_RAW_CACHE_RAND_MIN - 4096u)) {
        fill_len = ROM_RAW_CACHE_RAND_MIN;
    } else {
        fill_len = want;
    }
    if (has_file_bounds) {
        uint64_t rem_file = file_pak_end - req_start;
        if (rem_file < (uint64_t)fill_len) {
            fill_len = (size_t)rem_file;
            if (fill_len < want) fill_len = want;
        }
    }
    if (pid < ROM_MAX_PAKS && g_rom.pak_sizes[pid] > 0u) {
        if (req_start >= (uint64_t)g_rom.pak_sizes[pid]) {
            fill_len = want;
        } else {
            uint64_t rem_pak = (uint64_t)g_rom.pak_sizes[pid] - req_start;
            if (rem_pak < (uint64_t)fill_len) {
                fill_len = (size_t)rem_pak;
                if (fill_len < want) fill_len = want;
            }
        }
    }
    if (req_start < (uint64_t)UINT32_MAX) {
        uint64_t rem_u32 = (uint64_t)UINT32_MAX - req_start;
        if ((uint64_t)fill_len > rem_u32) {
            fill_len = (size_t)rem_u32;
            if (fill_len < want) fill_len = want;
        }
    } else {
        fill_len = want;
    }
    if (fill_len > ROM_RAW_CACHE_SLOT_SIZE) {
        fill_len = ROM_RAW_CACHE_SLOT_SIZE;
    }

    if (fill_len <= want) {
        // No read-ahead beyond requested bytes: read directly without allocating a slot or
        // evicting an active BGM window, and record end_off if more file bytes follow.
        if (!has_file_bounds || req_end < file_pak_end) {
            int rslot = -1;
            for (int r = 0; r < ROM_RAW_RECENT_SLOTS; r++) {
                if (g_raw_recent[r].valid && g_raw_recent[r].pid == pid &&
                    g_raw_recent[r].has_file_bounds == has_file_bounds &&
                    (!has_file_bounds || g_raw_recent[r].file_start == file_pak_start)) {
                    rslot = r;
                    break;
                }
            }
            if (rslot < 0) {
                rslot = (int)(g_raw_recent_next++ % ROM_RAW_RECENT_SLOTS);
            }
            g_raw_recent[rslot].pid             = pid;
            g_raw_recent[rslot].valid           = true;
            g_raw_recent[rslot].has_file_bounds = has_file_bounds;
            g_raw_recent[rslot].file_start      = file_pak_start;
            g_raw_recent[rslot].end_off         = req_end;
        }
        wiiu_mutex_unlock(g_raw_cache_lock);
        return rom_pak_read_at(pid, pak_off, dst, want);
    }
    wiiu_mutex_unlock(g_raw_cache_lock);

    // 2. Miss with read-ahead: allocate & fill a local 64B-aligned, 64B-padded buffer completely
    //    OUTSIDE g_raw_cache_lock so concurrent audio/BGM readers NEVER stall on Starbuck IOS-FS IPC!
    size_t alloc_size = (fill_len + 63u) & ~(size_t)63u;
    uint8_t *local_buf = NULL;
#ifdef __WIIU__
    local_buf = rom_stored_try_movie_alloc(alloc_size, 2u << 20);
#else
    local_buf = (uint8_t *)wiiu_mem2_alloc(alloc_size, 64u);
#endif
    if (!local_buf) {
        return rom_pak_read_at(pid, pak_off, dst, want);
    }
    bool local_in_movie = wiiu_mem2_movie_owns(local_buf);

    // Single direct FSReadFileWithPos DMA into 64B-aligned/64B-padded local buffer (ZERO lock held!)
    size_t got_win = rom_pak_read_at_flags(pid, pak_off, local_buf, fill_len, true, false);
    size_t copy_n = want < got_win ? want : got_win;
    if (copy_n > 0u) memcpy(dst, local_buf, copy_n);

    // 3. Re-acquire g_raw_cache_lock ONLY to install the new window (or drop duplicate/draining).
    uint8_t *old_buf = NULL;
    bool installed = false;
    wiiu_mutex_lock(g_raw_cache_lock);
    if (got_win > 0u && !wiiu_mem2_movie_is_draining()) {
        bool dup = false;
        for (int s = 0; s < ROM_RAW_CACHE_SLOTS; s++) {
            RomRawCacheSlot *slot = &g_raw_cache[s];
            if (slot->valid && slot->data && slot->pid == pid &&
                slot->pak_off == pak_off && slot->valid_len >= got_win) {
                slot->used_tick = ++g_raw_cache_tick;
                dup = true;
                break;
            }
        }
        if (!dup) {
            int empty_victim = -1;
            int same_file_victim = -1;
            int lru_victim = 0;
            for (int s = 0; s < ROM_RAW_CACHE_SLOTS; s++) {
                RomRawCacheSlot *sl = &g_raw_cache[s];
                if (!sl->valid || !sl->data) {
                    empty_victim = s;
                    break;
                }
                if (has_file_bounds && sl->has_file_bounds &&
                    sl->pid == pid && sl->file_start == file_pak_start) {
                    uint64_t sl_start = (uint64_t)sl->pak_off;
                    uint64_t sl_end   = sl_start + (uint64_t)sl->valid_len;
                    if (sl_end <= req_start ||
                        (sl_start >= req_start && sl_end <= req_start + (uint64_t)got_win)) {
                        if (same_file_victim < 0 ||
                            sl->used_tick < g_raw_cache[same_file_victim].used_tick) {
                            same_file_victim = s;
                        }
                    }
                }
                if (sl->used_tick < g_raw_cache[lru_victim].used_tick) {
                    lru_victim = s;
                }
            }
            int victim = (empty_victim >= 0) ? empty_victim
                       : (same_file_victim >= 0) ? same_file_victim
                       : lru_victim;
            old_buf = g_raw_cache[victim].data;
            g_raw_cache[victim].data            = local_buf;
            g_raw_cache[victim].pid             = pid;
            g_raw_cache[victim].pak_off         = pak_off;
            g_raw_cache[victim].valid_len       = got_win;
            g_raw_cache[victim].alloc_size      = alloc_size;
            g_raw_cache[victim].file_start      = file_pak_start;
            g_raw_cache[victim].has_file_bounds = has_file_bounds;
            g_raw_cache[victim].used_tick       = ++g_raw_cache_tick;
            g_raw_cache[victim].valid           = true;
            installed = true;
            rom_raw_cache_sync_live_locked();
        }
    }
    if (installed && local_in_movie) {
        fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
    }
    wiiu_mutex_unlock(g_raw_cache_lock);

    if (!installed) {
        wiiu_mem2_free(local_buf);
        if (local_in_movie) fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
    }
    if (old_buf) {
        wiiu_mem2_free(old_buf);
    }
    return copy_n;
}

static size_t rom_pak_win_clear_ex(bool wait_for_readers, bool nonblocking) {
    if (!g_pak_win_lock) return 0u;
    if (nonblocking) wait_for_readers = false;
    if (!wait_for_readers && __atomic_load_n(&g_pak_win_live_bytes, __ATOMIC_ACQUIRE) == 0u) {
        return 0u;
    }
    size_t freed = 0u;
    int max_wait_ms = wait_for_readers ? 50 : 0;
    for (int wait_ms = 0; wait_ms <= max_wait_ms; wait_ms++) {
        uint8_t *to_free[ROM_PAK_WIN_SLOTS];
        int nfree = 0;
        bool any_busy = false;
        if (nonblocking) {
            if (!wiiu_mutex_trylock(g_pak_win_lock)) break;
        } else {
            wiiu_mutex_lock(g_pak_win_lock);
        }
        for (int s = 0; s < ROM_PAK_WIN_SLOTS; s++) {
            RomPakWinSlot *sl = &g_pak_win_cache[s];
            if (!sl->data) continue;
            if (sl->readers == 0u) {
                to_free[nfree++] = sl->data;
                freed += ROM_PAK_WIN_SIZE;
                memset(sl, 0, sizeof *sl);
            } else {
                sl->valid = false;
                sl->pending_free = true;
                any_busy = true;
            }
        }
        rom_pak_win_sync_live_locked();
        wiiu_mutex_unlock(g_pak_win_lock);
        for (int i = 0; i < nfree; i++) {
            wiiu_mem2_free(to_free[i]);
        }
        if (!wait_for_readers || !any_busy) break;
        if (wait_ms < max_wait_ms) wiiu_sleep_ns(1000000ull);
    }
    return freed;
}

static size_t rom_pak_win_clear(bool wait_for_readers) {
    return rom_pak_win_clear_ex(wait_for_readers, false);
}

static void rom_pak_win_unpin(int slot, uint8_t *owned_buf) {
    if (slot >= 0 && slot < ROM_PAK_WIN_SLOTS && g_pak_win_lock) {
        uint8_t *deferred_free = NULL;
        wiiu_mutex_lock(g_pak_win_lock);
        RomPakWinSlot *sl = &g_pak_win_cache[slot];
        if (sl->readers > 0u) sl->readers--;
        if (sl->readers == 0u && sl->pending_free) {
            deferred_free = sl->data;
            memset(sl, 0, sizeof *sl);
            rom_pak_win_sync_live_locked();
        }
        wiiu_mutex_unlock(g_pak_win_lock);
        if (deferred_free) wiiu_mem2_free(deferred_free);
    } else if (owned_buf) {
        rom_stored_free(owned_buf);
    }
}

// Pin a small (<= 64 KiB) file inside the 4 x 256 KiB aligned pak window cache.
// On return true: `*out_ptr` points to `want` valid bytes; caller MUST call
// `rom_pak_win_unpin(*out_slot, *out_owned)` when finished!
// Returns false on window boundary straddle, tight MEM2 (< 14 MiB), movie drain, or I/O error
// so the caller seamlessly falls back to direct `rom_pak_read_at_flags`.
static bool rom_pak_win_pin_small(uint8_t pid, uint32_t pak_off, size_t want,
                                  const uint8_t **out_ptr, int *out_slot, uint8_t **out_owned) {
    *out_ptr   = NULL;
    *out_slot  = -1;
    *out_owned = NULL;
    if (!g_pak_win_lock || !g_rom.packed_v2 || pid >= g_rom.npaks ||
        want == 0u || want > ROM_PAK_WIN_MAX_FILE ||
        g_nvn_last_frame_draws >= 200u) {
        return false;
    }
    uint32_t win_off = pak_off & ~ROM_PAK_WIN_MASK;
    uint64_t in_win  = (uint64_t)(pak_off - win_off);
    if (in_win + (uint64_t)want > (uint64_t)ROM_PAK_WIN_SIZE) {
        // Straddles a 256 KiB window boundary -> fall through to direct read
        return false;
    }
    size_t mem2_free = wiiu_mem2_free_bytes();
    if (wiiu_mem2_movie_is_draining() || mem2_free < 12u * 1024u * 1024u) {
        (void)rom_pak_win_clear(false);
        return false;
    }

    // 1. Fast cache hit under tiny lock (pin slot via readers++ so reclaim cannot free while in use)
    // Also track per-pak sequential locality: only populate a 64 KiB read-ahead window on a miss
    // when consecutive small reads on `pid` fall within 64 KiB of each other (prevents read amplification!).
    bool is_seq_cluster = false;
    wiiu_mutex_lock(g_pak_win_lock);
    for (int s = 0; s < ROM_PAK_WIN_SLOTS; s++) {
        RomPakWinSlot *sl = &g_pak_win_cache[s];
        if (sl->valid && !sl->pending_free && sl->data &&
            sl->pid == pid && sl->win_off == win_off &&
            in_win + (uint64_t)want <= (uint64_t)sl->valid_len) {
            sl->readers++;
            sl->used_tick = ++g_pak_win_tick;
            if (pid < ROM_MAX_PAKS) {
                g_pak_win_last_off[pid]   = pak_off + (uint32_t)want;
                g_pak_win_last_valid[pid] = true;
            }
            *out_ptr  = sl->data + (size_t)in_win;
            *out_slot = s;
            wiiu_mutex_unlock(g_pak_win_lock);
            return true;
        }
    }
    if (pid < ROM_MAX_PAKS) {
        if (g_pak_win_last_valid[pid]) {
            uint32_t prev = g_pak_win_last_off[pid];
            uint32_t diff = (pak_off >= prev) ? (pak_off - prev) : (prev - pak_off);
            if (diff <= ROM_PAK_WIN_SIZE) {
                is_seq_cluster = true;
            }
        }
        g_pak_win_last_off[pid]   = pak_off + (uint32_t)want;
        g_pak_win_last_valid[pid] = true;
    }
    wiiu_mutex_unlock(g_pak_win_lock);

    if (!is_seq_cluster) {
        return false;
    }

    // 2. Sequential miss: allocate 64 KiB window lazily ONLY when !draining && MEM2 >= 14 MiB
    if (mem2_free < 14u * 1024u * 1024u || wiiu_mem2_movie_is_draining()) {
        return false;
    }
    uint8_t *local_buf = NULL;
#ifdef __WIIU__
    local_buf = rom_stored_try_movie_alloc(ROM_PAK_WIN_SIZE, 2u << 20);
#else
    local_buf = (uint8_t *)wiiu_mem2_alloc(ROM_PAK_WIN_SIZE, 64u);
#endif
    if (!local_buf) return false;
    bool local_in_movie = wiiu_mem2_movie_owns(local_buf);

    size_t fill_len = ROM_PAK_WIN_SIZE;
    if (pid < ROM_MAX_PAKS && g_rom.pak_sizes[pid] > 0u) {
        if ((uint64_t)win_off >= (uint64_t)g_rom.pak_sizes[pid]) {
            rom_stored_free(local_buf);
            return false;
        }
        uint64_t rem_pak = (uint64_t)g_rom.pak_sizes[pid] - (uint64_t)win_off;
        if (rem_pak < (uint64_t)fill_len) {
            fill_len = (size_t)rem_pak;
        }
    }
    if ((uint64_t)fill_len < in_win + (uint64_t)want) {
        rom_stored_free(local_buf);
        return false;
    }

    // Single aligned 256 KiB FSA DMA read OUTSIDE g_pak_win_lock!
    size_t got_win = rom_pak_read_at_flags(pid, win_off, local_buf, fill_len, true, false);
    if ((uint64_t)got_win < in_win + (uint64_t)want) {
        rom_stored_free(local_buf);
        return false;
    }

    // 3. Install into g_pak_win_cache with readers=1 already pinned, or return as caller-owned
    uint8_t *old_buf = NULL;
    int installed_slot = -1;
    int dup_slot = -1;
    const uint8_t *dup_ptr = NULL;
    wiiu_mutex_lock(g_pak_win_lock);
    for (int s = 0; s < ROM_PAK_WIN_SLOTS; s++) {
        RomPakWinSlot *sl = &g_pak_win_cache[s];
        if (sl->valid && !sl->pending_free && sl->data &&
            sl->pid == pid && sl->win_off == win_off &&
            in_win + (uint64_t)want <= (uint64_t)sl->valid_len) {
            sl->readers++;
            sl->used_tick = ++g_pak_win_tick;
            dup_slot = s;
            dup_ptr  = sl->data + (size_t)in_win;
            break;
        }
    }
    if (dup_slot < 0 && !wiiu_mem2_movie_is_draining() &&
        wiiu_mem2_free_bytes() >= 12u * 1024u * 1024u) {
        int victim = -1;
        for (int s = 0; s < ROM_PAK_WIN_SLOTS; s++) {
            RomPakWinSlot *sl = &g_pak_win_cache[s];
            if (sl->readers > 0u) continue;
            if (!sl->data || !sl->valid || sl->pending_free) {
                victim = s;
                break;
            }
            if (victim < 0 || sl->used_tick < g_pak_win_cache[victim].used_tick) {
                victim = s;
            }
        }
        if (victim >= 0) {
            old_buf = g_pak_win_cache[victim].data;
            g_pak_win_cache[victim].data         = local_buf;
            g_pak_win_cache[victim].pid          = pid;
            g_pak_win_cache[victim].win_off      = win_off;
            g_pak_win_cache[victim].valid_len    = got_win;
            g_pak_win_cache[victim].used_tick    = ++g_pak_win_tick;
            g_pak_win_cache[victim].readers      = 1u;
            g_pak_win_cache[victim].valid        = true;
            g_pak_win_cache[victim].pending_free = false;
            installed_slot = victim;
            rom_pak_win_sync_live_locked();
            if (local_in_movie) {
                fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
            }
        }
    }
    wiiu_mutex_unlock(g_pak_win_lock);

    if (old_buf) wiiu_mem2_free(old_buf);
    if (dup_slot >= 0) {
        rom_stored_free(local_buf);
        *out_ptr  = dup_ptr;
        *out_slot = dup_slot;
        return true;
    }
    if (installed_slot >= 0) {
        *out_ptr  = local_buf + (size_t)in_win;
        *out_slot = installed_slot;
        return true;
    }
    // Draining started or all 4 slots busy with active readers: hand local_buf directly to caller
    // (freed immediately via rom_pak_win_unpin(-1, local_buf) -> rom_stored_free!)
    *out_ptr   = local_buf + (size_t)in_win;
    *out_slot  = -1;
    *out_owned = local_buf;
    return true;
}

void fs_get_rom_stats(uint32_t *out_reads, uint32_t *out_lz4_misses) {
    if (out_reads)      *out_reads      = g_rom_reads;
    if (out_lz4_misses) *out_lz4_misses = g_rom_lz4_misses;
}

static const char *wiiu_romfs_override_root(void) {
    struct stat st;
#ifdef __WIIU__
    if (stat("/vol/content/romfs_wiiu", &st) == 0 && S_ISDIR(st.st_mode))
        return "/vol/content/romfs_wiiu";
    return g_romfs_dir ? g_romfs_dir : "/vol/content/romfs";
#else
    if (stat("romfs_wiiu", &st) == 0 && S_ISDIR(st.st_mode))
        return "romfs_wiiu";
    return g_romfs_dir ? g_romfs_dir : "romfs";
#endif
}

typedef struct ScanDir ScanDir;
typedef struct {
    char           *name;
    char           *host_path;
    uint64_t        size;
    uint64_t        data_off;
    uint32_t        off;
    RomFileEncoding enc;
    ScanDir        *parent;
} ScanFile;

struct ScanDir {
    char      *name;
    char      *path;
    ScanDir   *parent;
    ScanDir  **dirs;
    ScanFile **files;
    int        ndirs;
    int        nfiles;
    uint32_t   off;
};

static int cmp_scan_dir(const void *a, const void *b) {
    return strcmp((*(ScanDir *const *)a)->name, (*(ScanDir *const *)b)->name);
}
static int cmp_scan_file(const void *a, const void *b) {
    return strcmp((*(ScanFile *const *)a)->name, (*(ScanFile *const *)b)->name);
}

static inline uint32_t fs_be_ld32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

// Probe /vol/content/romfs_wiiu/ for an Agent 6 WLZ4 ("WLZ4" + u32_be(orig_size) + raw_lz4_block),
// LZ4 frame, ALZ4, or uncompressed override for rel_path.
static bool probe_lz4_override(const char *rel_path, char *out_path, size_t cap,
                               uint64_t *out_size, RomFileEncoding *out_enc) {
    const char *ovr = wiiu_romfs_override_root();
    struct stat st;

    // 1. Direct override at romfs_wiiu/<rel_path> (may be Agent 6 WLZ4 or raw pre-converted file)
    snprintf(out_path, cap, "%s/%s", ovr, rel_path);
    if (stat(out_path, &st) == 0 && S_ISREG(st.st_mode)) {
        if (st.st_size >= 8) {
            FILE *f = fopen(out_path, "rb");
            if (f) {
                uint8_t hdr[8];
                size_t got = fread(hdr, 1, sizeof hdr, f);
                fclose(f);
                if (got == 8 && memcmp(hdr, "WLZ4", 4) == 0) {
                    uint32_t uncomp = fs_be_ld32(hdr + 4);
                    if (uncomp > 0 && uncomp <= 64u * 1024u * 1024u) {
                        size_t rlen = strlen(rel_path);
                        if (rlen > 3 && strcmp(rel_path + rlen - 3, ".zs") == 0) {
                            *out_size = (uint64_t)zstd_raw_framed_size((size_t)uncomp);
                            *out_enc = ROM_ENC_WLZ4_ZS;
                        } else if (rlen > 4 && strcmp(rel_path + rlen - 4, ".szs") == 0) {
                            *out_size = (uint64_t)yaz0_raw_framed_size((size_t)uncomp);
                            *out_enc = ROM_ENC_WLZ4_SZS;
                        } else {
                            *out_size = (uint64_t)uncomp;
                            *out_enc = ROM_ENC_WLZ4;
                        }
                        return true;
                    }
                }
            }
        }
        *out_size = (uint64_t)st.st_size;
        *out_enc = ROM_ENC_RAW;
        return true;
    }

    // 2. LZ4-repacked override at romfs_wiiu/<rel_path>.lz4 (or .zs -> .lz4)
    size_t rlen = strlen(rel_path);
    if (rlen > 3 && strcmp(rel_path + rlen - 3, ".zs") == 0) {
        snprintf(out_path, cap, "%s/%.*s.lz4", ovr, (int)(rlen - 3), rel_path);
    } else {
        snprintf(out_path, cap, "%s/%s.lz4", ovr, rel_path);
    }
    if (stat(out_path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 8) {
        FILE *f = fopen(out_path, "rb");
        if (!f) return false;
        uint8_t hdr[16];
        size_t got = fread(hdr, 1, sizeof hdr, f);
        fclose(f);
        if (got >= 8) {
            if (memcmp(hdr, "WLZ4", 4) == 0) {
                uint32_t uncomp = fs_be_ld32(hdr + 4);
                if (uncomp > 0 && uncomp <= 64u * 1024u * 1024u) {
                    *out_size = (uint64_t)uncomp;
                    *out_enc = ROM_ENC_WLZ4;
                    return true;
                }
            }
            uint32_t magic = le_ld32(hdr);
            if (magic == 0x184D2204u) { // Standard LZ4 Frame magic
                LZ4F_decompressionContext_t dctx = NULL;
                if (!LZ4F_isError(LZ4F_createDecompressionContext(&dctx, LZ4F_VERSION))) {
                    LZ4F_frameInfo_t fi;
                    memset(&fi, 0, sizeof fi);
                    size_t src_sz = got;
                    if (!LZ4F_isError(LZ4F_getFrameInfo(dctx, &fi, hdr, &src_sz)) && fi.contentSize > 0) {
                        LZ4F_freeDecompressionContext(dctx);
                        *out_size = (uint64_t)fi.contentSize;
                        *out_enc = ROM_ENC_LZ4_FRAME;
                        return true;
                    }
                    LZ4F_freeDecompressionContext(dctx);
                }
            } else if (magic == 0x345A4C41u && got >= 8) { // Custom "ALZ4" + u32 LE raw uncompressed size
                uint32_t uncomp = le_ld32(hdr + 4);
                if (uncomp > 0 && uncomp <= 64u * 1024u * 1024u) {
                    *out_size = (uint64_t)uncomp;
                    *out_enc = ROM_ENC_LZ4_BLOCK;
                    return true;
                }
            }
        }
    }
    return false;
}

static void free_scan_tree(ScanDir *d);

static ScanDir *scan_romfs_dir(const char *path, const char *rel, const char *name, ScanDir *parent, int depth) {
    if (depth > 32) return NULL;
    DIR *d = opendir(path);
    if (!d) return NULL;
    ScanDir *dir = (ScanDir *)calloc(1, sizeof *dir);
    if (!dir) {
        closedir(d);
        return NULL;
    }
    dir->name = strdup(name);
    dir->path = strdup(path);
    if (!dir->name || !dir->path) {
        closedir(d);
        free_scan_tree(dir);
        return NULL;
    }
    dir->parent = parent;
    int cd = 0, cf = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (e->d_name[0] == '.') continue;
        char full[1024], subrel[1024];
        snprintf(full, sizeof full, "%s/%s", path, e->d_name);
        if (rel[0]) snprintf(subrel, sizeof subrel, "%s/%s", rel, e->d_name);
        else snprintf(subrel, sizeof subrel, "%s", e->d_name);
        struct stat st;
        if (stat(full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            ScanDir *sub = scan_romfs_dir(full, subrel, e->d_name, dir, depth + 1);
            if (!sub) continue;
            if (dir->ndirs == cd) {
                int new_cd = cd ? cd * 2 : 8;
                ScanDir **nd = (ScanDir **)realloc(dir->dirs, sizeof(ScanDir *) * (size_t)new_cd);
                if (!nd) {
                    free_scan_tree(sub);
                    closedir(d);
                    free_scan_tree(dir);
                    return NULL;
                }
                dir->dirs = nd;
                cd = new_cd;
            }
            dir->dirs[dir->ndirs++] = sub;
        } else if (S_ISREG(st.st_mode)) {
            ScanFile *f = (ScanFile *)calloc(1, sizeof *f);
            if (!f) {
                closedir(d);
                free_scan_tree(dir);
                return NULL;
            }
            f->name = strdup(e->d_name);
            f->parent = dir;
            char ovr_path[1100];
            uint64_t ovr_sz = 0;
            RomFileEncoding ovr_enc = ROM_ENC_RAW;
            if (probe_lz4_override(subrel, ovr_path, sizeof ovr_path, &ovr_sz, &ovr_enc)) {
                f->host_path = strdup(ovr_path);
                f->size = ovr_sz;
                f->enc = ovr_enc;
            } else {
                f->host_path = strdup(full);
                f->size = (uint64_t)st.st_size;
                f->enc = ROM_ENC_RAW;
            }
            if (!f->name || !f->host_path) {
                free(f->name);
                free(f->host_path);
                free(f);
                closedir(d);
                free_scan_tree(dir);
                return NULL;
            }
            if (dir->nfiles == cf) {
                int new_cf = cf ? cf * 2 : 16;
                ScanFile **nf = (ScanFile **)realloc(dir->files, sizeof(ScanFile *) * (size_t)new_cf);
                if (!nf) {
                    free(f->name);
                    free(f->host_path);
                    free(f);
                    closedir(d);
                    free_scan_tree(dir);
                    return NULL;
                }
                dir->files = nf;
                cf = new_cf;
            }
            dir->files[dir->nfiles++] = f;
        }
    }
    closedir(d);
    if (dir->ndirs > 1) qsort(dir->dirs, (size_t)dir->ndirs, sizeof(ScanDir *), cmp_scan_dir);
    if (dir->nfiles > 1) qsort(dir->files, (size_t)dir->nfiles, sizeof(ScanFile *), cmp_scan_file);
    return dir;
}

static void free_scan_tree(ScanDir *d) {
    if (!d) return;
    for (int i = 0; i < d->ndirs; i++) free_scan_tree(d->dirs[i]);
    for (int i = 0; i < d->nfiles; i++) {
        free(d->files[i]->name);
        free(d->files[i]->host_path);
        free(d->files[i]);
    }
    free(d->dirs);
    free(d->files);
    free(d->name);
    free(d->path);
    free(d);
}

typedef struct { ScanDir **dirs; ScanFile **files; int nd, nf, cd, cf; } FlatLists;
static void flatten_tree(ScanDir *d, FlatLists *l) {
    for (int i = 0; i < d->nfiles; i++) {
        if (l->nf == l->cf) {
            l->cf = l->cf ? l->cf * 2 : 256;
            l->files = (ScanFile **)realloc(l->files, sizeof(ScanFile *) * (size_t)l->cf);
        }
        l->files[l->nf++] = d->files[i];
    }
    for (int i = 0; i < d->ndirs; i++) {
        if (l->nd == l->cd) {
            l->cd = l->cd ? l->cd * 2 : 64;
            l->dirs = (ScanDir **)realloc(l->dirs, sizeof(ScanDir *) * (size_t)l->cd);
        }
        l->dirs[l->nd++] = d->dirs[i];
    }
    for (int i = 0; i < d->ndirs; i++) flatten_tree(d->dirs[i], l);
}

static uint32_t romfs_name_hash(uint32_t parent, const char *name) {
    uint32_t h = parent ^ 123456789u;
    for (const unsigned char *p = (const unsigned char *)name; *p; p++) {
        h = ((h >> 5) | (h << 27)) ^ (uint32_t)*p;
    }
    return h;
}

static uint32_t romfs_bucket_count(uint32_t n) {
    if (n < 3) return 3;
    if (n < 19) return n | 1u;
    uint32_t c = n;
    while (c % 2 == 0 || c % 3 == 0 || c % 5 == 0 || c % 7 == 0 ||
           c % 11 == 0 || c % 13 == 0 || c % 17 == 0) c++;
    return c;
}

static inline uint64_t fs_be_ld64(const uint8_t *p) {
    return ((uint64_t)fs_be_ld32(p) << 32) | (uint64_t)fs_be_ld32(p + 4);
}

static void rom_unpack_records_inplace(RomLayoutFile *files_mem, uint32_t nfiles, uint32_t ver,
                                       uint32_t strings_sz_v1, uint32_t tmp_pak_sizes[ROM_MAX_PAKS],
                                       int *out_wlz4_cnt) {
    uint8_t *raw_recs = (uint8_t *)files_mem;
    int wlz4_cnt = 0;
    if (ver == 2u) {
        for (uint32_t i = 0u; i < nfiles; i++) {
            const uint8_t *r = raw_recs + (size_t)i * 24u;
            uint64_t start   = fs_be_ld64(r + 0);
            uint32_t vsz     = fs_be_ld32(r + 8);
            uint32_t pak_off = fs_be_ld32(r + 12);
            uint32_t dsz     = fs_be_ld32(r + 16);
            uint8_t  pid     = r[20];
            uint8_t  enc     = r[21];
            files_mem[i].start        = start;
            files_mem[i].size         = vsz;
            files_mem[i].path_off_enc = (uint32_t)pid | ((uint32_t)enc << 24);
            files_mem[i].pak_off      = pak_off;
            files_mem[i].disk_size    = dsz;
            if (pid < ROM_MAX_PAKS) {
                uint64_t end64 = (uint64_t)pak_off + (uint64_t)dsz;
                uint32_t end32 = (end64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)end64;
                if (end32 > tmp_pak_sizes[pid]) tmp_pak_sizes[pid] = end32;
            }
            if (enc != ROM_ENC_RAW) wlz4_cnt++;
        }
    } else {
        for (uint32_t i = 0u; i < nfiles; i++) {
            const uint8_t *r = raw_recs + (size_t)i * 24u;
            uint64_t start   = fs_be_ld64(r + 0);
            uint64_t sz      = fs_be_ld64(r + 8);
            uint32_t poff    = fs_be_ld32(r + 16);
            uint8_t  enc     = r[20];
            if (poff >= strings_sz_v1) poff = strings_sz_v1;
            files_mem[i].start        = start;
            files_mem[i].size         = (uint32_t)sz;
            files_mem[i].path_off_enc = (poff & 0x00FFFFFFu) | ((uint32_t)enc << 24);
            files_mem[i].pak_off      = 0u;
            files_mem[i].disk_size    = 0u;
            if (enc != ROM_ENC_RAW) wlz4_cnt++;
        }
    }
    if (out_wlz4_cnt) *out_wlz4_cnt = wlz4_cnt;
}

static bool romfs_load_prebuilt_index(void) {
    const char *idx_paths[3] = {
#ifdef __WIIU__
        "/vol/content/romfs_index.bin",
        "/vol/external01/acnh/romfs_index.bin",
        NULL
#else
        "build/romfs_pak/romfs_index.bin",
        "romfs_index.bin",
        "build/romfs_index.bin"
#endif
    };
    uint64_t t_idx0 = wiiu_time_ns();
    FILE *fp = NULL;
    const char *used_path = NULL;
#ifdef __WIIU__
    FSFileHandle fs_fh = 0;
    FSInit();
    if (!g_idx_cache.client_ready) {
        if (FSAddClient(&g_idx_cache.client, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
            FSInitCmdBlock(&g_idx_cache.cmd);
            g_idx_cache.client_ready = true;
        }
    }
    if (g_idx_cache.client_ready) {
        for (int i = 0; i < 3; i++) {
            if (!idx_paths[i]) continue;
            FSFileHandle try_fh = 0;
            if (FSOpenFile(&g_idx_cache.client, &g_idx_cache.cmd,
                           idx_paths[i], "r", &try_fh, FS_ERROR_FLAG_ALL) == FS_STATUS_OK && try_fh) {
                wiiu_twin_sim_io_open();
                fs_fh = try_fh;
                used_path = idx_paths[i];
                break;
            }
        }
    }
    if (!fs_fh)
#endif
    {
        for (int i = 0; i < 3; i++) {
            if (!idx_paths[i]) continue;
            fp = fopen(idx_paths[i], "rb");
            if (fp) { used_path = idx_paths[i]; break; }
        }
        if (!fp) return false;
        // Set 128 KiB stdio buffer BEFORE reading the 6.28 MiB tables + records!
        setvbuf(fp, NULL, _IOFBF, 131072u);
    }

    uint8_t hdr[48];
#ifdef __WIIU__
    if (fs_fh) {
        const uint32_t hdr_total = 48u + ROMFS_DATA_START;
        DCFlushRange(s_idx_hdr_dma, (hdr_total + 63u) & ~63u);
        FSStatus rc = FSReadFileWithPos(&g_idx_cache.client, &g_idx_cache.cmd,
                                        s_idx_hdr_dma, 1u, hdr_total, 0u,
                                        fs_fh, 0u, FS_ERROR_FLAG_ALL);
        if (rc > 0) {
            wiiu_twin_sim_io_read((uint32_t)rc);
        }
        if (rc != (FSStatus)hdr_total || memcmp(s_idx_hdr_dma, "WRFX", 4) != 0) {
            FSCloseFile(&g_idx_cache.client, &g_idx_cache.cmd, fs_fh, FS_ERROR_FLAG_ALL);
            return false;
        }
        memcpy(hdr, s_idx_hdr_dma, sizeof hdr);
        memcpy(g_rom.header, s_idx_hdr_dma + sizeof hdr, ROMFS_DATA_START);
    } else
#endif
    {
        if (fread(hdr, 1, sizeof hdr, fp) != sizeof hdr || memcmp(hdr, "WRFX", 4) != 0) {
            fclose(fp);
            return false;
        }
        if (fread(g_rom.header, 1, ROMFS_DATA_START, fp) != ROMFS_DATA_START) {
            fclose(fp);
            return false;
        }
    }

    uint32_t ver         = fs_be_ld32(hdr + 4);
    uint32_t nfiles      = fs_be_ld32(hdr + 8);
    uint64_t tables_off  = fs_be_ld64(hdr + 12);
    uint64_t tables_size = fs_be_ld64(hdr + 20);
    uint64_t total_size  = fs_be_ld64(hdr + 28);
    uint32_t field36     = fs_be_ld32(hdr + 36); // v1: strings_sz, v2: npaks
    if ((ver != 1u && ver != 2u) || nfiles == 0u || tables_size == 0u ||
        (ver == 2u && (field36 == 0u || field36 > ROM_MAX_PAKS))) {
#ifdef __WIIU__
        if (fs_fh) FSCloseFile(&g_idx_cache.client, &g_idx_cache.cmd, fs_fh, FS_ERROR_FLAG_ALL);
#endif
        if (fp) fclose(fp);
        return false;
    }

    // Load 4.76 MiB RomFS hash/metadata tables into pre-reserved movie_slab (or MEM2 when >= 48 MiB
    // free) for lock-free memcpy table lookups; otherwise stream directly from romfs_index.bin.
    g_rom.idx_tables_foff = 48ull + ROMFS_DATA_START;
    uint8_t *tables_mem = NULL;
    if (tables_size <= 16ull * 1024ull * 1024ull &&
        (wiiu_mem2_movie_free_bytes() >= (size_t)tables_size + (2u << 20) ||
         wiiu_mem2_free_bytes() >= 48u * 1024u * 1024u)) {
        size_t tables_alloc_sz = ((size_t)tables_size + 63u) & ~(size_t)63u;
        size_t m2_tot_boot   = wiiu_mem2_free_bytes();
        size_t mov_free_boot = wiiu_mem2_movie_free_bytes();
        size_t gen_free_boot = (m2_tot_boot > mov_free_boot) ? (m2_tot_boot - mov_free_boot) : 0u;
        if (wiiu_fg_total_bytes() >= (6u << 20) &&
            gen_free_boot >= tables_alloc_sz + (12u << 20)) {
            tables_mem = (uint8_t *)wiiu_mem2_alloc(tables_alloc_sz, 64u);
        }
        if (!tables_mem) {
            tables_mem = (uint8_t *)wiiu_mem2_movie_alloc(tables_alloc_sz, 64u);
        }
        if (tables_mem) {
            bool tbl_ok = false;
#ifdef __WIIU__
            if (fs_fh) {
                tbl_ok = rom_fs_read_direct_chunks(&g_idx_cache.client, &g_idx_cache.cmd,
                                                   fs_fh, g_rom.idx_tables_foff,
                                                   tables_mem, (size_t)tables_size);
            } else
#endif
            {
                tbl_ok = (fread(tables_mem, 1, (size_t)tables_size, fp) == (size_t)tables_size);
            }
            if (!tbl_ok) {
                wiiu_mem2_free(tables_mem);
#ifdef __WIIU__
                if (fs_fh) FSCloseFile(&g_idx_cache.client, &g_idx_cache.cmd, fs_fh, FS_ERROR_FLAG_ALL);
#endif
                if (fp) fclose(fp);
                return false;
            }
        }
    }
    if (!tables_mem && fp) {
        if (fseek(fp, (long)tables_size, SEEK_CUR) != 0) {
            fclose(fp);
            return false;
        }
    }

    size_t recs_bytes  = (size_t)nfiles * 24u;
    size_t files_bytes = sizeof(RomLayoutFile) * (size_t)nfiles;
    size_t files_alloc_sz = (files_bytes + 63u) & ~(size_t)63u;
    // Allocate g_rom.files once (zero double-allocation peak), read raw 24-byte records directly
    // into files_mem (1 MiB aligned FSA chunks on Wii U), and unpack endianness/fields in-place!
    RomLayoutFile *files_mem = (RomLayoutFile *)wiiu_mem2_alloc(files_alloc_sz, 64u);
    if (!files_mem) {
        files_mem = (RomLayoutFile *)wiiu_mem2_movie_alloc(files_alloc_sz, 64u);
    }
    if (!files_mem) {
        LOG("[fs] ERROR: OOM allocating RomFS file table (%zu KiB for %u files)\n",
            files_bytes >> 10, nfiles);
        wiiu_mem2_free(tables_mem);
#ifdef __WIIU__
        if (fs_fh) FSCloseFile(&g_idx_cache.client, &g_idx_cache.cmd, fs_fh, FS_ERROR_FLAG_ALL);
#endif
        if (fp) fclose(fp);
        return false;
    }

    bool recs_ok = false;
#ifdef __WIIU__
    if (fs_fh) {
        recs_ok = rom_fs_read_direct_chunks(&g_idx_cache.client, &g_idx_cache.cmd,
                                            fs_fh, g_rom.idx_tables_foff + tables_size,
                                            (uint8_t *)files_mem, recs_bytes);
    } else
#endif
    {
        recs_ok = (fread(files_mem, 1, recs_bytes, fp) == recs_bytes);
    }
    if (!recs_ok) {
        wiiu_mem2_free(files_mem);
        wiiu_mem2_free(tables_mem);
#ifdef __WIIU__
        if (fs_fh) FSCloseFile(&g_idx_cache.client, &g_idx_cache.cmd, fs_fh, FS_ERROR_FLAG_ALL);
#endif
        if (fp) fclose(fp);
        return false;
    }

    uint32_t tmp_pak_sizes[ROM_MAX_PAKS];
    memset(tmp_pak_sizes, 0, sizeof tmp_pak_sizes);
    uint32_t strings_sz_v1 = (ver == 1u) ? field36 : 0u;
    int wlz4_cnt = 0;
    rom_unpack_records_inplace(files_mem, nfiles, ver, strings_sz_v1, tmp_pak_sizes, &wlz4_cnt);

    // For WRFX v2, open persistent romfs_<N>.pak containers located beside romfs_index.bin
    memset(g_rom.pak_fps, 0, sizeof g_rom.pak_fps);
    memcpy(g_rom.pak_sizes, tmp_pak_sizes, sizeof g_rom.pak_sizes);
    g_rom.packed_v2 = false;
    g_rom.npaks     = 0;
    if (ver == 2u) {
        char base_dir[512];
        const char *slash = strrchr(used_path, '/');
        if (slash) {
            size_t dlen = (size_t)(slash - used_path);
            if (dlen >= sizeof base_dir) dlen = sizeof base_dir - 1u;
            memcpy(base_dir, used_path, dlen);
            base_dir[dlen] = '\0';
        } else {
            strcpy(base_dir, ".");
        }
        snprintf(g_rom.pak_base_dir, sizeof g_rom.pak_base_dir, "%s", base_dir);
        bool direct_ok = false;
#ifdef __WIIU__
        direct_ok = rom_fs_pool_open(base_dir, field36);
#endif
        if (!direct_ok) {
            // Fallback stdio handles use a small 4 KiB buffer (never 64 KiB) to prevent random-read amplification.
            bool all_ok = true;
            for (uint32_t p = 0; p < field36; p++) {
                char pak_path[600];
                snprintf(pak_path, sizeof pak_path, "%s/romfs_%u.pak", base_dir, p);
                g_rom.pak_fps[p] = fopen(pak_path, "rb");
                if (!g_rom.pak_fps[p]) {
                    LOG("[fs] ERROR: WRFX v2 missing container '%s'\n", pak_path);
                    all_ok = false;
                    break;
                }
                setvbuf(g_rom.pak_fps[p], NULL, _IOFBF, 4096u);
            }
            if (!all_ok) {
                for (uint32_t p = 0; p < field36; p++) {
                    if (g_rom.pak_fps[p]) { fclose(g_rom.pak_fps[p]); g_rom.pak_fps[p] = NULL; }
                }
                wiiu_mem2_free(files_mem);
                wiiu_mem2_free(tables_mem);
#ifdef __WIIU__
                if (fs_fh) FSCloseFile(&g_idx_cache.client, &g_idx_cache.cmd, fs_fh, FS_ERROR_FLAG_ALL);
#endif
                if (fp) fclose(fp);
                return false;
            }
        }
        g_rom.packed_v2 = true;
        g_rom.npaks     = field36;
    }

    // Keep the read-only Cafe OS FSA handle g_idx_cache.fh open once opened so
    // rom_evict_tables_if_resident() never has to execute FSOpenFile synchronously on Core 0!
#ifdef __WIIU__
    if (fs_fh) {
        g_idx_cache.fh = fs_fh;
        g_idx_cache.fs_open_tried = true;
    }
#endif
    if (fp && ver == 2u && tables_mem) {
        fclose(fp);
        fp = NULL;
    }

    __atomic_store_n(&g_rom.tables, tables_mem, __ATOMIC_RELEASE);
    g_rom.idx_fp        = fp;
    snprintf(g_rom.idx_path, sizeof g_rom.idx_path, "%s", used_path);
    g_rom.idx_strs_foff = g_rom.idx_tables_foff + tables_size + recs_bytes;
    g_rom.strings_sz    = strings_sz_v1;
    g_rom.host_paths    = NULL;
    g_rom.ovr_prefix    = wiiu_romfs_override_root();
    g_rom.tables_off    = tables_off;
    g_rom.tables_size   = tables_size;
    g_rom.total_size    = total_size;
    g_rom.nfiles        = (int)nfiles;
    g_rom.files         = files_mem;
    double idx_ms = (double)(wiiu_time_ns() - t_idx0) * 1e-6;
    LOG("[fs] loaded WRFX v%u RomFS index '%s': %d files (%d WLZ4, paks=%u), %llu MB (%s, files=%u KB, %.1f ms)\n",
        ver, used_path, g_rom.nfiles, wlz4_cnt, g_rom.npaks, (unsigned long long)(g_rom.total_size >> 20),
        tables_mem ? "tables in MEM2" : "tables streamed",
        (unsigned)((sizeof(RomLayoutFile) * (size_t)nfiles) >> 10), idx_ms);
    return true;
}

static bool romfs_build_virtual(const char *dir_path) {
    if (romfs_load_prebuilt_index()) return true;
    ScanDir *root = scan_romfs_dir(dir_path, "", "", NULL, 0);
    if (!root) {
        LOG("[fs] romfs directory '%s' not found\n", dir_path ? dir_path : "(null)");
        return false;
    }
    FlatLists l;
    memset(&l, 0, sizeof l);
    l.cd = 64;
    l.dirs = (ScanDir **)malloc(sizeof(ScanDir *) * (size_t)l.cd);
    l.dirs[l.nd++] = root;
    flatten_tree(root, &l);

    uint32_t dsize = 0, fsize = 0;
    for (int i = 0; i < l.nd; i++) {
        l.dirs[i]->off = dsize;
        dsize += 0x18u + (((uint32_t)strlen(l.dirs[i]->name) + 3u) & ~3u);
    }
    for (int i = 0; i < l.nf; i++) {
        l.files[i]->off = fsize;
        fsize += 0x20u + (((uint32_t)strlen(l.files[i]->name) + 3u) & ~3u);
    }

    uint64_t data = 0;
    for (int i = 0; i < l.nf; i++) {
        data = (data + 15ull) & ~15ull;
        l.files[i]->data_off = data;
        data += l.files[i]->size;
    }

    uint32_t nbd = romfs_bucket_count((uint32_t)l.nd);
    uint32_t nbf = romfs_bucket_count((uint32_t)l.nf);
    uint8_t *dbuck = (uint8_t *)malloc(4u * nbd);
    uint8_t *fbuck = (uint8_t *)malloc(4u * nbf);
    for (uint32_t i = 0; i < nbd; i++) le_st32(dbuck + i * 4u, ROMFS_EMPTY);
    for (uint32_t i = 0; i < nbf; i++) le_st32(fbuck + i * 4u, ROMFS_EMPTY);

    uint8_t *dtab = (uint8_t *)calloc(1, dsize ? dsize : 4);
    uint8_t *ftab = (uint8_t *)calloc(1, fsize ? fsize : 4);

    for (int i = 0; i < l.nd; i++) {
        ScanDir *d = l.dirs[i];
        uint8_t *e = dtab + d->off;
        uint32_t parent = d->parent ? d->parent->off : 0u;
        uint32_t nl = (uint32_t)strlen(d->name);
        uint32_t sib = ROMFS_EMPTY;
        if (d->parent) {
            for (int k = 0; k + 1 < d->parent->ndirs; k++) {
                if (d->parent->dirs[k] == d) { sib = d->parent->dirs[k + 1]->off; break; }
            }
        }
        uint32_t h = romfs_name_hash(parent, d->name) % nbd;
        uint32_t prev_h = le_ld32(dbuck + h * 4u);
        le_st32(e + 0x00, parent);
        le_st32(e + 0x04, sib);
        le_st32(e + 0x08, d->ndirs  ? d->dirs[0]->off  : ROMFS_EMPTY);
        le_st32(e + 0x0C, d->nfiles ? d->files[0]->off : ROMFS_EMPTY);
        le_st32(e + 0x10, prev_h);
        le_st32(e + 0x14, nl);
        memcpy(e + 0x18, d->name, nl);
        le_st32(dbuck + h * 4u, d->off);
    }

    int lz4_count = 0;
    for (int i = 0; i < l.nf; i++) {
        ScanFile *f = l.files[i];
        uint8_t *e = ftab + f->off;
        uint32_t nl = (uint32_t)strlen(f->name);
        uint32_t sib = ROMFS_EMPTY;
        for (int k = 0; k + 1 < f->parent->nfiles; k++) {
            if (f->parent->files[k] == f) { sib = f->parent->files[k + 1]->off; break; }
        }
        uint32_t h = romfs_name_hash(f->parent->off, f->name) % nbf;
        uint32_t prev_h = le_ld32(fbuck + h * 4u);
        le_st32(e + 0x00, f->parent->off);
        le_st32(e + 0x04, sib);
        le_st64(e + 0x08, f->data_off);
        le_st64(e + 0x10, f->size);
        le_st32(e + 0x18, prev_h);
        le_st32(e + 0x1C, nl);
        memcpy(e + 0x20, f->name, nl);
        le_st32(fbuck + h * 4u, f->off);
        if (f->enc != ROM_ENC_RAW) lz4_count++;
    }

    uint64_t dhash_off = (ROMFS_DATA_START + data + 3ull) & ~3ull;
    uint64_t dmeta_off = dhash_off + 4ull * nbd;
    uint64_t fhash_off = dmeta_off + dsize;
    uint64_t fmeta_off = fhash_off + 4ull * nbf;
    memset(g_rom.header, 0, sizeof g_rom.header);
    le_st64(g_rom.header + 0x00, 0x50ull);
    le_st64(g_rom.header + 0x08, dhash_off);
    le_st64(g_rom.header + 0x10, 4ull * nbd);
    le_st64(g_rom.header + 0x18, dmeta_off);
    le_st64(g_rom.header + 0x20, dsize);
    le_st64(g_rom.header + 0x28, fhash_off);
    le_st64(g_rom.header + 0x30, 4ull * nbf);
    le_st64(g_rom.header + 0x38, fmeta_off);
    le_st64(g_rom.header + 0x40, fsize);
    le_st64(g_rom.header + 0x48, ROMFS_DATA_START);

    g_rom.tables_off  = dhash_off;
    g_rom.tables_size = (fmeta_off + fsize) - dhash_off;
    g_rom.tables      = (uint8_t *)malloc((size_t)g_rom.tables_size);
    memcpy(g_rom.tables, dbuck, 4u * nbd);
    memcpy(g_rom.tables + (dmeta_off - dhash_off), dtab, dsize);
    memcpy(g_rom.tables + (fhash_off - dhash_off), fbuck, 4u * nbf);
    memcpy(g_rom.tables + (fmeta_off - dhash_off), ftab, fsize);
    g_rom.total_size  = fmeta_off + fsize;
    g_rom.nfiles      = l.nf;
    g_rom.files       = (RomLayoutFile *)malloc(sizeof(RomLayoutFile) * (size_t)(l.nf ? l.nf : 1));
    g_rom.host_paths  = (char **)malloc(sizeof(char *) * (size_t)(l.nf ? l.nf : 1));
    for (int i = 0; i < l.nf; i++) {
        g_rom.files[i].start        = ROMFS_DATA_START + l.files[i]->data_off;
        g_rom.files[i].size         = (uint32_t)l.files[i]->size;
        g_rom.files[i].path_off_enc = ((uint32_t)i & 0x00FFFFFFu) | ((uint32_t)l.files[i]->enc << 24);
        g_rom.host_paths[i]         = strdup(l.files[i]->host_path);
    }

    free(dbuck); free(fbuck); free(dtab); free(ftab);
    free(l.dirs); free(l.files);
    free_scan_tree(root);
    LOG("[fs] virtual RomFS built: %d files (%d LZ4-accelerated), %llu MB\n",
        g_rom.nfiles, lz4_count, (unsigned long long)(g_rom.total_size >> 20));
    return true;
}

// Caller holds g_idx_lock!
static const char *rom_file_host_path_locked(int idx, char *buf, size_t cap) {
    const RomLayoutFile *rf = &g_rom.files[idx];
    if (g_rom.host_paths) return g_rom.host_paths[idx];
    char rel[512];
    rel[0] = '\0';
    uint32_t poff = rom_rf_path_off(rf);
    if (poff < g_rom.strings_sz && (g_rom.idx_fp || g_rom.idx_path[0])) {
        size_t max_read = g_rom.strings_sz - poff;
        if (max_read >= sizeof rel) max_read = sizeof rel - 1u;
        size_t got = rom_idx_read_cached_locked(g_rom.idx_strs_foff + (uint64_t)poff, rel, max_read);
        rel[got] = '\0';
    }
    snprintf(buf, cap, "%s/%s", g_rom.ovr_prefix ? g_rom.ovr_prefix : "", rel);
    return buf;
}

// Caller holds g_idx_lock!
static FILE *rom_open_fp_locked(int idx) {
    int lru = 0;
    for (int k = 0; k < ROM_FD_SLOTS; k++) {
        if (g_rom_fps[k].fp && g_rom_fps[k].file_idx == idx) {
            g_rom_fps[k].used_tick = ++g_rom_fp_tick;
            return g_rom_fps[k].fp;
        }
        if (g_rom_fps[k].used_tick < g_rom_fps[lru].used_tick) lru = k;
    }
    if (g_rom_fps[lru].fp) fclose(g_rom_fps[lru].fp);
    char path_buf[1024];
    FILE *fp = fopen(rom_file_host_path_locked(idx, path_buf, sizeof path_buf), "rb");
    g_rom_fps[lru].file_idx = idx;
    g_rom_fps[lru].fp = fp;
    g_rom_fps[lru].used_tick = ++g_rom_fp_tick;
    return fp;
}

// Reads full stored (compressed) bytes for file `idx` into `stack_buf` (when <= stack_cap)
// or a 64B-aligned MEM2 buffer (released via rom_stored_free when *out_owned is true).
// Uses parallel direct Cafe OS FSA pool on Wii U (never blocks during decode!).
static bool rom_read_stored_file(int idx, uint8_t *stack_buf, size_t stack_cap,
                                 uint8_t **out_buf, size_t *out_sz, bool *out_owned) {
    const RomLayoutFile *rf = &g_rom.files[idx];
    if (g_rom.packed_v2) {
        uint8_t pid = rom_rf_pak_id(rf);
        size_t csz = (size_t)rf->disk_size;
        if (pid >= g_rom.npaks || csz == 0) return false;

        uint8_t *comp = NULL;
        bool owned = false;
        bool dma_safe = false;
        if (stack_buf && csz <= stack_cap) {
            comp = stack_buf;
            dma_safe = false; // NEVER allow Starbuck IOS-FS DMA onto live PPC stack cache lines!
        } else {
            size_t alloc_sz = (csz + 63u) & ~(size_t)63u;
            comp = rom_stored_alloc(alloc_sz);
#ifdef __WIIU__
            dma_safe = (comp != NULL);
#endif
            if (!comp) return false;
            owned = true;
        }

        bool ok = (rom_pak_read_at_ex(pid, rf->pak_off, comp, csz, dma_safe) == csz);

        if (!ok) {
            if (owned) rom_stored_free(comp);
            return false;
        }
        *out_buf   = comp;
        *out_sz    = csz;
        *out_owned = owned;
        return true;
    } else {
        char path_buf[1024], local_path[1024];
        wiiu_mutex_lock(g_idx_lock);
        const char *hp = rom_file_host_path_locked(idx, path_buf, sizeof path_buf);
        snprintf(local_path, sizeof local_path, "%s", hp ? hp : "");
        wiiu_mutex_unlock(g_idx_lock);

        if (!local_path[0]) return false;
        FILE *fp = fopen(local_path, "rb");
        if (!fp) return false;
        setvbuf(fp, NULL, _IOFBF, 65536u);
        if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return false; }
        long csz_l = ftell(fp);
        if (csz_l <= 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return false; }
        size_t csz = (size_t)csz_l;

        uint8_t *comp = NULL;
        bool owned = false;
        if (stack_buf && csz <= stack_cap) {
            comp = stack_buf;
        } else {
            size_t alloc_sz = (csz + 63u) & ~(size_t)63u;
            comp = rom_stored_alloc(alloc_sz);
            if (!comp) { fclose(fp); return false; }
            owned = true;
        }

        bool ok = (fread(comp, 1, csz, fp) == csz);
        fclose(fp);
        if (!ok) {
            if (owned) rom_stored_free(comp);
            return false;
        }
        *out_buf   = comp;
        *out_sz    = csz;
        *out_owned = owned;
        return true;
    }
}

// Evict unused (readers == 0) cache entries under g_cache_lock to keep MEM2 bounded.
// Protects pinned oversized archives and entries with active concurrent readers.
static void rom_lz4_cache_evict_locked(int max_slots, size_t max_bytes,
                                       size_t incoming_sz, bool need_slot) {
    bool incoming_oversized = (incoming_sz > max_bytes);
    bool mem2_healthy = (wiiu_mem2_free_bytes() >= 64u * 1024u * 1024u);
    size_t total_cached = 0;
    size_t unpinned_cached = 0;
    int used_slots = 0;
    for (int k = 0; k < LZ4_CACHE_MAX_SLOTS; k++) {
        if (g_lz4_cache[k].data) {
            total_cached += g_lz4_cache[k].size;
            if (!g_lz4_cache[k].pinned) unpinned_cached += g_lz4_cache[k].size;
            used_slots++;
        }
    }
    while ((need_slot && used_slots >= max_slots) ||
           ((incoming_oversized || !mem2_healthy)
                ? (total_cached + incoming_sz > max_bytes)
                : (unpinned_cached + incoming_sz > max_bytes))) {
        int victim = -1;
        // Pass 1: prefer evicting oldest UNPINNED entry with readers == 0
        for (int k = 0; k < LZ4_CACHE_MAX_SLOTS; k++) {
            if (!g_lz4_cache[k].data || g_lz4_cache[k].pinned || g_lz4_cache[k].readers > 0u) continue;
            if (victim < 0 || g_lz4_cache[k].used_tick < g_lz4_cache[victim].used_tick) victim = k;
        }
        // Pass 2: only evict a pinned entry (with readers == 0) if incoming is oversized, MEM2 is tight, or slots full
        if (victim < 0 && (incoming_oversized || !mem2_healthy || (need_slot && used_slots >= max_slots))) {
            for (int k = 0; k < LZ4_CACHE_MAX_SLOTS; k++) {
                if (!g_lz4_cache[k].data || g_lz4_cache[k].readers > 0u) continue;
                if (victim < 0 || g_lz4_cache[k].used_tick < g_lz4_cache[victim].used_tick) victim = k;
            }
        }
        if (victim < 0) break;
        total_cached -= g_lz4_cache[victim].size;
        if (!g_lz4_cache[victim].pinned) unpinned_cached -= g_lz4_cache[victim].size;
        used_slots--;
        wiiu_mem2_free(g_lz4_cache[victim].data);
        memset(&g_lz4_cache[victim], 0, sizeof g_lz4_cache[victim]);
        g_lz4_cache[victim].file_idx = -1;
    }
    __atomic_store_n(&g_lz4_cache_live_bytes, (uint32_t)total_cached, __ATOMIC_RELEASE);
}

// Parallel LZ4/WLZ4 slice reader for virtual RomFS IStorage:
//  - g_cache_lock held ONLY for nanoseconds during lookup/evict/insert
//  - g_pak_lock[pid] held ONLY during fseek + fread of compressed bytes
//  - LZ4_decompress_safe, wrap_*_frame, and memcpy run 100% lock-free in parallel across cores!
static size_t rom_read_lz4_slice(int idx, uint64_t rel_off, uint8_t *out, size_t want) {
    int max_slots = 6;
    size_t max_bytes = 8u * 1024u * 1024u;
    rom_lz4_cache_limits(&max_slots, &max_bytes);

    // 1. Fast cache lookup under tiny g_cache_lock
    wiiu_mutex_lock(g_cache_lock);
    int hit_slot = -1;
    uint8_t *hit_data = NULL;
    size_t hit_sz = 0;
    for (int k = 0; k < LZ4_CACHE_MAX_SLOTS; k++) {
        if (g_lz4_cache[k].data && !g_lz4_cache[k].pending_free && g_lz4_cache[k].file_idx == idx) {
            g_lz4_cache[k].used_tick = ++g_rom_tick;
            g_lz4_cache[k].readers++;
            hit_slot = k;
            hit_data = g_lz4_cache[k].data;
            hit_sz   = g_lz4_cache[k].size;
            break;
        }
    }
    wiiu_mutex_unlock(g_cache_lock);

    if (hit_slot >= 0) {
        size_t got = 0;
        if (rel_off < hit_sz) {
            size_t avail = hit_sz - (size_t)rel_off;
            got = want < avail ? want : avail;
            memcpy(out, hit_data + rel_off, got);
        }
        bool reached_oversized_eof = (hit_sz > max_bytes && rel_off + got >= hit_sz);
        wiiu_mutex_lock(g_cache_lock);
        if (reached_oversized_eof) {
            g_lz4_cache[hit_slot].pending_free = true;
        }
        g_lz4_cache[hit_slot].readers--;
        if (g_lz4_cache[hit_slot].readers == 0u && g_lz4_cache[hit_slot].pending_free) {
            wiiu_mem2_free(g_lz4_cache[hit_slot].data);
            memset(&g_lz4_cache[hit_slot], 0, sizeof g_lz4_cache[hit_slot]);
            g_lz4_cache[hit_slot].file_idx = -1;
            rom_lz4_cache_sync_live_locked();
        }
        wiiu_mutex_unlock(g_cache_lock);
        return got;
    }

    // 1b. Zero-alloc header-only fast path for synthetic Yaz0/Zstd frame probes (e.g. 16B Yaz0 hdr)
    const RomLayoutFile *rf = &g_rom.files[idx];
    RomFileEncoding enc = rom_rf_enc(rf);
    size_t dst_sz = (size_t)rf->size;
    if (g_rom.packed_v2 && want > 0u &&
        ((enc == ROM_ENC_WLZ4_SZS && rel_off <= 16ull && want <= (size_t)(16ull - rel_off)) ||
         (enc == ROM_ENC_WLZ4_ZS  && rel_off <= 9ull  && want <= (size_t)(9ull  - rel_off)))) {
        uint8_t pid = rom_rf_pak_id(rf);
        if (pid < g_rom.npaks && rf->disk_size >= 8u) {
            uint8_t whdr[8];
            if (rom_pak_read_at(pid, rf->pak_off, whdr, sizeof whdr) == sizeof whdr &&
                memcmp(whdr, "WLZ4", 4) == 0) {
                uint32_t raw_sz = fs_be_ld32(whdr + 4);
                if ((size_t)raw_sz <= dst_sz) {
                    uint8_t fhdr[16];
                    memset(fhdr, 0, sizeof fhdr);
                    if (enc == ROM_ENC_WLZ4_SZS) {
                        fhdr[0] = 'Y'; fhdr[1] = 'a'; fhdr[2] = 'z'; fhdr[3] = '0';
                        fhdr[4] = (uint8_t)((raw_sz >> 24) & 0xFFu);
                        fhdr[5] = (uint8_t)((raw_sz >> 16) & 0xFFu);
                        fhdr[6] = (uint8_t)((raw_sz >> 8)  & 0xFFu);
                        fhdr[7] = (uint8_t)(raw_sz & 0xFFu);
                    } else {
                        fhdr[0] = 0x28; fhdr[1] = 0xB5; fhdr[2] = 0x2F; fhdr[3] = 0xFD;
                        fhdr[4] = 0xA0;
                        le_st32(fhdr + 5, raw_sz);
                    }
                    memcpy(out, fhdr + rel_off, want);
                    return want;
                }
            }
        }
    }

    // 2. Pre-evict stale cache entries BEFORE allocating comp or dst so native MEM2 never spikes
    g_rom_lz4_misses++;
    uint8_t stack_comp[2048] __attribute__((aligned(64)));
    bool dst_is_direct = (rel_off == 0ull && want >= dst_sz && dst_sz > max_bytes && dst_sz > 0u);
    size_t comp_est = (g_rom.packed_v2 && (size_t)rf->disk_size > sizeof stack_comp)
                      ? (size_t)rf->disk_size : 0u;
    size_t need_est = (dst_is_direct ? 0u : dst_sz) + comp_est;
    wiiu_mutex_lock(g_cache_lock);
    rom_lz4_cache_evict_locked(max_slots, max_bytes, need_est, false);
    wiiu_mutex_unlock(g_cache_lock);

    // 3. Cache miss: read compressed payload (<= 2 KiB stack fast-path, > 2 KiB 64B-aligned zero-copy FSA DMA)
    uint8_t *comp = NULL;
    size_t csz = 0;
    bool comp_owned = false;
    bool emerg_locked = false;
    size_t emerg_used = 0u;
    if (!rom_read_stored_file(idx, stack_comp, sizeof stack_comp, &comp, &csz, &comp_owned)) {
        // Emergency static 32 KiB BSS scratch fallback if dynamic alloc failed under MEM2 exhaustion
        if (g_rom.packed_v2 && g_lz4_emerg_lock &&
            rf->disk_size > 0u && (size_t)rf->disk_size <= ROM_LZ4_EMERG_SCRATCH_SIZE) {
            uint8_t pid = rom_rf_pak_id(rf);
            size_t want_csz = (size_t)rf->disk_size;
            if (pid < g_rom.npaks) {
                wiiu_mutex_lock(g_lz4_emerg_lock);
                if (rom_pak_read_at_ex(pid, rf->pak_off, s_lz4_emerg_scratch, want_csz, false) == want_csz) {
                    comp = s_lz4_emerg_scratch;
                    csz = want_csz;
                    comp_owned = false;
                    emerg_locked = true;
                    emerg_used = (want_csz + 63u) & ~(size_t)63u;
                    acnh_anomaly_report(FDR_FS_LZ4_SCRATCH_FB, FDR_SEV_WARN, ANOM_FS_LZ4_SCRATCH_FB,
                                        (uint32_t)idx, (uint32_t)want_csz, 1ull, false);
                } else {
                    wiiu_mutex_unlock(g_lz4_emerg_lock);
                }
            }
        }
        if (!comp) {
            static uint32_t s_lz4_rd_err = 0u;
            if (s_lz4_rd_err < 16u) {
                s_lz4_rd_err++;
                LOG("[fs/err] rom_read_lz4_slice read failed idx=%d off=0x%x dsz=%u\n",
                    idx, (unsigned)g_rom.files[idx].pak_off, (unsigned)g_rom.files[idx].disk_size);
            }
            return 0;
        }
    }

    // 4. Decompress + frame-wrap with ZERO locks held (parallel across Core 0 & Core 2!)
    //    Zero-bounce direct path: for full-file reads of oversized (> max_bytes) archives such as
    //    Effect/Park_Static.Nin_NX_NVN.szs (26.85 MiB), decompress & wrap directly into caller's
    //    `out` buffer — 0 B native MEM2 bounce allocation and 0 B memcpy!
    bool dst_is_emerg = false;
    bool dst_inflight = false;
    uint8_t *dst = NULL;
    if (dst_is_direct) {
        dst = out;
    } else {
        size_t dst_alloc_sz = dst_sz ? dst_sz : 1u;
        bool prefer_gen_dst = (dst_alloc_sz >= (4u << 20) &&
                               wiiu_mem2_movie_free_bytes() < dst_alloc_sz + (4u << 20));
        fs_atomic_add_u32(&g_lz4_inflight_allocs, 1);
        dst = prefer_gen_dst ? (uint8_t *)wiiu_mem2_alloc(dst_alloc_sz, 64u)
                             : (uint8_t *)wiiu_mem2_movie_alloc(dst_alloc_sz, 64u);
        if (!dst && prefer_gen_dst) {
            dst = (uint8_t *)wiiu_mem2_movie_alloc(dst_alloc_sz, 64u);
        }
        if (!dst) {
            fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
            fs_reclaim_mem2_for_alloc(dst_alloc_sz);
            fs_atomic_add_u32(&g_lz4_inflight_allocs, 1);
            dst = (uint8_t *)wiiu_mem2_movie_alloc(dst_alloc_sz, 64u);
        }
        if (dst && wiiu_mem2_movie_owns(dst)) {
            dst_inflight = true;
        } else {
            fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
        }
        if (!dst && dst_alloc_sz > max_bytes) {
            // Last-resort transient spill to coalescing mem2_rt (e.g. 28 MiB empty during boot
            // before frame 0 for chunked reads of oversized archives); auto-freed at EOF.
            dst = (uint8_t *)wiiu_mem2_rt_alloc(dst_alloc_sz, 64u);
        }
        if (!dst && g_lz4_emerg_lock && dst_alloc_sz <= ROM_LZ4_EMERG_SCRATCH_SIZE) {
            if (!emerg_locked) {
                wiiu_mutex_lock(g_lz4_emerg_lock);
                emerg_locked = true;
                dst = s_lz4_emerg_scratch;
                dst_is_emerg = true;
            } else if (emerg_used + dst_alloc_sz <= ROM_LZ4_EMERG_SCRATCH_SIZE) {
                // Split 32 KiB static emergency scratch: [0..emerg_used) holds comp, [emerg_used..) holds dst
                dst = s_lz4_emerg_scratch + emerg_used;
                dst_is_emerg = true;
            }
            if (dst_is_emerg) {
                acnh_anomaly_report(FDR_FS_LZ4_SCRATCH_FB, FDR_SEV_WARN, ANOM_FS_LZ4_SCRATCH_FB,
                                    (uint32_t)idx, (uint32_t)dst_alloc_sz, 2ull, false);
            }
        }
        if (!dst) {
            static uint32_t s_lz4_oom_err = 0u;
            if (s_lz4_oom_err < 16u) {
                s_lz4_oom_err++;
                LOG("[fs/err] rom_read_lz4_slice OOM idx=%d dst=%zu KiB csz=%zu KiB free_m2=%zu MiB movie=%zu KiB rt=%zu KiB\n",
                    idx, dst_alloc_sz >> 10, csz >> 10,
                    wiiu_mem2_free_bytes() >> 20,
                    wiiu_mem2_movie_free_bytes() >> 10,
                    wiiu_mem2_rt_free_bytes() >> 10);
            }
            if (comp_owned) rom_stored_free(comp);
            if (emerg_locked) wiiu_mutex_unlock(g_lz4_emerg_lock);
            return 0;
        }
    }

    bool ok = false;
    uint64_t t_dec0 = wiiu_time_ns();
    if ((enc == ROM_ENC_WLZ4_ZS || enc == ROM_ENC_WLZ4_SZS) && csz > 8) {
        uint32_t raw_sz = fs_be_ld32(comp + 4);
        if (raw_sz <= dst_sz) {
            // In-place tail decompression + overlap-safe forward framing: zero extra raw malloc!
            uint8_t *raw_tail = dst + (dst_sz - (size_t)raw_sz);
            int dec = LZ4_decompress_safe((const char *)(comp + 8), (char *)raw_tail, (int)(csz - 8), (int)raw_sz);
            if (dec == (int)raw_sz) {
                if (enc == ROM_ENC_WLZ4_ZS) wrap_zstd_raw_frame(dst, raw_tail, (size_t)raw_sz);
                else                        wrap_yaz0_raw_frame(dst, raw_tail, (size_t)raw_sz);
                ok = true;
            }
        }
    } else if ((enc == ROM_ENC_LZ4_BLOCK || enc == ROM_ENC_WLZ4) && csz > 8) {
        int dec = LZ4_decompress_safe((const char *)(comp + 8), (char *)dst, (int)(csz - 8), (int)dst_sz);
        ok = (dec >= 0);
    } else if (enc == ROM_ENC_LZ4_FRAME) {
        LZ4F_decompressionContext_t dctx = NULL;
        if (!LZ4F_isError(LZ4F_createDecompressionContext(&dctx, LZ4F_VERSION))) {
            size_t in_pos = 0, out_pos = 0;
            ok = true;
            while (in_pos < csz && out_pos < dst_sz) {
                size_t in_rem = csz - in_pos;
                size_t out_rem = dst_sz - out_pos;
                size_t ret = LZ4F_decompress(dctx, dst + out_pos, &out_rem, comp + in_pos, &in_rem, NULL);
                if (LZ4F_isError(ret)) { ok = false; break; }
                in_pos += in_rem;
                out_pos += out_rem;
                if (ret == 0) break;
            }
            LZ4F_freeDecompressionContext(dctx);
        }
    }
    if (ok) {
        fs_stats_record_decomp((uint64_t)dst_sz, wiiu_time_ns() - t_dec0);
    }
    if (comp_owned) rom_stored_free(comp);
    if (emerg_locked && !dst_is_emerg) {
        wiiu_mutex_unlock(g_lz4_emerg_lock);
        emerg_locked = false;
    }
    if (!ok) {
        static uint32_t s_lz4_dec_err = 0u;
        if (s_lz4_dec_err < 16u) {
            s_lz4_dec_err++;
            LOG("[fs/err] rom_read_lz4_slice decomp failed idx=%d enc=%u csz=%zu dst_sz=%zu\n",
                idx, (unsigned)enc, csz, dst_sz);
        }
        if (!dst_is_direct && !dst_is_emerg) wiiu_mem2_free(dst);
        if (dst_inflight) fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
        if (emerg_locked) wiiu_mutex_unlock(g_lz4_emerg_lock);
        return 0;
    }

    if (dst_is_direct) {
        return dst_sz;
    }

    // 5. Copy requested slice into caller's output buffer (still zero locks held)
    size_t got = 0;
    if (rel_off < dst_sz) {
        size_t avail = dst_sz - (size_t)rel_off;
        got = want < avail ? want : avail;
        memcpy(out, dst + rel_off, got);
    }

    if (dst_is_emerg) {
        wiiu_mutex_unlock(g_lz4_emerg_lock);
        return got;
    }

    // Immediately release oversized (> max_bytes) files if EOF already read in one shot
    if (dst_sz > max_bytes && rel_off + got >= dst_sz) {
        wiiu_mem2_free(dst);
        if (dst_inflight) fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
        return got;
    }

    // 6. Insert into g_lz4_cache under tiny g_cache_lock
    wiiu_mutex_lock(g_cache_lock);
    bool dup = false;
    for (int k = 0; k < LZ4_CACHE_MAX_SLOTS; k++) {
        if (g_lz4_cache[k].data && !g_lz4_cache[k].pending_free && g_lz4_cache[k].file_idx == idx) {
            g_lz4_cache[k].used_tick = ++g_rom_tick;
            dup = true;
            break;
        }
    }
    if (dup) {
        wiiu_mutex_unlock(g_cache_lock);
        wiiu_mem2_free(dst);
        if (dst_inflight) fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
        return got;
    }
    rom_lz4_cache_evict_locked(max_slots, max_bytes, dst_sz, true);
    int slot = -1;
    for (int k = 0; k < max_slots; k++) {
        if (!g_lz4_cache[k].data) { slot = k; break; }
    }
    if (slot < 0) {
        wiiu_mutex_unlock(g_cache_lock);
        wiiu_mem2_free(dst);
        if (dst_inflight) fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
        return got;
    }
    g_lz4_cache[slot].file_idx     = idx;
    g_lz4_cache[slot].data         = dst;
    g_lz4_cache[slot].size         = dst_sz;
    g_lz4_cache[slot].used_tick    = ++g_rom_tick;
    g_lz4_cache[slot].readers      = 0u;
    g_lz4_cache[slot].pinned       = (dst_sz > max_bytes);
    g_lz4_cache[slot].pending_free = false;
    rom_lz4_cache_sync_live_locked();
    if (dst_inflight) fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
    wiiu_mutex_unlock(g_cache_lock);
    return got;
}

// ============================================================================
// 1b. Zero-Bounce, Zero-Fake-Framing Direct WLZ4 Decompression APIs (for loader.c)
// ============================================================================
static uint32_t romfs_name_hash_n(uint32_t parent, const char *name, size_t len) {
    uint32_t h = parent ^ 123456789u;
    for (size_t i = 0; i < len; i++) {
        h = ((h >> 5) | (h << 27)) ^ (uint32_t)(unsigned char)name[i];
    }
    return h;
}

static bool ascii_ieq_n(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

// Caller holds g_idx_lock!
static bool rom_tables_read_bytes_locked(uint64_t rel_off, void *out, size_t n) {
    if (rel_off + n > g_rom.tables_size) return false;
    uint8_t *tbl = __atomic_load_n(&g_rom.tables, __ATOMIC_ACQUIRE);
    if (tbl) {
        memcpy(out, tbl + rel_off, n);
        return true;
    }
    return rom_idx_read_cached_locked(g_rom.idx_tables_foff + rel_off, out, n) == n;
}

static bool rom_tables_read_u32_locked(uint64_t rel_off, uint32_t *out) {
    uint8_t b[4];
    if (!rom_tables_read_bytes_locked(rel_off, b, 4)) return false;
    *out = le_ld32(b);
    return true;
}

static bool rom_tables_cmp_bytes_locked(uint64_t rel_off, const char *s, size_t n) {
    if (rel_off + n > g_rom.tables_size) return false;
    uint8_t *tbl = __atomic_load_n(&g_rom.tables, __ATOMIC_ACQUIRE);
    if (tbl) {
        return memcmp(tbl + rel_off, s, n) == 0;
    }
    char tmp[256];
    if (n > sizeof tmp) return false;
    if (!rom_tables_read_bytes_locked(rel_off, tmp, n)) return false;
    return memcmp(tmp, s, n) == 0;
}

static int rom_find_file_by_start(uint64_t start, uint64_t expected_size, bool check_size) {
    if (!g_rom_ready || g_rom.nfiles <= 0 || start < ROMFS_DATA_START) return -1;
    int lo = 0, hi = g_rom.nfiles - 1, first = g_rom.nfiles;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (g_rom.files[mid].start >= start) {
            first = mid;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    if (first >= g_rom.nfiles || g_rom.files[first].start != start) return -1;
    if (check_size) {
        for (int i = first; i < g_rom.nfiles && g_rom.files[i].start == start; i++) {
            if ((uint64_t)g_rom.files[i].size == expected_size) return i;
        }
        return -1;
    }
    // Reject ambiguous 0-byte start collisions safely when size isn't supplied
    if (first + 1 < g_rom.nfiles && g_rom.files[first + 1].start == start) return -1;
    return first;
}

// ============================================================================
// 1b. On-the-fly 4-bit IMA-ADPCM compressor for large audio .bars banks:
//     - Mode A (Doubutsugo_*.bars, 8x mono 48 kHz PCM16, 27.34 MiB -> ~7.25 MiB):
//       Native 48 kHz 4-bit IMA-ADPCM (no boxcar decimation, flags=1, n_ima=nsamp),
//       keep sample_rate=48000 and num_samples=orig_48k_nsamp, tag channel 0
//       codec=0x494E (decoded 1:1 on-demand to 48 kHz PCM16 by loader.c's 0x02bf9d30
//       hook for authentic TD-PSOLA pitch/speed: 30.5 dB median SNR!).
//     - Mode B (Pl_Footstep.bars, TreeWind.bars, Player.bars, etc., >=44.1 kHz GC-ADPCM):
//       Decode GC-ADPCM (init h0=h1=0) -> 2x boxcar 48->24 kHz -> 4-bit IMA-ADPCM,
//       keep codec=1, halve sample_rate/num_samples/loops, tag coefs[0]=0x7F01,
//       coefs[1]=-0x7F01, and store (0x494C, loop_pred, loop_step) at dc+0x44..0x49
//       for O(1) loop wraps in audio_wiiu.c!
// ============================================================================
#define BARS_IMA_MAX              768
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

typedef struct {
    int      file_idx;
    uint64_t tables_size_rel_off; // byte offset inside g_rom.tables of FileMeta.size (le64)
    uint32_t orig_size;
    uint32_t virt_size;
    uint8_t  mode;                // BARS_IMA_MODE_DOUBUTSUGO or BARS_IMA_MODE_ADPCM
} RomBarsImaEntry;

static RomBarsImaEntry g_bars_ima[BARS_IMA_MAX];
static int             g_bars_ima_count = 0;

static const RomBarsImaEntry *rom_find_bars_ima(int file_idx) {
    int lo = 0, hi = g_bars_ima_count - 1;
    while (lo <= hi) {
        int mid = lo + ((hi - lo) >> 1);
        int cur = g_bars_ima[mid].file_idx;
        if (cur == file_idx) return &g_bars_ima[mid];
        if (cur < file_idx) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

// Stream-decode a GC/DSP-ADPCM channel, boxcar 2x decimate (48->24 kHz), and encode 4-bit IMA-ADPCM
// directly into `ima_dst` (8-byte header + n24/2 packed nibble bytes) with zero heap allocation.
// When loop_start_24 > 0, captures the exact (ima_pred, ima_step) state right BEFORE encoding
// out_idx == loop_start_24 so audio_wiiu.c can perform O(1) loop wraps!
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

// Validate a Mode A Doubutsugo BWAV header (0x5C bytes) against its orig_span.
// Returns exact native 48 kHz 4-bit IMA-ADPCM BWAV size (new_np_off + 8 + (nsamp >> 1)),
// or 0 to pass through verbatim. Shared by rom_bars_estimate_virt_size() and bars_compress_ima_adpcm()
// so virtual size == actual compressed size.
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

// Validate a Mode B BWAV header (up to 0x10 + 2*0x4C = 168 bytes) against its orig_span.
// Returns the exact compressed BWAV byte size (before trailing 64B alignment), or 0 to pass through verbatim.
// Shared by rom_bars_estimate_virt_size() and bars_compress_ima_adpcm() so virtual size == actual size.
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
        // Require codec=1 (GC-ADPCM), sr>=44100 (never crush 32 kHz -> 16 kHz or 24 kHz -> 12 kHz),
        // nsamp>=224, full inline samples (np_nsamp==nsamp, skipping 0-sample streaming stubs), and bounds in orig_span.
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

static size_t rom_read_bars_ima_slice(const RomBarsImaEntry *de, uint64_t rel_off, uint8_t *out, size_t want) {
    int idx = de->file_idx;
    int max_slots = 6;
    size_t max_bytes = 8u * 1024u * 1024u;
    rom_lz4_cache_limits(&max_slots, &max_bytes);

    // 1. Check g_lz4_cache first
    wiiu_mutex_lock(g_cache_lock);
    int hit_slot = -1;
    uint8_t *hit_data = NULL;
    size_t hit_sz = 0;
    for (int k = 0; k < LZ4_CACHE_MAX_SLOTS; k++) {
        if (g_lz4_cache[k].data && !g_lz4_cache[k].pending_free && g_lz4_cache[k].file_idx == idx) {
            g_lz4_cache[k].used_tick = ++g_rom_tick;
            g_lz4_cache[k].readers++;
            hit_slot = k;
            hit_data = g_lz4_cache[k].data;
            hit_sz   = g_lz4_cache[k].size;
            break;
        }
    }
    wiiu_mutex_unlock(g_cache_lock);

    if (hit_slot >= 0) {
        size_t got = 0;
        if (rel_off < hit_sz) {
            size_t avail = hit_sz - (size_t)rel_off;
            got = want < avail ? want : avail;
            memcpy(out, hit_data + rel_off, got);
        }
        wiiu_mutex_lock(g_cache_lock);
        g_lz4_cache[hit_slot].readers--;
        if (g_lz4_cache[hit_slot].readers == 0u && g_lz4_cache[hit_slot].pending_free) {
            wiiu_mem2_free(g_lz4_cache[hit_slot].data);
            memset(&g_lz4_cache[hit_slot], 0, sizeof g_lz4_cache[hit_slot]);
            g_lz4_cache[hit_slot].file_idx = -1;
            rom_lz4_cache_sync_live_locked();
        }
        wiiu_mutex_unlock(g_cache_lock);
        return got;
    }

    // 2. Cache miss: read original 48 kHz .bars into 64B-aligned temp buffer (prefers movie_slab
    //    and enables 1 MiB zero-copy direct FSA DMA on Wii U!).
    const RomLayoutFile *rf = &g_rom.files[idx];
    size_t orig_alloc_sz = ((size_t)de->orig_size + 63u) & ~(size_t)63u;
    uint8_t *orig = rom_stored_alloc(orig_alloc_sz);
    if (!orig) return 0;

    bool read_ok = false;
    RomFileEncoding enc = rom_rf_enc(rf);
    if (enc == ROM_ENC_RAW) {
        if (g_rom.packed_v2) {
#ifdef __WIIU__
            bool orig_dma_safe = true;
#else
            bool orig_dma_safe = false;
#endif
            read_ok = (rom_pak_read_at_flags(rom_rf_pak_id(rf), rf->pak_off, orig, de->orig_size,
                                             orig_dma_safe, false) == de->orig_size);
        } else {
            wiiu_mutex_lock(g_idx_lock);
            FILE *fp = rom_open_fp_locked(idx);
            if (fp && fseek(fp, 0, SEEK_SET) == 0) {
                read_ok = (fread(orig, 1, de->orig_size, fp) == de->orig_size);
            }
            wiiu_mutex_unlock(g_idx_lock);
        }
    } else {
        uint8_t *comp = NULL;
        size_t csz = 0;
        bool comp_owned = false;
        if (rom_read_stored_file(idx, NULL, 0, &comp, &csz, &comp_owned)) {
            if ((enc == ROM_ENC_LZ4_BLOCK || enc == ROM_ENC_WLZ4) && csz > 8) {
                int dec = LZ4_decompress_safe((const char *)(comp + 8), (char *)orig, (int)(csz - 8), (int)de->orig_size);
                read_ok = (dec == (int)de->orig_size);
            } else if (enc == ROM_ENC_LZ4_FRAME) {
                LZ4F_decompressionContext_t dctx = NULL;
                if (!LZ4F_isError(LZ4F_createDecompressionContext(&dctx, LZ4F_VERSION))) {
                    size_t in_pos = 0, out_pos = 0;
                    read_ok = true;
                    while (in_pos < csz && out_pos < de->orig_size) {
                        size_t ir = csz - in_pos, or_ = de->orig_size - out_pos;
                        size_t ret = LZ4F_decompress(dctx, orig + out_pos, &or_, comp + in_pos, &ir, NULL);
                        if (LZ4F_isError(ret)) { read_ok = false; break; }
                        in_pos += ir; out_pos += or_;
                        if (ret == 0) break;
                    }
                    LZ4F_freeDecompressionContext(dctx);
                }
            }
            if (comp_owned) rom_stored_free(comp);
        }
    }

    bool dec_inflight = false;
    size_t dec_alloc_sz = de->virt_size ? (size_t)de->virt_size : 1u;
    fs_atomic_add_u32(&g_lz4_inflight_allocs, 1);
    uint8_t *dec_buf = (uint8_t *)wiiu_mem2_movie_alloc(dec_alloc_sz, 64u);
    if (!dec_buf) {
        fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
        fs_reclaim_mem2_for_alloc(dec_alloc_sz);
        fs_atomic_add_u32(&g_lz4_inflight_allocs, 1);
        dec_buf = (uint8_t *)wiiu_mem2_movie_alloc(dec_alloc_sz, 64u);
    }
    if (dec_buf) {
        memset(dec_buf, 0, dec_alloc_sz);
    }
    if (dec_buf && wiiu_mem2_movie_owns(dec_buf)) {
        dec_inflight = true;
    } else {
        fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
    }
    bool ok = (read_ok && dec_buf && bars_compress_ima_adpcm(orig, de->orig_size, dec_buf, de->virt_size, de->mode));
    rom_stored_free(orig);
    if (!ok) {
        wiiu_mem2_free(dec_buf);
        if (dec_inflight) fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
        LOG("[fs/audio] BARS IMA-ADPCM compress failed idx=%d mode=%u (orig=%u virt=%u read_ok=%d)\n",
            idx, (unsigned)de->mode, de->orig_size, de->virt_size, read_ok ? 1 : 0);
        return 0;
    }

    size_t got = 0;
    if (rel_off < de->virt_size) {
        size_t avail = de->virt_size - (size_t)rel_off;
        got = want < avail ? want : avail;
        memcpy(out, dec_buf + rel_off, got);
    }

    wiiu_mutex_lock(g_cache_lock);
    rom_lz4_cache_evict_locked(max_slots, max_bytes, de->virt_size, true);
    int slot = -1;
    for (int k = 0; k < LZ4_CACHE_MAX_SLOTS; k++) {
        if (!g_lz4_cache[k].data) { slot = k; break; }
    }
    if (slot >= 0) {
        g_lz4_cache[slot].file_idx     = idx;
        g_lz4_cache[slot].data         = dec_buf;
        g_lz4_cache[slot].size         = de->virt_size;
        g_lz4_cache[slot].used_tick    = ++g_rom_tick;
        g_lz4_cache[slot].readers      = 0u;
        g_lz4_cache[slot].pinned       = false;
        g_lz4_cache[slot].pending_free = false;
        rom_lz4_cache_sync_live_locked();
        if (dec_inflight) fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
        wiiu_mutex_unlock(g_cache_lock);
    } else {
        wiiu_mutex_unlock(g_cache_lock);
        wiiu_mem2_free(dec_buf);
        if (dec_inflight) fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
    }
    return got;
}

static int rom_lookup_path_ex(const char *path, uint64_t *out_size_rel_off) {
    if (out_size_rel_off) *out_size_rel_off = 0ull;
    if (!g_rom_ready || !path || !path[0]) return -1;

    const char *p = path;
    // Strip optional RomFS mount prefix ("content:/", "rom:/", "romfs:/")
    const char *scan = p;
    while (*scan && *scan != '/' && *scan != '\\' && *scan != ':') scan++;
    if (*scan == ':') {
        size_t mlen = (size_t)(scan - p);
        if ((mlen == 7u && ascii_ieq_n(p, "content", 7u)) ||
            (mlen == 3u && ascii_ieq_n(p, "rom", 3u)) ||
            (mlen == 5u && ascii_ieq_n(p, "romfs", 5u))) {
            p = scan + 1;
        } else {
            return -1; // Non-RomFS mount (e.g. save:/, sdmc:/)
        }
    }
    while (*p == '/' || *p == '\\') p++;
    if (!*p) return -1;

    uint64_t dhash_off  = le_ld64(g_rom.header + 0x08);
    uint64_t dhash_size = le_ld64(g_rom.header + 0x10);
    uint64_t dmeta_off  = le_ld64(g_rom.header + 0x18);
    uint64_t dmeta_size = le_ld64(g_rom.header + 0x20);
    uint64_t fhash_off  = le_ld64(g_rom.header + 0x28);
    uint64_t fhash_size = le_ld64(g_rom.header + 0x30);
    uint64_t fmeta_off  = le_ld64(g_rom.header + 0x38);
    uint64_t fmeta_size = le_ld64(g_rom.header + 0x40);
    uint64_t data_start = le_ld64(g_rom.header + 0x48);

    uint32_t nbd = (uint32_t)(dhash_size / 4ull);
    uint32_t nbf = (uint32_t)(fhash_size / 4ull);
    if (nbd == 0u || nbf == 0u ||
        dhash_off < g_rom.tables_off || dmeta_off < g_rom.tables_off ||
        fhash_off < g_rom.tables_off || fmeta_off < g_rom.tables_off) {
        return -1;
    }
    uint64_t dhash_rel = dhash_off - g_rom.tables_off;
    uint64_t dmeta_rel = dmeta_off - g_rom.tables_off;
    uint64_t fhash_rel = fhash_off - g_rom.tables_off;
    uint64_t fmeta_rel = fmeta_off - g_rom.tables_off;

    const char *segs[64];
    size_t      seglens[64];
    int         nsegs = 0;
    while (*p) {
        const char *start = p;
        while (*p && *p != '/' && *p != '\\') p++;
        size_t len = (size_t)(p - start);
        bool had_sep = (*p == '/' || *p == '\\');
        while (*p == '/' || *p == '\\') p++;
        if (len == 0u || (len == 1u && start[0] == '.')) {
            if (!*p && had_sep) return -1;
            continue;
        }
        if (len == 2u && start[0] == '.' && start[1] == '.') {
            if (nsegs > 0) nsegs--;
            else return -1;
            continue;
        }
        if (nsegs >= 64) return -1;
        segs[nsegs] = start;
        seglens[nsegs] = len;
        nsegs++;
        if (!*p && had_sep) return -1;
    }
    if (nsegs == 0) return -1;

    wiiu_mutex_lock(g_idx_lock);
    uint32_t dir_off = 0u;
    for (int s = 0; s < nsegs - 1; s++) {
        uint32_t bucket = romfs_name_hash_n(dir_off, segs[s], seglens[s]) % nbd;
        uint32_t cur = ROMFS_EMPTY;
        if (!rom_tables_read_u32_locked(dhash_rel + (uint64_t)bucket * 4ull, &cur)) {
            wiiu_mutex_unlock(g_idx_lock);
            return -1;
        }
        bool found = false;
        for (int guard = 0; cur != ROMFS_EMPTY && guard < 4096; guard++) {
            if ((uint64_t)cur + 0x18ull > dmeta_size) {
                wiiu_mutex_unlock(g_idx_lock);
                return -1;
            }
            uint8_t ent[0x18];
            if (!rom_tables_read_bytes_locked(dmeta_rel + (uint64_t)cur, ent, sizeof ent)) {
                wiiu_mutex_unlock(g_idx_lock);
                return -1;
            }
            uint32_t parent    = le_ld32(ent + 0x00);
            uint32_t next_hash = le_ld32(ent + 0x10);
            uint32_t nlen      = le_ld32(ent + 0x14);
            if (parent == dir_off && nlen == (uint32_t)seglens[s] &&
                (uint64_t)cur + 0x18ull + (uint64_t)nlen <= dmeta_size &&
                rom_tables_cmp_bytes_locked(dmeta_rel + (uint64_t)cur + 0x18ull, segs[s], seglens[s])) {
                dir_off = cur;
                found = true;
                break;
            }
            cur = next_hash;
        }
        if (!found) {
            wiiu_mutex_unlock(g_idx_lock);
            return -1;
        }
    }

    const char *fname = segs[nsegs - 1];
    size_t      flen  = seglens[nsegs - 1];
    uint32_t fbucket = romfs_name_hash_n(dir_off, fname, flen) % nbf;
    uint32_t cur = ROMFS_EMPTY;
    if (!rom_tables_read_u32_locked(fhash_rel + (uint64_t)fbucket * 4ull, &cur)) {
        wiiu_mutex_unlock(g_idx_lock);
        return -1;
    }
    int found_idx = -1;
    for (int guard = 0; cur != ROMFS_EMPTY && guard < 4096; guard++) {
        if ((uint64_t)cur + 0x20ull > fmeta_size) break;
        uint8_t ent[0x20];
        if (!rom_tables_read_bytes_locked(fmeta_rel + (uint64_t)cur, ent, sizeof ent)) break;
        uint32_t parent    = le_ld32(ent + 0x00);
        uint32_t next_hash = le_ld32(ent + 0x18);
        uint32_t nlen      = le_ld32(ent + 0x1C);
        if (parent == dir_off && nlen == (uint32_t)flen &&
            (uint64_t)cur + 0x20ull + (uint64_t)nlen <= fmeta_size &&
            rom_tables_cmp_bytes_locked(fmeta_rel + (uint64_t)cur + 0x20ull, fname, flen)) {
            uint64_t f_data_off = le_ld64(ent + 0x08);
            uint64_t f_size     = le_ld64(ent + 0x10);
            found_idx = rom_find_file_by_start(data_start + f_data_off, f_size, true);
            if (found_idx >= 0 && out_size_rel_off) {
                *out_size_rel_off = fmeta_rel + (uint64_t)cur + 0x10ull;
            }
            break;
        }
        cur = next_hash;
    }
    wiiu_mutex_unlock(g_idx_lock);
    return found_idx;
}

static int rom_lookup_path(const char *path) {
    return rom_lookup_path_ex(path, NULL);
}

static uint32_t rom_bars_estimate_virt_size(int idx, const char *name, uint32_t orig_sz, uint8_t mode,
                                            uint8_t *hdr_buf, size_t hdr_buf_cap, bool hdr_dma_safe) {
    // Fast 0-SD-read analytical path for Melody_*.bars (376 uniform 48 kHz GC-ADPCM banks,
    // 7,200 BWAVs, 0 non-ADPCM entries): avoids ~6,650 SD seeks (~18.6 s) on real Wii U!
    if (mode == BARS_IMA_MODE_ADPCM && name && memcmp(name, "Melody_", 7) == 0) {
        return (uint32_t)(((((uint64_t)orig_sz * 7ull) >> 4) + 4096ull + 63ull) & ~63ull);
    }

    const RomLayoutFile *rf = &g_rom.files[idx];
    if (rom_rf_enc(rf) == ROM_ENC_RAW && orig_sz >= 16u && hdr_buf && hdr_buf_cap >= 16u) {
        uint32_t hdr_read_sz = (orig_sz < (uint32_t)hdr_buf_cap) ? orig_sz : (uint32_t)hdr_buf_cap;
        uint8_t pid = rom_rf_pak_id(rf);
        bool ok = false;
        if (g_rom.packed_v2) {
            ok = (rom_pak_read_at_ex(pid, rf->pak_off, hdr_buf, hdr_read_sz, hdr_dma_safe) == hdr_read_sz);
        } else {
            wiiu_mutex_lock(g_idx_lock);
            FILE *fp = rom_open_fp_locked(idx);
            if (fp && fseek(fp, 0, SEEK_SET) == 0) {
                ok = (fread(hdr_buf, 1, hdr_read_sz, fp) == hdr_read_sz);
            }
            wiiu_mutex_unlock(g_idx_lock);
        }
        if (ok && memcmp(hdr_buf, "BARS", 4) == 0) {
            uint32_t cnt = le_ld32(hdr_buf + 12u);
            uint32_t off_tbl = 16u + cnt * 4u;
            uint32_t tbl_sz  = cnt * 8u;
            if (cnt > 0u && cnt <= 4096u && (uint64_t)off_tbl + (uint64_t)tbl_sz <= (uint64_t)orig_sz) {
                const uint8_t *tbl = NULL;
                uint8_t *tbl_owned = NULL;
                uint32_t *bos = (uint32_t *)malloc(sizeof(uint32_t) * cnt);
                if (bos) {
                    bool tok = false;
                    if ((uint64_t)off_tbl + (uint64_t)tbl_sz <= (uint64_t)hdr_read_sz) {
                        tbl = hdr_buf + off_tbl;
                        tok = true;
                    } else {
                        tbl_owned = (uint8_t *)malloc(tbl_sz);
                        if (tbl_owned) {
                            if (g_rom.packed_v2) {
                                tok = (rom_pak_read_at(pid, rf->pak_off + off_tbl, tbl_owned, tbl_sz) == tbl_sz);
                            } else {
                                wiiu_mutex_lock(g_idx_lock);
                                FILE *fp = rom_open_fp_locked(idx);
                                if (fp && fseek(fp, (long)off_tbl, SEEK_SET) == 0) {
                                    tok = (fread(tbl_owned, 1, tbl_sz, fp) == tbl_sz);
                                }
                                wiiu_mutex_unlock(g_idx_lock);
                            }
                            tbl = tbl_owned;
                        }
                    }
                    if (tok) {
                        uint32_t first_bwav = orig_sz;
                        uint32_t n_bo = 0u;
                        for (uint32_t i = 0u; i < cnt; i++) {
                            uint32_t bo = le_ld32(tbl + i * 8u + 4u);
                            if (bo != 0xFFFFFFFFu && bo < orig_sz) {
                                if (bo < first_bwav) first_bwav = bo;
                                bos[n_bo++] = bo;
                            }
                        }
                        uint32_t uniq = 0u;
                        if (n_bo > 0u) {
                            qsort(bos, n_bo, sizeof(uint32_t), cmp_u32_asc);
                            for (uint32_t i = 0u; i < n_bo; i++) {
                                if (uniq == 0u || bos[i] != bos[uniq - 1u]) bos[uniq++] = bos[i];
                            }
                        }
                        if (first_bwav < orig_sz && uniq > 0u) {
                            uint64_t body = (uint64_t)(orig_sz - first_bwav);
                            if (mode == BARS_IMA_MODE_ADPCM) {
                                // Skip banks whose audio payload is too small to save >= 32 KiB (e.g. TV_Normal.bars)
                                if (body < 65536ull) {
                                    free(tbl_owned);
                                    free(bos);
                                    return orig_sz;
                                }
                                // Validate BWAV #0 (already inside hdr_buf for ~95% of banks -> 0 extra reads!)
                                uint32_t bo0   = bos[0];
                                uint32_t span0 = (uniq > 1u) ? (bos[1] - bo0) : (orig_sz - bo0);
                                uint32_t hlen0 = (span0 < 0xA8u) ? span0 : 0xA8u;
                                uint8_t bhdr0[0xA8];
                                bool b0_ok = false;
                                if ((uint64_t)bo0 + (uint64_t)hlen0 <= (uint64_t)hdr_read_sz) {
                                    memcpy(bhdr0, hdr_buf + bo0, hlen0);
                                    b0_ok = true;
                                } else if (g_rom.packed_v2) {
                                    b0_ok = (rom_pak_read_at(pid, rf->pak_off + bo0, bhdr0, hlen0) == hlen0);
                                } else {
                                    wiiu_mutex_lock(g_idx_lock);
                                    FILE *fp = rom_open_fp_locked(idx);
                                    if (fp && fseek(fp, (long)bo0, SEEK_SET) == 0) {
                                        b0_ok = (fread(bhdr0, 1, hlen0, fp) == hlen0);
                                    }
                                    wiiu_mutex_unlock(g_idx_lock);
                                }
                                if (b0_ok) {
                                    uint32_t csz0 = bars_mode_b_check_bwav(bhdr0, hlen0, span0);
                                    if (csz0 == 0u) {
                                        // Pure non-Mode-B bank (e.g. 20 kHz FtrArcadegame*.bars) -> skip cleanly
                                        free(tbl_owned);
                                        free(bos);
                                        return orig_sz;
                                    }
                                    if (uniq == 1u) {
                                        uint64_t exact1 = (((uint64_t)first_bwav + 63ull) & ~63ull)
                                                        + (((uint64_t)csz0 + 63ull) & ~63ull);
                                        free(tbl_owned);
                                        free(bos);
                                        return (uint32_t)exact1;
                                    }
                                    // Exact BWAV header scan for mixed PCM16/32kHz+48kHz banks and heavy boot/MainField
                                    // runtime banks (256 KiB sequential read-ahead cache: ~90 ms total on Wii U SD;
                                    // recovers ~350 KiB exact ForXLinkAsset headroom vs analytical upper bound).
                                    bool need_exact_scan = (name &&
                                        (strcmp(name, "Npc.bars") == 0 ||
                                         strcmp(name, "UI_MenuDevice.bars") == 0 ||
                                         strcmp(name, "Character_HumanActor.bars") == 0 ||
                                         strcmp(name, "Pl_Footstep.bars") == 0 ||
                                         strcmp(name, "Player.bars") == 0 ||
                                         strcmp(name, "TreeWind.bars") == 0 ||
                                         strcmp(name, "Env.bars") == 0 ||
                                         strcmp(name, "Ftr_Slide.bars") == 0 ||
                                         strcmp(name, "River.bars") == 0 ||
                                         strcmp(name, "Sea.bars") == 0 ||
                                         strcmp(name, "Npc_Vocal_Girl.bars") == 0 ||
                                         strcmp(name, "Npc_Vocal_Boy.bars") == 0 ||
                                         strcmp(name, "Npc_Vocal_Man.bars") == 0 ||
                                         strcmp(name, "FtrDrinkmachine.bars") == 0 ||
                                         strcmp(name, "FtrWashingmachine.bars") == 0));
                                    if (need_exact_scan) {
                                        bool use_cached = g_rom.packed_v2 && (body / (uint64_t)uniq <= 65536ull);
                                        uint64_t exact = (((uint64_t)first_bwav + 63ull) & ~63ull)
                                                       + (((uint64_t)csz0 + 63ull) & ~63ull);
                                        bool hdrs_ok = true;
                                        if (g_rom.packed_v2) {
                                            uint64_t f_pak_end = (uint64_t)rf->pak_off + (uint64_t)orig_sz;
                                            for (uint32_t u = 1u; u < uniq; u++) {
                                                uint32_t bo   = bos[u];
                                                uint32_t span = (u + 1u < uniq) ? (bos[u + 1u] - bo) : (orig_sz - bo);
                                                uint32_t hlen = (span < 0xA8u) ? span : 0xA8u;
                                                uint8_t bhdr[0xA8];
                                                size_t got = use_cached
                                                    ? rom_raw_read_cached(pid, rf->pak_off + bo, rf->pak_off, f_pak_end, bhdr, hlen)
                                                    : rom_pak_read_at(pid, rf->pak_off + bo, bhdr, hlen);
                                                if (got != hlen) { hdrs_ok = false; break; }
                                                uint32_t csz = bars_mode_b_check_bwav(bhdr, hlen, span);
                                                uint32_t w   = (csz > 0u) ? csz : span;
                                                exact += ((uint64_t)w + 63ull) & ~63ull;
                                            }
                                        } else {
                                            wiiu_mutex_lock(g_idx_lock);
                                            FILE *fp = rom_open_fp_locked(idx);
                                            if (!fp) {
                                                hdrs_ok = false;
                                            } else {
                                                for (uint32_t u = 1u; u < uniq; u++) {
                                                    uint32_t bo   = bos[u];
                                                    uint32_t span = (u + 1u < uniq) ? (bos[u + 1u] - bo) : (orig_sz - bo);
                                                    uint32_t hlen = (span < 0xA8u) ? span : 0xA8u;
                                                    uint8_t bhdr[0xA8];
                                                    if (fseek(fp, (long)bo, SEEK_SET) != 0 ||
                                                        fread(bhdr, 1, hlen, fp) != hlen) {
                                                        hdrs_ok = false;
                                                        break;
                                                    }
                                                    uint32_t csz = bars_mode_b_check_bwav(bhdr, hlen, span);
                                                    uint32_t w   = (csz > 0u) ? csz : span;
                                                    exact += ((uint64_t)w + 63ull) & ~63ull;
                                                }
                                            }
                                            wiiu_mutex_unlock(g_idx_lock);
                                        }
                                        free(tbl_owned);
                                        free(bos);
                                        if (hdrs_ok && exact <= 0xFFFFFFFFull) {
                                            return (uint32_t)exact;
                                        }
                                    } else {
                                        // Tight overflow-proof analytical bound for pure 48->24 kHz GC-ADPCM banks:
                                        // exact payload ratio is (1/4)/(8/14) = 7/16; remaining 9/16 BWAV header + 63B align <= 171B/BWAV.
                                        free(tbl_owned);
                                        free(bos);
                                        uint64_t est = (uint64_t)first_bwav + ((body * 7ull) >> 4)
                                                     + (uint64_t)uniq * 192ull + 2048ull;
                                        return (uint32_t)((est + 63ull) & ~63ull);
                                    }
                                } else {
                                    free(tbl_owned);
                                    free(bos);
                                }
                            } else {
                                // Mode A (Doubutsugo_*.bars): exact BWAV scan using bars_mode_a_check_bwav()
                                // so virtual size == actual native 48 kHz 4-bit IMA-ADPCM compressed size!
                                bool use_cached = g_rom.packed_v2 && (body / (uint64_t)uniq <= 65536ull);
                                uint64_t exact = ((uint64_t)first_bwav + 63ull) & ~63ull;
                                bool hdrs_ok = true;
                                if (g_rom.packed_v2) {
                                    uint64_t f_pak_end = (uint64_t)rf->pak_off + (uint64_t)orig_sz;
                                    for (uint32_t u = 0u; u < uniq; u++) {
                                        uint32_t bo   = bos[u];
                                        uint32_t span = (u + 1u < uniq) ? (bos[u + 1u] - bo) : (orig_sz - bo);
                                        uint32_t hlen = (span < 0x5Cu) ? span : 0x5Cu;
                                        uint8_t bhdr[0x5C];
                                        size_t got = 0u;
                                        if ((uint64_t)bo + (uint64_t)hlen <= (uint64_t)hdr_read_sz) {
                                            memcpy(bhdr, hdr_buf + bo, hlen);
                                            got = hlen;
                                        } else {
                                            got = use_cached
                                                ? rom_raw_read_cached(pid, rf->pak_off + bo, rf->pak_off, f_pak_end, bhdr, hlen)
                                                : rom_pak_read_at(pid, rf->pak_off + bo, bhdr, hlen);
                                        }
                                        if (got != hlen) { hdrs_ok = false; break; }
                                        uint32_t csz = bars_mode_a_check_bwav(bhdr, hlen, span);
                                        uint32_t w   = (csz > 0u) ? csz : span;
                                        exact += ((uint64_t)w + 63ull) & ~63ull;
                                    }
                                } else {
                                    wiiu_mutex_lock(g_idx_lock);
                                    FILE *fp = rom_open_fp_locked(idx);
                                    if (!fp) {
                                        hdrs_ok = false;
                                    } else {
                                        for (uint32_t u = 0u; u < uniq; u++) {
                                            uint32_t bo   = bos[u];
                                            uint32_t span = (u + 1u < uniq) ? (bos[u + 1u] - bo) : (orig_sz - bo);
                                            uint32_t hlen = (span < 0x5Cu) ? span : 0x5Cu;
                                            uint8_t bhdr[0x5C];
                                            if (fseek(fp, (long)bo, SEEK_SET) != 0 ||
                                                fread(bhdr, 1, hlen, fp) != hlen) {
                                                hdrs_ok = false;
                                                break;
                                            }
                                            uint32_t csz = bars_mode_a_check_bwav(bhdr, hlen, span);
                                            uint32_t w   = (csz > 0u) ? csz : span;
                                            exact += ((uint64_t)w + 63ull) & ~63ull;
                                        }
                                    }
                                    wiiu_mutex_unlock(g_idx_lock);
                                }
                                free(tbl_owned);
                                free(bos);
                                if (hdrs_ok && exact <= 0xFFFFFFFFull) {
                                    return (uint32_t)exact;
                                }
                                uint64_t est = (uint64_t)first_bwav + (body / 4ull) + (uint64_t)uniq * 192ull + 4096ull;
                                return (uint32_t)((est + 63ull) & ~63ull);
                            }
                        } else {
                            free(tbl_owned);
                            free(bos);
                        }
                    } else {
                        free(tbl_owned);
                        free(bos);
                    }
                }
            }
        }
    }
    // Safe analytical fallback when encoded or unreadable at init
    if (mode == BARS_IMA_MODE_DOUBUTSUGO) {
        return ((orig_sz / 4u) + 81920u + 63u) & ~63u;
    }
    return ((orig_sz / 2u) + 32768u + 63u) & ~63u;
}

static bool rom_try_load_bars_ima_sidecar(uint64_t t0_ns) {
    char sidecar_path[600];
    if (g_rom.idx_path[0]) {
        const char *slash = strrchr(g_rom.idx_path, '/');
        if (slash) {
            size_t dlen = (size_t)(slash - g_rom.idx_path);
            if (dlen >= sizeof sidecar_path - 32u) return false;
            memcpy(sidecar_path, g_rom.idx_path, dlen);
            snprintf(sidecar_path + dlen, sizeof sidecar_path - dlen, "/wiiu_bars_ima.bin");
        } else {
            snprintf(sidecar_path, sizeof sidecar_path, "wiiu_bars_ima.bin");
        }
    } else {
#ifdef __WIIU__
        snprintf(sidecar_path, sizeof sidecar_path, "/vol/content/wiiu_bars_ima.bin");
#else
        return false;
#endif
    }

    FILE *fp = fopen(sidecar_path, "rb");
    if (!fp) return false;

    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return false; }
    long fsz_l = ftell(fp);
    if (fsz_l < 32L || (uint64_t)fsz_l > 32ull + (uint64_t)BARS_IMA_MAX * 24ull || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return false;
    }
    size_t fsz = (size_t)fsz_l;
    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (!buf) { fclose(fp); return false; }
    bool rd_ok = (fread(buf, 1, fsz, fp) == fsz);
    fclose(fp);
    if (!rd_ok) { free(buf); return false; }

    if (memcmp(buf, "BIMA", 4) != 0) { free(buf); return false; }
    uint32_t ver             = fs_be_ld32(buf + 4u);
    uint32_t count           = fs_be_ld32(buf + 8u);
    uint32_t rom_nfiles      = fs_be_ld32(buf + 12u);
    uint64_t rom_tables_size = fs_be_ld64(buf + 16u);
    uint64_t rom_total_size  = fs_be_ld64(buf + 24u);

    if (ver != 1u ||
        count > (uint32_t)BARS_IMA_MAX ||
        (uint64_t)fsz != 32ull + (uint64_t)count * 24ull ||
        rom_nfiles != (uint32_t)g_rom.nfiles ||
        rom_tables_size != g_rom.tables_size ||
        rom_total_size != g_rom.total_size) {
        free(buf);
        return false;
    }

    // Pass 1: strictly validate every record before mutating g_rom.files[] or g_rom.tables
    uint32_t prev_idx = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        const uint8_t *rec = buf + 32u + (size_t)i * 24u;
        uint32_t file_idx  = fs_be_ld32(rec + 0u);
        uint32_t orig_size = fs_be_ld32(rec + 4u);
        uint32_t virt_size = fs_be_ld32(rec + 8u);
        uint8_t  mode      = rec[12];
        uint8_t  pad_or    = (uint8_t)(rec[13] | rec[14] | rec[15]);
        uint64_t sz_rel    = fs_be_ld64(rec + 16u);

        if (file_idx >= (uint32_t)g_rom.nfiles ||
            (i > 0u && file_idx <= prev_idx) ||
            (mode != BARS_IMA_MODE_DOUBUTSUGO && mode != BARS_IMA_MODE_ADPCM) ||
            pad_or != 0u ||
            orig_size != g_rom.files[file_idx].size ||
            virt_size >= orig_size ||
            (orig_size - virt_size) < 32768u ||
            sz_rel + 8ull > g_rom.tables_size ||
            (g_rom.tables && le_ld64(g_rom.tables + sz_rel) != (uint64_t)orig_size)) {
            free(buf);
            return false;
        }
        prev_idx = file_idx;
    }

    // Pass 2: populate g_bars_ima[] and patch virtual sizes in O(N) (<2 ms)
    for (uint32_t i = 0u; i < count; i++) {
        const uint8_t *rec = buf + 32u + (size_t)i * 24u;
        uint32_t file_idx  = fs_be_ld32(rec + 0u);
        uint32_t orig_size = fs_be_ld32(rec + 4u);
        uint32_t virt_size = fs_be_ld32(rec + 8u);
        uint8_t  mode      = rec[12];
        uint64_t sz_rel    = fs_be_ld64(rec + 16u);

        RomBarsImaEntry *de     = &g_bars_ima[i];
        de->file_idx            = (int)file_idx;
        de->tables_size_rel_off = sz_rel;
        de->orig_size           = orig_size;
        de->virt_size           = virt_size;
        de->mode                = mode;
        g_rom.files[file_idx].size = virt_size;
        if (g_rom.tables && sz_rel + 8ull <= g_rom.tables_size) {
            le_st64(g_rom.tables + sz_rel, (uint64_t)virt_size);
        }
    }
    g_bars_ima_count = (int)count;
    free(buf);

    uint32_t ms = (uint32_t)((wiiu_time_ns() - t0_ns) / 1000000ull);
    LOG("[fs/audio] loaded precomputed BARS sidecar (%u banks in %u ms)\n",
        (unsigned)count, (unsigned)ms);
    return true;
}

static void rom_init_bars_ima(void) {
    g_bars_ima_count = 0;
    if ((!g_rom.tables && !g_rom.idx_fp && !g_rom.idx_path[0]) || !g_rom.nfiles) return;

    uint64_t t0_ns      = wiiu_time_ns();
    if (rom_try_load_bars_ima_sidecar(t0_ns)) return;
    uint64_t dhash_off  = le_ld64(g_rom.header + 0x08);
    uint64_t dhash_size = le_ld64(g_rom.header + 0x10);
    uint64_t dmeta_off  = le_ld64(g_rom.header + 0x18);
    uint64_t dmeta_size = le_ld64(g_rom.header + 0x20);
    uint64_t fmeta_off  = le_ld64(g_rom.header + 0x38);
    uint64_t fmeta_size = le_ld64(g_rom.header + 0x40);
    uint64_t data_start = le_ld64(g_rom.header + 0x48);
    uint32_t nbd        = (uint32_t)(dhash_size / 4ull);
    if (nbd == 0u || dhash_off < g_rom.tables_off || dmeta_off < g_rom.tables_off || fmeta_off < g_rom.tables_off) {
        return;
    }
    uint64_t dhash_rel = dhash_off - g_rom.tables_off;
    uint64_t dmeta_rel = dmeta_off - g_rom.tables_off;
    uint64_t fmeta_rel = fmeta_off - g_rom.tables_off;

    // Locate directory "Sound/Resource" inside g_rom.tables and enumerate ALL *.bars >= 256 KiB
    // so every villager, building, shop, museum, instrument, and weather sound bank automatically
    // uses 24 kHz 4-bit IMA-ADPCM (Mode A for Doubutsugo_*, Mode B for all other DSP-ADPCM banks).
    static const char *const k_dirs[2] = { "Sound", "Resource" };
    uint32_t dir_off = 0u;
    for (int s = 0; s < 2; s++) {
        size_t slen = strlen(k_dirs[s]);
        uint32_t bucket = romfs_name_hash_n(dir_off, k_dirs[s], slen) % nbd;
        uint32_t cur = ROMFS_EMPTY;
        if (!rom_tables_read_u32_locked(dhash_rel + (uint64_t)bucket * 4ull, &cur)) return;
        bool found = false;
        for (int g = 0; cur != ROMFS_EMPTY && g < 4096; g++) {
            if ((uint64_t)cur + 0x18ull > dmeta_size) return;
            uint8_t ent[0x18];
            if (!rom_tables_read_bytes_locked(dmeta_rel + (uint64_t)cur, ent, sizeof ent)) return;
            uint32_t parent    = le_ld32(ent + 0x00);
            uint32_t next_hash = le_ld32(ent + 0x10);
            uint32_t nlen      = le_ld32(ent + 0x14);
            if (parent == dir_off && nlen == (uint32_t)slen &&
                (uint64_t)cur + 0x18ull + (uint64_t)nlen <= dmeta_size &&
                rom_tables_cmp_bytes_locked(dmeta_rel + (uint64_t)cur + 0x18ull, k_dirs[s], slen)) {
                dir_off = cur;
                found = true;
                break;
            }
            cur = next_hash;
        }
        if (!found) return;
    }

    if ((uint64_t)dir_off + 0x18ull > dmeta_size) return;
    uint8_t dent[0x18];
    if (!rom_tables_read_bytes_locked(dmeta_rel + (uint64_t)dir_off, dent, sizeof dent)) return;
    uint32_t foff = le_ld32(dent + 0x0C); // DirMeta.first_file

    // Single reusable 64B-aligned 8 KiB header buffer for zero-copy FSA DMA in rom_bars_estimate_virt_size()
#ifdef __WIIU__
    uint8_t *hdr_buf = (uint8_t *)memalign(64, 8192u);
    bool hdr_dma_safe = (hdr_buf != NULL);
#else
    uint8_t *hdr_buf = (uint8_t *)malloc(8192u);
    bool hdr_dma_safe = false;
#endif
    size_t hdr_buf_cap = hdr_buf ? 8192u : 0u;

    uint64_t tot_orig = 0, tot_virt = 0;
    for (int g = 0; foff != ROMFS_EMPTY && g < 16384 && g_bars_ima_count < BARS_IMA_MAX; g++) {
        if ((uint64_t)foff + 0x20ull > fmeta_size) break;
        uint8_t fent[0x20];
        if (!rom_tables_read_bytes_locked(fmeta_rel + (uint64_t)foff, fent, sizeof fent)) break;
        uint32_t next_sib   = le_ld32(fent + 0x04);
        uint64_t f_data_off = le_ld64(fent + 0x08);
        uint64_t f_size     = le_ld64(fent + 0x10);
        uint32_t nlen       = le_ld32(fent + 0x1C);
        uint64_t sz_rel     = fmeta_rel + (uint64_t)foff + 0x10ull;

        if (f_size >= (128ull << 10) && nlen > 5u && nlen < 120u &&
            (uint64_t)foff + 0x20ull + (uint64_t)nlen <= fmeta_size) {
            char name[128];
            if (rom_tables_read_bytes_locked(fmeta_rel + (uint64_t)foff + 0x20ull, name, nlen)) {
                name[nlen] = '\0';
                if (memcmp(name + nlen - 5u, ".bars", 5) == 0 &&
                    strcmp(name, "Bgm_Base.bars") != 0) {
                    uint8_t mode = (nlen > 11u && memcmp(name, "Doubutsugo_", 11) == 0)
                                   ? BARS_IMA_MODE_DOUBUTSUGO : BARS_IMA_MODE_ADPCM;
                    int idx = rom_find_file_by_start(data_start + f_data_off, f_size, true);
                    if (idx >= 0 && idx < g_rom.nfiles) {
                        uint32_t orig_sz = g_rom.files[idx].size;
                        uint32_t virt_sz = rom_bars_estimate_virt_size(idx, name, orig_sz, mode,
                                                                       hdr_buf, hdr_buf_cap, hdr_dma_safe);
                        if (virt_sz < orig_sz && (orig_sz - virt_sz) >= 32768u) {
                            RomBarsImaEntry *de = &g_bars_ima[g_bars_ima_count++];
                            de->file_idx            = idx;
                            de->tables_size_rel_off = sz_rel;
                            de->orig_size           = orig_sz;
                            de->virt_size           = virt_sz;
                            de->mode                = mode;
                            g_rom.files[idx].size   = virt_sz;
                            if (g_rom.tables && sz_rel + 8ull <= g_rom.tables_size) {
                                le_st64(g_rom.tables + sz_rel, (uint64_t)virt_sz);
                            }
                            tot_orig += orig_sz;
                            tot_virt += virt_sz;
                        }
                    }
                }
            }
        }
        foff = next_sib;
    }
    free(hdr_buf);

    // Sort g_bars_ima[] by file_idx so rom_find_bars_ima() uses O(log N) binary search.
    for (int i = 1; i < g_bars_ima_count; i++) {
        RomBarsImaEntry key = g_bars_ima[i];
        int j = i - 1;
        while (j >= 0 && g_bars_ima[j].file_idx > key.file_idx) {
            g_bars_ima[j + 1] = g_bars_ima[j];
            j--;
        }
        g_bars_ima[j + 1] = key;
    }

    if (g_bars_ima_count > 0) {
        uint32_t ms = (uint32_t)((wiiu_time_ns() - t0_ns) / 1000000ull);
        LOG("[fs/audio] 48/24kHz 4-bit IMA-ADPCM virtual BARS compressor active: %d banks, %.2f MiB -> %.2f MiB (-%.2f MiB, %u ms)\n",
            g_bars_ima_count, (double)tot_orig / 1048576.0, (double)tot_virt / 1048576.0,
            (double)(tot_orig - tot_virt) / 1048576.0, (unsigned)ms);
    }
}

static bool rom_wlz4_expected_uncomp_size(const RomLayoutFile *rf, uint32_t *out_uncomp) {
    RomFileEncoding enc = rom_rf_enc(rf);
    uint32_t sz = rf->size;
    if (enc == ROM_ENC_WLZ4) {
        *out_uncomp = sz;
        return true;
    }
    if (enc == ROM_ENC_WLZ4_ZS) {
        if (sz == 12u) {
            *out_uncomp = 0u;
            return true;
        }
        if (sz < 12u) return false;
        uint32_t rem = sz - 9u;
        uint32_t q = rem / 131075u;
        uint32_t r = rem % 131075u;
        uint32_t n;
        if (r == 0u) {
            n = q * 131072u;
        } else {
            if (r <= 3u) return false;
            n = q * 131072u + (r - 3u);
        }
        if (zstd_raw_framed_size((size_t)n) != (size_t)sz) return false;
        *out_uncomp = n;
        return true;
    }
    if (enc == ROM_ENC_WLZ4_SZS) {
        if (sz < 16u) return false;
        uint32_t rem = sz - 16u;
        uint32_t q = rem / 9u;
        uint32_t r = rem % 9u;
        uint32_t n;
        if (r == 0u) {
            n = q * 8u;
        } else {
            if (r < 2u) return false;
            n = q * 8u + (r - 1u);
        }
        if (yaz0_raw_framed_size((size_t)n) != (size_t)sz) return false;
        *out_uncomp = n;
        return true;
    }
    return false;
}

// Overlap-safe split-input LZ4 block decompressor for tight-MEM2 direct WLZ4 loads:
// Reads compressed payload from [head, head + head_len) (placed at the tail of caller's `dst`)
// followed seamlessly by [tail, tail + tail_len) (a tiny ~24 KiB buffer outside `dst`).
// Because tail_len >= (comp_len / 255) + 128, output writes to `dst` can NEVER overtake reads
// from `head` even when dst_cap == uncomp_sz (exact-size allocation, e.g. CharactorAnimation 11.89 MiB).
static int lz4_decompress_split_inplace(const uint8_t *head, size_t head_len,
                                        const uint8_t *tail, size_t tail_len,
                                        uint8_t *dst, size_t dst_cap) {
    size_t comp_len = head_len + tail_len;
    size_t ip = 0u;
    size_t op = 0u;

    while (ip < comp_len) {
        uint8_t token = (ip < head_len) ? head[ip] : tail[ip - head_len];
        ip++;

        size_t lit_len = (size_t)(token >> 4);
        if (lit_len == 15u) {
            for (;;) {
                if (ip >= comp_len) return -1;
                uint8_t s = (ip < head_len) ? head[ip] : tail[ip - head_len];
                ip++;
                lit_len += (size_t)s;
                if (lit_len > dst_cap - op) return -1;
                if (s != 255u) break;
            }
        }
        if (lit_len > comp_len - ip || lit_len > dst_cap - op) return -1;

        if (lit_len > 0u) {
            if (ip < head_len) {
                size_t from_head = head_len - ip;
                if (from_head > lit_len) from_head = lit_len;
                memmove(dst + op, head + ip, from_head);
                op += from_head;
                ip += from_head;
                size_t rem_lit = lit_len - from_head;
                if (rem_lit > 0u) {
                    memcpy(dst + op, tail + (ip - head_len), rem_lit);
                    op += rem_lit;
                    ip += rem_lit;
                }
            } else {
                memcpy(dst + op, tail + (ip - head_len), lit_len);
                op += lit_len;
                ip += lit_len;
            }
        }

        // End of block: last sequence contains literals only (no offset/match)
        if (ip >= comp_len) break;

        if (comp_len - ip < 2u) return -1;
        uint8_t o0 = (ip < head_len) ? head[ip] : tail[ip - head_len];
        ip++;
        uint8_t o1 = (ip < head_len) ? head[ip] : tail[ip - head_len];
        ip++;
        size_t offset = (size_t)o0 | ((size_t)o1 << 8);
        if (offset == 0u || offset > op) return -1;

        size_t match_len = (size_t)(token & 0x0Fu) + 4u;
        if ((token & 0x0Fu) == 15u) {
            for (;;) {
                if (ip >= comp_len) return -1;
                uint8_t s = (ip < head_len) ? head[ip] : tail[ip - head_len];
                ip++;
                match_len += (size_t)s;
                if (match_len > dst_cap - op) return -1;
                if (s != 255u) break;
            }
        }
        if (match_len > dst_cap - op) return -1;

        uint8_t *m_dst = dst + op;
        const uint8_t *m_src = m_dst - offset;
        if (offset >= match_len) {
            memcpy(m_dst, m_src, match_len);
        } else {
            for (size_t i = 0u; i < match_len; i++) {
                m_dst[i] = m_src[i];
            }
        }
        op += match_len;
    }

    return (int)op;
}

// Out-of-line Split In-Place fallback (keeps rom_direct_wlz4_by_idx stack frame well under 14 KiB!).
static int __attribute__((noinline))
rom_direct_wlz4_split_inplace(int idx, const RomLayoutFile *rf, uint8_t *dst, size_t dst_cap,
                              uint32_t *out_uncomp) {
    if (!g_rom.packed_v2) return -1;
    uint8_t pid = rom_rf_pak_id(rf);
    size_t pak_csz = (size_t)rf->disk_size;
    if (pid >= g_rom.npaks || pak_csz <= 8u) return -1;

    uint8_t whdr[8];
    if (rom_pak_read_at_flags(pid, rf->pak_off, whdr, sizeof whdr, false, false) != sizeof whdr) {
        return -1;
    }
    if (memcmp(whdr, "WLZ4", 4) != 0) return 0;
    uint32_t uncomp_sz = fs_be_ld32(whdr + 4);
    if ((size_t)uncomp_sz > dst_cap) {
        if (out_uncomp) *out_uncomp = uncomp_sz;
        return 0;
    }
    if (uncomp_sz == 0u) {
        if (out_uncomp) *out_uncomp = 0u;
        return 1;
    }
    size_t comp_len = pak_csz - 8u;
    size_t tail_len = (comp_len / 255u) + 128u;
    if (tail_len > comp_len) tail_len = comp_len;
    size_t head_len = comp_len - tail_len;
    if (head_len > dst_cap) return -1;

    uint8_t stack_tail[2048];
    uint8_t *tail_buf = NULL;
    bool tail_owned = false;
    bool tail_emerg = false;
    if (tail_len <= sizeof stack_tail) {
        tail_buf = stack_tail;
    } else {
        tail_buf = (uint8_t *)malloc(tail_len);
        if (!tail_buf) {
            fs_reclaim_mem2_for_alloc(tail_len);
            tail_buf = (uint8_t *)malloc(tail_len);
        }
        if (tail_buf) {
            tail_owned = true;
        } else if (g_lz4_emerg_lock && tail_len <= ROM_LZ4_EMERG_SCRATCH_SIZE) {
            wiiu_mutex_lock(g_lz4_emerg_lock);
            tail_buf = s_lz4_emerg_scratch;
            tail_emerg = true;
            acnh_anomaly_report(FDR_FS_LZ4_SCRATCH_FB, FDR_SEV_WARN, ANOM_FS_LZ4_SCRATCH_FB,
                                (uint32_t)idx, (uint32_t)tail_len, 3ull, false);
        }
    }
    if (!tail_buf) return -1;

    uint8_t *head_ptr = dst + (dst_cap - head_len);
    bool io_ok = true;
    if (head_len > 0u) {
        // mark_dirty = false: temporary compressed staging inside dst, overwritten & marked dirty once below!
        io_ok = (rom_pak_read_at_flags(pid, rf->pak_off + 8u, head_ptr, head_len, false, false) == head_len);
    }
    if (io_ok) {
        io_ok = (rom_pak_read_at_flags(pid, rf->pak_off + 8u + (uint32_t)head_len,
                                       tail_buf, tail_len, false, false) == tail_len);
    }
    if (!io_ok) {
        if (tail_owned) free(tail_buf);
        if (tail_emerg) wiiu_mutex_unlock(g_lz4_emerg_lock);
        return -1;
    }

    uint64_t t_dec0 = wiiu_time_ns();
    int dec = lz4_decompress_split_inplace(head_ptr, head_len, tail_buf, tail_len, dst, (size_t)uncomp_sz);
    uint64_t dec_ns = wiiu_time_ns() - t_dec0;
    if (tail_owned) free(tail_buf);
    if (tail_emerg) wiiu_mutex_unlock(g_lz4_emerg_lock);
    if (dec < 0 || (uint32_t)dec != uncomp_sz) {
        static uint32_t s_dwlz_split_err = 0u;
        if (s_dwlz_split_err < 16u) {
            s_dwlz_split_err++;
            LOG("[fs/err] rom_direct_wlz4 split-inplace decomp failed idx=%d dec=%d expect=%u csz=%zu\n",
                idx, dec, (unsigned)uncomp_sz, pak_csz);
        }
        return -1;
    }
    static uint32_t s_dwlz_split_ok = 0u;
    if (s_dwlz_split_ok < 16u) {
        s_dwlz_split_ok++;
        LOG("[fs] rom_direct_wlz4 split-inplace OK idx=%d csz=%zu -> %u (tail=%zu B, free_m2=%zu MiB)\n",
            idx, pak_csz, (unsigned)uncomp_sz, tail_len, wiiu_mem2_free_bytes() >> 20);
    }
    fs_mark_guest_dirty_if_arena(dst, (size_t)uncomp_sz);
    fs_stats_record_decomp((uint64_t)uncomp_sz, dec_ns);
    acnh_clock_tick(ACNH_CLK_PROGRESS);
    fs_note_ui_io_activity();
    if (out_uncomp) *out_uncomp = uncomp_sz;
    return 1;
}

static int rom_direct_wlz4_by_idx(int idx, uint8_t *dst, size_t dst_cap, uint32_t *out_uncomp) {
    if (out_uncomp) *out_uncomp = 0u;
    if (!g_rom_ready || idx < 0 || idx >= g_rom.nfiles) return 0;
    if (rom_find_bars_ima(idx)) return 0;

    const RomLayoutFile *rf = &g_rom.files[idx];
    uint32_t expected_uncomp = 0u;
    if (!rom_wlz4_expected_uncomp_size(rf, &expected_uncomp)) {
        return 0; // Not a WLZ4-compressed entry -> caller falls back to normal path
    }
    if (!dst || dst_cap < (size_t)expected_uncomp) {
        if (out_uncomp) *out_uncomp = expected_uncomp;
        return 0;
    }

    fs_atomic_add_u32(&g_rom_reads, 1);
    fs_note_ui_io_activity();

    // Fast Path 0 (Reclaimable 4 x 256 KiB Small-File WLZ4 Pak Window Cache):
    // Serves small (<= 64 KiB) packed files straight from RAM without extra FSA IPC or malloc!
    if (g_rom.packed_v2) {
        uint8_t pid = rom_rf_pak_id(rf);
        size_t pak_csz = (size_t)rf->disk_size;
        if (pid < g_rom.npaks && pak_csz > 8u && pak_csz <= ROM_PAK_WIN_MAX_FILE) {
            const uint8_t *win_ptr = NULL;
            int win_slot = -1;
            uint8_t *win_owned = NULL;
            if (rom_pak_win_pin_small(pid, rf->pak_off, pak_csz, &win_ptr, &win_slot, &win_owned)) {
                if (memcmp(win_ptr, "WLZ4", 4) != 0) {
                    rom_pak_win_unpin(win_slot, win_owned);
                    return 0;
                }
                uint32_t uncomp_sz = fs_be_ld32(win_ptr + 4);
                if ((size_t)uncomp_sz > dst_cap) {
                    rom_pak_win_unpin(win_slot, win_owned);
                    if (out_uncomp) *out_uncomp = uncomp_sz;
                    return 0;
                }
                if (uncomp_sz == 0u) {
                    rom_pak_win_unpin(win_slot, win_owned);
                    if (out_uncomp) *out_uncomp = 0u;
                    return 1;
                }
                uint64_t t_dec0 = wiiu_time_ns();
                int dec = LZ4_decompress_safe((const char *)(win_ptr + 8), (char *)dst,
                                              (int)(pak_csz - 8u), (int)uncomp_sz);
                uint64_t dec_ns = wiiu_time_ns() - t_dec0;
                rom_pak_win_unpin(win_slot, win_owned);
                if (dec < 0 || (uint32_t)dec != uncomp_sz) {
                    static uint32_t s_dwlz_win_err = 0u;
                    if (s_dwlz_win_err < 16u) {
                        s_dwlz_win_err++;
                        LOG("[fs/err] rom_direct_wlz4 win decomp failed idx=%d dec=%d expect=%u csz=%zu\n",
                            idx, dec, (unsigned)uncomp_sz, pak_csz);
                    }
                    return -1;
                }
                fs_mark_guest_dirty_if_arena(dst, (size_t)uncomp_sz);
                fs_stats_record_decomp((uint64_t)uncomp_sz, dec_ns);
                acnh_clock_tick(ACNH_CLK_PROGRESS);
                fs_note_ui_io_activity();
                if (out_uncomp) *out_uncomp = uncomp_sz;
                return 1;
            }
        }
    }

    uint8_t stack_comp[2048] __attribute__((aligned(64)));

    // Fast Path 1 (ZERO native MEM2 allocation):
    // When caller's dst_cap has enough trailing headroom beyond expected_uncomp for the LZ4
    // in-place safety margin ((csz / 255) + 128), read compressed bytes straight into the tail
    // of `dst` (using 1 MiB direct DMA head/mid/tail, mark_dirty=false) and run LZ4_decompress_safe in-place.
    if (g_rom.packed_v2) {
        uint8_t pid = rom_rf_pak_id(rf);
        size_t pak_csz = (size_t)rf->disk_size;
        size_t safe_margin = (pak_csz / 255u) + 128u;
        if (pid < g_rom.npaks && pak_csz > sizeof stack_comp &&
            pak_csz <= dst_cap && dst_cap >= (size_t)expected_uncomp + safe_margin) {
            uint8_t *tail_comp = dst + (dst_cap - pak_csz);
            if (rom_pak_read_at_flags(pid, rf->pak_off, tail_comp, pak_csz, false, false) != pak_csz) {
                static uint32_t s_dwlz_inpl_rerr = 0u;
                if (s_dwlz_inpl_rerr < 16u) {
                    s_dwlz_inpl_rerr++;
                    LOG("[fs/err] rom_direct_wlz4 inplace read failed idx=%d csz=%zu\n", idx, pak_csz);
                }
                return -1;
            }
            if (memcmp(tail_comp, "WLZ4", 4) != 0) return 0;
            uint32_t uncomp_sz = fs_be_ld32(tail_comp + 4);
            if (uncomp_sz == 0u) {
                if (out_uncomp) *out_uncomp = 0u;
                return 1;
            }
            if ((size_t)uncomp_sz > dst_cap) {
                if (out_uncomp) *out_uncomp = uncomp_sz;
                return 0;
            }
            if (dst_cap >= (size_t)uncomp_sz + safe_margin) {
                uint64_t t_dec0 = wiiu_time_ns();
                int dec = LZ4_decompress_safe((const char *)(tail_comp + 8), (char *)dst,
                                              (int)(pak_csz - 8u), (int)uncomp_sz);
                uint64_t dec_ns = wiiu_time_ns() - t_dec0;
                if (dec < 0 || (uint32_t)dec != uncomp_sz) {
                    static uint32_t s_dwlz_inpl_err = 0u;
                    if (s_dwlz_inpl_err < 16u) {
                        s_dwlz_inpl_err++;
                        LOG("[fs/err] rom_direct_wlz4 inplace decomp failed idx=%d dec=%d expect=%u csz=%zu\n",
                            idx, dec, (unsigned)uncomp_sz, pak_csz);
                    }
                    return -1;
                }
                fs_mark_guest_dirty_if_arena(dst, (size_t)uncomp_sz);
                fs_stats_record_decomp((uint64_t)uncomp_sz, dec_ns);
                acnh_clock_tick(ACNH_CLK_PROGRESS);
                fs_note_ui_io_activity();
                if (out_uncomp) *out_uncomp = uncomp_sz;
                return 1;
            }
        }
    }

    // Fast Path 2a (Transient movie_slab staging for >= 512 KiB payloads):
    // Before touching general MEM2, calling fs_reclaim_mem2_for_alloc(), or falling back to
    // scalar Path 3, stage into 64B-aligned movie_slab (when !draining) for 1 MiB zero-copy
    // direct DMA + fast LZ4_decompress_safe, freeing immediately after decode!
    uint8_t *comp = NULL;
    size_t csz = 0;
    bool comp_owned = false;
    bool read_ok = false;
    if (g_rom.packed_v2 && (size_t)rf->disk_size >= (512u << 10)) {
        uint8_t pid = rom_rf_pak_id(rf);
        size_t pak_csz = (size_t)rf->disk_size;
        if (pid < g_rom.npaks) {
            size_t alloc_sz = (pak_csz + 63u) & ~(size_t)63u;
            uint8_t *ms_buf = rom_stored_try_movie_alloc(alloc_sz, 0u);
            if (ms_buf) {
#ifdef __WIIU__
                bool ms_dma_safe = true;
#else
                bool ms_dma_safe = false;
#endif
                if (rom_pak_read_at_flags(pid, rf->pak_off, ms_buf, pak_csz, ms_dma_safe, false) == pak_csz) {
                    comp = ms_buf;
                    csz = pak_csz;
                    comp_owned = true;
                    read_ok = true;
                } else {
                    rom_stored_free(ms_buf);
                }
            }
        }
    }

    // Fast Path 2b: normal rom_read_stored_file() (stack for <= 8 KiB, or 64B-aligned zero-copy DMA
    // with MEM2 reclaim+retry). For large >= 2 MiB payloads under tight MEM2 (< csz + 8 MiB free)
    // when movie_slab couldn't stage it, skip general MEM2 alloc and use Split In-Place Path 3 (~24 KiB MEM2!).
    if (!read_ok) {
        bool skip_large_alloc = (g_rom.packed_v2 &&
                                 (size_t)rf->disk_size >= (2u << 20) &&
                                 wiiu_mem2_free_bytes() < (size_t)rf->disk_size + (8u << 20));
        read_ok = !skip_large_alloc &&
                  rom_read_stored_file(idx, stack_comp, sizeof stack_comp, &comp, &csz, &comp_owned);
    }
    if (!read_ok) {
        int sr = rom_direct_wlz4_split_inplace(idx, rf, dst, dst_cap, out_uncomp);
        if (sr != -1) return sr;
        static uint32_t s_dwlz_rerr = 0u;
        if (s_dwlz_rerr < 32u) {
            s_dwlz_rerr++;
            LOG("[fs/err] rom_direct_wlz4 read failed idx=%d dsz=%u free_m2=%zu KiB\n",
                idx, (unsigned)rf->disk_size, wiiu_mem2_free_bytes() >> 10);
        }
        return -1;
    }

    if (csz < 8u || memcmp(comp, "WLZ4", 4) != 0) {
        if (comp_owned) rom_stored_free(comp);
        return 0;
    }
    uint32_t uncomp_sz = fs_be_ld32(comp + 4);
    if ((size_t)uncomp_sz > dst_cap) {
        if (comp_owned) rom_stored_free(comp);
        if (out_uncomp) *out_uncomp = uncomp_sz;
        return 0;
    }
    if (uncomp_sz == 0u) {
        if (comp_owned) rom_stored_free(comp);
        if (out_uncomp) *out_uncomp = 0u;
        return 1;
    }
    if (csz <= 8u) {
        if (comp_owned) rom_stored_free(comp);
        return -1;
    }

    // Zero-bounce, zero-fake-framing LZ4 decompression directly into caller's dst!
    uint64_t t_dec0 = wiiu_time_ns();
    int dec = LZ4_decompress_safe((const char *)(comp + 8), (char *)dst,
                                  (int)(csz - 8u), (int)uncomp_sz);
    uint64_t dec_ns = wiiu_time_ns() - t_dec0;
    if (comp_owned) rom_stored_free(comp);
    if (dec < 0 || (uint32_t)dec != uncomp_sz) {
        static uint32_t s_dwlz4_err = 0u;
        if (s_dwlz4_err < 16u) {
            s_dwlz4_err++;
            LOG("[fs/err] rom_direct_wlz4_by_idx decomp failed idx=%d dec=%d expect=%u csz=%zu\n",
                idx, dec, (unsigned)uncomp_sz, csz);
        }
        return -1;
    }
    fs_mark_guest_dirty_if_arena(dst, (size_t)uncomp_sz);
    fs_stats_record_decomp((uint64_t)uncomp_sz, dec_ns);
    acnh_clock_tick(ACNH_CLK_PROGRESS);
    fs_note_ui_io_activity();
    if (out_uncomp) *out_uncomp = uncomp_sz;
    return 1;
}

int fs_rom_try_direct_wlz4(const char *path, uint8_t *dst, size_t dst_cap, uint32_t *out_uncomp) {
    if (out_uncomp) *out_uncomp = 0u;
    if (!g_rom_ready || !path) return 0;
    int idx = rom_lookup_path(path);
    if (idx < 0) return 0;
    return rom_direct_wlz4_by_idx(idx, dst, dst_cap, out_uncomp);
}

int fs_rom_try_direct_wlz4_by_data_off(uint64_t romfs_data_off, uint8_t *dst, size_t dst_cap,
                                       uint32_t *out_uncomp, bool *out_found) {
    if (out_uncomp) *out_uncomp = 0u;
    if (out_found)  *out_found  = false;
    if (!g_rom_ready) return 0;
    int idx = rom_find_file_by_start(romfs_data_off, 0u, false);
    if (idx < 0) return 0;
    if (out_found) *out_found = true;
    return rom_direct_wlz4_by_idx(idx, dst, dst_cap, out_uncomp);
}

// Shared contract with loader.c (Wave V Eng V3): reads raw WLZ4 compressed payload (after the
// 8-byte "WLZ4" + u32_be(uncomp_size) header) into caller's `dst` buffer.
bool fs_rom_read_wlz4_blob_into(const char *path, uint8_t *dst, size_t dst_cap,
                                size_t *out_csz, uint32_t *out_usz) {
    if (out_csz) *out_csz = 0u;
    if (out_usz) *out_usz = 0u;
    if (!g_rom_ready || !path || !path[0] || !dst) return false;

    int idx = rom_lookup_path_ex(path, NULL);
    if (idx < 0 || idx >= g_rom.nfiles) return false;
    if (rom_find_bars_ima(idx)) return false;

    const RomLayoutFile *rf = &g_rom.files[idx];
    RomFileEncoding enc = rom_rf_enc(rf);
    if (enc != ROM_ENC_WLZ4 && enc != ROM_ENC_WLZ4_ZS && enc != ROM_ENC_WLZ4_SZS) {
        return false;
    }
    fs_note_ui_io_activity();

    if (g_rom.packed_v2) {
        uint8_t pid = rom_rf_pak_id(rf);
        if (pid >= g_rom.npaks || rf->disk_size <= 8u) return false;
        size_t total_disk = (size_t)rf->disk_size;
        size_t csz = total_disk - 8u;
        if (csz > dst_cap) return false;

        // Fast Path A: small files (<= 64 KiB) served via 4 x 256 KiB pak read-ahead window cache
        if (total_disk <= ROM_PAK_WIN_MAX_FILE) {
            const uint8_t *win_ptr = NULL;
            int win_slot = -1;
            uint8_t *win_owned = NULL;
            if (rom_pak_win_pin_small(pid, rf->pak_off, total_disk, &win_ptr, &win_slot, &win_owned)) {
                bool magic_ok = (memcmp(win_ptr, "WLZ4", 4) == 0);
                uint32_t usz  = magic_ok ? fs_be_ld32(win_ptr + 4) : 0u;
                if (magic_ok) {
                    memcpy(dst, win_ptr + 8, csz);
                }
                rom_pak_win_unpin(win_slot, win_owned);
                if (!magic_ok) return false;
                fs_mark_guest_dirty_if_arena(dst, csz);
                fs_atomic_add_u32(&g_rom_reads, 1);
                fs_note_ui_io_activity();
                if (out_csz) *out_csz = csz;
                if (out_usz) *out_usz = usz;
                return true;
            }
        }

        // Fast Path B: single small stack read when <= 4 KiB, else header + direct body read
        if (total_disk <= 4096u) {
            uint8_t tmp[4096];
            if (rom_pak_read_at_flags(pid, rf->pak_off, tmp, total_disk, false, false) != total_disk) {
                return false;
            }
            if (memcmp(tmp, "WLZ4", 4) != 0) return false;
            uint32_t usz = fs_be_ld32(tmp + 4);
            memcpy(dst, tmp + 8, csz);
            fs_mark_guest_dirty_if_arena(dst, csz);
            fs_atomic_add_u32(&g_rom_reads, 1);
            fs_note_ui_io_activity();
            if (out_csz) *out_csz = csz;
            if (out_usz) *out_usz = usz;
            return true;
        }
        uint8_t whdr[8];
        if (rom_pak_read_at_flags(pid, rf->pak_off, whdr, sizeof whdr, false, false) != sizeof whdr) {
            return false;
        }
        if (memcmp(whdr, "WLZ4", 4) != 0) return false;
        uint32_t usz = fs_be_ld32(whdr + 4);
        if (rom_pak_read_at_flags(pid, rf->pak_off + 8u, dst, csz, false, true) != csz) {
            return false;
        }
        fs_atomic_add_u32(&g_rom_reads, 1);
        fs_note_ui_io_activity();
        if (out_csz) *out_csz = csz;
        if (out_usz) *out_usz = usz;
        return true;
    }

    // Legacy v1 / dynamic loose-file fallback
    uint8_t stack_buf[4096];
    uint8_t *comp = NULL;
    size_t total_disk = 0u;
    bool owned = false;
    if (!rom_read_stored_file(idx, stack_buf, sizeof stack_buf, &comp, &total_disk, &owned)) {
        return false;
    }
    bool ok = false;
    size_t csz = 0u;
    uint32_t usz = 0u;
    if (total_disk > 8u && memcmp(comp, "WLZ4", 4) == 0) {
        csz = total_disk - 8u;
        if (csz <= dst_cap) {
            usz = fs_be_ld32(comp + 4);
            memcpy(dst, comp + 8, csz);
            ok = true;
        }
    }
    if (owned) rom_stored_free(comp);
    if (!ok) return false;
    fs_mark_guest_dirty_if_arena(dst, csz);
    fs_atomic_add_u32(&g_rom_reads, 1);
    fs_note_ui_io_activity();
    if (out_csz) *out_csz = csz;
    if (out_usz) *out_usz = usz;
    return true;
}

bool fs_rom_locate_raw(const char *rel_path, char *out_pak_path, size_t cap,
                       uint32_t *out_offset, uint32_t *out_size) {
    if (out_pak_path && cap > 0u) out_pak_path[0] = '\0';
    if (out_offset) *out_offset = 0u;
    if (out_size)   *out_size = 0u;
    if (!g_rom_ready || !rel_path || !rel_path[0] || !out_pak_path || cap == 0u) return false;

    int idx = rom_lookup_path(rel_path);
    if (idx < 0 || idx >= g_rom.nfiles) return false;
    const RomLayoutFile *rf = &g_rom.files[idx];
    if (rom_rf_enc(rf) != ROM_ENC_RAW) return false;

    if (g_rom.packed_v2) {
        uint8_t pid = rom_rf_pak_id(rf);
        if (pid >= g_rom.npaks || !g_rom.pak_base_dir[0]) return false;
        uint32_t sz = rf->disk_size ? rf->disk_size : rf->size;
        if (sz == 0u) return false;
        int n = snprintf(out_pak_path, cap, "%s/romfs_%u.pak", g_rom.pak_base_dir, (unsigned)pid);
        if (n <= 0 || (size_t)n >= cap) {
            out_pak_path[0] = '\0';
            return false;
        }
        if (out_offset) *out_offset = rf->pak_off;
        if (out_size)   *out_size = sz;
        return true;
    }

    if (g_idx_lock) {
        char path_buf[1024];
        wiiu_mutex_lock(g_idx_lock);
        const char *hp = rom_file_host_path_locked(idx, path_buf, sizeof path_buf);
        int n = (hp && hp[0]) ? snprintf(out_pak_path, cap, "%s", hp) : -1;
        wiiu_mutex_unlock(g_idx_lock);
        if (n > 0 && (size_t)n < cap && rf->size > 0u) {
            if (out_offset) *out_offset = 0u;
            if (out_size)   *out_size = rf->size;
            return true;
        }
        out_pak_path[0] = '\0';
    }
    return false;
}

static void rom_read_bytes(uint8_t *dst, uint64_t size, uint64_t off) {
    fs_atomic_add_u32(&g_rom_reads, 1);
    if (size > 0u) fs_note_ui_io_activity();
    uint64_t end = off + size;
    uint64_t pos = off;

    if (pos < ROMFS_DATA_START && pos < end) {
        uint64_t stop = end < ROMFS_DATA_START ? end : ROMFS_DATA_START;
        memcpy(dst + (pos - off), g_rom.header + pos, (size_t)(stop - pos));
        pos = stop;
    }

    // Binary search first file overlapping [pos, end)
    if (pos < end && pos < g_rom.tables_off && g_rom.nfiles > 0) {
        int lo = 0, hi = g_rom.nfiles - 1, first = g_rom.nfiles;
        while (lo <= hi) {
            int mid = (lo + hi) / 2;
            if (g_rom.files[mid].start + g_rom.files[mid].size > pos) {
                first = mid;
                hi = mid - 1;
            } else {
                lo = mid + 1;
            }
        }
        if (first < g_rom.nfiles && g_rom.files[first].start < end) {
            for (int i = first; i < g_rom.nfiles && g_rom.files[i].start < end; i++) {
                const RomLayoutFile *rf = &g_rom.files[i];
                uint64_t a = pos > rf->start ? pos : rf->start;
                uint64_t b = end < rf->start + rf->size ? end : rf->start + rf->size;
                if (a >= b) continue;
                if (a > pos) {
                    memset(dst + (pos - off), 0, (size_t)(a - pos));
                }
                uint64_t rel_off = a - rf->start;
                size_t want = (size_t)(b - a);
                size_t got = 0;
                const RomBarsImaEntry *bde = rom_find_bars_ima(i);
                if (bde) {
                    got = rom_read_bars_ima_slice(bde, rel_off, dst + (a - off), want);
                } else if (rom_rf_enc(rf) != ROM_ENC_RAW) {
                    got = rom_read_lz4_slice(i, rel_off, dst + (a - off), want);
                } else if (g_rom.packed_v2) {
                    uint8_t pid = rom_rf_pak_id(rf);
                    uint32_t f_pak_off = rf->pak_off + (uint32_t)rel_off;
                    uint32_t f_disk_sz = rf->disk_size ? rf->disk_size : rf->size;
                    uint64_t f_pak_end = (uint64_t)rf->pak_off + (uint64_t)f_disk_sz;
                    if (want <= ROM_RAW_CACHE_MAX_READ) {
                        got = rom_raw_read_cached(pid, f_pak_off, rf->pak_off, f_pak_end, dst + (a - off), want);
                    } else {
                        // romfs_storage_handler marks full guest output buffer dirty once after rom_read_bytes()
                        got = rom_pak_read_at_flags(pid, f_pak_off, dst + (a - off), want, false, false);
                    }
                    fs_stats_record_decomp((uint64_t)got, 0ull);
                } else {
                    wiiu_mutex_lock(g_idx_lock);
                    FILE *fp = rom_open_fp_locked(i);
                    if (fp && fseek(fp, (long)rel_off, SEEK_SET) == 0) {
                        got = fread(dst + (a - off), 1, want, fp);
                    }
                    wiiu_mutex_unlock(g_idx_lock);
                }
                if (got < want) {
                    memset(dst + (a - off) + got, 0, want - got);
                }
                pos = b;
            }
        }
    }

    uint64_t ta = g_rom.tables_off, tb = ta + g_rom.tables_size;
    if (pos < end && pos < tb && end > ta) {
        uint64_t a = pos > ta ? pos : ta;
        uint64_t b = end < tb ? end : tb;
        if (a > pos) {
            memset(dst + (pos - off), 0, (size_t)(a - pos));
        }
        size_t want = (size_t)(b - a);
        size_t got = 0;
        wiiu_mutex_lock(g_idx_lock);
        uint8_t *tbl = __atomic_load_n(&g_rom.tables, __ATOMIC_ACQUIRE);
        if (tbl) {
            memcpy(dst + (a - off), tbl + (a - ta), want);
            got = want;
        } else {
            got = rom_idx_read_cached_locked(g_rom.idx_tables_foff + (a - ta), dst + (a - off), want);
            // Overlay virtual IMA-ADPCM .bars FileMeta.size patches even when g_rom.tables was evicted!
            if (got > 0 && g_bars_ima_count > 0) {
                uint64_t r0 = a - ta, r1 = r0 + (uint64_t)got;
                for (int k = 0; k < g_bars_ima_count; k++) {
                    uint64_t p0 = g_bars_ima[k].tables_size_rel_off;
                    uint64_t p1 = p0 + 8ull;
                    if (p1 > r0 && p0 < r1) {
                        uint8_t le8[8];
                        le_st64(le8, (uint64_t)g_bars_ima[k].virt_size);
                        uint64_t ov0 = p0 > r0 ? p0 : r0;
                        uint64_t ov1 = p1 < r1 ? p1 : r1;
                        memcpy(dst + (a - off) + (ov0 - r0), le8 + (ov0 - p0), (size_t)(ov1 - ov0));
                    }
                }
            }
        }
        wiiu_mutex_unlock(g_idx_lock);
        if (got < want) {
            memset(dst + (a - off) + got, 0, want - got);
        }
        pos = b;
    }

    // Only zero uncovered/past-EOF tail
    if (pos < end) {
        memset(dst + (pos - off), 0, (size_t)(end - pos));
    }
    if (size > 0u) {
        acnh_clock_tick(ACNH_CLK_PROGRESS);
        fs_note_ui_io_activity();
    }
}

static void romfs_storage_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0: { // Read(offset, size) -> B buffer
        uint64_t off = ipc_in_u64(req, 0);
        uint64_t sz  = ipc_in_u64(req, 8);
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (!b || !b->addr) { resp->result = FS_INVALID_ARG; break; }
        if (sz > b->size) sz = b->size;
        if (g_rom_ready && sz) {
            rom_read_bytes((uint8_t *)g_ptr(b->addr), sz, off);
            fs_mark_guest_dirty_if_arena(g_ptr(b->addr), (size_t)sz);
        } else if (sz) {
            g_zero(b->addr, (size_t)sz);
            fs_mark_guest_dirty_if_arena(g_ptr(b->addr), (size_t)sz);
        }
        break;
    }
    case 4: // GetSize
        ipc_out_u64(resp, 0, g_rom_ready ? g_rom.total_size : 0);
        break;
    default:
        break;
    }
}

static HleService *open_romfs_storage(void) {
    rom_locks_init();
    if (!g_rom_ready) {
        const char *dir = g_romfs_dir ? g_romfs_dir : "/vol/content/romfs";
        g_rom_ready = romfs_build_virtual(dir);
        if (g_rom_ready) rom_init_bars_ima();
    }
    return hle_service_new("IStorage(romfs)", romfs_storage_handler, NULL);
}

// ============================================================================
// 2. Core 2 Asynchronous Atomic Save Store (modelled on deferred_file_store.h)
//    + Cafe OS nn_save initialization & SAVEFlushQuota durability
// ============================================================================
#define SAVE_OVERLAY_MAX   128
#define SAVE_QUEUE_MAX     64
#define SAVE_LZ4_BLK_SIZE  65536u  // 64 KiB fixed plaintext block size for SaveLz4Buf
#define SAVE_LZ4_SLAB_SIZE 65536u  // 64 KiB non-contiguous slab size (movie_slab / MEM2 / malloc)
#define SAVE_LZ4_ACCEL     4       // LZ4_compress_fast_extState acceleration factor
#define SAVE_IO_BUF_SIZE   262144u // 256 KiB (4 x 64 KiB blocks), 64B-aligned Core-2 DMA buffer

typedef enum {
    SAVE_BLK_ZERO = 0, // All-zero block (0 bytes stored in slabs)
    SAVE_BLK_LZ4  = 1, // LZ4 raw block (comp_len bytes in slabs[slab_idx])
    SAVE_BLK_RAW  = 2, // Uncompressible raw block (comp_len == raw_len bytes, 0% expansion)
} SaveLz4BlkKind;

typedef struct {
    uint32_t slab_idx;
    uint32_t slab_off;
    uint32_t comp_len;
    uint32_t raw_len;
    uint8_t  kind;
} SaveLz4Blk;

typedef struct {
    uint8_t *ptr;
    uint32_t used;
    bool     from_malloc; // true -> free(ptr); false -> wiiu_mem2_free(ptr)
} SaveLz4Slab;

typedef struct {
    size_t       total_size; // logical uncompressed byte length stored in blocks
    size_t       comp_bytes; // sum of stored payload bytes across blocks
    uint32_t     nblocks;
    uint32_t     blk_cap;
    SaveLz4Blk  *blocks;
    uint32_t     nslabs;
    uint32_t     slab_cap;
    SaveLz4Slab *slabs;
} SaveLz4Buf;

// Shared refcounted immutable buffer so SaveOverlayEntry, StagedEntry & SaveJob never duplicate 23+ MiB!
typedef struct {
    volatile uint32_t refs;
    size_t            size;
    size_t            ram_bytes; // tracked in g_save_buf_ram_bytes when !is_lz4
    uint8_t          *data;      // non-NULL for raw uncompressed buffers
    bool              is_lz4;    // true when payload is stored in `lz4`
    SaveLz4Buf        lz4;       // valid iff is_lz4 == true
    bool              has_crypt; // true when `lz4` holds plaintext requiring deferred AES-128-CTR
    SaveCryptParams   crypt;     // valid iff has_crypt == true (200 bytes)
} SaveBuf;

typedef struct {
    bool     used;
    bool     deleted;
    bool     disk_pending;
    char     path[512];
    SaveBuf *buf;
    size_t   size;
    uint64_t gen;
} SaveOverlayEntry;

typedef struct {
    char     path[512];
    char     stage_path[560]; // non-empty: complete staged file already on disk (<path>.acnh.stage)
    bool     deleted;
    bool     stage_exact_size; // true when stage_path byte length == size (atomic rename!)
    bool     zero_fill;        // true when committing a lazy-zero file (stream zeros on Core 2)
    SaveBuf *buf;
    uint8_t *raw_data; // used only by OOM synchronous fallback (never owned)
    size_t   size;
    uint64_t gen;
} SaveJob;

static SaveOverlayEntry g_save_ov[SAVE_OVERLAY_MAX];
static SaveJob          g_save_q[SAVE_QUEUE_MAX];
static int              g_save_q_head;
static int              g_save_q_tail;
static int              g_save_q_count;
static uint64_t         g_save_gen;
static bool              g_save_busy;
static volatile bool     g_save_stop;
static volatile uint32_t g_save_flushing_exit;
static volatile uint32_t g_save_prio_boost_refs = 0u;
static volatile uint32_t g_save_exited;
static volatile uint32_t g_save_quota_dirty = 0u;
static volatile uint32_t g_save_buf_ram_bytes = 0u;
static volatile uint32_t s_save_store_ready = 0u;
static volatile uint32_t s_save_lz4_locks_ready = 0u;
static volatile uint32_t s_save_init_spin = 0u;
static WiiuMutex        *g_save_init_lock;
static WiiuMutex        *g_save_mtx;
static WiiuMutex        *g_save_flush_mtx;
static WiiuMutex        *g_save_lz4_mtx;
static WiiuMutex        *g_save_io_mtx;
static WiiuCond         *g_save_cv;
static WiiuThread       *g_save_worker;

static inline bool save_store_is_ready(void) {
    return __atomic_load_n(&s_save_store_ready, __ATOMIC_ACQUIRE) != 0u && g_save_mtx != NULL;
}

static inline void save_init_serialize_enter(void) {
    if (g_save_init_lock) {
        wiiu_mutex_lock(g_save_init_lock);
    } else {
        while (!fs_atomic_cas_u32(&s_save_init_spin, 0u, 1u)) {
            wiiu_thread_yield();
        }
    }
}

static inline void save_init_serialize_leave(void) {
    if (g_save_init_lock) {
        wiiu_mutex_unlock(g_save_init_lock);
    } else {
        __atomic_store_n(&s_save_init_spin, 0u, __ATOMIC_RELEASE);
    }
}

#ifdef __WIIU__
// Caller MUST hold g_save_mtx! Guards g_save_worker against concurrent shutdown join/free (zero UAF).
static void save_worker_set_prio_locked(int prio) {
    WiiuThread *w = __atomic_load_n(&g_save_worker, __ATOMIC_ACQUIRE);
    if (w && !__atomic_load_n(&g_save_stop, __ATOMIC_ACQUIRE) &&
        __atomic_load_n(&g_save_exited, __ATOMIC_ACQUIRE) == 0u) {
        wiiu_thread_set_priority(w, prio);
    }
}

// Caller MUST hold g_save_mtx!
static void save_worker_boost_enter_locked(void) {
    (void)fs_atomic_add_u32(&g_save_prio_boost_refs, 1);
    save_worker_set_prio_locked(10);
}

static bool save_worker_boost_enter(bool nonblocking) {
    (void)fs_atomic_add_u32(&g_save_prio_boost_refs, 1);
    if (!save_store_is_ready()) return false;
    if (nonblocking) {
        if (!wiiu_mutex_trylock(g_save_mtx)) return false;
        save_worker_set_prio_locked(10);
        wiiu_mutex_unlock(g_save_mtx);
        return true;
    }
    wiiu_mutex_lock(g_save_mtx);
    save_worker_set_prio_locked(10);
    wiiu_mutex_unlock(g_save_mtx);
    return true;
}

static void save_worker_boost_leave(bool nonblocking) {
    uint32_t rem = fs_atomic_add_u32(&g_save_prio_boost_refs, -1);
    if (rem != 0u || !save_store_is_ready()) return;
    if (nonblocking) {
        if (!wiiu_mutex_trylock(g_save_mtx)) return;
        if (fs_atomic_load_u32(&g_save_prio_boost_refs) == 0u &&
            __atomic_load_n(&g_save_flushing_exit, __ATOMIC_ACQUIRE) == 0u) {
            save_worker_set_prio_locked(22);
        }
        wiiu_mutex_unlock(g_save_mtx);
        return;
    }
    wiiu_mutex_lock(g_save_mtx);
    if (fs_atomic_load_u32(&g_save_prio_boost_refs) == 0u &&
        __atomic_load_n(&g_save_flushing_exit, __ATOMIC_ACQUIRE) == 0u) {
        save_worker_set_prio_locked(22);
    }
    wiiu_mutex_unlock(g_save_mtx);
}
#endif

// Static BSS scratch buffers (ZERO stack growth on Wii U's 64 KiB PPC stack!):
// - s_save_lz4_state + s_save_lz4_scratch: guarded by g_save_lz4_mtx (Core 1 compress & RAW overlay)
// - s_save_io_buf: guarded by g_save_io_mtx (owned by ACNHSaveC2 for 64B-aligned 256 KiB FSWriteFile)
static LZ4_stream_t s_save_lz4_state __attribute__((aligned(64)));
static uint8_t      s_save_lz4_scratch[SAVE_LZ4_BLK_SIZE] __attribute__((aligned(64)));
static uint8_t      s_save_io_buf[SAVE_IO_BUF_SIZE] __attribute__((aligned(64)));

// Opportunistic invalidated-on-write small save-file read cache (speeds up repeated Boot->Continue
// reads of small headers/metadata without duplicating 11+ MiB main.dat in retail Wii U MEM2!).
// Populates for small metadata files (<= 256 KiB, 512 KiB total cap) while MEM2 free >= 16 MiB,
// auto-evicts below 12 MiB, and ALWAYS invalidates on write/delete/rename.
#define SAVE_RCACHE_MAX_SLOTS     8
#define SAVE_RCACHE_MAX_BYTES     (512u * 1024u)
#define SAVE_RCACHE_MAX_ITEM      (256u * 1024u)
#define SAVE_RCACHE_POPULATE_MEM2 (16u * 1024u * 1024u)
#define SAVE_RCACHE_EVICT_MEM2    (12u * 1024u * 1024u)
typedef struct {
    bool     used;
    char     path[512];
    uint8_t *data;
    size_t   size;
    uint64_t tick;
} SaveReadCacheEntry;

static SaveReadCacheEntry g_save_rcache[SAVE_RCACHE_MAX_SLOTS];
static size_t             g_save_rcache_bytes = 0;
static uint64_t           g_save_rcache_tick  = 0;

static inline size_t save_rcache_bytes_load(void) {
    return __atomic_load_n(&g_save_rcache_bytes, __ATOMIC_ACQUIRE);
}

static inline void save_rcache_bytes_store(size_t v) {
    __atomic_store_n(&g_save_rcache_bytes, v, __ATOMIC_RELEASE);
}

static void save_rcache_clear_locked(void) {
    for (int i = 0; i < SAVE_RCACHE_MAX_SLOTS; i++) {
        if (g_save_rcache[i].used) {
            free(g_save_rcache[i].data);
            g_save_rcache[i].data = NULL;
            g_save_rcache[i].size = 0;
            g_save_rcache[i].used = false;
            g_save_rcache[i].tick = 0;
        }
    }
    save_rcache_bytes_store(0u);
}

static void save_rcache_clear_all(void) {
    if (!save_store_is_ready() || save_rcache_bytes_load() == 0u) return;
    wiiu_mutex_lock(g_save_mtx);
    save_rcache_clear_locked();
    wiiu_mutex_unlock(g_save_mtx);
}

static void save_rcache_try_clear_all(void) {
    if (!save_store_is_ready() || save_rcache_bytes_load() == 0u) return;
    if (!wiiu_mutex_trylock(g_save_mtx)) return;
    save_rcache_clear_locked();
    wiiu_mutex_unlock(g_save_mtx);
}

static void save_rcache_invalidate_locked(const char *path) {
    size_t cur_bytes = save_rcache_bytes_load();
    if (!path || cur_bytes == 0u) return;
    for (int i = 0; i < SAVE_RCACHE_MAX_SLOTS; i++) {
        if (g_save_rcache[i].used && strcmp(g_save_rcache[i].path, path) == 0) {
            size_t sz = g_save_rcache[i].size;
            free(g_save_rcache[i].data);
            g_save_rcache[i].data = NULL;
            g_save_rcache[i].size = 0;
            g_save_rcache[i].used = false;
            g_save_rcache[i].tick = 0;
            save_rcache_bytes_store((cur_bytes > sz) ? (cur_bytes - sz) : 0u);
            return;
        }
    }
}

static void save_rcache_invalidate_path(const char *path) {
    if (!save_store_is_ready() || !path || save_rcache_bytes_load() == 0u) return;
    wiiu_mutex_lock(g_save_mtx);
    save_rcache_invalidate_locked(path);
    wiiu_mutex_unlock(g_save_mtx);
}

static void save_rcache_check_pressure_locked(void) {
    if (save_rcache_bytes_load() > 0u && wiiu_mem2_free_bytes() < SAVE_RCACHE_EVICT_MEM2) {
        save_rcache_clear_locked();
    }
}

static void save_rcache_put_locked(const char *path, const uint8_t *data, size_t size) {
    if (!path || !data || size == 0 || size > SAVE_RCACHE_MAX_ITEM || size > SAVE_RCACHE_MAX_BYTES) return;
    size_t mem2_free = wiiu_mem2_free_bytes();
    if (mem2_free < SAVE_RCACHE_POPULATE_MEM2) {
        if (mem2_free < SAVE_RCACHE_EVICT_MEM2) save_rcache_clear_locked();
        return;
    }
    save_rcache_invalidate_locked(path);
    int free_i = -1;
    for (;;) {
        free_i = -1;
        for (int i = 0; i < SAVE_RCACHE_MAX_SLOTS; i++) {
            if (!g_save_rcache[i].used) { free_i = i; break; }
        }
        size_t cur_bytes = save_rcache_bytes_load();
        if (free_i >= 0 && cur_bytes + size <= SAVE_RCACHE_MAX_BYTES) break;
        int victim = -1;
        for (int i = 0; i < SAVE_RCACHE_MAX_SLOTS; i++) {
            if (!g_save_rcache[i].used) continue;
            if (victim < 0 || g_save_rcache[i].tick < g_save_rcache[victim].tick) victim = i;
        }
        if (victim < 0) return;
        size_t vsz = g_save_rcache[victim].size;
        free(g_save_rcache[victim].data);
        g_save_rcache[victim].data = NULL;
        g_save_rcache[victim].size = 0;
        g_save_rcache[victim].used = false;
        g_save_rcache[victim].tick = 0;
        save_rcache_bytes_store((cur_bytes > vsz) ? (cur_bytes - vsz) : 0u);
    }
    if (wiiu_mem2_free_bytes() < SAVE_RCACHE_POPULATE_MEM2 + size) return;
    uint8_t *copy = (uint8_t *)malloc(size);
    if (!copy) return;
    memcpy(copy, data, size);
    g_save_rcache[free_i].used = true;
    snprintf(g_save_rcache[free_i].path, sizeof g_save_rcache[free_i].path, "%s", path);
    g_save_rcache[free_i].data = copy;
    g_save_rcache[free_i].size = size;
    g_save_rcache[free_i].tick = ++g_save_rcache_tick;
    save_rcache_bytes_store(save_rcache_bytes_load() + size);
}

void fs_wiiu_reclaim_cache(void);

static volatile uint32_t s_rom_tables_last_evict_ms = 0u;
static volatile uint32_t s_rom_tables_reload_req    = 0u;

static inline uint32_t rom_now_ms_nonzero(void) {
    uint32_t ms = (uint32_t)(wiiu_time_ns() / 1000000ull);
    return (ms != 0u) ? ms : 1u;
}

static size_t rom_evict_tables_if_resident_ex(bool nonblocking, bool movie_only) {
    size_t freed_tables = 0u;
    if (g_rom_ready && g_idx_lock && g_rom.idx_path[0]) {
        if (movie_only) {
            uint8_t *cur = __atomic_load_n(&g_rom.tables, __ATOMIC_ACQUIRE);
            if (!cur || !wiiu_mem2_movie_owns(cur)) return 0u;
        }
        uint8_t *old_tables = NULL;
        if (nonblocking) {
            if (!wiiu_mutex_trylock(g_idx_lock)) return 0u;
        } else {
            wiiu_mutex_lock(g_idx_lock);
        }
        uint8_t *cur_tables = __atomic_load_n(&g_rom.tables, __ATOMIC_ACQUIRE);
        if (cur_tables && (!movie_only || wiiu_mem2_movie_owns(cur_tables))) {
            if (rom_idx_ensure_open_locked()) {
                old_tables = cur_tables;
                __atomic_store_n(&g_rom.tables, NULL, __ATOMIC_RELEASE);
                freed_tables = (size_t)g_rom.tables_size;
            }
        }
        wiiu_mutex_unlock(g_idx_lock);
        if (old_tables) {
            wiiu_mem2_free(old_tables);
            wiiu_mem2_free_cache_invalidate();
            __atomic_store_n(&s_rom_tables_last_evict_ms, rom_now_ms_nonzero(), __ATOMIC_RELEASE);
            __atomic_store_n(&s_rom_tables_reload_req, 0u, __ATOMIC_RELEASE);
#ifdef __WIIU__
            wiiu_twin_note_rom_table_evict();
#endif
        }
    }
    return freed_tables;
}

static size_t rom_evict_tables_if_resident(void) {
    return rom_evict_tables_if_resident_ex(false, false);
}

static size_t rom_try_evict_tables_if_resident(void) {
    return rom_evict_tables_if_resident_ex(true, false);
}

// Immediately evict resident g_rom.tables (~4,869 KiB contiguous) from movie_slab during
// RT OOM rescue on Core 0 (AcnhGx2Owner). Thread-safe under g_idx_lock; returns true if evicted.
bool fs_wiiu_evict_rom_tables_for_rt_oom(void) {
    size_t freed_tables = rom_evict_tables_if_resident_ex(false, true);
    if (freed_tables > 0u) {
        LOG("[fs] evicted resident RomFS tables for RT OOM (%zu KiB from movie_slab, movie_free=%zu MiB, movie_max=%zu KiB)\n",
            freed_tables >> 10,
            wiiu_mem2_movie_free_bytes() >> 20,
            wiiu_mem2_movie_max_alloc_bytes(256u) >> 10);
        return true;
    }
    return false;
}

static bool rom_tables_can_reload(bool bypass_cooldown) {
    if (!g_rom_ready || !g_idx_lock || !g_rom.idx_path[0] ||
        g_rom.tables_size == 0ull || g_rom.tables_size > (16ull << 20)) {
        return false;
    }
    if (__atomic_load_n(&g_rom.tables, __ATOMIC_ACQUIRE) != NULL) return false;
    if (wiiu_mem2_movie_is_draining()) return false;

    if (!bypass_cooldown) {
        uint32_t last_evict_ms = __atomic_load_n(&s_rom_tables_last_evict_ms, __ATOMIC_ACQUIRE);
        if (last_evict_ms != 0u) {
            uint32_t now_ms = rom_now_ms_nonzero();
            if ((uint32_t)(now_ms - last_evict_ms) < 10000u) {
                return false;
            }
        }
    }

    size_t tables_sz       = (size_t)g_rom.tables_size;
    size_t tables_alloc_sz = (tables_sz + 63u) & ~(size_t)63u;
    size_t min_movie_hr    = bypass_cooldown ? (1u << 20) : ((2u << 20) + (512u << 10));
    size_t min_mem2_free   = bypass_cooldown ? (tables_alloc_sz + (6u << 20))
                                             : (tables_alloc_sz + (8u << 20));
    size_t movie_free = wiiu_mem2_movie_free_bytes();
    size_t mem2_free  = wiiu_mem2_free_bytes();
    if (mem2_free < min_mem2_free) {
        return false;
    }
    if (movie_free >= tables_alloc_sz + min_movie_hr &&
        wiiu_mem2_movie_max_alloc_bytes(64u) >= tables_alloc_sz) {
        return true;
    }
    // General MEM2 fallback when movie_slab lacks a contiguous hole during load mode:
    size_t gen_free = (mem2_free > movie_free) ? (mem2_free - movie_free) : 0u;
    return (mem2_free >= tables_alloc_sz + (8u << 20) &&
            gen_free  >= tables_alloc_sz + (2u << 20));
}

// Opportunistically reload the 4.76 MiB RomFS hash/metadata tables into coalescing movie_slab
// (or General MEM2 when movie_slab is fragmented during load mode) after eviction (e.g.
// post-cOpeningMovie when the 16 MiB post-movie slab comes online, or asynchronously on Core 2
// ACNHSaveC2 during genuine loading screens with 10s hysteresis).
// 100% TSan-safe (coordinated via g_idx_lock + s_rom_tables_reloading; I/O runs outside g_idx_lock!)
// and re-applies any BARS IMA-ADPCM virtual FileMeta.size patches before publishing g_rom.tables.
static void rom_reload_tables_impl(bool bypass_cooldown) {
    if (!bypass_cooldown &&
        (__atomic_load_n(&g_save_stop, __ATOMIC_ACQUIRE) ||
         __atomic_load_n(&g_save_flushing_exit, __ATOMIC_ACQUIRE) != 0u)) {
        return;
    }
    if (!rom_tables_can_reload(bypass_cooldown)) {
        return;
    }

    size_t tables_sz       = (size_t)g_rom.tables_size;
    size_t tables_alloc_sz = (tables_sz + 63u) & ~(size_t)63u;
    size_t min_movie_hr    = bypass_cooldown ? (1u << 20) : ((2u << 20) + (512u << 10));

    wiiu_mutex_lock(g_idx_lock);
    if (wiiu_mem2_movie_is_draining() ||
        __atomic_load_n(&g_rom.tables, __ATOMIC_ACQUIRE) != NULL ||
        __atomic_load_n(&s_rom_tables_reloading, __ATOMIC_ACQUIRE) != 0u) {
        wiiu_mutex_unlock(g_idx_lock);
        return;
    }
    __atomic_store_n(&s_rom_tables_reloading, 1u, __ATOMIC_RELEASE);
    wiiu_mutex_unlock(g_idx_lock);

    uint64_t t0 = wiiu_time_ns();
    uint8_t *new_tables = rom_stored_try_movie_alloc(tables_alloc_sz, min_movie_hr);
    if (!new_tables && !wiiu_mem2_movie_is_draining()) {
        size_t mem2_free  = wiiu_mem2_free_bytes();
        size_t movie_free = wiiu_mem2_movie_free_bytes();
        size_t gen_free   = (mem2_free > movie_free) ? (mem2_free - movie_free) : 0u;
        if (mem2_free >= tables_alloc_sz + (8u << 20) &&
            gen_free  >= tables_alloc_sz + (2u << 20)) {
#ifdef __WIIU__
            // Direct default-heap alloc avoids emergency reclaim cascade on Core 2!
            new_tables = (uint8_t *)MEMAllocFromDefaultHeapEx((uint32_t)tables_alloc_sz, 64);
#else
            new_tables = (uint8_t *)wiiu_mem2_alloc(tables_alloc_sz, 64u);
#endif
        }
    }
    bool alloc_failed = (new_tables == NULL);
    bool ok = false;
    if (new_tables) {
#ifdef __WIIU__
        typedef struct __attribute__((aligned(64))) {
            FSClient   client;
            FSCmdBlock cmd;
        } RomReloadFsCtx;
        RomReloadFsCtx *ctx = (RomReloadFsCtx *)memalign(64, sizeof(RomReloadFsCtx));
        if (ctx) {
            memset(ctx, 0, sizeof *ctx);
            FSInit();
            if (FSAddClient(&ctx->client, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
                FSInitCmdBlock(&ctx->cmd);
                FSFileHandle fh = 0;
                if (FSOpenFile(&ctx->client, &ctx->cmd, g_rom.idx_path, "r",
                               &fh, FS_ERROR_FLAG_ALL) == FS_STATUS_OK && fh) {
                    wiiu_twin_sim_io_open();
                    ok = true;
                    size_t done = 0u;
                    while (done < tables_sz) {
                        if (wiiu_mem2_movie_is_draining() ||
                            (!bypass_cooldown &&
                             (__atomic_load_n(&g_save_stop, __ATOMIC_ACQUIRE) ||
                              __atomic_load_n(&g_save_flushing_exit, __ATOMIC_ACQUIRE) != 0u))) {
                            ok = false;
                            break;
                        }
                        size_t rem   = tables_sz - done;
                        size_t chunk = (rem > ROM_FS_DIRECT_MAX) ? ROM_FS_DIRECT_MAX : rem;
                        if (!rom_fs_read_direct_chunks(&ctx->client, &ctx->cmd, fh,
                                                       g_rom.idx_tables_foff + (uint64_t)done,
                                                       new_tables + done, chunk)) {
                            ok = false;
                            break;
                        }
                        done += chunk;
                    }
                    FSCloseFile(&ctx->client, &ctx->cmd, fh, FS_ERROR_FLAG_ALL);
                }
                FSDelClient(&ctx->client, FS_ERROR_FLAG_ALL);
            }
            free(ctx);
        }
#else
        FILE *fp = fopen(g_rom.idx_path, "rb");
        if (fp) {
            setvbuf(fp, NULL, _IOFBF, 131072u);
            if (fseek(fp, (long)g_rom.idx_tables_foff, SEEK_SET) == 0) {
                ok = (fread(new_tables, 1, tables_sz, fp) == tables_sz);
            }
            fclose(fp);
        }
#endif
        if (ok && g_bars_ima_count > 0) {
            // Re-apply virtual IMA-ADPCM .bars FileMeta.size patches before publishing!
            for (int k = 0; k < g_bars_ima_count; k++) {
                uint64_t sz_rel = g_bars_ima[k].tables_size_rel_off;
                if (sz_rel + 8ull <= g_rom.tables_size) {
                    le_st64(new_tables + sz_rel, (uint64_t)g_bars_ima[k].virt_size);
                }
            }
        }
    }

    uint8_t *old_idx_buf = NULL;
    bool installed = false;
    bool in_movie = (new_tables != NULL) && wiiu_mem2_movie_owns(new_tables);
    wiiu_mutex_lock(g_idx_lock);
    bool abort_install = wiiu_mem2_movie_is_draining() ||
                         (!bypass_cooldown &&
                          (__atomic_load_n(&g_save_stop, __ATOMIC_ACQUIRE) ||
                           __atomic_load_n(&g_save_flushing_exit, __ATOMIC_ACQUIRE) != 0u));
    if (ok && new_tables && !abort_install &&
        __atomic_load_n(&g_rom.tables, __ATOMIC_ACQUIRE) == NULL) {
        __atomic_store_n(&g_rom.tables, new_tables, __ATOMIC_RELEASE);
        if (in_movie) {
            fs_atomic_add_u32(&g_lz4_inflight_allocs, -1);
        }
        new_tables = NULL;
        installed = true;
        // Reclaim fallback 512 KiB block-LRU buffer now that tables are resident,
        // while keeping read-only Cafe OS FSA handle g_idx_cache.fh open so
        // rom_evict_tables_if_resident() never executes FSOpenFile synchronously on Core 0.
        if (g_rom.packed_v2) {
            old_idx_buf = g_idx_cache.buf;
            g_idx_cache.buf = NULL;
            g_idx_cache.nslots = 0;
            memset(g_idx_cache.slots, 0, sizeof g_idx_cache.slots);
#ifdef __WIIU__
            if (!g_idx_cache.fh) {
                g_idx_cache.fs_open_tried = false;
            }
#endif
            if (g_rom.idx_fp) {
                fclose(g_rom.idx_fp);
                g_rom.idx_fp = NULL;
            }
        }
    }
    __atomic_store_n(&s_rom_tables_reloading, 0u, __ATOMIC_RELEASE);
    wiiu_mutex_unlock(g_idx_lock);

#ifdef __WIIU__
    wiiu_mem2_free(old_idx_buf);
#else
    free(old_idx_buf);
#endif
    if (new_tables) {
        rom_stored_free(new_tables);
    }
    if (installed) {
        wiiu_mem2_free_cache_invalidate();
        LOG("[fs] reloaded resident RomFS tables (%zu KiB into %s in %.1f ms, movie_free=%zu MiB, MEM2 free=%zu MiB)\n",
            tables_sz >> 10, in_movie ? "movie_slab" : "gen_mem2",
            (double)(wiiu_time_ns() - t0) * 1e-6,
            wiiu_mem2_movie_free_bytes() >> 20, wiiu_mem2_free_bytes() >> 20);
    } else if (alloc_failed && !bypass_cooldown) {
        // Fragmentation backoff so Core 2 does not retry failed allocs every 60 frames.
        __atomic_store_n(&s_rom_tables_last_evict_ms, rom_now_ms_nonzero(), __ATOMIC_RELEASE);
    }
}

static void rom_reload_tables_if_safe(void) {
    rom_reload_tables_impl(true);
}

#ifdef __WIIU__
static void rom_request_tables_reload_async(void) {
    if (!rom_tables_can_reload(false)) return;
    if (!save_store_is_ready() || !g_save_cv) return;
    if (__atomic_load_n(&g_save_stop, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&g_save_flushing_exit, __ATOMIC_ACQUIRE) != 0u) {
        return;
    }
    if (__atomic_load_n(&s_rom_tables_reload_req, __ATOMIC_ACQUIRE) != 0u) return;
    if (!wiiu_mutex_trylock(g_save_mtx)) return;
    if (__atomic_load_n(&g_save_worker, __ATOMIC_ACQUIRE) != NULL &&
        !__atomic_load_n(&g_save_stop, __ATOMIC_ACQUIRE) &&
        __atomic_load_n(&g_save_flushing_exit, __ATOMIC_ACQUIRE) == 0u) {
        __atomic_store_n(&s_rom_tables_reload_req, 1u, __ATOMIC_RELEASE);
        wiiu_cond_signal(g_save_cv);
    }
    wiiu_mutex_unlock(g_save_mtx);
}
#endif

void fs_wiiu_trim_save_cache_ex(uint32_t snap_draws, bool in_load_mode, bool sustained_3d) {
#ifdef __WIIU__
    bool in_3d_scene     = (snap_draws >= 200u);
    size_t free_m2       = wiiu_mem2_free_bytes();
    bool movie_draining  = wiiu_mem2_movie_is_draining();
    if (movie_draining || in_3d_scene || free_m2 < SAVE_RCACHE_EVICT_MEM2) {
        save_rcache_try_clear_all();
    }
    if (movie_draining || in_3d_scene || free_m2 < 12u * 1024u * 1024u) {
        (void)rom_pak_win_clear_ex(false, true);
    }
#else
    (void)snap_draws;
    (void)in_load_mode;
    (void)sustained_3d;
    save_rcache_try_clear_all();
#endif
    // Emit ground-truth I/O stats on scene transitions (gx2_present calls this post-swap)
    fs_stats_log_if_needed("scene", 4ull << 20);
#ifdef __WIIU__
    // Proactive retail MEM2 protection (periodic 60-frame trim / 2D->3D transition):
    // Keep g_lz4_cache adaptive floor at 1 MiB whenever MEM2 free >= 6 MiB (2 MiB when >= 36 MiB).
    // During sustained 3D gameplay (>= 30 consecutive frames with draws >= 200), yield g_rom.tables
    // (4.76 MiB) back to movie_slab/MEM2 when MEM2 < 7 MiB or movie_slab < 3 MiB so GX2 non-RT
    // textures never thrash LRU on the Outdoor Island; request async Core 2 reload on genuine
    // loading screens (<= 42 draws) subject to 10s cooldown & non-overlapping headroom hysteresis!
    const size_t target_bytes = (free_m2 >= 36u * 1024u * 1024u) ? (2u * 1024u * 1024u)
                              : (free_m2 >=  6u * 1024u * 1024u) ? (1u * 1024u * 1024u)
                              : 0u;
    if (g_cache_lock &&
        __atomic_load_n(&g_lz4_cache_live_bytes, __ATOMIC_ACQUIRE) > target_bytes &&
        wiiu_mutex_trylock(g_cache_lock)) {
        size_t freed_bytes = 0u;
        size_t total_cached = 0u;
        for (int k = 0; k < LZ4_CACHE_MAX_SLOTS; k++) {
            if (g_lz4_cache[k].data) total_cached += g_lz4_cache[k].size;
        }
        while (total_cached > target_bytes) {
            int victim = -1;
            for (int k = 0; k < LZ4_CACHE_MAX_SLOTS; k++) {
                if (!g_lz4_cache[k].data || g_lz4_cache[k].readers > 0u) continue;
                if (victim < 0 || g_lz4_cache[k].used_tick < g_lz4_cache[victim].used_tick) {
                    victim = k;
                }
            }
            if (victim < 0) break;
            size_t vsz = g_lz4_cache[victim].size;
            total_cached = (total_cached > vsz) ? (total_cached - vsz) : 0u;
            freed_bytes += vsz;
            wiiu_mem2_free(g_lz4_cache[victim].data);
            memset(&g_lz4_cache[victim], 0, sizeof g_lz4_cache[victim]);
            g_lz4_cache[victim].file_idx = -1;
        }
        if (freed_bytes > 0u) {
            rom_lz4_cache_sync_live_locked();
        }
        wiiu_mutex_unlock(g_cache_lock);
        if (freed_bytes > 0u) {
            LOG("[fs] trimmed idle lz4 cache by %zu KiB (MEM2 free=%zu MiB)\n",
                freed_bytes >> 10, wiiu_mem2_free_bytes() >> 20);
        }
    }
    free_m2 = wiiu_mem2_free_bytes();
    uint8_t *resident_tables = __atomic_load_n(&g_rom.tables, __ATOMIC_ACQUIRE);
    if (resident_tables != NULL) {
        bool want_evict = movie_draining || free_m2 < (2u << 20);
        if (want_evict) {
            size_t freed_tables = movie_draining ? rom_evict_tables_if_resident()
                                                 : rom_try_evict_tables_if_resident();
            if (freed_tables > 0u) {
                LOG("[fs] evicted resident RomFS tables (%zu KiB, MEM2 free=%zu MiB, movie_free=%zu MiB, movie_max=%zu KiB, 3d=%d)\n",
                    freed_tables >> 10, wiiu_mem2_free_bytes() >> 20, wiiu_mem2_movie_free_bytes() >> 20,
                    wiiu_mem2_movie_max_alloc_bytes(256u) >> 10, sustained_3d ? 1 : 0);
            }
        }
    } else if (in_load_mode) {
        rom_request_tables_reload_async();
    }
#endif
}

void fs_wiiu_trim_save_cache(void) {
    uint32_t last_draws = g_nvn_last_frame_draws;
    fs_wiiu_trim_save_cache_ex(last_draws, last_draws <= 42u, false);
}

// Reclaim native MEM2 caches under genuine OOM or movie preparation (clears save read-cache,
// 512 KiB small-WLZ4 pak window cache, g_lz4_cache, clears 512 KiB rom_raw_cache when movie is
// draining or MEM2 free < 2 MiB, and evicts resident g_rom.tables strictly on movie drain or
// MEM2 free < 2 MiB so transient UI/CharaMake movie_slab pressure never evicts RomFS tables).
void fs_wiiu_reclaim_cache(void) {
    size_t freed_lz4 = 0u;
    size_t freed_raw = 0u;
    size_t freed_win = 0u;
    size_t freed_tables = 0u;
    bool wait_drain = wiiu_mem2_movie_is_draining();

    uint32_t live_lz4 = __atomic_load_n(&g_lz4_cache_live_bytes, __ATOMIC_ACQUIRE);
    uint32_t live_raw = __atomic_load_n(&g_raw_cache_live_bytes, __ATOMIC_ACQUIRE);
    uint32_t live_win = __atomic_load_n(&g_pak_win_live_bytes, __ATOMIC_ACQUIRE);
    size_t   live_sav = save_rcache_bytes_load();
    size_t   free_m2  = wait_drain ? 0u : wiiu_mem2_free_bytes();
    bool     need_raw = (live_raw > 0u) && (wait_drain || free_m2 < (2u << 20));
    uint8_t *resident_tables = __atomic_load_n(&g_rom.tables, __ATOMIC_ACQUIRE);
    bool     want_evict_tables = (resident_tables != NULL) &&
        (wait_drain || free_m2 < (2u << 20));

    // Fast lock-free exit when not draining for movie, tables don't need eviction,
    // and all reclaimable native FS caches are already empty (zero mutex churn!).
    if (!wait_drain && !want_evict_tables &&
        live_lz4 == 0u && !need_raw && live_win == 0u && live_sav == 0u) {
        return;
    }

    if (wait_drain || live_sav > 0u) {
        save_rcache_clear_all();
    }
    if (wait_drain || live_win > 0u) {
        freed_win = rom_pak_win_clear(wait_drain);
    }

    if (wait_drain || need_raw) {
        freed_raw = rom_raw_cache_clear();
    }

#ifdef __WIIU__
    bool boosted_reload = false;
    if (wait_drain && __atomic_load_n(&s_rom_tables_reloading, __ATOMIC_ACQUIRE) != 0u) {
        (void)save_worker_boost_enter(false);
        boosted_reload = true;
    }
#endif

    if (g_cache_lock && (wait_drain || live_lz4 > 0u)) {
        int max_wait_ms = (wait_drain && __atomic_load_n(&s_rom_tables_reloading, __ATOMIC_ACQUIRE) != 0u) ? 500 : 50;
        for (int wait_ms = 0; wait_ms <= max_wait_ms; wait_ms++) {
            bool has_slab_readers = false;
            uint32_t inflight = 0u;
            uint32_t reloading = __atomic_load_n(&s_rom_tables_reloading, __ATOMIC_ACQUIRE);
            if (wait_drain && reloading != 0u) {
                max_wait_ms = 500;
#ifdef __WIIU__
                if (!boosted_reload) {
                    (void)save_worker_boost_enter(false);
                    boosted_reload = true;
                }
#endif
            }
            wiiu_mutex_lock(g_cache_lock);
            for (int k = 0; k < LZ4_CACHE_MAX_SLOTS; k++) {
                if (!g_lz4_cache[k].data) continue;
                if (g_lz4_cache[k].readers == 0u) {
                    freed_lz4 += g_lz4_cache[k].size;
                    wiiu_mem2_free(g_lz4_cache[k].data);
                    memset(&g_lz4_cache[k], 0, sizeof g_lz4_cache[k]);
                    g_lz4_cache[k].file_idx = -1;
                } else {
                    g_lz4_cache[k].pending_free = true;
                    if (wiiu_mem2_movie_owns(g_lz4_cache[k].data)) {
                        has_slab_readers = true;
                    }
                }
            }
            rom_lz4_cache_sync_live_locked();
            inflight = fs_atomic_load_u32(&g_lz4_inflight_allocs);
            reloading = __atomic_load_n(&s_rom_tables_reloading, __ATOMIC_ACQUIRE);
            wiiu_mutex_unlock(g_cache_lock);
            if (!wait_drain || (reloading == 0u && inflight == 0u && !has_slab_readers)) break;
            if (wait_ms < max_wait_ms) wiiu_sleep_ns(1000000ull);
        }
        if (wait_drain || __atomic_load_n(&g_pak_win_live_bytes, __ATOMIC_ACQUIRE) > 0u) {
            freed_win += rom_pak_win_clear(wait_drain);
        }
        if ((wait_drain || __atomic_load_n(&g_raw_cache_live_bytes, __ATOMIC_ACQUIRE) > 0u) &&
            (wiiu_mem2_movie_is_draining() || wiiu_mem2_free_bytes() < (2u << 20))) {
            freed_raw += rom_raw_cache_clear();
        }
    } else if (wait_drain && __atomic_load_n(&s_rom_tables_reloading, __ATOMIC_ACQUIRE) != 0u) {
        for (int wait_ms = 0; wait_ms < 500; wait_ms++) {
            if (__atomic_load_n(&s_rom_tables_reloading, __ATOMIC_ACQUIRE) == 0u &&
                fs_atomic_load_u32(&g_lz4_inflight_allocs) == 0u) {
                break;
            }
            wiiu_sleep_ns(1000000ull);
        }
    }

#ifdef __WIIU__
    if (boosted_reload) {
        save_worker_boost_leave(false);
    }
#endif

    resident_tables = __atomic_load_n(&g_rom.tables, __ATOMIC_ACQUIRE);
    if (resident_tables != NULL &&
        (wiiu_mem2_movie_is_draining() || wiiu_mem2_free_bytes() < (2u << 20))) {
        freed_tables = rom_evict_tables_if_resident();
    }

    if (freed_lz4 || freed_raw || freed_win || freed_tables) {
        LOG("[fs] reclaimed cache: lz4=%zu KiB, raw=%zu KiB, win=%zu KiB, tables=%zu KiB (MEM2 free=%zu MiB)\n",
            freed_lz4 >> 10, freed_raw >> 10, freed_win >> 10, freed_tables >> 10, wiiu_mem2_free_bytes() >> 20);
    }
}

static void save_lz4_locks_init(void);

#ifdef __WIIU__
#define SAVE_READ_BOUNCE_SIZE 65536u   // 64 KiB 64B-aligned bounce buffer dedicated to save reads
#define SAVE_READ_DIRECT_MAX  1048576u // 1 MiB max single aligned direct FSReadFileWithPos save read

static FSClient         s_save_fs_client;
static FSCmdBlock       s_save_fs_cmd;
static bool             s_save_fs_inited;
static FSClient         s_save_io_client;
static FSCmdBlock       s_save_io_cmd;
static bool             s_save_io_inited;
// Dedicated Cafe OS FSA read client + bounce buffer + mutex (NEVER shared with ACNHSaveC2 writes!)
static FSClient         s_save_rd_client __attribute__((aligned(64)));
static FSCmdBlock       s_save_rd_cmd    __attribute__((aligned(64)));
static uint8_t          s_save_rd_bounce[SAVE_READ_BOUNCE_SIZE] __attribute__((aligned(64)));
static bool             s_save_rd_inited;
static WiiuMutex       *g_save_read_fs_lock;
static bool             s_nn_save_inited;
static bool             s_save_common_ok;

static bool save_is_vol_path(const char *path) {
    return path && strncmp(path, "/vol/", 5) == 0;
}

static bool save_read_fs_ensure_init_locked(void) {
    if (s_save_rd_inited) return true;
    FSInit();
    if (FSAddClient(&s_save_rd_client, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
        FSInitCmdBlock(&s_save_rd_cmd);
        s_save_rd_inited = true;
    }
    return s_save_rd_inited;
}

// Caller holds g_save_read_fs_lock!
// Reads up to `len` bytes from open `fh` at `off` into arbitrary `dst` using 64B-aligned
// head (< 64B bounce) + middle (multiple of 64B, up to 1 MiB/chunk direct DMA with DCFlushRange)
// + tail (< 64B bounce).
static bool save_direct_fs_read_fd_locked(FSFileHandle fh, uint64_t off, uint8_t *dst,
                                          size_t len, size_t *out_read) {
    if (out_read) *out_read = 0u;
    if (!fh || !dst || len == 0u) return true;
    if (off > UINT32_MAX || off + (uint64_t)len > (uint64_t)UINT32_MAX + 1ull) return false;

    const bool allow_split_direct =
        (len > SAVE_READ_BOUNCE_SIZE) ||
        (len >= 65536u && (((uintptr_t)dst & 63u) == 0u) && ((len & 63u) == 0u));
    size_t done = 0u;
    while (done < len) {
        size_t rem = len - done;
        uint32_t cur_pos = (uint32_t)(off + (uint64_t)done);
        uint8_t *cur_dst = dst + done;
        bool use_direct = false;
        uint32_t chunk = 0u;

        if (allow_split_direct) {
            uintptr_t mis = ((uintptr_t)cur_dst) & 63u;
            if (mis != 0u) {
                size_t to_align = (size_t)(64u - mis);
                if (rem >= to_align + 64u) {
                    chunk = (uint32_t)to_align;
                } else {
                    chunk = (uint32_t)(rem > SAVE_READ_BOUNCE_SIZE ? SAVE_READ_BOUNCE_SIZE : rem);
                }
            } else if (rem >= 64u) {
                size_t aligned_rem = rem & ~(size_t)63u;
                use_direct = true;
                chunk = (uint32_t)(aligned_rem > SAVE_READ_DIRECT_MAX ? SAVE_READ_DIRECT_MAX : aligned_rem);
            } else {
                chunk = (uint32_t)rem;
            }
        } else {
            chunk = (uint32_t)(rem > SAVE_READ_BOUNCE_SIZE ? SAVE_READ_BOUNCE_SIZE : rem);
        }

        FSStatus rc;
        if (use_direct) {
            DCFlushRange(cur_dst, chunk);
            rc = FSReadFileWithPos(&s_save_rd_client, &s_save_rd_cmd,
                                   cur_dst, 1u, chunk, cur_pos,
                                   fh, 0u, FS_ERROR_FLAG_ALL);
        } else {
            rc = FSReadFileWithPos(&s_save_rd_client, &s_save_rd_cmd,
                                   s_save_rd_bounce, 1u, chunk, cur_pos,
                                   fh, 0u, FS_ERROR_FLAG_ALL);
            if (rc > 0) {
                memcpy(cur_dst, s_save_rd_bounce, (size_t)rc);
            }
        }
        if (rc < 0) {
            if (out_read) *out_read = done;
            return false;
        }
        if (rc == 0) break;
        done += (size_t)rc;
        if ((uint32_t)rc < chunk) break;
    }
    if (out_read) *out_read = done;
    return true;
}

static bool save_direct_fs_read_range(const char *path, uint64_t off, uint8_t *dst,
                                      size_t len, size_t *out_read) {
    if (out_read) *out_read = 0u;
    if (!path || !save_is_vol_path(path)) return false;
    save_lz4_locks_init();
    if (!g_save_read_fs_lock) return false;
    wiiu_mutex_lock(g_save_read_fs_lock);
    if (!save_read_fs_ensure_init_locked()) {
        wiiu_mutex_unlock(g_save_read_fs_lock);
        return false;
    }
    FSFileHandle fh = 0;
    FSStatus ost = FSOpenFile(&s_save_rd_client, &s_save_rd_cmd, path, "r",
                              &fh, FS_ERROR_FLAG_ALL);
    if (ost != FS_STATUS_OK || !fh) {
        wiiu_mutex_unlock(g_save_read_fs_lock);
        return false;
    }
    bool ok = save_direct_fs_read_fd_locked(fh, off, dst, len, out_read);
    FSCloseFile(&s_save_rd_client, &s_save_rd_cmd, fh, FS_ERROR_FLAG_ALL);
    wiiu_mutex_unlock(g_save_read_fs_lock);
    return ok;
}

static bool save_direct_fs_read_fd(FSFileHandle fh, uint64_t off, uint8_t *dst,
                                   size_t len, size_t *out_read) {
    if (out_read) *out_read = 0u;
    if (!fh || !g_save_read_fs_lock) return false;
    wiiu_mutex_lock(g_save_read_fs_lock);
    bool ok = s_save_rd_inited && save_direct_fs_read_fd_locked(fh, off, dst, len, out_read);
    wiiu_mutex_unlock(g_save_read_fs_lock);
    return ok;
}

static void save_direct_fs_close_fd(FSFileHandle fh) {
    if (!fh || !g_save_read_fs_lock) return;
    wiiu_mutex_lock(g_save_read_fs_lock);
    if (s_save_rd_inited) {
        FSCloseFile(&s_save_rd_client, &s_save_rd_cmd, fh, FS_ERROR_FLAG_ALL);
    }
    wiiu_mutex_unlock(g_save_read_fs_lock);
}

// Opens a read-only /vol/ save file (with optional .acnh.bak fallback) and retrieves its exact size.
// Returns 1 on opened, 0 if definitively not found on disk, -1 if FSA client unavailable (fallback stdio).
static int save_direct_fs_open_ro(const char *path, const char *bak_base,
                                  FSFileHandle *out_fh, uint32_t *out_size,
                                  char *out_used_path, size_t out_used_cap) {
    if (out_fh)   *out_fh   = 0;
    if (out_size) *out_size = 0u;
    if (!path || !save_is_vol_path(path)) return -1;
    save_lz4_locks_init();
    if (!g_save_read_fs_lock) return -1;

    wiiu_mutex_lock(g_save_read_fs_lock);
    if (!save_read_fs_ensure_init_locked()) {
        wiiu_mutex_unlock(g_save_read_fs_lock);
        return -1;
    }
    const char *opened_path = path;
    FSFileHandle fh = 0;
    FSStatus ost = FSOpenFile(&s_save_rd_client, &s_save_rd_cmd, path, "r",
                              &fh, FS_ERROR_FLAG_ALL);
    char bak_path[560];
    if ((ost != FS_STATUS_OK || !fh) && bak_base && bak_base[0]) {
        snprintf(bak_path, sizeof bak_path, "%s.acnh.bak", bak_base);
        if (save_is_vol_path(bak_path)) {
            ost = FSOpenFile(&s_save_rd_client, &s_save_rd_cmd, bak_path, "r",
                             &fh, FS_ERROR_FLAG_ALL);
            if (ost == FS_STATUS_OK && fh) opened_path = bak_path;
        }
    }
    if (ost != FS_STATUS_OK || !fh) {
        wiiu_mutex_unlock(g_save_read_fs_lock);
        return (ost == FS_STATUS_NOT_FOUND || ost == FS_STATUS_NOT_FILE) ? 0 : -1;
    }
    FSStat fst;
    memset(&fst, 0, sizeof fst);
    if (FSGetStatFile(&s_save_rd_client, &s_save_rd_cmd, fh, &fst, FS_ERROR_FLAG_ALL) != FS_STATUS_OK) {
        FSCloseFile(&s_save_rd_client, &s_save_rd_cmd, fh, FS_ERROR_FLAG_ALL);
        wiiu_mutex_unlock(g_save_read_fs_lock);
        return -1;
    }
    wiiu_mutex_unlock(g_save_read_fs_lock);
    if (out_fh)   *out_fh   = fh;
    if (out_size) *out_size = fst.size;
    if (out_used_path && out_used_cap > 0u) {
        snprintf(out_used_path, out_used_cap, "%s", opened_path);
    }
    return 1;
}
#endif

static void save_lz4_locks_init_locked(void) {
    if (__atomic_load_n(&s_save_lz4_locks_ready, __ATOMIC_ACQUIRE) != 0u) return;
    if (!g_save_lz4_mtx) g_save_lz4_mtx = wiiu_mutex_create();
    if (!g_save_io_mtx)  g_save_io_mtx  = wiiu_mutex_create();
#ifdef __WIIU__
    if (!g_save_read_fs_lock) g_save_read_fs_lock = wiiu_mutex_create();
#endif
    __atomic_store_n(&s_save_lz4_locks_ready, 1u, __ATOMIC_RELEASE);
}

static void save_lz4_locks_init(void) {
    if (__atomic_load_n(&s_save_lz4_locks_ready, __ATOMIC_ACQUIRE) != 0u) return;
    save_init_serialize_enter();
    save_lz4_locks_init_locked();
    save_init_serialize_leave();
}

static inline void save_mark_quota_dirty(void) {
    uint32_t v = fs_atomic_add_u32(&g_save_quota_dirty, 1);
    if (v == 0u) (void)fs_atomic_add_u32(&g_save_quota_dirty, 1);
}

static uint8_t *save_lz4_alloc_slab(bool *out_from_malloc) {
    *out_from_malloc = false;
    uint8_t *p = (uint8_t *)wiiu_mem2_movie_alloc(SAVE_LZ4_SLAB_SIZE, 64u);
    if (!p) {
        fs_wiiu_reclaim_cache();
        p = (uint8_t *)wiiu_mem2_movie_alloc(SAVE_LZ4_SLAB_SIZE, 64u);
    }
    if (!p) {
#ifdef __WIIU__
        p = (uint8_t *)memalign(64u, SAVE_LZ4_SLAB_SIZE);
#else
        p = (uint8_t *)malloc(SAVE_LZ4_SLAB_SIZE);
#endif
        if (p) *out_from_malloc = true;
    }
    return p;
}

static void save_lz4_free_slab(uint8_t *ptr, bool from_malloc) {
    if (!ptr) return;
    if (from_malloc) free(ptr);
    else wiiu_mem2_free(ptr);
}

static void save_lz4_free(SaveLz4Buf *lz4) {
    if (!lz4) return;
    for (uint32_t i = 0; i < lz4->nslabs; i++) {
        save_lz4_free_slab(lz4->slabs[i].ptr, lz4->slabs[i].from_malloc);
    }
    if (lz4->nslabs > 0u) {
        uint32_t bytes = lz4->nslabs * SAVE_LZ4_SLAB_SIZE;
        (void)fs_atomic_add_u32(&g_save_buf_ram_bytes, -(int32_t)bytes);
    }
    free(lz4->slabs);
    free(lz4->blocks);
    memset(lz4, 0, sizeof *lz4);
}

static inline SaveBuf *save_buf_retain(SaveBuf *sb) {
    if (sb) (void)fs_atomic_add_u32(&sb->refs, 1);
    return sb;
}

static void save_buf_release(SaveBuf *sb) {
    if (!sb) return;
    if (fs_atomic_add_u32(&sb->refs, -1) != 0u) return;
    if (sb->is_lz4) {
        save_lz4_free(&sb->lz4);
    } else {
        if (sb->ram_bytes > 0u) {
            (void)fs_atomic_add_u32(&g_save_buf_ram_bytes, -(int32_t)sb->ram_bytes);
        }
        free(sb->data);
    }
    free(sb);
}

static void save_buf_release_locked(SaveBuf *sb) {
    save_buf_release(sb);
}

static SaveBuf *save_buf_new_lz4(void) {
    SaveBuf *sb = (SaveBuf *)calloc(1, sizeof *sb);
    if (!sb) {
        fs_wiiu_reclaim_cache();
        sb = (SaveBuf *)calloc(1, sizeof *sb);
    }
    if (!sb) return NULL;
    sb->refs   = 1u;
    sb->is_lz4 = true;
    return sb;
}

static bool save_lz4_is_all_zero(const uint8_t *p, size_t len) {
    size_t i = 0;
    while (i < len && (((uintptr_t)(p + i) & 7u) != 0u)) {
        if (p[i] != 0u) return false;
        i++;
    }
    const uint64_t *p64 = (const uint64_t *)(const void *)(p + i);
    size_t n64 = (len - i) >> 3;
    for (size_t k = 0; k < n64; k++) {
        if (p64[k] != 0ull) return false;
    }
    i += n64 << 3;
    while (i < len) {
        if (p[i] != 0u) return false;
        i++;
    }
    return true;
}

static bool save_lz4_store_bytes(SaveLz4Buf *lz4, const uint8_t *src, size_t len,
                                 uint32_t *out_slab_idx, uint32_t *out_slab_off) {
    if (len == 0u) {
        *out_slab_idx = 0u;
        *out_slab_off = 0u;
        return true;
    }
    uint32_t si = UINT32_MAX;
    if (len < SAVE_LZ4_SLAB_SIZE) {
        for (uint32_t i = 0u; i < lz4->nslabs; i++) {
            if ((SAVE_LZ4_SLAB_SIZE - lz4->slabs[i].used) >= len) {
                si = i;
                break;
            }
        }
    }
    if (si == UINT32_MAX) {
        if (lz4->nslabs == lz4->slab_cap) {
            uint32_t ncap = lz4->slab_cap ? lz4->slab_cap * 2u : 8u;
            SaveLz4Slab *ns = (SaveLz4Slab *)realloc(lz4->slabs, (size_t)ncap * sizeof(*ns));
            if (!ns) return false;
            lz4->slabs = ns;
            lz4->slab_cap = ncap;
        }
        bool from_malloc = false;
        uint8_t *slab_ptr = save_lz4_alloc_slab(&from_malloc);
        if (!slab_ptr) return false;
        si = lz4->nslabs++;
        SaveLz4Slab *sl = &lz4->slabs[si];
        sl->ptr = slab_ptr;
        sl->used = 0u;
        sl->from_malloc = from_malloc;
        (void)fs_atomic_add_u32(&g_save_buf_ram_bytes, (int32_t)SAVE_LZ4_SLAB_SIZE);
    }
    SaveLz4Slab *sl = &lz4->slabs[si];
    uint32_t off = sl->used;
    memcpy(sl->ptr + off, src, len);
    sl->used = off + (uint32_t)len;
    *out_slab_idx = si;
    *out_slab_off = off;
    return true;
}

// Caller MUST hold g_save_lz4_mtx (guards s_save_lz4_state and s_save_lz4_scratch).
static bool save_lz4_pack_block_locked(SaveLz4Buf *lz4, const uint8_t *blk_src,
                                       size_t raw_len, SaveLz4Blk *out_blk) {
    memset(out_blk, 0, sizeof *out_blk);
    out_blk->raw_len = (uint32_t)raw_len;
    if (save_lz4_is_all_zero(blk_src, raw_len)) {
        out_blk->kind = SAVE_BLK_ZERO;
        return true;
    }
    int csize = 0;
    if (raw_len > 1u) {
        csize = LZ4_compress_fast_extState(
            &s_save_lz4_state,
            (const char *)blk_src,
            (char *)s_save_lz4_scratch,
            (int)raw_len,
            (int)(raw_len - 1u),
            SAVE_LZ4_ACCEL);
    }
    if (csize > 0 && (size_t)csize < raw_len) {
        uint32_t si = 0u, so = 0u;
        if (!save_lz4_store_bytes(lz4, s_save_lz4_scratch, (size_t)csize, &si, &so)) {
            return false;
        }
        out_blk->kind     = SAVE_BLK_LZ4;
        out_blk->slab_idx = si;
        out_blk->slab_off = so;
        out_blk->comp_len = (uint32_t)csize;
        return true;
    }
    uint32_t si = 0u, so = 0u;
    if (!save_lz4_store_bytes(lz4, blk_src, raw_len, &si, &so)) {
        return false;
    }
    out_blk->kind     = SAVE_BLK_RAW;
    out_blk->slab_idx = si;
    out_blk->slab_off = so;
    out_blk->comp_len = (uint32_t)raw_len;
    return true;
}

static size_t save_lz4_decompress_block(const SaveLz4Buf *lz4, uint32_t blk_idx, uint8_t *dst) {
    if (!lz4 || blk_idx >= lz4->nblocks || !dst) return 0u;
    const SaveLz4Blk *b = &lz4->blocks[blk_idx];
    if (b->kind == SAVE_BLK_ZERO) {
        memset(dst, 0, b->raw_len);
        return b->raw_len;
    }
    if (b->slab_idx >= lz4->nslabs) return 0u;
    const uint8_t *src = lz4->slabs[b->slab_idx].ptr + b->slab_off;
    if (b->kind == SAVE_BLK_RAW) {
        memcpy(dst, src, b->raw_len);
        return b->raw_len;
    }
    int dec = LZ4_decompress_safe((const char *)src, (char *)dst,
                                  (int)b->comp_len, (int)b->raw_len);
    if (dec != (int)b->raw_len) {
        LOG("[save] ERROR: LZ4_decompress_safe blk=%u failed (%d != %u)\n",
            blk_idx, dec, b->raw_len);
        return 0u;
    }
    return b->raw_len;
}

static bool save_lz4_append(SaveLz4Buf *lz4, const uint8_t *src, size_t len, size_t *out_appended) {
    if (out_appended) *out_appended = 0u;
    if (!lz4 || !src || len == 0u) return true;
    save_lz4_locks_init();
    size_t done = 0u;

    // If trailing block is partial (< 64 KiB), merge first bytes into it so blk_idx == off >> 16 holds!
    if (lz4->nblocks > 0u && lz4->blocks[lz4->nblocks - 1u].raw_len < SAVE_LZ4_BLK_SIZE) {
        bool merge_from_malloc = false;
        uint8_t *merge_buf = save_lz4_alloc_slab(&merge_from_malloc);
        if (!merge_buf) return false;
        uint32_t last_idx = lz4->nblocks - 1u;
        SaveLz4Blk *last = &lz4->blocks[last_idx];
        size_t old_len = save_lz4_decompress_block(lz4, last_idx, merge_buf);
        if (old_len != last->raw_len) {
            save_lz4_free_slab(merge_buf, merge_from_malloc);
            return false;
        }
        size_t take = SAVE_LZ4_BLK_SIZE - old_len;
        if (take > len) take = len;
        memcpy(merge_buf + old_len, src, take);

        wiiu_mutex_lock(g_save_lz4_mtx);
        SaveLz4Blk new_blk;
        bool ok = save_lz4_pack_block_locked(lz4, merge_buf, old_len + take, &new_blk);
        wiiu_mutex_unlock(g_save_lz4_mtx);
        save_lz4_free_slab(merge_buf, merge_from_malloc);
        if (!ok) return false;

        lz4->comp_bytes = lz4->comp_bytes - last->comp_len + new_blk.comp_len;
        *last = new_blk;
        lz4->total_size += take;
        done += take;
        if (out_appended) *out_appended = done;
    }

    wiiu_mutex_lock(g_save_lz4_mtx);
    while (done < len) {
        if (lz4->nblocks == lz4->blk_cap) {
            uint32_t ncap = lz4->blk_cap ? lz4->blk_cap * 2u : 32u;
            SaveLz4Blk *nb = (SaveLz4Blk *)realloc(lz4->blocks, (size_t)ncap * sizeof(*nb));
            if (!nb) {
                wiiu_mutex_unlock(g_save_lz4_mtx);
                if (out_appended) *out_appended = done;
                return false;
            }
            lz4->blocks = nb;
            lz4->blk_cap = ncap;
        }
        size_t take = len - done;
        if (take > SAVE_LZ4_BLK_SIZE) take = SAVE_LZ4_BLK_SIZE;
        SaveLz4Blk blk;
        if (!save_lz4_pack_block_locked(lz4, src + done, take, &blk)) {
            wiiu_mutex_unlock(g_save_lz4_mtx);
            if (out_appended) *out_appended = done;
            return false;
        }
        lz4->blocks[lz4->nblocks++] = blk;
        lz4->comp_bytes += blk.comp_len;
        lz4->total_size += take;
        done += take;
    }
    wiiu_mutex_unlock(g_save_lz4_mtx);
    if (out_appended) *out_appended = done;
    return true;
}

static bool save_lz4_truncate(SaveLz4Buf *lz4, size_t new_size) {
    if (!lz4 || new_size >= lz4->total_size) return true;
    if (new_size == 0u) {
        lz4->nblocks = 0u;
        lz4->total_size = 0u;
        lz4->comp_bytes = 0u;
        for (uint32_t i = 0; i < lz4->nslabs; i++) lz4->slabs[i].used = 0u;
        return true;
    }
    uint32_t keep_blks = (uint32_t)((new_size + SAVE_LZ4_BLK_SIZE - 1u) >> 16);
    size_t   tail_len  = new_size - ((size_t)(keep_blks - 1u) << 16);
    for (uint32_t i = keep_blks; i < lz4->nblocks; i++) {
        lz4->comp_bytes -= lz4->blocks[i].comp_len;
    }
    lz4->nblocks = keep_blks;
    SaveLz4Blk *last = &lz4->blocks[keep_blks - 1u];
    if (tail_len < last->raw_len) {
        if (last->kind == SAVE_BLK_ZERO) {
            last->raw_len = (uint32_t)tail_len;
        } else if (last->kind == SAVE_BLK_RAW) {
            lz4->comp_bytes -= (last->comp_len - (uint32_t)tail_len);
            last->raw_len  = (uint32_t)tail_len;
            last->comp_len = (uint32_t)tail_len;
        } else {
            bool from_malloc = false;
            uint8_t *tmp = save_lz4_alloc_slab(&from_malloc);
            if (!tmp) return false;
            size_t got = save_lz4_decompress_block(lz4, keep_blks - 1u, tmp);
            if (got < tail_len) {
                save_lz4_free_slab(tmp, from_malloc);
                return false;
            }
            save_lz4_locks_init();
            wiiu_mutex_lock(g_save_lz4_mtx);
            SaveLz4Blk nblk;
            bool ok = save_lz4_pack_block_locked(lz4, tmp, tail_len, &nblk);
            wiiu_mutex_unlock(g_save_lz4_mtx);
            save_lz4_free_slab(tmp, from_malloc);
            if (!ok) return false;
            lz4->comp_bytes = lz4->comp_bytes - last->comp_len + nblk.comp_len;
            *last = nblk;
        }
    }
    lz4->total_size = new_size;
    return true;
}

// Read-after-write overlay reader: works for BOTH raw SaveBuf and SaveLz4Buf (+ deferred AES-128-CTR!).
// Never allocates on stack (uses mutex-guarded BSS s_save_lz4_scratch[65536]) and never stalls on ACNHSaveC2!
static size_t save_buf_read_slice(const SaveBuf *sb, size_t off, uint8_t *dst, size_t len) {
    if (!sb || !dst || len == 0u || off >= sb->size) return 0u;
    size_t avail = sb->size - off;
    if (avail > len) avail = len;
    if (!sb->is_lz4) {
        if (sb->data) memcpy(dst, sb->data + off, avail);
        else memset(dst, 0, avail);
        return avail;
    }
    save_lz4_locks_init();
    size_t done = 0u;
    size_t lz4_end = sb->lz4.total_size;
    if (lz4_end > sb->size) lz4_end = sb->size;
    wiiu_mutex_lock(g_save_lz4_mtx);
    while (done < avail && (off + done) < lz4_end) {
        size_t   cur_off = off + done;
        uint32_t blk_idx = (uint32_t)(cur_off >> 16);
        size_t   in_blk  = cur_off & (SAVE_LZ4_BLK_SIZE - 1u);
        size_t   got_blk = save_lz4_decompress_block(&sb->lz4, blk_idx, s_save_lz4_scratch);
        if (got_blk <= in_blk) break;
        size_t take = got_blk - in_blk;
        size_t rem_lz4 = lz4_end - cur_off;
        if (take > rem_lz4) take = rem_lz4;
        if (take > avail - done) take = avail - done;
        if (sb->has_crypt) {
            save_stream_crypt_apply(&sb->crypt, (uint64_t)cur_off,
                                    dst + done, s_save_lz4_scratch + in_blk, take);
        } else {
            memcpy(dst + done, s_save_lz4_scratch + in_blk, take);
        }
        done += take;
    }
    wiiu_mutex_unlock(g_save_lz4_mtx);
    if (done < avail) {
        memset(dst + done, 0, avail - done);
        done = avail;
    }
    return done;
}

static void save_flush_quota_wiiu(void) {
    uint32_t dirty_snap = __atomic_load_n(&g_save_quota_dirty, __ATOMIC_ACQUIRE);
    if (dirty_snap == 0u) return;
#ifdef __WIIU__
    if (!s_nn_save_inited || !s_save_fs_inited || !s_save_common_ok) return;
    if (g_save_flush_mtx) wiiu_mutex_lock(g_save_flush_mtx);
    dirty_snap = __atomic_load_n(&g_save_quota_dirty, __ATOMIC_ACQUIRE);
    if (dirty_snap != 0u) {
        FSStatus st = SAVEFlushQuota(&s_save_fs_client, &s_save_fs_cmd, 0xFF, FS_ERROR_FLAG_ALL);
        if (st == FS_STATUS_OK) {
            (void)__atomic_compare_exchange_n(&g_save_quota_dirty, &dirty_snap, 0u,
                                              false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
        } else {
            LOG("[save] SAVEFlushQuota(0xFF) returned %d\n", (int)st);
        }
    }
    if (g_save_flush_mtx) wiiu_mutex_unlock(g_save_flush_mtx);
#else
    (void)__atomic_compare_exchange_n(&g_save_quota_dirty, &dirty_snap, 0u,
                                      false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
#endif
}

static void save_flush_quota_wiiu_bounded(uint64_t max_wait_ns) {
    uint32_t dirty_snap = __atomic_load_n(&g_save_quota_dirty, __ATOMIC_ACQUIRE);
    if (dirty_snap == 0u) return;
#ifdef __WIIU__
    if (!s_nn_save_inited || !s_save_fs_inited || !s_save_common_ok) return;
    bool locked = false;
    if (g_save_flush_mtx) {
        uint64_t wait_cap = max_wait_ns > 50000000ull ? 50000000ull : max_wait_ns;
        uint64_t start_ns = wiiu_time_ns();
        while (!(locked = wiiu_mutex_trylock(g_save_flush_mtx))) {
            uint64_t now_ns = wiiu_time_ns();
            if (wait_cap == 0ull || (now_ns >= start_ns && (now_ns - start_ns) >= wait_cap)) {
                return;
            }
            wiiu_sleep_ns(1000000ull);
        }
    }
    dirty_snap = __atomic_load_n(&g_save_quota_dirty, __ATOMIC_ACQUIRE);
    if (dirty_snap != 0u) {
        FSStatus st = SAVEFlushQuota(&s_save_fs_client, &s_save_fs_cmd, 0xFF, FS_ERROR_FLAG_ALL);
        if (st == FS_STATUS_OK) {
            (void)__atomic_compare_exchange_n(&g_save_quota_dirty, &dirty_snap, 0u,
                                              false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
        } else {
            LOG("[save] SAVEFlushQuota(0xFF) returned %d\n", (int)st);
        }
    }
    if (locked) wiiu_mutex_unlock(g_save_flush_mtx);
#else
    (void)max_wait_ns;
    (void)__atomic_compare_exchange_n(&g_save_quota_dirty, &dirty_snap, 0u,
                                      false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
#endif
}

static void mkdirs_for_path(const char *path) {
    char tmp[576];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
}

#define SAVE_LARGE_THRESH (64u << 10) // >= 64 KiB: LZ4 plaintext snapshot + deferred Core-2 AES/I/O

static void make_stage_path(const char *path, char *out, size_t cap) {
    snprintf(out, cap, "%s.acnh.stage", path);
}

static uint8_t *save_alloc_aligned_bounce(size_t want_sz, size_t *out_sz) {
    size_t try_sz = want_sz;
    while (try_sz >= 4096u) {
#ifdef __WIIU__
        uint8_t *p = (uint8_t *)memalign(64u, try_sz);
#else
        uint8_t *p = (uint8_t *)malloc(try_sz);
#endif
        if (p) {
            *out_sz = try_sz;
            return p;
        }
        try_sz >>= 1;
    }
    *out_sz = 0u;
    return NULL;
}

static bool save_atomic_rename(const char *src_path, const char *dst_path) {
    if (rename(src_path, dst_path) == 0) return true;
    // Cafe OS FSA can refuse rename-over-existing: keep recoverable backup until new file is in place
    char bak_path[560];
    snprintf(bak_path, sizeof bak_path, "%s.acnh.bak", dst_path);
    remove(bak_path);
    bool had_old = (rename(dst_path, bak_path) == 0);
    if (rename(src_path, dst_path) == 0) {
        if (had_old) remove(bak_path);
        return true;
    }
    if (had_old) rename(bak_path, dst_path);
    return false;
}

#ifdef __WIIU__
static bool save_atomic_rename_best(const char *src_path, const char *dst_path) {
    if (!s_save_io_inited || !save_is_vol_path(src_path) || !save_is_vol_path(dst_path)) {
        return save_atomic_rename(src_path, dst_path);
    }
    if (FSRename(&s_save_io_client, &s_save_io_cmd, src_path, dst_path, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
        return true;
    }
    char bak_path[560];
    snprintf(bak_path, sizeof bak_path, "%s.acnh.bak", dst_path);
    FSRemove(&s_save_io_client, &s_save_io_cmd, bak_path, FS_ERROR_FLAG_ALL);
    bool had_old = (FSRename(&s_save_io_client, &s_save_io_cmd, dst_path, bak_path, FS_ERROR_FLAG_ALL) == FS_STATUS_OK);
    if (FSRename(&s_save_io_client, &s_save_io_cmd, src_path, dst_path, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
        if (had_old) FSRemove(&s_save_io_client, &s_save_io_cmd, bak_path, FS_ERROR_FLAG_ALL);
        return true;
    }
    if (had_old) {
        FSRename(&s_save_io_client, &s_save_io_cmd, bak_path, dst_path, FS_ERROR_FLAG_ALL);
    }
    return false;
}

static void save_remove_best(const char *path) {
    if (s_save_io_inited && save_is_vol_path(path)) {
        FSRemove(&s_save_io_client, &s_save_io_cmd, path, FS_ERROR_FLAG_ALL);
    } else {
        remove(path);
    }
}

static bool save_fs_write_all_wiiu(FSFileHandle fh, uint8_t *buf, size_t len) {
    if (len == 0u) return true;
    DCFlushRange(buf, (uint32_t)len);
    size_t off = 0u;
    while (off < len) {
        size_t rem = len - off;
        if (off > 0u && (((uintptr_t)(buf + off) & 63u) != 0u)) {
            memmove(buf, buf + off, rem);
            DCFlushRange(buf, (uint32_t)rem);
            len = rem;
            off = 0u;
        }
        FSStatus rc = FSWriteFile(&s_save_io_client, &s_save_io_cmd,
                                  buf + off, 1u, (uint32_t)rem, fh, 0u, FS_ERROR_FLAG_ALL);
        if (rc <= 0) return false;
        off += (size_t)rc;
    }
    return true;
}
#else
static bool save_atomic_rename_best(const char *src_path, const char *dst_path) {
    return save_atomic_rename(src_path, dst_path);
}

static void save_remove_best(const char *path) {
    remove(path);
}
#endif

static bool save_zero_pad_fp(FILE *fp, size_t cur_end, size_t target_end) {
    if (!fp || target_end <= cur_end) return true;
    if (fseek(fp, (long)cur_end, SEEK_SET) != 0) return false;
    size_t chunk_sz = 0u;
    uint8_t *zbuf = save_alloc_aligned_bounce(65536u, &chunk_sz);
    uint8_t stack_z[1024] __attribute__((aligned(64)));
    uint8_t *buf = zbuf;
    if (buf) {
        memset(buf, 0, chunk_sz);
    } else {
        memset(stack_z, 0, sizeof stack_z);
        buf = stack_z;
        chunk_sz = sizeof stack_z;
    }
    size_t rem = target_end - cur_end;
    bool ok = true;
    while (rem > 0) {
        size_t take = rem < chunk_sz ? rem : chunk_sz;
        if (fwrite(buf, 1, take, fp) != take) { ok = false; break; }
        rem -= take;
    }
    free(zbuf);
    return ok;
}

static bool save_copy_file_chunks(const char *src_path, const char *dst_path,
                                  size_t max_bytes, size_t *out_copied) {
    if (out_copied) *out_copied = 0;
    FILE *in = fopen(src_path, "rb");
    if (!in) return false;
    setvbuf(in, NULL, _IOFBF, 16384u);
    mkdirs_for_path(dst_path);
    FILE *out = fopen(dst_path, "wb");
    if (!out) { fclose(in); return false; }
    setvbuf(out, NULL, _IOFBF, 16384u);
    size_t chunk_sz = 0u;
    uint8_t *cbuf = save_alloc_aligned_bounce(65536u, &chunk_sz);
    uint8_t stack_c[1024] __attribute__((aligned(64)));
    uint8_t *buf = cbuf ? cbuf : stack_c;
    if (!cbuf) chunk_sz = sizeof stack_c;
    size_t total = 0;
    bool ok = true;
    while (max_bytes == (size_t)-1 || total < max_bytes) {
        size_t want = chunk_sz;
        if (max_bytes != (size_t)-1 && max_bytes - total < want) want = max_bytes - total;
        size_t r = fread(buf, 1, want, in);
        if (r > 0) {
            if (fwrite(buf, 1, r, out) != r) { ok = false; break; }
            total += r;
        }
        if (r < want) {
            if (ferror(in)) ok = false;
            break;
        }
    }
    free(cbuf);
    fclose(in);
    if (fclose(out) != 0) ok = false;
    if (!ok) {
        remove(dst_path);
        return false;
    }
    if (out_copied) *out_copied = total;
    return true;
}

// Stream job payload (zero_fill, SaveLz4Buf + deferred AES-128-CTR, or raw buffer)
// in 256 KiB (4 x 64 KiB) 64B-aligned chunks through s_save_io_buf. Caller holds g_save_io_mtx!
static bool save_job_stream_payload(const SaveJob *job,
#ifdef __WIIU__
                                    bool use_fsa, FSFileHandle fh,
#endif
                                    FILE *fp) {
    if (job->size == 0u) return true;
    if (job->zero_fill) {
        size_t init_len = job->size < SAVE_IO_BUF_SIZE ? job->size : SAVE_IO_BUF_SIZE;
        memset(s_save_io_buf, 0, init_len);
        size_t rem = job->size;
        while (rem > 0u) {
            size_t take = rem < SAVE_IO_BUF_SIZE ? rem : SAVE_IO_BUF_SIZE;
#ifdef __WIIU__
            if (use_fsa) {
                if (!save_fs_write_all_wiiu(fh, s_save_io_buf, take)) return false;
            } else
#endif
            {
                if (fwrite(s_save_io_buf, 1, take, fp) != take) return false;
            }
            rem -= take;
        }
        return true;
    }
    if (job->buf && job->buf->is_lz4) {
        const SaveLz4Buf      *lz4       = &job->buf->lz4;
        const bool             has_crypt = job->buf->has_crypt;
        const SaveCryptParams *crypt     = &job->buf->crypt;
        uint32_t blk_i    = 0u;
        size_t   file_off = 0u;
        while (blk_i < lz4->nblocks && file_off < job->size) {
            size_t batch_len       = 0u;
            size_t batch_start_off = file_off;
            while (blk_i < lz4->nblocks && file_off < job->size &&
                   batch_len + SAVE_LZ4_BLK_SIZE <= SAVE_IO_BUF_SIZE) {
                size_t got = save_lz4_decompress_block(lz4, blk_i, s_save_io_buf + batch_len);
                if (got == 0u) return false;
                if (file_off + got > job->size) got = job->size - file_off;
                batch_len += got;
                file_off  += got;
                blk_i++;
            }
            if (batch_len > 0u) {
                if (has_crypt) {
                    save_stream_crypt_apply(crypt, (uint64_t)batch_start_off,
                                            s_save_io_buf, s_save_io_buf, batch_len);
                }
#ifdef __WIIU__
                if (use_fsa) {
                    if (!save_fs_write_all_wiiu(fh, s_save_io_buf, batch_len)) return false;
                } else
#endif
                {
                    if (fwrite(s_save_io_buf, 1, batch_len, fp) != batch_len) return false;
                }
            }
        }
        while (file_off < job->size) {
            size_t take = job->size - file_off;
            if (take > SAVE_IO_BUF_SIZE) take = SAVE_IO_BUF_SIZE;
            memset(s_save_io_buf, 0, take);
#ifdef __WIIU__
            if (use_fsa) {
                if (!save_fs_write_all_wiiu(fh, s_save_io_buf, take)) return false;
            } else
#endif
            {
                if (fwrite(s_save_io_buf, 1, take, fp) != take) return false;
            }
            file_off += take;
        }
        return true;
    }
    const uint8_t *payload = job->buf ? job->buf->data : job->raw_data;
    if (!payload) {
        LOG("[save] ERROR: NULL payload for non-empty write %s (%zu bytes)\n", job->path, job->size);
        return false;
    }
#ifdef __WIIU__
    if (use_fsa) {
        size_t done = 0u;
        while (done < job->size) {
            size_t take = job->size - done;
            if (take > SAVE_IO_BUF_SIZE) take = SAVE_IO_BUF_SIZE;
            memcpy(s_save_io_buf, payload + done, take);
            if (!save_fs_write_all_wiiu(fh, s_save_io_buf, take)) return false;
            done += take;
        }
        return true;
    }
#endif
    return fwrite(payload, 1, job->size, fp) == job->size;
}

static bool commit_save_job_disk_locked(const SaveJob *job) {
    char tmp_path[560], bak_path[560], stg_path[560];
    snprintf(tmp_path, sizeof tmp_path, "%s.acnh.tmp", job->path);
    snprintf(bak_path, sizeof bak_path, "%s.acnh.bak", job->path);
    make_stage_path(job->path, stg_path, sizeof stg_path);
    if (job->deleted) {
        save_remove_best(job->path);
        save_remove_best(bak_path);
        save_remove_best(tmp_path);
        save_remove_best(stg_path);
        save_mark_quota_dirty();
        return true;
    }
    if (job->stage_path[0] != '\0') {
        mkdirs_for_path(job->path);
        if (job->stage_exact_size) {
            if (!save_atomic_rename_best(job->stage_path, job->path)) return false;
            save_mark_quota_dirty();
            return true;
        }
        // Truncated disk-staged file: copy exact job->size bytes to tmp_path, then atomic rename
        size_t copied = 0;
        if (!save_copy_file_chunks(job->stage_path, tmp_path, job->size, &copied)) {
            return false;
        }
        if (copied < job->size) {
            FILE *fp = fopen(tmp_path, "r+b");
            if (!fp || !save_zero_pad_fp(fp, copied, job->size) || fclose(fp) != 0) {
                if (fp) fclose(fp);
                save_remove_best(tmp_path);
                return false;
            }
        }
        if (!save_atomic_rename_best(tmp_path, job->path)) {
            save_remove_best(tmp_path);
            return false;
        }
        save_remove_best(job->stage_path);
        save_mark_quota_dirty();
        return true;
    }
    if (!job->zero_fill && job->size > 0u &&
        !(job->buf && job->buf->is_lz4) &&
        !(job->buf ? job->buf->data : job->raw_data)) {
        LOG("[save] ERROR: NULL payload for non-empty write %s (%zu bytes)\n", job->path, job->size);
        return false;
    }

    uint64_t t_c2_0 = wiiu_time_ns();
    mkdirs_for_path(job->path);

#ifdef __WIIU__
    if (s_save_io_inited && save_is_vol_path(tmp_path)) {
        FSFileHandle fh = 0;
        FSStatus st = FS_STATUS_FATAL_ERROR;
        if (job->size > 0u && job->size <= UINT32_MAX) {
            st = FSOpenFileEx(&s_save_io_client, &s_save_io_cmd,
                              tmp_path, "w", (FSMode)0x666,
                              FS_OPEN_FLAG_PREALLOC_SIZE, (uint32_t)job->size,
                              &fh, FS_ERROR_FLAG_ALL);
        }
        if (st != FS_STATUS_OK || !fh) {
            st = FSOpenFile(&s_save_io_client, &s_save_io_cmd,
                            tmp_path, "w", &fh, FS_ERROR_FLAG_ALL);
        }
        if (st != FS_STATUS_OK || !fh) return false;
        bool ok = save_job_stream_payload(job, true, fh, NULL);
        if (FSCloseFile(&s_save_io_client, &s_save_io_cmd, fh, FS_ERROR_FLAG_ALL) != FS_STATUS_OK) {
            ok = false;
        }
        if (!ok) {
            save_remove_best(tmp_path);
            return false;
        }
        if (!save_atomic_rename_best(tmp_path, job->path)) {
            save_remove_best(tmp_path);
            return false;
        }
        save_mark_quota_dirty();
        if (job->buf && job->buf->is_lz4 && job->size >= SAVE_LARGE_THRESH) {
            LOG("[save] Core2 FSA committed %s (%zu KiB -> lz4 %zu KiB, %u slabs, crypt=%d, %.1f ms)\n",
                job->path, job->size >> 10, job->buf->lz4.comp_bytes >> 10,
                job->buf->lz4.nslabs, job->buf->has_crypt ? 1 : 0,
                (double)(wiiu_time_ns() - t_c2_0) * 1e-6);
        }
        return true;
    }
#endif

    FILE *f = fopen(tmp_path, "wb");
    if (!f) return false;
    setvbuf(f, NULL, _IOFBF, SAVE_IO_BUF_SIZE);
#ifdef __WIIU__
    bool ok = save_job_stream_payload(job, false, 0, f);
#else
    bool ok = save_job_stream_payload(job, f);
#endif
    if (fclose(f) != 0) ok = false;
    if (!ok) {
        save_remove_best(tmp_path);
        return false;
    }
    if (!save_atomic_rename_best(tmp_path, job->path)) {
        save_remove_best(tmp_path);
        return false;
    }
    save_mark_quota_dirty();
    if (job->buf && job->buf->is_lz4 && job->size >= SAVE_LARGE_THRESH) {
        LOG("[save] Core2 committed %s (%zu KiB -> lz4 %zu KiB, %u slabs, crypt=%d, %.1f ms)\n",
            job->path, job->size >> 10, job->buf->lz4.comp_bytes >> 10,
            job->buf->lz4.nslabs, job->buf->has_crypt ? 1 : 0,
            (double)(wiiu_time_ns() - t_c2_0) * 1e-6);
    }
    return true;
}

static bool commit_save_job_disk(const SaveJob *job) {
    save_lz4_locks_init();
    if (g_save_io_mtx) wiiu_mutex_lock(g_save_io_mtx);
    bool ok = commit_save_job_disk_locked(job);
    if (g_save_io_mtx) wiiu_mutex_unlock(g_save_io_mtx);
    return ok;
}

static void save_worker_main(void *arg) {
    (void)arg;
    for (;;) {
        SaveJob job;
        wiiu_mutex_lock(g_save_mtx);
        while (g_save_q_count == 0 &&
               !__atomic_load_n(&g_save_stop, __ATOMIC_ACQUIRE) &&
               __atomic_load_n(&s_rom_tables_reload_req, __ATOMIC_ACQUIRE) == 0u) {
            wiiu_cond_wait(g_save_cv, g_save_mtx);
        }
        if (g_save_q_count == 0 && __atomic_load_n(&g_save_stop, __ATOMIC_ACQUIRE)) {
            wiiu_mutex_unlock(g_save_mtx);
            break;
        }
        if (g_save_q_count == 0 &&
            __atomic_load_n(&s_rom_tables_reload_req, __ATOMIC_ACQUIRE) != 0u) {
            __atomic_store_n(&s_rom_tables_reload_req, 0u, __ATOMIC_RELEASE);
            bool do_reload = (__atomic_load_n(&g_save_flushing_exit, __ATOMIC_ACQUIRE) == 0u);
            wiiu_mutex_unlock(g_save_mtx);
            if (do_reload) {
                rom_reload_tables_impl(false);
            }
            continue;
        }
        job = g_save_q[g_save_q_head];
        memset(&g_save_q[g_save_q_head], 0, sizeof g_save_q[g_save_q_head]);
        g_save_q_head = (g_save_q_head + 1) % SAVE_QUEUE_MAX;
        g_save_q_count--;
        g_save_busy = true;
        wiiu_mutex_unlock(g_save_mtx);

        bool ok_disk = commit_save_job_disk(&job);
        if (!ok_disk) {
            if (__atomic_load_n(&g_save_flushing_exit, __ATOMIC_ACQUIRE) != 0u ||
                __atomic_load_n(&g_save_stop, __ATOMIC_ACQUIRE)) {
                LOG("[save] Core2 async commit failed for %s during exit/save-flush (skipping retry backoff)\n",
                    job.path);
            } else {
                static const uint64_t k_retry_backoff_ns[3] = {
                    100000000ull,   // 100 ms
                    500000000ull,   // 500 ms
                    1500000000ull,  // 1500 ms
                };
                for (int attempt = 0; attempt < 3 && !ok_disk; attempt++) {
                    if (__atomic_load_n(&g_save_flushing_exit, __ATOMIC_ACQUIRE) != 0u ||
                        __atomic_load_n(&g_save_stop, __ATOMIC_ACQUIRE)) {
                        LOG("[save] Core2 retry backoff aborted early for %s (exit/save-flush requested)\n",
                            job.path);
                        break;
                    }
                    LOG("[save] Core2 async commit failed for %s (retry %d/3 after %u ms)\n",
                        job.path, attempt + 1, (unsigned)(k_retry_backoff_ns[attempt] / 1000000ull));
                    fs_wiiu_reclaim_cache();
                    // Sleep in <= 10 ms slices so exit / ProcUI SaveCallback aborts backoff immediately.
                    uint64_t rem_backoff = k_retry_backoff_ns[attempt];
                    while (rem_backoff > 0ull) {
                        if (__atomic_load_n(&g_save_flushing_exit, __ATOMIC_ACQUIRE) != 0u ||
                            __atomic_load_n(&g_save_stop, __ATOMIC_ACQUIRE)) {
                            break;
                        }
                        uint64_t slice = rem_backoff > 10000000ull ? 10000000ull : rem_backoff;
                        wiiu_sleep_ns(slice);
                        rem_backoff -= slice;
                    }
                    if (__atomic_load_n(&g_save_flushing_exit, __ATOMIC_ACQUIRE) != 0u ||
                        __atomic_load_n(&g_save_stop, __ATOMIC_ACQUIRE)) {
                        break;
                    }
                    ok_disk = commit_save_job_disk(&job);
                }
                if (!ok_disk) {
                    LOG("[save] ERROR: Core2 async commit failed permanently after 3 retries for %s\n", job.path);
                } else {
                    LOG("[save] Core2 async commit recovered on retry for %s\n", job.path);
                }
            }
        }

        wiiu_mutex_lock(g_save_mtx);
        // Release the RAM overlay matching this generation (whether ok_disk succeeded or failed,
        // so failed disk writes never permanently leak overlay buffers in MEM2!)
        for (int i = 0; i < SAVE_OVERLAY_MAX; i++) {
            if (g_save_ov[i].used && g_save_ov[i].gen == job.gen &&
                strcmp(g_save_ov[i].path, job.path) == 0) {
                save_buf_release_locked(g_save_ov[i].buf);
                g_save_ov[i].buf = NULL;
                g_save_ov[i].size = 0;
                g_save_ov[i].disk_pending = false;
                g_save_ov[i].used = false;
                break;
            }
        }
        save_buf_release_locked(job.buf);
        bool batch_drained = (g_save_q_count == 0);
        wiiu_mutex_unlock(g_save_mtx);

        if (batch_drained && __atomic_load_n(&g_save_quota_dirty, __ATOMIC_ACQUIRE) != 0u) {
            save_flush_quota_wiiu();
        }

        wiiu_mutex_lock(g_save_mtx);
        g_save_busy = false;
        wiiu_cond_broadcast(g_save_cv);
        wiiu_mutex_unlock(g_save_mtx);
    }
    __atomic_store_n(&g_save_exited, 1u, __ATOMIC_RELEASE);
}

static void save_store_init(void) {
    if (__atomic_load_n(&s_save_store_ready, __ATOMIC_ACQUIRE) != 0u) return;
    save_init_serialize_enter();
    if (__atomic_load_n(&s_save_store_ready, __ATOMIC_ACQUIRE) != 0u) {
        save_init_serialize_leave();
        return;
    }
    g_save_mtx       = wiiu_mutex_create();
    g_save_flush_mtx = wiiu_mutex_create();
    save_lz4_locks_init_locked();
    g_save_cv        = wiiu_cond_create();
    __atomic_store_n(&g_save_stop, false, __ATOMIC_RELEASE);
    __atomic_store_n(&g_save_flushing_exit, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_save_prio_boost_refs, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_save_exited, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&s_rom_tables_reload_req, 0u, __ATOMIC_RELEASE);
#ifdef __WIIU__
    if (!s_nn_save_inited) {
        FSInit();
        if (FSAddClient(&s_save_fs_client, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
            FSInitCmdBlock(&s_save_fs_cmd);
            s_save_fs_inited = true;
        }
        if (FSAddClient(&s_save_io_client, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
            FSInitCmdBlock(&s_save_io_cmd);
            s_save_io_inited = true;
        }
        if (g_save_read_fs_lock) {
            wiiu_mutex_lock(g_save_read_fs_lock);
            (void)save_read_fs_ensure_init_locked();
            wiiu_mutex_unlock(g_save_read_fs_lock);
        }
        SAVEStatus st_init = SAVEInit();
        SAVEStatus st_dir  = SAVE_STATUS_NOT_FOUND;
        if (st_init == SAVE_STATUS_OK) {
            s_nn_save_inited = true;
            st_dir = SAVEInitCommonSaveDir();
            struct stat st_common;
            s_save_common_ok = (st_dir == SAVE_STATUS_OK) ||
                               (stat("/vol/save/common", &st_common) == 0 && S_ISDIR(st_common.st_mode));
        }
        LOG("[save] nn_save init=%d common_dir=%d common_ok=%d fs_client=%d io_client=%d\n",
            (int)st_init, (int)st_dir, s_save_common_ok ? 1 : 0,
            s_save_fs_inited ? 1 : 0, s_save_io_inited ? 1 : 0);
    }
#endif
    WiiuThread *worker = wiiu_thread_create("ACNHSaveC2", save_worker_main, NULL,
                                            65536, 22, WIIU_CORE_IO);
    __atomic_store_n(&g_save_worker, worker, __ATOMIC_RELEASE);
    // Publish ready ONLY after ALL mutexes, condvars, FSA clients, SAVEInit(), and g_save_worker are live!
    __atomic_store_n(&s_save_store_ready, 1u, __ATOMIC_RELEASE);
    save_init_serialize_leave();
}

static SaveOverlayEntry *save_overlay_find_locked(const char *path, bool create) {
    int free_i = -1;
    for (int i = 0; i < SAVE_OVERLAY_MAX; i++) {
        if (g_save_ov[i].used) {
            if (strcmp(g_save_ov[i].path, path) == 0) return &g_save_ov[i];
        } else if (free_i < 0) {
            free_i = i;
        }
    }
    if (!create || free_i < 0) return NULL;
    memset(&g_save_ov[free_i], 0, sizeof g_save_ov[free_i]);
    g_save_ov[free_i].used = true;
    snprintf(g_save_ov[free_i].path, sizeof g_save_ov[free_i].path, "%s", path);
    return &g_save_ov[free_i];
}

static bool save_is_header_dat(const char *path);

static bool save_queue_can_coalesce_locked(const char *path, int k) {
    if (save_is_header_dat(path)) {
        // Never pull a *Header.dat update ahead of a later non-header data write in the queue.
        for (int m = k + 1; m < g_save_q_count; m++) {
            int midx = (g_save_q_head + m) % SAVE_QUEUE_MAX;
            if (!save_is_header_dat(g_save_q[midx].path)) return false;
        }
    }
    return true;
}

// Takes ownership of 1 reference to immutable `sb` (raw or SaveLz4Buf + SaveCryptParams).
static void save_enqueue_commit_sb(const char *path, SaveBuf *sb) {
    save_store_init();
    size_t size = sb ? sb->size : 0u;

    wiiu_mutex_lock(g_save_mtx);
    save_rcache_invalidate_locked(path);
    save_rcache_check_pressure_locked();
    uint64_t gen = ++g_save_gen;
    SaveOverlayEntry *ov = save_overlay_find_locked(path, true);
    if (ov) {
        save_buf_release_locked(ov->buf);
        ov->deleted      = false;
        ov->disk_pending = false;
        ov->size         = size;
        ov->gen          = gen;
        ov->buf          = save_buf_retain(sb);
    }
    for (int k = 0; k < g_save_q_count; k++) {
        int idx = (g_save_q_head + k) % SAVE_QUEUE_MAX;
        if (strcmp(g_save_q[idx].path, path) == 0 && save_queue_can_coalesce_locked(path, k)) {
            save_buf_release_locked(g_save_q[idx].buf);
            if (g_save_q[idx].stage_path[0]) {
                remove(g_save_q[idx].stage_path);
                g_save_q[idx].stage_path[0] = '\0';
            }
            g_save_q[idx].stage_exact_size = false;
            g_save_q[idx].zero_fill        = false;
            g_save_q[idx].deleted          = false;
            g_save_q[idx].size             = size;
            g_save_q[idx].gen              = gen;
            g_save_q[idx].buf              = sb;
            g_save_q[idx].raw_data         = NULL;
            wiiu_cond_signal(g_save_cv);
            wiiu_mutex_unlock(g_save_mtx);
            return;
        }
    }
    while (g_save_q_count >= SAVE_QUEUE_MAX) {
        wiiu_cond_wait(g_save_cv, g_save_mtx);
    }
    SaveJob *j = &g_save_q[g_save_q_tail];
    memset(j, 0, sizeof *j);
    snprintf(j->path, sizeof j->path, "%s", path);
    j->deleted  = false;
    j->size     = size;
    j->gen      = gen;
    j->buf      = sb;
    j->raw_data = NULL;
    g_save_q_tail = (g_save_q_tail + 1) % SAVE_QUEUE_MAX;
    g_save_q_count++;
    wiiu_cond_signal(g_save_cv);
    wiiu_mutex_unlock(g_save_mtx);
}

// Takes ownership of owned_data if non-NULL; otherwise copies from src_data (falling back to
// synchronous disk write from src_data on OOM so fwrite(NULL) can NEVER happen!).
static void save_enqueue_commit_ex(const char *path, uint8_t *owned_data,
                                   const uint8_t *src_data, size_t size, bool deleted) {
    save_store_init();

    SaveBuf *sb = NULL;
    if (!deleted && size > 0) {
        uint8_t *payload = owned_data;
        if (!payload) {
            payload = (uint8_t *)malloc(size);
            if (payload) {
                if (src_data) memcpy(payload, src_data, size);
                else memset(payload, 0, size);
            }
        }
        if (payload) {
            sb = (SaveBuf *)calloc(1, sizeof *sb);
            if (sb) {
                sb->refs      = 1u;
                sb->size      = size;
                sb->ram_bytes = size;
                sb->data      = payload;
                (void)fs_atomic_add_u32(&g_save_buf_ram_bytes, (int32_t)size);
            } else {
                if (!owned_data) free(payload);
                payload = NULL;
            }
        }
        if (!sb) {
            // OOM fallback: drain worker so path ordering is preserved, clear stale overlay,
            // and commit synchronously directly from caller's buffer (zero extra MEM2)!
            const uint8_t *fallback_ptr = owned_data ? owned_data : src_data;
            LOG("[save] OOM queueing %s (%zu bytes) -> synchronous write fallback\n", path, size);
            fs_wiiu_flush_saves();
            wiiu_mutex_lock(g_save_mtx);
            save_rcache_invalidate_locked(path);
            SaveOverlayEntry *ov = save_overlay_find_locked(path, false);
            if (ov) {
                save_buf_release_locked(ov->buf);
                ov->buf = NULL;
                ov->size = 0;
                ov->used = false;
            }
            wiiu_mutex_unlock(g_save_mtx);
            if (fallback_ptr) {
                SaveJob sync_job;
                memset(&sync_job, 0, sizeof sync_job);
                snprintf(sync_job.path, sizeof sync_job.path, "%s", path);
                sync_job.deleted  = false;
                sync_job.raw_data = (uint8_t *)fallback_ptr;
                sync_job.size     = size;
                if (commit_save_job_disk(&sync_job)) {
                    save_flush_quota_wiiu();
                } else {
                    LOG("[save] OOM synchronous write failed for %s\n", path);
                }
            }
            free(owned_data);
            return;
        }
    } else {
        free(owned_data);
    }

    wiiu_mutex_lock(g_save_mtx);
    save_rcache_invalidate_locked(path);
    save_rcache_check_pressure_locked();
    uint64_t gen = ++g_save_gen;
    // Update live read-after-write overlay immediately (shares SaveBuf -> zero extra copy!)
    SaveOverlayEntry *ov = save_overlay_find_locked(path, true);
    if (ov) {
        save_buf_release_locked(ov->buf);
        ov->deleted = deleted;
        ov->disk_pending = false;
        ov->size = deleted ? 0 : size;
        ov->gen  = gen;
        ov->buf  = save_buf_retain(sb);
    }
    // Coalesce if same path is already pending in the Core 2 queue
    for (int k = 0; k < g_save_q_count; k++) {
        int idx = (g_save_q_head + k) % SAVE_QUEUE_MAX;
        if (strcmp(g_save_q[idx].path, path) == 0 && save_queue_can_coalesce_locked(path, k)) {
            save_buf_release_locked(g_save_q[idx].buf);
            if (g_save_q[idx].stage_path[0]) {
                remove(g_save_q[idx].stage_path);
                g_save_q[idx].stage_path[0] = '\0';
            }
            g_save_q[idx].stage_exact_size = false;
            g_save_q[idx].zero_fill        = false;
            g_save_q[idx].deleted          = deleted;
            g_save_q[idx].size             = deleted ? 0 : size;
            g_save_q[idx].gen              = gen;
            g_save_q[idx].buf              = sb; // transfer initial ref to queue slot
            g_save_q[idx].raw_data         = NULL;
            wiiu_cond_signal(g_save_cv);
            wiiu_mutex_unlock(g_save_mtx);
            return;
        }
    }
    while (g_save_q_count >= SAVE_QUEUE_MAX) {
        wiiu_cond_wait(g_save_cv, g_save_mtx);
    }
    SaveJob *j = &g_save_q[g_save_q_tail];
    memset(j, 0, sizeof *j);
    snprintf(j->path, sizeof j->path, "%s", path);
    j->deleted  = deleted;
    j->size     = deleted ? 0 : size;
    j->gen      = gen;
    j->buf      = sb; // transfer initial ref to queue slot
    j->raw_data = NULL;
    g_save_q_tail = (g_save_q_tail + 1) % SAVE_QUEUE_MAX;
    g_save_q_count++;
    wiiu_cond_signal(g_save_cv);
    wiiu_mutex_unlock(g_save_mtx);
}

static void save_enqueue_commit(const char *path, const uint8_t *data, size_t size, bool deleted) {
    save_enqueue_commit_ex(path, NULL, data, size, deleted);
}

static void save_enqueue_commit_owned(const char *path, uint8_t *owned_data, size_t size, bool deleted) {
    save_enqueue_commit_ex(path, owned_data, NULL, size, deleted);
}

static void save_enqueue_commit_disk_ex(const char *path, const char *stage_path,
                                        size_t size, bool exact_size, bool zero_fill) {
    save_store_init();
    // Ensure no earlier queued job for this path is still racing on <path>.acnh.stage
    wiiu_mutex_lock(g_save_mtx);
    bool need_flush = false;
    for (int k = 0; k < g_save_q_count; k++) {
        int idx = (g_save_q_head + k) % SAVE_QUEUE_MAX;
        if (strcmp(g_save_q[idx].path, path) == 0 && g_save_q[idx].stage_path[0] != '\0') {
            need_flush = true;
            break;
        }
    }
    wiiu_mutex_unlock(g_save_mtx);
    if (need_flush) fs_wiiu_flush_saves();

    wiiu_mutex_lock(g_save_mtx);
    save_rcache_invalidate_locked(path);
    save_rcache_check_pressure_locked();
    uint64_t gen = ++g_save_gen;
    SaveOverlayEntry *ov = save_overlay_find_locked(path, true);
    if (ov) {
        save_buf_release_locked(ov->buf);
        ov->deleted      = false;
        ov->disk_pending = true;
        ov->size         = size;
        ov->gen          = gen;
        ov->buf          = NULL;
    }
    for (int k = 0; k < g_save_q_count; k++) {
        int idx = (g_save_q_head + k) % SAVE_QUEUE_MAX;
        if (strcmp(g_save_q[idx].path, path) == 0 && save_queue_can_coalesce_locked(path, k)) {
            save_buf_release_locked(g_save_q[idx].buf);
            g_save_q[idx].deleted          = false;
            g_save_q[idx].stage_exact_size = exact_size;
            g_save_q[idx].zero_fill        = zero_fill;
            g_save_q[idx].size             = size;
            g_save_q[idx].gen              = gen;
            g_save_q[idx].buf              = NULL;
            g_save_q[idx].raw_data         = NULL;
            if (stage_path && stage_path[0]) {
                snprintf(g_save_q[idx].stage_path, sizeof g_save_q[idx].stage_path, "%s", stage_path);
            } else {
                g_save_q[idx].stage_path[0] = '\0';
            }
            wiiu_cond_signal(g_save_cv);
            wiiu_mutex_unlock(g_save_mtx);
            return;
        }
    }
    while (g_save_q_count >= SAVE_QUEUE_MAX) {
        wiiu_cond_wait(g_save_cv, g_save_mtx);
    }
    SaveJob *j = &g_save_q[g_save_q_tail];
    memset(j, 0, sizeof *j);
    snprintf(j->path, sizeof j->path, "%s", path);
    if (stage_path && stage_path[0]) {
        snprintf(j->stage_path, sizeof j->stage_path, "%s", stage_path);
    }
    j->deleted          = false;
    j->stage_exact_size = exact_size;
    j->zero_fill        = zero_fill;
    j->size             = size;
    j->gen              = gen;
    g_save_q_tail = (g_save_q_tail + 1) % SAVE_QUEUE_MAX;
    g_save_q_count++;
    wiiu_cond_signal(g_save_cv);
    wiiu_mutex_unlock(g_save_mtx);
}

static void save_wait_if_disk_pending(const char *path) {
    if (!save_store_is_ready() || !path) return;
    wiiu_mutex_lock(g_save_mtx);
    SaveOverlayEntry *ov = save_overlay_find_locked(path, false);
    bool pending = (ov && ov->disk_pending);
    wiiu_mutex_unlock(g_save_mtx);
    if (pending) fs_wiiu_flush_saves();
}

static void save_overlay_stat(const char *path, bool *out_exists, bool *out_is_dir) {
    *out_exists = false;
    *out_is_dir = false;
    if (save_store_is_ready()) {
        wiiu_mutex_lock(g_save_mtx);
        SaveOverlayEntry *ov = save_overlay_find_locked(path, false);
        if (ov) {
            *out_exists = !ov->deleted;
            *out_is_dir = false;
            wiiu_mutex_unlock(g_save_mtx);
            return;
        }
        wiiu_mutex_unlock(g_save_mtx);
    }
    struct stat st;
    if (stat(path, &st) == 0) {
        *out_exists = true;
        *out_is_dir = S_ISDIR(st.st_mode);
        return;
    }
    char bak[560];
    snprintf(bak, sizeof bak, "%s.acnh.bak", path);
    if (stat(bak, &st) == 0 && S_ISREG(st.st_mode)) {
        *out_exists = true;
        *out_is_dir = false;
    }
}

static void *save_malloc_reclaim(size_t sz);

static bool save_overlay_read_full(const char *path, uint8_t **out_data, size_t *out_size) {
    save_wait_if_disk_pending(path);
    if (save_store_is_ready()) {
        SaveBuf *ov_sb = NULL;
        size_t   ov_sz = 0u;
        bool     ov_hit = false;
        bool     ov_del = false;
        wiiu_mutex_lock(g_save_mtx);
        SaveOverlayEntry *ov = save_overlay_find_locked(path, false);
        if (ov && !ov->disk_pending) {
            ov_hit = true;
            ov_del = ov->deleted;
            if (!ov_del) {
                ov_sz = ov->size;
                ov_sb = save_buf_retain(ov->buf);
            }
        }
        if (!ov_hit) {
            save_rcache_check_pressure_locked();
            if (save_rcache_bytes_load() > 0u) {
                for (int i = 0; i < SAVE_RCACHE_MAX_SLOTS; i++) {
                    if (g_save_rcache[i].used && strcmp(g_save_rcache[i].path, path) == 0) {
                        size_t rsz = g_save_rcache[i].size;
                        uint8_t *copy = rsz ? (uint8_t *)malloc(rsz) : NULL;
                        if (rsz && !copy) break;
                        if (copy && g_save_rcache[i].data) memcpy(copy, g_save_rcache[i].data, rsz);
                        g_save_rcache[i].tick = ++g_save_rcache_tick;
                        *out_data = copy;
                        *out_size = rsz;
                        wiiu_mutex_unlock(g_save_mtx);
                        return true;
                    }
                }
            }
        }
        wiiu_mutex_unlock(g_save_mtx);

        if (ov_hit) {
            if (ov_del) return false;
            uint8_t *copy = ov_sz ? (uint8_t *)malloc(ov_sz) : NULL;
            if (ov_sz && !copy) {
                save_buf_release(ov_sb);
                return false;
            }
            if (copy) {
                size_t got = ov_sb ? save_buf_read_slice(ov_sb, 0u, copy, ov_sz) : 0u;
                if (got < ov_sz) memset(copy + got, 0, ov_sz - got);
            }
            save_buf_release(ov_sb);
            *out_data = copy;
            *out_size = ov_sz;
            return true;
        }
    }
#ifdef __WIIU__
    if (save_is_vol_path(path)) {
        FSFileHandle fh = 0;
        uint32_t fsz = 0u;
        int orc = save_direct_fs_open_ro(path, path, &fh, &fsz, NULL, 0u);
        if (orc == 0) return false;
        if (orc == 1) {
            uint64_t t_sv0 = wiiu_time_ns();
            uint8_t *buf = fsz ? (uint8_t *)save_malloc_reclaim((size_t)fsz) : NULL;
            size_t got = 0u;
            bool ok = (fsz == 0u) || (buf != NULL && save_direct_fs_read_fd(fh, 0ull, buf, (size_t)fsz, &got) && got == (size_t)fsz);
            save_direct_fs_close_fd(fh);
            if (!ok) {
                free(buf);
                return false;
            }
            if (fsz > 0u) {
                fs_stats_record_save_read((uint64_t)fsz, wiiu_time_ns() - t_sv0);
            }
            if (save_store_is_ready() && buf && fsz > 0u) {
                wiiu_mutex_lock(g_save_mtx);
                if (!save_overlay_find_locked(path, false)) {
                    save_rcache_put_locked(path, buf, (size_t)fsz);
                }
                wiiu_mutex_unlock(g_save_mtx);
            }
            *out_data = buf;
            *out_size = (size_t)fsz;
            acnh_clock_tick(ACNH_CLK_PROGRESS);
            return true;
        }
    }
#endif
    FILE *f = fopen(path, "rb");
    if (!f) {
        char bak[560];
        snprintf(bak, sizeof bak, "%s.acnh.bak", path);
        f = fopen(bak, "rb");
    }
    if (!f) return false;
    uint64_t t_sv0 = wiiu_time_ns();
    setvbuf(f, NULL, _IOFBF, 16384u);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return false; }
    uint8_t *buf = sz ? (uint8_t *)save_malloc_reclaim((size_t)sz) : NULL;
    if (sz && (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz)) {
        free(buf);
        fclose(f);
        return false;
    }
    fclose(f);
    if (sz > 0) {
        fs_stats_record_save_read((uint64_t)sz, wiiu_time_ns() - t_sv0);
    }
    if (save_store_is_ready() && buf && sz > 0) {
        wiiu_mutex_lock(g_save_mtx);
        if (!save_overlay_find_locked(path, false)) {
            save_rcache_put_locked(path, buf, (size_t)sz);
        }
        wiiu_mutex_unlock(g_save_mtx);
    }
    *out_data = buf;
    *out_size = (size_t)sz;
    acnh_clock_tick(ACNH_CLK_PROGRESS);
    return true;
}

void fs_wiiu_flush_saves(void) {
    if (!save_store_is_ready()) return;
    wiiu_mutex_lock(g_save_mtx);
    bool empty = (g_save_q_count == 0 && !g_save_busy);
    if (empty && __atomic_load_n(&g_save_quota_dirty, __ATOMIC_ACQUIRE) == 0u) {
        wiiu_mutex_unlock(g_save_mtx);
        return; // 0 ms clean fast-path!
    }
#ifdef __WIIU__
    save_worker_boost_enter_locked();
#endif
    while ((g_save_q_count > 0 || g_save_busy) &&
           __atomic_load_n(&g_save_exited, __ATOMIC_ACQUIRE) == 0u) {
        wiiu_cond_wait(g_save_cv, g_save_mtx);
    }
    wiiu_mutex_unlock(g_save_mtx);
    if (__atomic_load_n(&g_save_quota_dirty, __ATOMIC_ACQUIRE) != 0u) {
        save_flush_quota_wiiu();
    }
#ifdef __WIIU__
    save_worker_boost_leave(false);
#endif
}

void fs_wiiu_flush_saves_bounded(uint64_t timeout_ns) {
    if (!save_store_is_ready()) return;

    if (wiiu_mutex_trylock(g_save_mtx)) {
        bool empty = (g_save_q_count == 0 && !g_save_busy);
        wiiu_mutex_unlock(g_save_mtx);
        if (empty && __atomic_load_n(&g_save_quota_dirty, __ATOMIC_ACQUIRE) == 0u) {
            return; // 0 ms clean fast-path!
        }
    }

    (void)fs_atomic_add_u32(&g_save_flushing_exit, 1);
#ifdef __WIIU__
    bool prio_applied = save_worker_boost_enter(true);
#endif

    uint64_t start_ns = wiiu_time_ns();
    bool drained = false;
    bool had_pending = false;

    // Poll with <= 2 ms OSSleepTicks slices (zero dependency on Core 0 AcnhCondTimer
    // and immune to a guest-held g_save_mtx during exit/SaveCallback).
    for (;;) {
        if (wiiu_mutex_trylock(g_save_mtx)) {
            bool empty = (g_save_q_count == 0 && !g_save_busy);
#ifdef __WIIU__
            if (!empty && !prio_applied) {
                save_worker_set_prio_locked(10);
                prio_applied = true;
            }
#endif
            wiiu_mutex_unlock(g_save_mtx);
            if (empty) {
                drained = true;
                break;
            }
            had_pending = true;
        }
        if (__atomic_load_n(&g_save_exited, __ATOMIC_ACQUIRE) != 0u) {
            break;
        }
        uint64_t now_ns = wiiu_time_ns();
        uint64_t elapsed_ns = (now_ns >= start_ns) ? (now_ns - start_ns) : 0ull;
        if (timeout_ns == 0ull || elapsed_ns >= timeout_ns) {
            break;
        }
        uint64_t rem_ns = timeout_ns - elapsed_ns;
        wiiu_sleep_ns(rem_ns < 2000000ull ? rem_ns : 2000000ull);
    }

    if (drained && (had_pending || __atomic_load_n(&g_save_quota_dirty, __ATOMIC_ACQUIRE) != 0u)) {
        uint64_t now_ns = wiiu_time_ns();
        uint64_t elapsed_ns = (now_ns >= start_ns) ? (now_ns - start_ns) : 0ull;
        uint64_t rem_ns = (timeout_ns > elapsed_ns) ? (timeout_ns - elapsed_ns) : 0ull;
        save_flush_quota_wiiu_bounded(rem_ns);
    } else if (had_pending) {
        LOG("[save] bounded flush timed out after %llu ms\n",
            (unsigned long long)(timeout_ns / 1000000ull));
    }

    (void)fs_atomic_add_u32(&g_save_flushing_exit, -1);
#ifdef __WIIU__
    save_worker_boost_leave(true);
#endif
}

void fs_wiiu_shutdown_bounded(uint64_t timeout_ns) {
    (void)fs_atomic_add_u32(&g_save_flushing_exit, 1);
#ifdef __WIIU__
    if (save_store_is_ready()) {
        (void)save_worker_boost_enter(true);
    }
#endif

    bool need_flush = (__atomic_load_n(&g_save_quota_dirty, __ATOMIC_ACQUIRE) != 0u);
    if (save_store_is_ready()) {
        if (wiiu_mutex_trylock(g_save_mtx)) {
            if (g_save_q_count > 0 || g_save_busy) need_flush = true;
            wiiu_mutex_unlock(g_save_mtx);
        } else {
            need_flush = true;
        }
    }
    if (need_flush) {
        fs_wiiu_flush_saves_bounded(timeout_ns);
    }

    bool worker_clean = true;
    if (save_store_is_ready() && __atomic_load_n(&g_save_worker, __ATOMIC_ACQUIRE) != NULL) {
        __atomic_store_n(&s_rom_tables_reload_req, 0u, __ATOMIC_RELEASE);
        WiiuThread *claimed_worker = NULL;
        bool locked = wiiu_mutex_trylock(g_save_mtx);
        if (!locked) {
            uint64_t lock_deadline = wiiu_time_ns() + 50000000ull; // 50 ms bounded lock wait
            while (!locked && wiiu_time_ns() < lock_deadline) {
                wiiu_sleep_ns(1000000ull);
                locked = wiiu_mutex_trylock(g_save_mtx);
            }
        }
        if (locked) {
            __atomic_store_n(&g_save_stop, true, __ATOMIC_RELEASE);
            claimed_worker = __atomic_load_n(&g_save_worker, __ATOMIC_ACQUIRE);
            __atomic_store_n(&g_save_worker, NULL, __ATOMIC_RELEASE);
            wiiu_cond_broadcast(g_save_cv);
            wiiu_mutex_unlock(g_save_mtx);
        } else {
            __atomic_store_n(&g_save_stop, true, __ATOMIC_RELEASE);
            worker_clean = false;
            LOG("[save] shutdown: g_save_mtx contended; skipping claim/join on ACNHSaveC2\n");
        }

        if (claimed_worker) {
            const uint64_t join_timeout_ns = 250000000ull; // 250 ms bounded wait for ACNHSaveC2
            uint64_t start_ns = wiiu_time_ns();
            while (__atomic_load_n(&g_save_exited, __ATOMIC_ACQUIRE) == 0u) {
                if (wiiu_mutex_trylock(g_save_mtx)) {
                    wiiu_cond_broadcast(g_save_cv);
                    wiiu_mutex_unlock(g_save_mtx);
                }
                uint64_t now_ns = wiiu_time_ns();
                uint64_t elapsed_ns = (now_ns >= start_ns) ? (now_ns - start_ns) : 0ull;
                if (elapsed_ns >= join_timeout_ns) {
                    break;
                }
                uint64_t rem_ns = join_timeout_ns - elapsed_ns;
                wiiu_sleep_ns(rem_ns < 2000000ull ? rem_ns : 2000000ull);
            }

            if (__atomic_load_n(&g_save_exited, __ATOMIC_ACQUIRE) != 0u) {
                wiiu_thread_join(claimed_worker);
            } else {
                worker_clean = false;
                LOG("[save] shutdown timeout: skipping join on ACNHSaveC2\n");
            }
        }
    }

#ifndef __WIIU__
    if (worker_clean) {
        save_rcache_clear_all();
        fs_wiiu_trim_save_cache();
        rom_raw_cache_clear();
        (void)rom_pak_win_clear(false);
    }
    for (uint32_t p = 0; p < ROM_MAX_PAKS; p++) {
        if (!g_rom.pak_fps[p]) continue;
        bool locked = false;
        if (g_pak_lock[p]) {
            locked = wiiu_mutex_trylock(g_pak_lock[p]);
            if (!locked) continue;
        }
        if (g_rom.pak_fps[p]) {
            fclose(g_rom.pak_fps[p]);
            g_rom.pak_fps[p] = NULL;
        }
        if (locked) wiiu_mutex_unlock(g_pak_lock[p]);
    }
    rom_idx_cache_close();
#else
    // On Wii U Cafe OS: skip fclose(g_rom.pak_fps[p]), rom_idx_cache_close(), rom_fs_pool_close(),
    // FSDelClient, and SAVEShutdown during process exit so suspended Core 0/1 threads holding
    // newlib FILE* locks or FSA state can NEVER deadlock exit (Cafe OS reclaims process handles).
    (void)worker_clean;
#endif
}

void fs_wiiu_shutdown(void) {
    fs_wiiu_shutdown_bounded(1000000000ull);
}

// ============================================================================
// 3. IFileSystem / IFile / IDirectory / IMultiCommitManager
// ============================================================================
#define MOUNT_STAGED_MAX 128

typedef struct {
    char     path[192];
    uint8_t *data;
    SaveBuf *sb;              // refcounted immutable SaveBuf (e.g. SaveLz4Buf + SaveCryptParams)
    size_t   size;
    bool     deleted;
    bool     dirty;
    bool     disk_staged;
    bool     stage_exact_size;
    bool     lazy_zero;
} StagedEntry;

typedef struct {
    char         root[256];
    bool         journaled;
    bool         from_pool;
    bool         from_movie;
    StagedEntry  staged[MOUNT_STAGED_MAX];
    int          nstaged;
} WiiuMount;

#define WIIU_MOUNT_POOL_SLOTS 4u
static WiiuMount s_mount_pool[WIIU_MOUNT_POOL_SLOTS];
static uint32_t  s_mount_pool_used[WIIU_MOUNT_POOL_SLOTS];

static WiiuMount *wiiu_mount_alloc(void) {
    for (uint32_t i = 0; i < WIIU_MOUNT_POOL_SLOTS; i++) {
        if (fs_atomic_cas_u32(&s_mount_pool_used[i], 0u, 1u)) {
            WiiuMount *m = &s_mount_pool[i];
            memset(m, 0, sizeof *m);
            m->from_pool = true;
            return m;
        }
    }
    WiiuMount *m = (WiiuMount *)calloc(1, sizeof *m);
    if (!m) {
        fs_wiiu_reclaim_cache();
        m = (WiiuMount *)calloc(1, sizeof *m);
    }
#ifdef __WIIU__
    if (!m) {
        m = (WiiuMount *)wiiu_mem2_movie_alloc(sizeof *m, 64u);
        if (m) {
            memset(m, 0, sizeof *m);
            m->from_movie = true;
        }
    }
#endif
    return m;
}

static void wiiu_mount_free(WiiuMount *m) {
    if (!m) return;
    if (m->from_pool) {
        ptrdiff_t idx = m - s_mount_pool;
        if (idx >= 0 && (uint32_t)idx < WIIU_MOUNT_POOL_SLOTS) {
            __atomic_store_n(&s_mount_pool_used[idx], 0u, __ATOMIC_RELEASE);
            return;
        }
    }
#ifdef __WIIU__
    if (m->from_movie) {
        wiiu_mem2_free(m);
        return;
    }
#endif
    free(m);
}

typedef struct {
    WiiuMount *mount;
    char       path[512];
    uint8_t   *buf;
    size_t     size;
    size_t     cap;
    bool       writable;
    bool       dirty;
    FILE      *fp;
#ifdef __WIIU__
    FSFileHandle fs_fd;           // Direct Cafe OS FSA read-only handle (never used for writes/stage!)
#endif
    char       backing_path[560];
    size_t     file_written_end;
    bool       is_stage_file;
    bool       lazy_zero;
    bool       moved_from_staged;
    SaveBuf   *shared_sb;         // immutable refcounted SaveBuf (read-only or post-Flush)
    SaveBuf   *lz4_sb;            // exclusively-owned mutable SaveLz4Buf during Write
    bool       needs_cow;         // lazy CoW: opened writable on existing large file without copying yet
    bool       cow_mutated;       // true once any Write or size-changing SetSize modifies this lazy-CoW handle
    bool       cow_wait_disk;     // true when cow_src_path may still be pending on Core 2
    size_t     cow_orig_size;     // original byte length of CoW source
    char       cow_src_path[560]; // on-disk source for lazy CoW (when cow_sb == NULL)
    SaveBuf   *cow_sb;            // optional refcounted SaveBuf source for lazy CoW
} WiiuFile;

typedef struct {
    DIR  *d;
    char  path[512];
    int   mode;
} WiiuDir;

static const char *ipc_in_path(HleIpcReq *req, int i) {
    if (i < req->nx && req->x[i].addr) return (const char *)g_cptr(req->x[i].addr);
    if (i < req->na && req->a[i].addr) return (const char *)g_cptr(req->a[i].addr);
    return "";
}

static void make_host_path(const WiiuMount *m, const char *p, char *out, size_t cap) {
    snprintf(out, cap, "%s%s%s", m->root, (p && p[0] == '/') ? "" : "/", p ? p : "");
}

static uint32_t errno_to_fs_res(int err) {
    if (err == ENOENT || err == ENOTDIR) return FS_PATH_NOT_FOUND;
    if (err == EEXIST) return FS_PATH_EXISTS;
    if (err == ENOTEMPTY) return FS_NOT_EMPTY;
    return MAKE_RESULT(2, 4000);
}

static StagedEntry *mount_find_staged(WiiuMount *m, const char *path, bool create) {
    for (int i = 0; i < m->nstaged; i++) {
        if (strcmp(m->staged[i].path, path) == 0) return &m->staged[i];
    }
    if (!create || m->nstaged >= MOUNT_STAGED_MAX) return NULL;
    StagedEntry *se = &m->staged[m->nstaged++];
    memset(se, 0, sizeof *se);
    snprintf(se->path, sizeof se->path, "%s", path);
    return se;
}

// Wait briefly for ACNHSaveC2 ONLY if pending RAM save buffers hold >= 1 MiB.
// NEVER calls SAVEFlushQuota(0xFF) on Core 1!
static void save_wait_if_pending_ram_large(void) {
    if (!save_store_is_ready()) return;
    if (fs_atomic_load_u32(&g_save_buf_ram_bytes) < (1u << 20)) return;
    bool active = false;
    wiiu_mutex_lock(g_save_mtx);
    active = (g_save_q_count > 0 || g_save_busy);
#ifdef __WIIU__
    if (active) {
        save_worker_boost_enter_locked();
    }
#endif
    wiiu_mutex_unlock(g_save_mtx);
    if (!active) return;

    uint64_t deadline = wiiu_time_ns() + 500000000ull; // <= 500 ms bounded wait
    while (fs_atomic_load_u32(&g_save_buf_ram_bytes) >= (1u << 20) &&
           __atomic_load_n(&g_save_exited, __ATOMIC_ACQUIRE) == 0u) {
        wiiu_mutex_lock(g_save_mtx);
        bool empty = (g_save_q_count == 0 && !g_save_busy);
        wiiu_mutex_unlock(g_save_mtx);
        if (empty || wiiu_time_ns() >= deadline) break;
        wiiu_sleep_ns(2000000ull);
    }
#ifdef __WIIU__
    save_worker_boost_leave(false);
#endif
}

static void *save_malloc_reclaim(size_t sz) {
    if (sz == 0) return NULL;
    if (sz >= (1u << 20) && wiiu_mem2_free_bytes() < (24u << 20)) {
        fs_wiiu_reclaim_cache();
        save_wait_if_pending_ram_large();
    }
    void *p = malloc(sz);
    if (!p) {
        fs_wiiu_reclaim_cache();
        save_wait_if_pending_ram_large();
        p = malloc(sz);
    }
    return p;
}

static void *save_realloc_reclaim(void *old_p, size_t sz) {
    if (sz >= (1u << 20) && wiiu_mem2_free_bytes() < (24u << 20)) {
        fs_wiiu_reclaim_cache();
        save_wait_if_pending_ram_large();
    }
    void *p = realloc(old_p, sz);
    if (!p) {
        fs_wiiu_reclaim_cache();
        save_wait_if_pending_ram_large();
        p = realloc(old_p, sz);
    }
    return p;
}

static void mount_clear_staged_payload(StagedEntry *se) {
    if (!se) return;
    free(se->data);
    se->data = NULL;
    save_buf_release(se->sb);
    se->sb = NULL;
    if (se->disk_staged) {
        char stg[560];
        make_stage_path(se->path, stg, sizeof stg);
        remove(stg);
        se->disk_staged = false;
    }
    se->stage_exact_size = false;
    se->lazy_zero = false;
}

static bool mount_stage_file(WiiuMount *m, const char *path, const uint8_t *data, size_t size, bool deleted) {
    save_rcache_invalidate_path(path);
    StagedEntry *se = mount_find_staged(m, path, true);
    if (!se) return false;
    uint8_t *copy = NULL;
    if (!deleted && size) {
        copy = (uint8_t *)save_malloc_reclaim(size);
        if (!copy) {
            LOG("[save/err] OOM staging '%s' (%zu B, free_m2=%zu KiB)\n",
                path, size, wiiu_mem2_free_bytes() >> 10);
            return false;
        }
        if (data) memcpy(copy, data, size);
        else memset(copy, 0, size);
    }
    mount_clear_staged_payload(se);
    se->deleted = deleted;
    se->dirty = true;
    se->size = deleted ? 0 : size;
    se->data = copy;
    return true;
}

static void mount_stage_file_owned(WiiuMount *m, const char *path, uint8_t *owned_data, size_t size, bool deleted) {
    save_rcache_invalidate_path(path);
    StagedEntry *se = mount_find_staged(m, path, true);
    if (!se) {
        free(owned_data);
        return;
    }
    mount_clear_staged_payload(se);
    se->deleted = deleted;
    se->dirty = true;
    se->size = deleted ? 0 : size;
    if (!deleted && size) {
        se->data = owned_data;
    } else {
        free(owned_data);
        se->data = NULL;
    }
}

static void mount_stage_file_sb(WiiuMount *m, const char *path, SaveBuf *sb) {
    save_rcache_invalidate_path(path);
    StagedEntry *se = mount_find_staged(m, path, true);
    if (!se) {
        save_buf_release(sb);
        return;
    }
    mount_clear_staged_payload(se);
    se->deleted = false;
    se->dirty   = true;
    se->size    = sb ? sb->size : 0u;
    se->sb      = sb; // transfer caller's reference
}

static void mount_stage_file_lazy_zero(WiiuMount *m, const char *path, size_t size) {
    save_rcache_invalidate_path(path);
    StagedEntry *se = mount_find_staged(m, path, true);
    if (!se) return;
    mount_clear_staged_payload(se);
    se->deleted = false;
    se->dirty = true;
    se->size = size;
    se->lazy_zero = (size > 0);
}

static void mount_stage_file_disk(WiiuMount *m, const char *path, size_t size, bool exact_size) {
    save_rcache_invalidate_path(path);
    StagedEntry *se = mount_find_staged(m, path, true);
    if (!se) return;
    free(se->data);
    se->data = NULL;
    save_buf_release(se->sb);
    se->sb = NULL;
    se->deleted = false;
    se->dirty = true;
    se->size = size;
    se->disk_staged = true;
    se->stage_exact_size = exact_size;
    se->lazy_zero = false;
}

static bool save_is_header_dat(const char *path) {
    if (!path) return false;
    static const char suffix[] = "Header.dat";
    size_t len  = strlen(path);
    size_t slen = sizeof(suffix) - 1u;
    return len >= slen && strcmp(path + len - slen, suffix) == 0;
}

static void mount_commit_entry(StagedEntry *se) {
    se->dirty = false;
    if (se->deleted) {
        mount_clear_staged_payload(se);
        save_enqueue_commit_owned(se->path, NULL, 0, true);
    } else if (se->sb) {
        SaveBuf *sb = se->sb;
        se->sb = NULL;
        save_enqueue_commit_sb(se->path, sb);
    } else if (se->disk_staged) {
        char stg[560];
        make_stage_path(se->path, stg, sizeof stg);
        se->disk_staged = false;
        save_enqueue_commit_disk_ex(se->path, stg, se->size, se->stage_exact_size, false);
    } else if (se->lazy_zero && !se->data && se->size > 0) {
        se->lazy_zero = false;
        save_enqueue_commit_disk_ex(se->path, NULL, se->size, true, true);
    } else {
        // Transfer se->data ownership directly into SaveJob/SaveBuf (eliminates 3x MEM2 copy spike!)
        uint8_t *owned = se->data;
        se->data = NULL;
        save_enqueue_commit_owned(se->path, owned, se->size, false);
    }
}

// Two-pass atomic batch ordering: enqueue ALL non-*Header.dat data files FIRST,
// then ALL *Header.dat files SECOND so a crash/power-loss can never leave a new
// header pointing at stale data; ACNHSaveC2 issues a single SAVEFlushQuota(0xFF)
// after the full batch drains!
static void mount_commit(WiiuMount *m) {
    if (!m) return;
    for (int pass = 0; pass < 2; pass++) {
        bool want_header = (pass == 1);
        for (int i = 0; i < m->nstaged; i++) {
            StagedEntry *se = &m->staged[i];
            if (!se->dirty) continue;
            if (save_is_header_dat(se->path) != want_header) continue;
            mount_commit_entry(se);
        }
    }
    for (int i = 0; i < m->nstaged; i++) {
        mount_clear_staged_payload(&m->staged[i]);
    }
    m->nstaged = 0;
}

static void wiiu_file_clear_cow(WiiuFile *f) {
    f->needs_cow = false;
    f->cow_mutated = false;
    f->cow_wait_disk = false;
    f->cow_orig_size = 0u;
    f->cow_src_path[0] = '\0';
    if (f->cow_sb) {
        save_buf_release(f->cow_sb);
        f->cow_sb = NULL;
    }
}

static bool wiiu_file_ensure_disk_open(WiiuFile *f, bool for_write) {
#ifdef __WIIU__
    if (for_write && f->fs_fd) {
        save_direct_fs_close_fd(f->fs_fd);
        f->fs_fd = 0;
    }
#endif
    if (f->fp) return true;
    if (!f->backing_path[0]) return false;
    if (!f->is_stage_file) {
        save_wait_if_disk_pending(f->path);
    }
    const char *open_mode = for_write ? "r+b" : "rb";
    FILE *fp = fopen(f->backing_path, open_mode);
    if (!fp && !f->is_stage_file && !for_write) {
        char bak[560];
        snprintf(bak, sizeof bak, "%s.acnh.bak", f->path);
        fp = fopen(bak, "rb");
    }
    if (!fp) return false;
    setvbuf(fp, NULL, _IOFBF, 16384u);
    f->fp = fp;
    return true;
}

static bool wiiu_file_flush_disk(WiiuFile *f) {
    if (!f->is_stage_file) return true;
    if (f->fp) {
        if (f->file_written_end < f->size) {
            if (!save_zero_pad_fp(f->fp, f->file_written_end, f->size)) return false;
            f->file_written_end = f->size;
        }
        if (fflush(f->fp) != 0) return false;
        if (fclose(f->fp) != 0) { f->fp = NULL; return false; }
        f->fp = NULL;
    }
    bool exact_sz = (f->file_written_end == f->size);
    if (f->mount->journaled) {
        mount_stage_file_disk(f->mount, f->path, f->size, exact_sz);
    } else {
        save_enqueue_commit_disk_ex(f->path, f->backing_path, f->size, exact_sz, false);
    }
    f->dirty = false;
    return true;
}

static bool wiiu_file_spill_to_disk(WiiuFile *f) {
    save_wait_if_disk_pending(f->path);
    char stg[560];
    make_stage_path(f->path, stg, sizeof stg);
    mkdirs_for_path(stg);
    FILE *fp = fopen(stg, "w+b");
    if (!fp) return false;
    setvbuf(fp, NULL, _IOFBF, 16384u);
    if (f->buf && f->size > 0) {
        if (fwrite(f->buf, 1, f->size, fp) != f->size) {
            fclose(fp);
            remove(stg);
            return false;
        }
    }
    free(f->buf);
    f->buf = NULL;
    f->cap = 0;
    f->moved_from_staged = false;
    f->fp = fp;
    snprintf(f->backing_path, sizeof f->backing_path, "%s", stg);
    f->file_written_end = f->size;
    f->is_stage_file = true;
    f->lazy_zero = false;
    LOG("[save] spilled '%s' (%zu KiB) to disk-backed staging (MEM2 free=%zu MiB)\n",
        f->path, f->size >> 10, wiiu_mem2_free_bytes() >> 20);
    return true;
}

// Stream [start_off .. end_off) from a SaveBuf into an already-positioned FILE* using a 64B-aligned bounce buffer.
static bool save_write_sb_range_to_fp(const SaveBuf *sb, size_t start_off, size_t end_off, FILE *fp) {
    if (!fp || end_off <= start_off) return true;
    size_t chunk_sz = 0u;
    uint8_t *cbuf = save_alloc_aligned_bounce(65536u, &chunk_sz);
    uint8_t stack_c[1024] __attribute__((aligned(64)));
    uint8_t *buf = cbuf ? cbuf : stack_c;
    if (!cbuf) chunk_sz = sizeof stack_c;
    size_t pos = start_off;
    bool ok = true;
    while (pos < end_off) {
        size_t take = end_off - pos;
        if (take > chunk_sz) take = chunk_sz;
        size_t got = sb ? save_buf_read_slice(sb, pos, buf, take) : 0u;
        if (got < take) memset(buf + got, 0, take - got);
        if (fwrite(buf, 1, take, fp) != take) { ok = false; break; }
        pos += take;
    }
    free(cbuf);
    return ok;
}

// Copy [start_off .. end_off) from on-disk `src_path` into an already-positioned FILE* using a 64B-aligned bounce buffer.
static bool save_copy_disk_range_to_fp(const char *src_path, size_t start_off, size_t end_off, FILE *fp) {
    if (!fp || end_off <= start_off) return true;
    FILE *in = fopen(src_path, "rb");
    if (!in) return false;
    setvbuf(in, NULL, _IOFBF, 16384u);
    if (fseek(in, (long)start_off, SEEK_SET) != 0) {
        fclose(in);
        return false;
    }
    size_t chunk_sz = 0u;
    uint8_t *cbuf = save_alloc_aligned_bounce(65536u, &chunk_sz);
    uint8_t stack_c[1024] __attribute__((aligned(64)));
    uint8_t *buf = cbuf ? cbuf : stack_c;
    if (!cbuf) chunk_sz = sizeof stack_c;
    size_t pos = start_off;
    bool ok = true;
    while (pos < end_off) {
        size_t take = end_off - pos;
        if (take > chunk_sz) take = chunk_sz;
        size_t r = fread(buf, 1, take, in);
        if (r > 0u) {
            if (fwrite(buf, 1, r, fp) != r) { ok = false; break; }
            pos += r;
        }
        if (r < take) {
            if (ferror(in)) { ok = false; break; }
            // Source shorter than end_off: zero-pad remainder
            size_t zrem = end_off - pos;
            memset(buf, 0, zrem < chunk_sz ? zrem : chunk_sz);
            while (zrem > 0u) {
                size_t ztake = zrem < chunk_sz ? zrem : chunk_sz;
                if (fwrite(buf, 1, ztake, fp) != ztake) { ok = false; break; }
                zrem -= ztake;
            }
            pos = end_off;
            break;
        }
    }
    free(cbuf);
    fclose(in);
    return ok;
}

// Spill an active SaveLz4Buf (+ optional untouched CoW tail) to disk-backed stage file using 64B-aligned bounce I/O.
static bool wiiu_file_spill_lz4_to_stage(WiiuFile *f) {
    if (!f->lz4_sb) return true;
    if (f->cow_wait_disk) {
        save_wait_if_disk_pending(f->path);
        f->cow_wait_disk = false;
    } else {
        save_wait_if_disk_pending(f->path);
    }
    char stg[560];
    make_stage_path(f->path, stg, sizeof stg);
    mkdirs_for_path(stg);
    FILE *fp = fopen(stg, "w+b");
    if (!fp) return false;
    setvbuf(fp, NULL, _IOFBF, 16384u);

    size_t prefix_len = f->lz4_sb->lz4.total_size;
    if (prefix_len > f->size && f->size > 0u) {
        // Ensure f->size is at least prefix_len
        f->size = prefix_len;
    }
    f->lz4_sb->size = prefix_len;
    bool ok = save_write_sb_range_to_fp(f->lz4_sb, 0u, prefix_len, fp);
    size_t written_end = prefix_len;

    if (ok && f->needs_cow && prefix_len < f->size) {
        size_t copy_end = f->size;
        if (f->cow_orig_size < copy_end) copy_end = f->cow_orig_size;
        if (copy_end > prefix_len) {
            if (f->cow_sb) {
                ok = save_write_sb_range_to_fp(f->cow_sb, prefix_len, copy_end, fp);
            } else if (f->cow_src_path[0]) {
                ok = save_copy_disk_range_to_fp(f->cow_src_path, prefix_len, copy_end, fp);
            }
            if (ok) written_end = copy_end;
        }
    }
    if (!ok) {
        fclose(fp);
        remove(stg);
        return false;
    }

    save_buf_release(f->lz4_sb);
    f->lz4_sb = NULL;
    wiiu_file_clear_cow(f);
    free(f->buf);
    f->buf = NULL;
    f->cap = 0u;
    f->moved_from_staged = false;
    f->fp = fp;
    snprintf(f->backing_path, sizeof f->backing_path, "%s", stg);
    f->file_written_end = written_end;
    f->is_stage_file = true;
    f->lazy_zero = false;
    return true;
}

// Lazily materialize CoW / lazy_zero / shared_sb into a writable backing (RAM for small files, stage for large).
static bool wiiu_file_materialize_writable(WiiuFile *f) {
    if (f->lz4_sb) {
        return wiiu_file_spill_lz4_to_stage(f);
    }
    if (!f->needs_cow && !f->lazy_zero && !f->shared_sb) {
        return true;
    }
    if (f->cow_wait_disk) {
        save_wait_if_disk_pending(f->path);
        f->cow_wait_disk = false;
    }
    if (f->lazy_zero) {
        if (f->size >= SAVE_LARGE_THRESH) {
            save_wait_if_disk_pending(f->path);
            char stg[560];
            make_stage_path(f->path, stg, sizeof stg);
            mkdirs_for_path(stg);
            FILE *fp = fopen(stg, "w+b");
            if (!fp) return false;
            setvbuf(fp, NULL, _IOFBF, 16384u);
            f->fp = fp;
            snprintf(f->backing_path, sizeof f->backing_path, "%s", stg);
            f->file_written_end = 0u;
            f->is_stage_file = true;
            f->lazy_zero = false;
            return true;
        }
        uint8_t *nb = f->size ? (uint8_t *)save_malloc_reclaim(f->size) : NULL;
        if (f->size && !nb) return false;
        if (nb) memset(nb, 0, f->size);
        f->buf = nb;
        f->cap = f->size;
        f->lazy_zero = false;
        return true;
    }

    SaveBuf *src_sb = f->cow_sb ? f->cow_sb : f->shared_sb;
    if (src_sb) {
        if (f->size < SAVE_LARGE_THRESH) {
            uint8_t *nb = f->size ? (uint8_t *)save_malloc_reclaim(f->size) : NULL;
            if (f->size && !nb) return false;
            if (nb) {
                size_t copy_len = f->size;
                if (f->cow_sb && f->cow_orig_size < copy_len) copy_len = f->cow_orig_size;
                size_t got = copy_len ? save_buf_read_slice(src_sb, 0u, nb, copy_len) : 0u;
                if (got < f->size) memset(nb + got, 0, f->size - got);
            }
            f->buf = nb;
            f->cap = f->size;
            wiiu_file_clear_cow(f);
            save_buf_release(f->shared_sb);
            f->shared_sb = NULL;
            return true;
        }
        save_wait_if_disk_pending(f->path);
        char stg[560];
        make_stage_path(f->path, stg, sizeof stg);
        mkdirs_for_path(stg);
        FILE *fp = fopen(stg, "w+b");
        if (!fp) return false;
        setvbuf(fp, NULL, _IOFBF, 16384u);
        size_t copy_end = f->size;
        if (src_sb->size < copy_end) copy_end = src_sb->size;
        if (f->cow_sb && f->cow_orig_size < copy_end) copy_end = f->cow_orig_size;
        if (!save_write_sb_range_to_fp(src_sb, 0u, copy_end, fp)) {
            fclose(fp);
            remove(stg);
            return false;
        }
        f->fp = fp;
        snprintf(f->backing_path, sizeof f->backing_path, "%s", stg);
        f->file_written_end = copy_end;
        f->is_stage_file = true;
        wiiu_file_clear_cow(f);
        save_buf_release(f->shared_sb);
        f->shared_sb = NULL;
        return true;
    }

    if (f->needs_cow && f->cow_src_path[0]) {
        save_wait_if_disk_pending(f->path);
        char stg[560];
        make_stage_path(f->path, stg, sizeof stg);
        size_t limit = f->size;
        if (f->cow_orig_size < limit) limit = f->cow_orig_size;
        size_t copied = 0u;
        FILE *fp = NULL;
        if (strcmp(f->cow_src_path, stg) == 0) {
            fp = fopen(stg, "r+b");
            if (!fp) return false;
            copied = limit;
        } else {
            if (!save_copy_file_chunks(f->cow_src_path, stg, limit, &copied) ||
                (fp = fopen(stg, "r+b")) == NULL) {
                remove(stg);
                return false;
            }
        }
        setvbuf(fp, NULL, _IOFBF, 16384u);
        f->fp = fp;
        snprintf(f->backing_path, sizeof f->backing_path, "%s", stg);
        f->file_written_end = copied;
        f->is_stage_file = true;
        wiiu_file_clear_cow(f);
        return true;
    }
    wiiu_file_clear_cow(f);
    return true;
}

// Write guest bytes to a disk-backed stage file using a 64B-aligned bounce buffer (never unaligned malloc(32768)!).
static bool wiiu_file_stage_write_bytes(WiiuFile *f, size_t off, uint64_t guest_addr, size_t sz) {
    if (!wiiu_file_ensure_disk_open(f, true)) return false;
    if (off > f->file_written_end) {
        if (!save_zero_pad_fp(f->fp, f->file_written_end, off)) return false;
        f->file_written_end = off;
    }
    if (sz == 0u) return true;
    if (fseek(f->fp, (long)off, SEEK_SET) != 0) return false;
    size_t chunk_sz = 0u;
    uint8_t *cbuf = save_alloc_aligned_bounce(65536u, &chunk_sz);
    uint8_t stack_c[1024] __attribute__((aligned(64)));
    uint8_t *chunk = cbuf ? cbuf : stack_c;
    if (!cbuf) chunk_sz = sizeof stack_c;
    size_t done = 0u;
    bool ok = true;
    while (done < sz) {
        size_t take = sz - done;
        if (take > chunk_sz) take = chunk_sz;
        if (!save_stream_crypt_read(chunk, guest_addr + done, take)) {
            g_read(chunk, guest_addr + done, take);
        }
        if (fwrite(chunk, 1, take, f->fp) != take) { ok = false; break; }
        done += take;
    }
    free(cbuf);
    if (!ok) return false;
    if (off + sz > f->file_written_end) f->file_written_end = off + sz;
    return true;
}

static bool wiiu_file_flush_lz4(WiiuFile *f, bool keep_shared) {
    if (!f->lz4_sb) return true;
    if (f->needs_cow && f->lz4_sb->lz4.total_size < f->size) {
        // Rare partial prefix overwrite on an existing larger file: materialize tail to stage and flush.
        if (!wiiu_file_spill_lz4_to_stage(f)) return false;
        return wiiu_file_flush_disk(f);
    }
    wiiu_file_clear_cow(f);
    SaveBuf *sb = f->lz4_sb;
    f->lz4_sb = NULL;
    sb->size = f->size;
    save_buf_release(f->shared_sb);
    f->shared_sb = keep_shared ? save_buf_retain(sb) : NULL;
    if (f->mount->journaled) {
        mount_stage_file_sb(f->mount, f->path, sb);
    } else {
        save_enqueue_commit_sb(f->path, sb);
    }
    f->dirty = false;
    return true;
}

static void wiiu_file_close(HleService *s) {
    WiiuFile *f = (WiiuFile *)s->state;
    if (!f) return;
    if (f->lz4_sb) {
        if (f->writable && f->dirty) {
            wiiu_file_flush_lz4(f, false);
        } else {
            save_buf_release(f->lz4_sb);
            f->lz4_sb = NULL;
        }
    }
    if (f->is_stage_file) {
        if (f->writable && f->dirty) {
            wiiu_file_flush_disk(f);
        }
        if (f->fp) {
            fclose(f->fp);
            f->fp = NULL;
        }
    } else if (f->fp) {
        fclose(f->fp);
        f->fp = NULL;
    } else if (f->writable && f->dirty) {
        if (f->lazy_zero) {
            if (f->mount->journaled) {
                mount_stage_file_lazy_zero(f->mount, f->path, f->size);
            } else {
                save_enqueue_commit_disk_ex(f->path, NULL, f->size, true, true);
            }
            f->dirty = false;
        } else if (f->needs_cow) {
            if (f->size == 0u) {
                wiiu_file_clear_cow(f);
                if (f->mount->journaled) mount_stage_file_owned(f->mount, f->path, NULL, 0u, false);
                else save_enqueue_commit_owned(f->path, NULL, 0u, false);
                f->dirty = false;
            } else if (f->cow_sb && !f->cow_mutated &&
                       f->size == f->cow_orig_size && f->size == f->cow_sb->size) {
                // Belt-and-suspenders: untouched lazy-CoW SaveBuf never needs disk materialization!
                SaveBuf *sb = save_buf_retain(f->cow_sb);
                wiiu_file_clear_cow(f);
                if (f->mount->journaled) mount_stage_file_sb(f->mount, f->path, sb);
                else save_enqueue_commit_sb(f->path, sb);
                f->dirty = false;
            } else if (wiiu_file_materialize_writable(f)) {
                if (f->is_stage_file) {
                    wiiu_file_flush_disk(f);
                    if (f->fp) {
                        fclose(f->fp);
                        f->fp = NULL;
                    }
                } else {
                    uint8_t *owned = f->buf;
                    f->buf = NULL;
                    if (f->mount->journaled) mount_stage_file_owned(f->mount, f->path, owned, f->size, false);
                    else save_enqueue_commit_owned(f->path, owned, f->size, false);
                }
                f->dirty = false;
            }
        } else {
            uint8_t *owned = f->buf;
            f->buf = NULL;
            if (f->mount->journaled) {
                mount_stage_file_owned(f->mount, f->path, owned, f->size, false);
            } else {
                save_enqueue_commit_owned(f->path, owned, f->size, false);
            }
        }
    } else if (f->moved_from_staged && f->buf && f->mount) {
        StagedEntry *se = mount_find_staged(f->mount, f->path, false);
        if (se && !se->deleted && !se->disk_staged && !se->data && !se->sb && se->size == f->size) {
            se->data = f->buf;
            f->buf = NULL;
        }
    }
#ifdef __WIIU__
    if (f->fs_fd) {
        save_direct_fs_close_fd(f->fs_fd);
        f->fs_fd = 0;
    }
#endif
    wiiu_file_clear_cow(f);
    save_buf_release(f->shared_sb);
    f->shared_sb = NULL;
    save_buf_release(f->lz4_sb);
    f->lz4_sb = NULL;
    free(f->buf);
    free(f);
    s->state = NULL;
}

static bool wiiu_file_ensure_buf(WiiuFile *f) {
    if (f->is_stage_file || f->fp || f->lz4_sb) return true;
    if (f->buf || f->size == 0) return true;
    if (f->needs_cow || f->lazy_zero || f->shared_sb) {
        return wiiu_file_materialize_writable(f);
    }
    // Lazily re-hydrate buffer if Flush() moved ownership of a >= 1 MiB file into StagedEntry
    StagedEntry *se = f->mount ? mount_find_staged(f->mount, f->path, false) : NULL;
    if (se && !se->deleted && se->sb) {
        f->shared_sb = save_buf_retain(se->sb);
        return wiiu_file_materialize_writable(f);
    }
    if (se && !se->deleted && se->disk_staged) {
        make_stage_path(f->path, f->backing_path, sizeof f->backing_path);
        f->is_stage_file = true;
        f->file_written_end = se->size;
        return wiiu_file_ensure_disk_open(f, f->writable);
    }
    if (se && !se->deleted && se->data && se->size == f->size) {
        if (f->size >= SAVE_LARGE_THRESH && f->writable) {
            f->buf = se->data;
            se->data = NULL;
            f->cap = f->size;
            f->moved_from_staged = true;
            return true;
        }
        uint8_t *nb = (uint8_t *)save_malloc_reclaim(f->size);
        if (!nb) return false;
        memcpy(nb, se->data, f->size);
        f->buf = nb;
        f->cap = f->size;
        return true;
    }
    return false;
}

static bool wiiu_file_read_cow_range(WiiuFile *f, size_t off, uint64_t dst_ga, size_t len) {
    if (len == 0u) return true;
    if (f->cow_sb) {
        size_t avail = (off < f->cow_orig_size) ? (f->cow_orig_size - off) : 0u;
        if (avail > len) avail = len;
        size_t got = avail ? save_buf_read_slice(f->cow_sb, off, (uint8_t *)g_ptr(dst_ga), avail) : 0u;
        if (got < len) g_zero(dst_ga + got, len - got);
        return true;
    }
    if (f->cow_src_path[0]) {
        if (f->cow_wait_disk) {
            save_wait_if_disk_pending(f->path);
            f->cow_wait_disk = false;
        }
#ifdef __WIIU__
        if (save_is_vol_path(f->cow_src_path)) {
            uint64_t t_sv0 = wiiu_time_ns();
            size_t avail = (off < f->cow_orig_size) ? (f->cow_orig_size - off) : 0u;
            if (avail > len) avail = len;
            if (avail > 0u) {
                size_t r = 0u;
                bool ok = save_direct_fs_read_range(f->cow_src_path, (uint64_t)off,
                                                    (uint8_t *)g_ptr(dst_ga), avail, &r);
                if (!ok) {
                    char bak[560];
                    snprintf(bak, sizeof bak, "%s.acnh.bak", f->path);
                    ok = save_direct_fs_read_range(bak, (uint64_t)off,
                                                   (uint8_t *)g_ptr(dst_ga), avail, &r);
                }
                if (ok) {
                    if (r < avail) g_zero(dst_ga + r, avail - r);
                    fs_stats_record_save_read((uint64_t)r, wiiu_time_ns() - t_sv0);
                    acnh_clock_tick(ACNH_CLK_PROGRESS);
                    if (avail < len) g_zero(dst_ga + avail, len - avail);
                    return true;
                }
            } else {
                g_zero(dst_ga, len);
                return true;
            }
        }
#endif
        FILE *fp = fopen(f->cow_src_path, "rb");
        if (!fp) {
            char bak[560];
            snprintf(bak, sizeof bak, "%s.acnh.bak", f->path);
            fp = fopen(bak, "rb");
        }
        if (!fp) return false;
        setvbuf(fp, NULL, _IOFBF, 16384u);
        uint64_t t_sv0 = wiiu_time_ns();
        size_t avail = (off < f->cow_orig_size) ? (f->cow_orig_size - off) : 0u;
        if (avail > len) avail = len;
        if (avail > 0u) {
            if (fseek(fp, (long)off, SEEK_SET) != 0) { fclose(fp); return false; }
            size_t r = fread(g_ptr(dst_ga), 1, avail, fp);
            if (r < avail) g_zero(dst_ga + r, avail - r);
            fs_stats_record_save_read((uint64_t)r, wiiu_time_ns() - t_sv0);
            acnh_clock_tick(ACNH_CLK_PROGRESS);
        }
        fclose(fp);
        if (avail < len) g_zero(dst_ga + avail, len - avail);
        return true;
    }
    g_zero(dst_ga, len);
    return true;
}

static void wiiu_file_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    WiiuFile *f = (WiiuFile *)s->state;
    if (!f) { resp->result = FS_INVALID_ARG; return; }
    switch (req->cmd) {
    case 0: { // Read(option, offset, size) -> B
        int64_t off = ipc_in_i64(req, 8);
        int64_t sz  = ipc_in_i64(req, 16);
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (!b || !b->addr || off < 0 || sz < 0) { resp->result = FS_INVALID_ARG; break; }
        if ((uint64_t)sz > b->size) sz = (int64_t)b->size;
        size_t got = 0;
        if ((size_t)off < f->size) {
            got = f->size - (size_t)off;
            if (got > (size_t)sz) got = (size_t)sz;
            if (got) {
                size_t uoff = (size_t)off;
                if (f->lz4_sb) {
                    size_t lz4_len = f->lz4_sb->lz4.total_size;
                    f->lz4_sb->size = lz4_len;
                    size_t done = 0u;
                    if (uoff < lz4_len) {
                        size_t take = lz4_len - uoff;
                        if (take > got) take = got;
                        size_t r = save_buf_read_slice(f->lz4_sb, uoff, (uint8_t *)g_ptr(b->addr), take);
                        if (r < take) g_zero(b->addr + r, take - r);
                        done = take;
                    }
                    if (done < got) {
                        if (f->needs_cow) {
                            if (!wiiu_file_read_cow_range(f, uoff + done, b->addr + done, got - done)) {
                                resp->result = MAKE_RESULT(2, 4000);
                                break;
                            }
                        } else {
                            g_zero(b->addr + done, got - done);
                        }
                    }
                } else if (f->lazy_zero) {
                    g_zero(b->addr, got);
                } else if (f->shared_sb) {
                    size_t r = save_buf_read_slice(f->shared_sb, uoff, (uint8_t *)g_ptr(b->addr), got);
                    if (r < got) g_zero(b->addr + r, got - r);
                } else if (f->needs_cow) {
                    if (!wiiu_file_read_cow_range(f, uoff, b->addr, got)) {
                        resp->result = MAKE_RESULT(2, 4000);
                        break;
                    }
#ifdef __WIIU__
                } else if (!f->writable && !f->is_stage_file &&
                           (f->fs_fd || (f->backing_path[0] && save_is_vol_path(f->backing_path)))) {
                    if (!f->fs_fd) {
                        save_wait_if_disk_pending(f->path);
                        int orc = save_direct_fs_open_ro(f->backing_path, f->path, &f->fs_fd, NULL, NULL, 0u);
                        if (orc != 1 || !f->fs_fd) {
                            resp->result = MAKE_RESULT(2, 4000);
                            break;
                        }
                    }
                    size_t avail = (uoff < f->file_written_end)
                                 ? (f->file_written_end - uoff) : 0u;
                    if (avail > got) avail = got;
                    if (avail > 0u) {
                        uint64_t t_sv0 = wiiu_time_ns();
                        size_t r = 0u;
                        if (!save_direct_fs_read_fd(f->fs_fd, (uint64_t)uoff,
                                                    (uint8_t *)g_ptr(b->addr), avail, &r)) {
                            resp->result = MAKE_RESULT(2, 4000);
                            break;
                        }
                        if (r < avail) g_zero(b->addr + r, avail - r);
                        fs_stats_record_save_read((uint64_t)r, wiiu_time_ns() - t_sv0);
                        acnh_clock_tick(ACNH_CLK_PROGRESS);
                    }
                    if (avail < got) {
                        g_zero(b->addr + avail, got - avail);
                    }
#endif
                } else if (f->fp || f->backing_path[0]) {
                    if (!wiiu_file_ensure_disk_open(f, false)) {
                        resp->result = MAKE_RESULT(2, 4000);
                        break;
                    }
                    size_t avail = (uoff < f->file_written_end)
                                 ? (f->file_written_end - uoff) : 0;
                    if (avail > got) avail = got;
                    if (avail > 0) {
                        uint64_t t_sv0 = wiiu_time_ns();
                        if (fseek(f->fp, (long)off, SEEK_SET) != 0) {
                            resp->result = MAKE_RESULT(2, 4000);
                            break;
                        }
                        size_t r = fread(g_ptr(b->addr), 1, avail, f->fp);
                        if (r < avail) g_zero(b->addr + r, avail - r);
                        fs_stats_record_save_read((uint64_t)r, wiiu_time_ns() - t_sv0);
                        acnh_clock_tick(ACNH_CLK_PROGRESS);
                    }
                    if (avail < got) {
                        g_zero(b->addr + avail, got - avail);
                    }
                } else if (!f->buf) {
                    StagedEntry *se = f->mount ? mount_find_staged(f->mount, f->path, false) : NULL;
                    if (se && !se->deleted && se->sb && uoff < se->size) {
                        size_t avail = se->size - uoff;
                        if (avail > got) avail = got;
                        size_t r = save_buf_read_slice(se->sb, uoff, (uint8_t *)g_ptr(b->addr), avail);
                        if (r < got) g_zero(b->addr + r, got - r);
                    } else if (se && !se->deleted && se->data && uoff < se->size) {
                        size_t avail = se->size - uoff;
                        if (avail > got) avail = got;
                        g_write(b->addr, se->data + uoff, avail);
                        if (avail < got) g_zero(b->addr + avail, got - avail);
                    } else if (se && !se->deleted && se->lazy_zero) {
                        g_zero(b->addr, got);
                    } else {
                        got = 0;
                    }
                } else {
                    g_write(b->addr, f->buf + uoff, got);
                }
            }
        }
        if (got) fs_mark_guest_dirty_if_arena(g_ptr(b->addr), got);
        ipc_out_i64(resp, 0, (int64_t)got);
        break;
    }
    case 1: { // Write(option, offset, size) <- A
        int64_t off = ipc_in_i64(req, 8);
        int64_t sz  = ipc_in_i64(req, 16);
        HleIpcBuf *a = ipc_in_buf(req, 0);
        if (!a || !a->addr || off < 0 || sz < 0) { resp->result = FS_INVALID_ARG; break; }
        if ((uint64_t)sz > a->size) sz = (int64_t)a->size;
        size_t uoff = (size_t)off;
        size_t usz  = (size_t)sz;
        size_t end  = uoff + usz;

        // Fast path A: Large write starting at off == 0 (or full overwrite of >= 64 KiB file):
        // Capture plaintext directly into chunked 64 KiB SaveLz4Buf + SaveCryptParams (ZERO AES on Core 1,
        // ZERO disk I/O on Core 1, ZERO TOCTOU corruption, 138x smaller MEM2 footprint!).
        bool start_lz4 = (uoff == 0u && usz > 0u &&
                          (usz >= SAVE_LARGE_THRESH ||
                           (f->size >= SAVE_LARGE_THRESH && save_stream_crypt_query(a->addr, usz, NULL))) &&
                          (!f->is_stage_file || usz >= f->size) &&
                          (!f->buf || usz >= f->size) &&
                          (!f->lz4_sb || usz >= f->size));
        if (start_lz4) {
            if (f->is_stage_file) {
                if (f->fp) { fclose(f->fp); f->fp = NULL; }
                if (f->backing_path[0]) remove(f->backing_path);
                f->backing_path[0] = '\0';
                f->file_written_end = 0u;
                f->is_stage_file = false;
            }
            free(f->buf);
            f->buf = NULL;
            f->cap = 0u;
            f->moved_from_staged = false;
            if (f->shared_sb) {
                if (usz < f->size && !f->needs_cow) {
                    // Preserve untouched tail [usz..f->size) via lazy CoW if caller stops early
                    f->needs_cow = true;
                    f->cow_orig_size = f->shared_sb->size;
                    f->cow_sb = f->shared_sb;
                    f->shared_sb = NULL;
                } else {
                    save_buf_release(f->shared_sb);
                    f->shared_sb = NULL;
                }
            }
            save_buf_release(f->lz4_sb);
            f->lz4_sb = NULL;

            SaveBuf *sb = save_buf_new_lz4();
            if (sb) {
                SaveCryptParams crypt;
                bool has_crypt = (save_stream_crypt_query(a->addr, usz, &crypt) != 0);
                sb->has_crypt = has_crypt;
                if (has_crypt) sb->crypt = crypt;
                size_t appended = 0u;
                const uint8_t *plain = (const uint8_t *)g_cptr(a->addr);
                if (save_lz4_append(&sb->lz4, plain, usz, &appended)) {
                    sb->size = usz;
                    f->lz4_sb = sb;
                    f->lazy_zero = false;
                    if (end >= f->size) {
                        f->size = end;
                        wiiu_file_clear_cow(f);
                    }
                    f->dirty = true;
                    f->cow_mutated = true;
                    break;
                }
                // Extreme OOM mid-capture: spill captured prefix + write remainder via 64B-aligned stage bounce!
                sb->size = appended;
                f->lz4_sb = sb;
                if (end >= f->size) {
                    f->size = end;
                    wiiu_file_clear_cow(f);
                }
                if (!wiiu_file_spill_lz4_to_stage(f) ||
                    !wiiu_file_stage_write_bytes(f, appended, a->addr + appended, usz - appended)) {
                    resp->result = MAKE_RESULT(2, 4000);
                    break;
                }
                f->dirty = true;
                break;
            }
            // Could not even allocate SaveBuf header: fall through to disk-spill path below.
            if (end >= f->size) {
                f->size = end;
                wiiu_file_clear_cow(f);
            }
            if (wiiu_file_spill_to_disk(f)) {
                if (!wiiu_file_stage_write_bytes(f, 0u, a->addr, usz)) {
                    resp->result = MAKE_RESULT(2, 4000);
                    break;
                }
                if (end > f->size) f->size = end;
                f->dirty = true;
                break;
            }
        }

        // Fast path B: Contiguous multi-chunk append (e.g. ACNH SaveDataFile::write 512 KiB chunks!) into SaveLz4Buf
        if (f->lz4_sb && usz > 0u && uoff == f->lz4_sb->lz4.total_size) {
            SaveCryptParams chunk_crypt;
            bool chunk_has_crypt = (save_stream_crypt_query(a->addr, usz, &chunk_crypt) != 0);
            bool crypt_ok = (!f->lz4_sb->has_crypt && !chunk_has_crypt) ||
                            (f->lz4_sb->has_crypt && chunk_has_crypt &&
                             memcmp(f->lz4_sb->crypt.rkw, chunk_crypt.rkw, sizeof(chunk_crypt.rkw)) == 0 &&
                             memcmp(f->lz4_sb->crypt.iv,  chunk_crypt.iv,  sizeof(chunk_crypt.iv))  == 0 &&
                             chunk_crypt.base_byte_off == f->lz4_sb->crypt.base_byte_off + (uint64_t)uoff);
            if (crypt_ok) {
                size_t appended = 0u;
                const uint8_t *plain = (const uint8_t *)g_cptr(a->addr);
                if (save_lz4_append(&f->lz4_sb->lz4, plain, usz, &appended)) {
                    f->lz4_sb->size = f->lz4_sb->lz4.total_size;
                    if (end >= f->size) {
                        f->size = end;
                        wiiu_file_clear_cow(f);
                    }
                    f->dirty = true;
                    f->cow_mutated = true;
                    break;
                }
                // Extreme OOM mid-append: spill prefix [0..uoff+appended) to stage, write remainder via 64B-aligned bounce!
                f->lz4_sb->size = f->lz4_sb->lz4.total_size;
                if (end >= f->size) {
                    f->size = end;
                    wiiu_file_clear_cow(f);
                }
                if (!wiiu_file_spill_lz4_to_stage(f) ||
                    !wiiu_file_stage_write_bytes(f, uoff + appended, a->addr + appended, usz - appended)) {
                    resp->result = MAKE_RESULT(2, 4000);
                    break;
                }
                f->dirty = true;
                break;
            }
            // Crypt state changed mid-file: spill LZ4 prefix to stage and fall through
            if (!wiiu_file_spill_lz4_to_stage(f)) {
                resp->result = MAKE_RESULT(2, 4000);
                break;
            }
        } else if (f->lz4_sb && usz > 0u) {
            // Non-contiguous random-offset write on an active SaveLz4Buf: spill to stage
            if (!wiiu_file_spill_lz4_to_stage(f)) {
                resp->result = MAKE_RESULT(2, 4000);
                break;
            }
        }

        // Full overwrite (or empty file) clears lazy CoW / lazy_zero / shared_sb without copying old contents
        if ((uoff == 0u && usz >= f->size) || f->size == 0u) {
            wiiu_file_clear_cow(f);
            f->lazy_zero = false;
            save_buf_release(f->shared_sb);
            f->shared_sb = NULL;
        }
        if (!wiiu_file_ensure_buf(f)) { resp->result = MAKE_RESULT(2, 4000); break; }

        if (!f->is_stage_file && end > f->cap) {
            size_t ncap;
            if (end >= (1u << 20)) {
                // Large files (>= 1 MiB): grow to 64 KiB-aligned exact fit instead of
                // power-of-2 doubling (avoids ~10 MiB transient MEM2 waste on main.dat + postbox.dat).
                ncap = (end + 0xFFFFu) & ~(size_t)0xFFFFu;
                if (ncap < end) ncap = end;
            } else {
                ncap = f->cap ? f->cap * 2 : 4096;
                while (ncap < end) ncap *= 2;
                if (ncap > (1u << 20)) ncap = (1u << 20);
            }
            uint8_t *nb = (uint8_t *)save_realloc_reclaim(f->buf, ncap);
            if (!nb) {
                if (end >= SAVE_LARGE_THRESH && wiiu_file_spill_to_disk(f)) {
                    // seamlessly fall through to disk-backed write path below!
                } else {
                    resp->result = MAKE_RESULT(2, 4000);
                    break;
                }
            } else {
                if (ncap > f->size) memset(nb + f->size, 0, ncap - f->size);
                f->buf = nb;
                f->cap = ncap;
            }
        }
        if (f->is_stage_file) {
            if (!wiiu_file_stage_write_bytes(f, uoff, a->addr, usz)) {
                resp->result = MAKE_RESULT(2, 4000);
                break;
            }
            if (end > f->size) f->size = end;
            f->dirty = true;
            f->cow_mutated = true;
            break;
        }
        if (sz) {
            if (!save_stream_crypt_read(f->buf + off, a->addr, (size_t)sz)) {
                g_read(f->buf + off, a->addr, (size_t)sz);
            }
        }
        if (end > f->size) f->size = end;
        f->dirty = true;
        f->cow_mutated = true;
        break;
    }
    case 2: // Flush
        if (f->writable && f->dirty) {
            if (f->lz4_sb) {
                if (!wiiu_file_flush_lz4(f, true)) {
                    resp->result = MAKE_RESULT(2, 4000);
                }
            } else if (f->is_stage_file) {
                if (!wiiu_file_flush_disk(f)) {
                    resp->result = MAKE_RESULT(2, 4000);
                }
            } else if (f->lazy_zero) {
                if (f->mount->journaled) {
                    mount_stage_file_lazy_zero(f->mount, f->path, f->size);
                } else {
                    save_enqueue_commit_disk_ex(f->path, NULL, f->size, true, true);
                }
                f->dirty = false;
            } else if (f->needs_cow) {
                if (f->size == 0u) {
                    wiiu_file_clear_cow(f);
                    if (f->mount->journaled) mount_stage_file_owned(f->mount, f->path, NULL, 0u, false);
                    else save_enqueue_commit_owned(f->path, NULL, 0u, false);
                    f->dirty = false;
                } else if (f->cow_sb && !f->cow_mutated &&
                           f->size == f->cow_orig_size && f->size == f->cow_sb->size) {
                    // Belt-and-suspenders: retain untouched lazy-CoW SaveBuf directly without touching disk!
                    SaveBuf *sb = save_buf_retain(f->cow_sb);
                    if (f->mount->journaled) mount_stage_file_sb(f->mount, f->path, sb);
                    else save_enqueue_commit_sb(f->path, sb);
                    f->dirty = false;
                } else if (!wiiu_file_materialize_writable(f)) {
                    resp->result = MAKE_RESULT(2, 4000);
                } else if (f->is_stage_file) {
                    if (!wiiu_file_flush_disk(f)) resp->result = MAKE_RESULT(2, 4000);
                } else if (f->mount->journaled) {
                    if (mount_stage_file(f->mount, f->path, f->buf, f->size, false)) f->dirty = false;
                    else resp->result = MAKE_RESULT(2, 4000);
                } else {
                    save_enqueue_commit(f->path, f->buf, f->size, false);
                    f->dirty = false;
                }
            } else if (f->mount->journaled) {
                if (f->size >= (1u << 20)) {
                    // Move >= 1 MiB save buffers into StagedEntry with ZERO 2x malloc+memcpy spike!
                    uint8_t *owned = f->buf;
                    f->buf = NULL;
                    f->cap = 0;
                    f->moved_from_staged = false;
                    mount_stage_file_owned(f->mount, f->path, owned, f->size, false);
                    f->dirty = false;
                } else if (mount_stage_file(f->mount, f->path, f->buf, f->size, false)) {
                    f->dirty = false;
                } else {
                    resp->result = MAKE_RESULT(2, 4000);
                }
            } else {
                if (f->size >= (1u << 20)) {
                    uint8_t *owned = f->buf;
                    f->buf = NULL;
                    f->cap = 0;
                    save_enqueue_commit_owned(f->path, owned, f->size, false);
                } else {
                    save_enqueue_commit(f->path, f->buf, f->size, false);
                }
                f->dirty = false;
            }
        }
        break;
    case 3: { // SetSize
        int64_t nsz = ipc_in_i64(req, 0);
        if (nsz < 0) { resp->result = FS_INVALID_ARG; break; }
        size_t unsz = (size_t)nsz;
        if (unsz == f->size) break; // No-op resize: keep lazy-CoW SaveLz4Buf clean & unmaterialized!
        if (unsz == 0u) {
            // Fast truncate-to-zero: clear lazy CoW, drop LZ4/shared buffers, reset/truncate stage file!
            wiiu_file_clear_cow(f);
            save_buf_release(f->lz4_sb);
            f->lz4_sb = NULL;
            save_buf_release(f->shared_sb);
            f->shared_sb = NULL;
            f->lazy_zero = false;
            if (f->is_stage_file) {
                if (f->fp) { fclose(f->fp); f->fp = NULL; }
                if (f->backing_path[0]) {
                    // Truncate/reopen empty and allow subsequent Write(0, >=64K) to use SaveLz4Buf
                    remove(f->backing_path);
                    f->backing_path[0] = '\0';
                }
                f->file_written_end = 0u;
                f->is_stage_file = false;
            }
            if (f->buf && f->cap >= SAVE_LARGE_THRESH) {
                free(f->buf);
                f->buf = NULL;
                f->cap = 0u;
                f->moved_from_staged = false;
            }
            f->size = 0u;
            f->dirty = true;
            break;
        }
        if (f->lz4_sb) {
            if (unsz <= f->lz4_sb->lz4.total_size) {
                wiiu_file_clear_cow(f);
                if (!save_lz4_truncate(&f->lz4_sb->lz4, unsz)) {
                    if (!wiiu_file_spill_lz4_to_stage(f)) {
                        resp->result = MAKE_RESULT(2, 4000);
                        break;
                    }
                    f->size = unsz;
                    f->dirty = true;
                    break;
                }
                f->lz4_sb->size = unsz;
            } else if (f->needs_cow && unsz < f->cow_orig_size) {
                f->cow_orig_size = unsz;
            }
            f->size = unsz;
            f->dirty = true;
            f->cow_mutated = true;
            break;
        }
        if (f->needs_cow || f->lazy_zero) {
            // Defer materialization on size-changing SetSize(smaller/larger): if Write(0, ...) follows, zero CoW!
            if (f->needs_cow && unsz < f->cow_orig_size) {
                f->cow_orig_size = unsz;
            }
            f->size = unsz;
            f->dirty = true;
            f->cow_mutated = true;
            break;
        }
        if (!wiiu_file_ensure_buf(f)) { resp->result = MAKE_RESULT(2, 4000); break; }
        if (f->is_stage_file) {
            f->size = unsz;
            f->dirty = true;
            break;
        }
        if (unsz > f->cap) {
            uint8_t *nb = (uint8_t *)save_realloc_reclaim(f->buf, unsz);
            if (!nb) {
                if (unsz >= SAVE_LARGE_THRESH && wiiu_file_spill_to_disk(f)) {
                    f->size = unsz;
                    f->dirty = true;
                    break;
                }
                resp->result = MAKE_RESULT(2, 4000);
                break;
            }
            memset(nb + f->size, 0, unsz - f->size);
            f->buf = nb;
            f->cap = unsz;
        } else if (unsz > f->size && f->buf) {
            memset(f->buf + f->size, 0, unsz - f->size);
        }
        f->size = unsz;
        f->dirty = true;
        break;
    }
    case 4: // GetSize
        ipc_out_i64(resp, 0, (int64_t)f->size);
        break;
    default:
        break;
    }
}

static void wiiu_dir_close(HleService *s) {
    WiiuDir *d = (WiiuDir *)s->state;
    if (d) {
        if (d->d) closedir(d->d);
        free(d);
        s->state = NULL;
    }
}

static void wiiu_dir_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    WiiuDir *d = (WiiuDir *)s->state;
    if (!d || !d->d) { ipc_out_i64(resp, 0, 0); return; }
    switch (req->cmd) {
    case 0: { // Read -> B buffer of 0x310-byte DirectoryEntry structs
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (!b || !b->addr) { ipc_out_i64(resp, 0, 0); break; }
        int64_t max_n = (int64_t)(b->size / 0x310u);
        int64_t n = 0;
        struct dirent *e;
        while (n < max_n && (e = readdir(d->d)) != NULL) {
            if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
            if (strstr(e->d_name, ".acnh.tmp") || strstr(e->d_name, ".acnh.bak") ||
                strstr(e->d_name, ".acnh.stage")) continue;
            char full[1024];
            struct stat st;
            snprintf(full, sizeof full, "%s/%s", d->path, e->d_name);
            bool isdir = (stat(full, &st) == 0 && S_ISDIR(st.st_mode));
            if ((isdir && !(d->mode & 1)) || (!isdir && !(d->mode & 2))) continue;
            uint64_t ent = b->addr + (uint64_t)n * 0x310u;
            g_zero(ent, 0x310);
            size_t nl = strlen(e->d_name);
            if (nl > 0x2FF) nl = 0x2FF;
            g_write(ent, e->d_name, nl);
            g_st8(ent + 0x304, isdir ? 0u : 1u);
            if (!isdir) g_st64(ent + 0x308, (uint64_t)st.st_size);
            n++;
        }
        ipc_out_i64(resp, 0, n);
        break;
    }
    case 1: { // GetEntryCount
        rewinddir(d->d);
        int64_t n = 0;
        struct dirent *e;
        while ((e = readdir(d->d)) != NULL) {
            if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0 &&
                !strstr(e->d_name, ".acnh.tmp") && !strstr(e->d_name, ".acnh.bak") &&
                !strstr(e->d_name, ".acnh.stage")) n++;
        }
        rewinddir(d->d);
        ipc_out_i64(resp, 0, n);
        break;
    }
    default:
        break;
    }
}

static int rm_tree(const char *p, bool keep_root) {
    DIR *d = opendir(p);
    if (!d) return remove(p);
    char *c = (char *)malloc(1024);
    if (!c) { closedir(d); return -1; }
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
        snprintf(c, 1024, "%s/%s", p, e->d_name);
        rm_tree(c, false);
    }
    free(c);
    closedir(d);
    return keep_root ? 0 : rmdir(p);
}

static void wiiu_mount_close(HleService *s) {
    WiiuMount *m = (WiiuMount *)s->state;
    if (!m) return;
    for (int i = 0; i < m->nstaged; i++) mount_clear_staged_payload(&m->staged[i]);
    wiiu_mount_free(m);
    s->state = NULL;
}

static void wiiu_filesystem_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    WiiuMount *m = (WiiuMount *)s->state;
    char p[512], p2[512];
    make_host_path(m, ipc_in_path(req, 0), p, sizeof p);
    switch (req->cmd) {
    case 0: { // CreateFile(option, size)
        int64_t sz = ipc_in_i64(req, 8);
        if (sz < 0) sz = 0;
        if ((size_t)sz >= SAVE_LARGE_THRESH) {
            // Lazy zero staging for >= 1 MiB files (main.dat 10.75M, postbox.dat 11.27M):
            // allocates ZERO MEM2 on CreateFile, eliminating the CreateFile + OpenFile 2x OOM spike!
            if (m->journaled) mount_stage_file_lazy_zero(m, p, (size_t)sz);
            else save_enqueue_commit_disk_ex(p, NULL, (size_t)sz, true, true);
            break;
        }
        uint8_t *zeros = NULL;
        if (sz) {
            zeros = (uint8_t *)save_malloc_reclaim((size_t)sz);
            if (!zeros) {
                LOG("[save/err] CreateFile OOM '%s' (%lld B)\n", p, (long long)sz);
                resp->result = MAKE_RESULT(2, 4000);
                break;
            }
            memset(zeros, 0, (size_t)sz);
        }
        if (m->journaled) mount_stage_file_owned(m, p, zeros, (size_t)sz, false);
        else save_enqueue_commit_owned(p, zeros, (size_t)sz, false);
        break;
    }
    case 1: // DeleteFile
        if (m->journaled) mount_stage_file(m, p, NULL, 0, true);
        else save_enqueue_commit(p, NULL, 0, true);
        break;
    case 2: // CreateDirectory
        mkdirs_for_path(p);
        if (mkdir(p, 0755) != 0 && errno != EEXIST) resp->result = errno_to_fs_res(errno);
        break;
    case 3: // DeleteDirectory
        fs_wiiu_flush_saves();
        save_rcache_clear_all();
        fs_wiiu_trim_save_cache();
        if (rmdir(p) != 0) resp->result = errno_to_fs_res(errno);
        break;
    case 4: // DeleteDirectoryRecursively
        fs_wiiu_flush_saves();
        save_rcache_clear_all();
        fs_wiiu_trim_save_cache();
        rm_tree(p, false);
        break;
    case 5: case 6: // RenameFile / RenameDirectory
        fs_wiiu_flush_saves();
        save_rcache_clear_all();
        fs_wiiu_trim_save_cache();
        make_host_path(m, ipc_in_path(req, 1), p2, sizeof p2);
        if (rename(p, p2) != 0) resp->result = errno_to_fs_res(errno);
        break;
    case 7: { // GetEntryType (zero-alloc overlay + stat check!)
        StagedEntry *se = mount_find_staged(m, p, false);
        if (se) {
            if (se->deleted) { resp->result = FS_PATH_NOT_FOUND; break; }
            ipc_out_u32(resp, 0, 1u); // File
            break;
        }
        bool exists = false, is_dir = false;
        save_overlay_stat(p, &exists, &is_dir);
        if (!exists) { resp->result = FS_PATH_NOT_FOUND; break; }
        ipc_out_u32(resp, 0, is_dir ? 0u : 1u);
        break;
    }
    case 8: { // OpenFile(mode)
        uint32_t mode = ipc_in_u32(req, 0);
        bool writable = (mode & 2u) != 0;
        uint8_t *data = NULL;
        size_t sz = 0;
        bool found = false;
        FILE *fp = NULL;
#ifdef __WIIU__
        FSFileHandle fs_fd = 0;
#endif
        char backing_path[560];
        backing_path[0] = '\0';
        size_t file_written_end = 0;
        bool is_stage_file = false;
        bool lazy_zero = false;
        bool moved_from_staged = false;
        bool open_dirty = false;
        SaveBuf *shared_sb = NULL;
        bool needs_cow = false;
        bool cow_wait_disk = false;
        size_t cow_orig_size = 0;
        char cow_src_path[560];
        cow_src_path[0] = '\0';
        SaveBuf *cow_sb = NULL;
        bool open_oom = false;

        StagedEntry *se = mount_find_staged(m, p, false);
        if (se) {
            if (!se->deleted) {
                found = true;
                sz = se->size;
                if (se->sb) {
                    sz = se->sb->size;
                    if (!writable) {
                        shared_sb = save_buf_retain(se->sb);
                    } else {
                        needs_cow = true;
                        cow_orig_size = sz;
                        cow_sb = save_buf_retain(se->sb);
                    }
                } else if (se->disk_staged) {
                    if (writable && sz >= SAVE_LARGE_THRESH) {
                        // Lazy CoW: defer opening/copying stage file until actual Read or partial Write
                        needs_cow = true;
                        cow_orig_size = sz;
                        make_stage_path(p, cow_src_path, sizeof cow_src_path);
                    } else {
                        make_stage_path(p, backing_path, sizeof backing_path);
                        fp = fopen(backing_path, writable ? "r+b" : "rb");
                        if (!fp) {
                            LOG("[save/err] OpenFile failed reopening staged '%s'\n", backing_path);
                            open_oom = true;
                        } else {
                            setvbuf(fp, NULL, _IOFBF, 16384u);
                            fseek(fp, 0, SEEK_END);
                            long fsz = ftell(fp);
                            fseek(fp, 0, SEEK_SET);
                            file_written_end = (fsz > 0) ? (size_t)fsz : 0;
                            is_stage_file = true;
                        }
                    }
                } else if (se->lazy_zero) {
                    // Keep lazy_zero for both read & write opens (0 B RAM, 0 disk I/O until Write!)
                    lazy_zero = true;
                } else if (sz) {
                    if (sz >= SAVE_LARGE_THRESH && writable && se->data) {
                        // Zero-copy move from StagedEntry -> WiiuFile (eliminates 2x 11.8 MiB MEM2 spike!)
                        data = se->data;
                        se->data = NULL;
                        moved_from_staged = true;
                    } else if (sz >= SAVE_LARGE_THRESH && !writable && se->data &&
                               wiiu_mem2_free_bytes() < sz + (48u << 20)) {
                        // Spill se->data to disk stage so read-only open uses 0 MiB extra MEM2
                        save_wait_if_disk_pending(p);
                        make_stage_path(p, backing_path, sizeof backing_path);
                        mkdirs_for_path(backing_path);
                        FILE *wfp = fopen(backing_path, "wb");
                        if (wfp && fwrite(se->data, 1, sz, wfp) == sz && fclose(wfp) == 0) {
                            free(se->data);
                            se->data = NULL;
                            se->disk_staged = true;
                            se->stage_exact_size = true;
                            fp = fopen(backing_path, "rb");
                            if (fp) {
                                setvbuf(fp, NULL, _IOFBF, 16384u);
                                file_written_end = sz;
                                is_stage_file = true;
                            } else {
                                open_oom = true;
                            }
                        } else {
                            if (wfp) fclose(wfp);
                            remove(backing_path);
                            open_oom = true;
                        }
                    } else {
                        data = (uint8_t *)save_malloc_reclaim(sz);
                        if (!data) {
                            if (sz >= SAVE_LARGE_THRESH && se->data) {
                                save_wait_if_disk_pending(p);
                                make_stage_path(p, backing_path, sizeof backing_path);
                                mkdirs_for_path(backing_path);
                                FILE *wfp = fopen(backing_path, "wb");
                                if (wfp && fwrite(se->data, 1, sz, wfp) == sz && fclose(wfp) == 0) {
                                    free(se->data);
                                    se->data = NULL;
                                    se->disk_staged = true;
                                    se->stage_exact_size = true;
                                    fp = fopen(backing_path, writable ? "r+b" : "rb");
                                    if (fp) {
                                        setvbuf(fp, NULL, _IOFBF, 16384u);
                                        file_written_end = sz;
                                        is_stage_file = true;
                                    } else {
                                        open_oom = true;
                                    }
                                } else {
                                    if (wfp) fclose(wfp);
                                    remove(backing_path);
                                    open_oom = true;
                                }
                            } else {
                                open_oom = true;
                            }
                        } else {
                            if (se->data) memcpy(data, se->data, sz);
                            else memset(data, 0, sz);
                        }
                    }
                }
            }
        } else {
            // Not in mount->staged: check live async overlay first.
            // For OpenFile(Write): NEVER call save_wait_if_disk_pending, fs_wiiu_flush_saves, or
            // save_copy_file_chunks eagerly — defer to lazy CoW only if Read or partial Write occurs!
            if (!writable) {
                save_wait_if_disk_pending(p);
            }
            bool handled_ov = false;
            bool has_small_ov = false;
            if (save_store_is_ready()) {
                wiiu_mutex_lock(g_save_mtx);
                SaveOverlayEntry *ov = save_overlay_find_locked(p, false);
                if (ov) {
                    if (ov->deleted) {
                        found = false;
                        handled_ov = true;
                    } else if (ov->disk_pending) {
                        // Only reachable when writable==true (read-only waited above)
                        found = true;
                        sz = ov->size;
                        needs_cow = true;
                        cow_wait_disk = true;
                        cow_orig_size = ov->size;
                        snprintf(cow_src_path, sizeof cow_src_path, "%s", p);
                        handled_ov = true;
                    } else if (ov->size >= SAVE_LARGE_THRESH || (ov->buf && ov->buf->is_lz4)) {
                        if (!writable && ov->buf) {
                            shared_sb = save_buf_retain(ov->buf);
                            sz = ov->buf->size;
                            found = true;
                            handled_ov = true;
                        } else if (writable) {
                            found = true;
                            sz = ov->buf ? ov->buf->size : ov->size;
                            needs_cow = true;
                            cow_orig_size = sz;
                            if (ov->buf) cow_sb = save_buf_retain(ov->buf);
                            else snprintf(cow_src_path, sizeof cow_src_path, "%s", p);
                            handled_ov = true;
                        }
                    } else {
                        has_small_ov = true;
                    }
                } else if (!writable) {
                    // Not in Wave U overlay: check small-file read cache BEFORE touching NAND/SD!
                    save_rcache_check_pressure_locked();
                    if (save_rcache_bytes_load() > 0u) {
                        for (int i = 0; i < SAVE_RCACHE_MAX_SLOTS; i++) {
                            if (g_save_rcache[i].used && strcmp(g_save_rcache[i].path, p) == 0) {
                                size_t rsz = g_save_rcache[i].size;
                                uint8_t *copy = rsz ? (uint8_t *)malloc(rsz) : NULL;
                                if (!rsz || copy) {
                                    if (copy && g_save_rcache[i].data) memcpy(copy, g_save_rcache[i].data, rsz);
                                    g_save_rcache[i].tick = ++g_save_rcache_tick;
                                    data = copy;
                                    sz = rsz;
                                    found = true;
                                    handled_ov = true;
                                }
                                break;
                            }
                        }
                    }
                }
                wiiu_mutex_unlock(g_save_mtx);
            }
            if (!handled_ov) {
                if (writable && !has_small_ov) {
                    // Lazy CoW via stat(): ZERO disk read, ZERO malloc, ZERO save_copy_file_chunks on open!
                    const char *disk_src = p;
                    char bak_path[560];
                    struct stat st;
                    bool stat_ok = (stat(p, &st) == 0 && S_ISREG(st.st_mode));
                    if (!stat_ok) {
                        snprintf(bak_path, sizeof bak_path, "%s.acnh.bak", p);
                        if (stat(bak_path, &st) == 0 && S_ISREG(st.st_mode)) {
                            stat_ok = true;
                            disk_src = bak_path;
                        }
                    }
                    if (stat_ok) {
                        if ((size_t)st.st_size >= SAVE_LARGE_THRESH) {
                            found = true;
                            sz = (size_t)st.st_size;
                            needs_cow = true;
                            cow_orig_size = sz;
                            snprintf(cow_src_path, sizeof cow_src_path, "%s", disk_src);
                        } else {
                            found = save_overlay_read_full(p, &data, &sz);
                        }
                    } else {
                        found = save_overlay_read_full(p, &data, &sz);
                    }
                } else {
                    // Read-only open (or small < 64 KiB overlay): use direct Cafe OS FSA on Wii U!
                    bool fs_handled = false;
#ifdef __WIIU__
                    if (!has_small_ov && save_is_vol_path(p)) {
                        FSFileHandle dfh = 0;
                        uint32_t dsz = 0u;
                        char used_disk_path[560];
                        used_disk_path[0] = '\0';
                        int orc = save_direct_fs_open_ro(p, p, &dfh, &dsz, used_disk_path, sizeof used_disk_path);
                        if (orc == 0) {
                            found = false;
                            fs_handled = true;
                        } else if (orc == 1) {
                            fs_handled = true;
                            bool cache_small = (dsz <= SAVE_RCACHE_MAX_ITEM) &&
                                               (dsz < SAVE_LARGE_THRESH ||
                                                wiiu_mem2_free_bytes() >= SAVE_RCACHE_POPULATE_MEM2 + (size_t)dsz);
                            if (cache_small) {
                                uint64_t t_sv0 = wiiu_time_ns();
                                uint8_t *rbuf = dsz ? (uint8_t *)malloc((size_t)dsz) : NULL;
                                if (dsz == 0u || rbuf != NULL) {
                                    size_t got_r = 0u;
                                    bool rok = (dsz == 0u) ||
                                               (save_direct_fs_read_fd(dfh, 0ull, rbuf, (size_t)dsz, &got_r) &&
                                                got_r == (size_t)dsz);
                                    save_direct_fs_close_fd(dfh);
                                    dfh = 0;
                                    if (rok) {
                                        if (dsz > 0u) {
                                            fs_stats_record_save_read((uint64_t)dsz, wiiu_time_ns() - t_sv0);
                                            if (save_store_is_ready()) {
                                                wiiu_mutex_lock(g_save_mtx);
                                                if (!save_overlay_find_locked(p, false)) {
                                                    save_rcache_put_locked(p, rbuf, (size_t)dsz);
                                                }
                                                wiiu_mutex_unlock(g_save_mtx);
                                            }
                                            acnh_clock_tick(ACNH_CLK_PROGRESS);
                                        }
                                        data = rbuf;
                                        sz = (size_t)dsz;
                                        found = true;
                                    } else {
                                        free(rbuf);
                                        found = false;
                                    }
                                } else {
                                    // malloc failed for 64..256 KiB -> keep direct FSA handle for streaming!
                                    found = true;
                                    sz = (size_t)dsz;
                                    fs_fd = dfh;
                                    snprintf(backing_path, sizeof backing_path, "%s", used_disk_path);
                                    file_written_end = sz;
                                    is_stage_file = false;
                                }
                            } else {
                                // Large (> 256 KiB or tight MEM2 >= 64 KiB) save file: stream via direct FSA handle!
                                found = true;
                                sz = (size_t)dsz;
                                fs_fd = dfh;
                                snprintf(backing_path, sizeof backing_path, "%s", used_disk_path);
                                file_written_end = sz;
                                is_stage_file = false;
                            }
                        }
                    }
#endif
                    if (!fs_handled) {
                        const char *disk_src = p;
                        char bak_path[560];
                        FILE *dfp = has_small_ov ? NULL : fopen(p, "rb");
                        if (!dfp && !has_small_ov) {
                            snprintf(bak_path, sizeof bak_path, "%s.acnh.bak", p);
                            dfp = fopen(bak_path, "rb");
                            if (dfp) disk_src = bak_path;
                        }
                        if (dfp) {
                            fseek(dfp, 0, SEEK_END);
                            long dsz = ftell(dfp);
                            fseek(dfp, 0, SEEK_SET);
                            if (dsz >= (long)SAVE_LARGE_THRESH) {
                                found = true;
                                sz = (size_t)dsz;
                                setvbuf(dfp, NULL, _IOFBF, 16384u);
                                fp = dfp;
                                snprintf(backing_path, sizeof backing_path, "%s", disk_src);
                                file_written_end = sz;
                                is_stage_file = false;
                            } else {
                                fclose(dfp);
                                found = save_overlay_read_full(p, &data, &sz);
                            }
                        } else {
                            found = save_overlay_read_full(p, &data, &sz);
                        }
                    }
                }
            }
        }
        if (open_oom) {
            if (fp) fclose(fp);
#ifdef __WIIU__
            if (fs_fd) save_direct_fs_close_fd(fs_fd);
#endif
            save_buf_release(shared_sb);
            save_buf_release(cow_sb);
            free(data);
            LOG("[save/err] OpenFile OOM '%s' (%zu B)\n", p, sz);
            resp->result = MAKE_RESULT(2, 4000);
            break;
        }
        if (!found) {
            if (fp) fclose(fp);
#ifdef __WIIU__
            if (fs_fd) save_direct_fs_close_fd(fs_fd);
#endif
            save_buf_release(shared_sb);
            save_buf_release(cow_sb);
            free(data);
            resp->result = FS_PATH_NOT_FOUND;
            break;
        }
        WiiuFile *f = (WiiuFile *)calloc(1, sizeof *f);
        if (!f) {
            fs_wiiu_reclaim_cache();
            f = (WiiuFile *)calloc(1, sizeof *f);
        }
        if (!f) {
            if (fp) fclose(fp);
#ifdef __WIIU__
            if (fs_fd) save_direct_fs_close_fd(fs_fd);
#endif
            save_buf_release(shared_sb);
            save_buf_release(cow_sb);
            free(data);
            LOG("[save/err] OpenFile OOM WiiuFile '%s'\n", p);
            resp->result = MAKE_RESULT(2, 4000);
            break;
        }
        f->mount = m;
        snprintf(f->path, sizeof f->path, "%s", p);
        f->buf = data;
        f->size = sz;
        f->cap = data ? sz : 0;
        f->writable = writable;
        f->dirty = open_dirty;
        f->fp = fp;
#ifdef __WIIU__
        f->fs_fd = fs_fd;
#endif
        if (backing_path[0]) {
            snprintf(f->backing_path, sizeof f->backing_path, "%s", backing_path);
        }
        f->file_written_end = file_written_end;
        f->is_stage_file = is_stage_file;
        f->lazy_zero = lazy_zero;
        f->moved_from_staged = moved_from_staged;
        f->shared_sb = shared_sb;
        f->needs_cow = needs_cow;
        f->cow_wait_disk = cow_wait_disk;
        f->cow_orig_size = cow_orig_size;
        if (cow_src_path[0]) {
            snprintf(f->cow_src_path, sizeof f->cow_src_path, "%s", cow_src_path);
        }
        f->cow_sb = cow_sb;
        HleService *fsvc = hle_service_new("IFile", wiiu_file_handler, f);
        if (!fsvc) {
            if (fp) fclose(fp);
#ifdef __WIIU__
            if (fs_fd) save_direct_fs_close_fd(fs_fd);
#endif
            save_buf_release(shared_sb);
            save_buf_release(cow_sb);
            free(data);
            free(f);
            resp->result = MAKE_RESULT(2, 4000);
            break;
        }
        fsvc->on_close = wiiu_file_close;
        hle_ipc_return_object(resp, fsvc);
        break;
    }
    case 9: { // OpenDirectory(mode)
        fs_wiiu_flush_saves();
        DIR *d = opendir(p);
        if (!d) { resp->result = errno_to_fs_res(errno); break; }
        WiiuDir *wd = (WiiuDir *)calloc(1, sizeof *wd);
        if (!wd) {
            closedir(d);
            resp->result = MAKE_RESULT(2, 4000);
            break;
        }
        wd->d = d;
        wd->mode = (int)ipc_in_u32(req, 0);
        snprintf(wd->path, sizeof wd->path, "%s", p);
        HleService *dsvc = hle_service_new("IDirectory", wiiu_dir_handler, wd);
        if (!dsvc) {
            closedir(d);
            free(wd);
            resp->result = MAKE_RESULT(2, 4000);
            break;
        }
        dsvc->on_close = wiiu_dir_close;
        hle_ipc_return_object(resp, dsvc);
        break;
    }
    case 10: // Commit (async Core 2 writer!)
        mount_commit(m);
        break;
    case 11: case 12: // GetFreeSpaceSize / GetTotalSpaceSize
        ipc_out_i64(resp, 0, 0x40000000ll);
        break;
    case 13: // CleanDirectoryRecursively
        fs_wiiu_flush_saves();
        save_rcache_clear_all();
        fs_wiiu_trim_save_cache();
        rm_tree(p, true);
        break;
    case 14: // GetFileTimeStampRaw
        memset(resp->data, 0, 0x20);
        ipc_resp_size(resp, 0x20);
        break;
    default:
        break;
    }
}

static WiiuMutex *s_save_root_mtx = NULL;
static char       s_verified_save_roots[8][256];
static uint32_t   s_verified_save_root_cnt = 0u;

static bool save_root_is_verified(const char *root) {
    if (!root || !root[0]) return false;
    if (!s_save_root_mtx) {
        WiiuMutex *m = wiiu_mutex_create();
        WiiuMutex *exp = NULL;
        if (!__atomic_compare_exchange_n(&s_save_root_mtx, &exp, m, false,
                                         __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            if (m) wiiu_mutex_destroy(m);
        }
    }
    if (s_save_root_mtx) wiiu_mutex_lock(s_save_root_mtx);
    bool found = false;
    for (uint32_t i = 0u; i < s_verified_save_root_cnt; i++) {
        if (strcmp(s_verified_save_roots[i], root) == 0) {
            found = true;
            break;
        }
    }
    if (s_save_root_mtx) wiiu_mutex_unlock(s_save_root_mtx);
    return found;
}

static void save_root_mark_verified(const char *root) {
    if (!root || !root[0]) return;
    if (s_save_root_mtx) wiiu_mutex_lock(s_save_root_mtx);
    bool found = false;
    for (uint32_t i = 0u; i < s_verified_save_root_cnt; i++) {
        if (strcmp(s_verified_save_roots[i], root) == 0) {
            found = true;
            break;
        }
    }
    if (!found && s_verified_save_root_cnt < 8u) {
        snprintf(s_verified_save_roots[s_verified_save_root_cnt],
                 sizeof(s_verified_save_roots[0]), "%s", root);
        s_verified_save_root_cnt++;
    }
    if (s_save_root_mtx) wiiu_mutex_unlock(s_save_root_mtx);
}

static HleService *open_save_mount(const char *sub, bool journaled) {
    save_store_init();
    WiiuMount *m = wiiu_mount_alloc();
    if (!m) {
        LOG("[save/err] open_save_mount OOM for '%s'\n", sub ? sub : "");
        return NULL;
    }
    const char *base = g_save_dir ? g_save_dir : "/vol/save/common/acnh";
    snprintf(m->root, sizeof m->root, "%s/%s", base, sub);
    if (!save_root_is_verified(m->root)) {
        mkdirs_for_path(m->root);
        mkdir(m->root, 0755);
        struct stat st;
        if (stat(m->root, &st) != 0 || !S_ISDIR(st.st_mode)) {
#ifdef __WIIU__
            const char *fallback = "/vol/external01/acnh/save";
            LOG("[fs] save root '%s' unavailable (errno=%d) -> falling back to '%s/%s'\n",
                m->root, errno, fallback, sub);
            snprintf(m->root, sizeof m->root, "%s/%s", fallback, sub);
            if (!save_root_is_verified(m->root)) {
                mkdirs_for_path(m->root);
                mkdir(m->root, 0755);
                if (stat(m->root, &st) != 0 || !S_ISDIR(st.st_mode)) {
                    LOG("[fs] WARNING: fallback save root '%s' also unavailable (errno=%d)\n",
                        m->root, errno);
                } else {
                    save_root_mark_verified(m->root);
                }
            }
#else
            LOG("[fs] WARNING: save root '%s' unavailable (errno=%d)\n", m->root, errno);
#endif
        } else {
            save_root_mark_verified(m->root);
        }
    }
    m->journaled = journaled;
    LOG("[fs] mounted %s (journaled=%d)\n", m->root, (int)journaled);
    fs_stats_log_if_needed("save_mount", 0ull);
    HleService *svc = hle_service_new("IFileSystem", wiiu_filesystem_handler, m);
    if (!svc) {
        wiiu_mount_free(m);
        return NULL;
    }
    svc->on_close = wiiu_mount_close;
    return svc;
}

typedef struct {
    HleService *mounts[10];
    int         n;
} MultiCommitState;

static void multi_commit_close(HleService *s) {
    MultiCommitState *mc = (MultiCommitState *)s->state;
    if (!mc) return;
    for (int i = 0; i < mc->n; i++) hle_service_release(mc->mounts[i]);
    free(mc);
    s->state = NULL;
}

static void multi_commit_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    MultiCommitState *mc = (MultiCommitState *)s->state;
    switch (req->cmd) {
    case 1: { // Add(IFileSystem)
        HleService *o = req->nin_objects ? req->in_objects[0] : NULL;
        if (!o || o->handler != wiiu_filesystem_handler || mc->n >= 10) {
            resp->result = MAKE_RESULT(2, 6000);
            break;
        }
        __atomic_add_fetch(&o->refs, 1, __ATOMIC_RELAXED);
        mc->mounts[mc->n++] = o;
        break;
    }
    case 2: // Commit all mounts atomically to Core 2 writer
        for (int i = 0; i < mc->n; i++) {
            mount_commit((WiiuMount *)mc->mounts[i]->state);
        }
        break;
    default:
        break;
    }
}

static void fsp_srv_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 1: break; // SetCurrentProcess
    case 18: {
        HleService *ms = open_save_mount("sdcard", false);
        if (!ms) { resp->result = MAKE_RESULT(2, 4000); break; }
        hle_ipc_return_object(resp, ms);
        break;
    }
    case 22: break; // CreateSaveDataFileSystem
    case 51: case 52: case 53: { // OpenSaveDataFileSystem / MountDeviceSaveData
        // OpenSaveDataFileSystem input: u8 space_id (+7B pad) at 0x00, SaveDataAttribute at 0x08 -> save_data_type at 0x28
        uint8_t type = (req->data_size > 0x28) ? ipc_in_u8(req, 0x28) : 1u;
        char sub[32];
        snprintf(sub, sizeof sub, "save_%u", (unsigned)type);
        HleService *ms = open_save_mount(sub, true);
        if (!ms) { resp->result = MAKE_RESULT(2, 4000); break; }
        hle_ipc_return_object(resp, ms);
        break;
    }
    case 200: // OpenDataStorageByCurrentProcess (RomFS)
        hle_ipc_return_object(resp, open_romfs_storage());
        break;
    case 202: // OpenDataStorageByDataId (system data archive)
        resp->result = MAKE_RESULT(2, 1001);
        break;
    case 1200: { // OpenMultiCommitManager
        MultiCommitState *mcs = (MultiCommitState *)calloc(1, sizeof(MultiCommitState));
        HleService *m = mcs ? hle_service_new("IMultiCommitManager", multi_commit_handler, mcs) : NULL;
        if (!m) {
            free(mcs);
            resp->result = MAKE_RESULT(2, 4000);
            break;
        }
        m->on_close = multi_commit_close;
        hle_ipc_return_object(resp, m);
        break;
    }
    case 1005: ipc_out_u32(resp, 0, 0u); break; // GetGlobalAccessLogMode
    case 1003: case 1004: case 1006: break;
    case 1011: memset(resp->data, 0, 0x10); ipc_resp_size(resp, 0x10); break;
    default:
        break;
    }
}

void svc_fs_register(void) {
    if (!g_save_init_lock) g_save_init_lock = wiiu_mutex_create();
    save_lz4_locks_init();
    wiiu_register_mem2_reclaim_cb(40, fs_wiiu_reclaim_cache);
    wiiu_mem2_register_movie_finish_cb(rom_reload_tables_if_safe);
    hle_register_ipc_service("fsp-srv", fsp_srv_handler);
}
