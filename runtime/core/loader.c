// 100% Big-Endian safe NSO0 loader, MOD0/ELF64 dynamic linker, and ACNH v1.0.0 MEM2 heap budget patcher.
// Uses ppc-lz4 (LZ4_decompress_safe) and loads only `main` + `sdk` (subsdk0 is replaced by movie_wiiu.c HLE).
#include <lz4.h>
#include <zstd.h>
#include <zstd_errors.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __WIIU__
#include <coreinit/filesystem.h>
#endif

#include "acnh_bot.h"
#include "acnh_perf_hooks.h"
#include "fontll_hle.h"
#include "game_hot_hle.h"
#include "game_hot_hle_t2.h"
#include "game_hot_hle_t3.h"
#include "game_hot_hle_t4.h"
#include "game_hot_hle_t5.h"
#include "game_hot_hle_t6.h"
#include "game_hot_hle_t7.h"
#include "game_hot_hle_t9.h"
#include "game_hot_hle_t10.h"
#include "game_hot_hle_t11.h"
#include "game_hot_hle_t11_wk.h"
#include "game_hot_hle_t12_mdl.h"
#include "game_hot_hle_t12_nvn.h"
#include "game_hot_hle_t12_sys.h"
#include "game_hot_hle_t13_hk.h"
#include "game_hot_hle_t13_fld.h"
#include "game_hot_hle_t14_wait.h"
#include "game_hot_hle_t14_gfx.h"
#include "game_hot_hle_t15_draw.h"
#include "game_hot_hle_t15_ui_hk.h"
#include "game_hot_hle_t16_cull.h"
#include "game_hot_hle_t16_misc.h"
extern void game_hot_hle_t17_cloth_register(void);
extern void game_hot_hle_t18_phive_register(void);
extern void game_hot_hle_t19_p1_register(void);
extern void game_hot_hle_t18_p1_register(void);
extern void game_hot_hle_t20_cloth_sub_register(void);
extern void game_hot_hle_t20_cloth2_register(void);
extern void game_hot_hle_t20_hot_register(void);
extern void game_hot_hle_t21_island_register(void);
extern void game_hot_hle_t22_render_smp_register(void);
extern void game_hot_hle_t23_gsys_register(void);
extern void game_hot_hle_t23_world_register(void);
extern void game_hot_hle_t23_p1_register(void);
extern void game_hot_hle_t23_phive_register(void);
extern void game_hot_hle_t24_p1_hot_register(void);
extern void game_hot_hle_t25_phive_grp_register(void);
extern void game_hot_hle_t26_island_hot_register(void);
extern void game_hot_hle_t27_cold_leaves_register(void);
extern void game_hot_hle_t28_world_hot_register(void);
extern void game_hot_hle_t29_final_hot_register(void);
extern void game_hot_hle_t30_ui_draw_register(void);
#include "game_hot_hle_t31_audio_dsp.h"
extern void game_hot_hle_t32_player_p23_register(void);
extern void game_hot_hle_t33_island_cold_register(void);
extern void game_hot_hle_t34_p1_serial_register(void);
extern void game_hot_hle_t35_human_p23_register(void);
extern void game_hot_hle_t36_jq_nngfx_register(void);
extern void game_hot_hle_t37_xlink_p3_register(void);
extern void game_hot_hle_t38_phive_as_register(void);
extern void game_hot_hle_t39_field_jq_hot_register(void);
extern void game_hot_hle_t40_render_jq_register(void);
extern void game_hot_hle_t41_amc_p23_hot_register(void);
extern void game_hot_hle_t42_main_outside_register(void);
extern void game_hot_hle_t43_as_npc_hot_register(void);
extern void game_hot_hle_t44_amc_hot_register(void);
extern void game_hot_hle_t45_render_eui_k_register(void);
extern void game_hot_hle_t46_p1_walk_k_register(void);
extern void game_hot_hle_t47_p23_as_k_register(void);
extern void game_hot_hle_t48_register(void);
extern void game_hot_hle_t49_register(void);
extern void game_hot_hle_t50_register(void);
extern void game_hot_hle_t51_register(void);
extern void game_hot_hle_t52_register(void);
extern void game_hot_hle_t54_wave_q11_register(void);
extern void game_hot_hle_t55_wave_q13_register(void);
extern void game_hot_hle_t56_wave_w_register(void);
#include "game_hot_hle_t57_wave_w4.h"
extern void hle_game_029d7540(Cpu *c);
extern void hle_game_02a08280(Cpu *c);
extern void hle_game_02a08370(Cpu *c);
extern void hle_game_0311eda0(Cpu *c);
extern void hle_game_02ab7c60(Cpu *c);
extern void hle_game_010d45c0(Cpu *c);
extern void hle_game_017371c0(Cpu *c);
extern void hle_game_0174d230(Cpu *c);
extern void hle_game_01768dc0(Cpu *c);
#ifdef __WIIU__
extern void gx2_guest_mark_dirty(uint64_t guest_addr, uint64_t size);
extern void gx2_tex_sweep_scene_rts(void);
#endif
extern void nvn_cmdbuf_free_overflow_range(uint64_t base, uint64_t size);
#include "nn_os_hot_hle.h"
#include "acnh_telemetry.h"
#include "generated/memory_budget_gen.h"
#include "hle_registry.h"
#include "guest_mem.h"
#include "kernel.h"
#include "nvn.h"
#include "rt.h"

// Shared Wave V boot/stage/RomFS contracts with sibling runtime TUs:
// - main_wiiu.c sets g_boot_prefix_zeroed = 1 after espresso_memset_zero() of [GUEST_LO, HEAP_BASE).
// - kernel.c provides kernel_notify_stage_loading() / kernel_notify_ui_loading() to boost loading threads.
// - acnh_bot.c provides acnh_bot_on_actor_heap() to track indoor workbench/ATM/lost-box actors.
// - fs_wiiu.c provides fs_rom_read_wlz4_blob_into() to fetch raw post-header LZ4 blocks for pbc-cache RAM pool.
int g_boot_prefix_zeroed = 0;
extern void kernel_notify_stage_loading(void) __attribute__((weak));
extern void kernel_notify_ui_loading(void) __attribute__((weak));
extern void kernel_note_ui_io_activity(void) __attribute__((weak));
extern void t12_eui_calc_join_if_pending(void) __attribute__((weak));
extern bool g_gx2_retail_mem_policy __attribute__((weak));
extern void acnh_bot_on_actor_heap(const char *name, uint64_t heap_ga) __attribute__((weak));
extern bool fs_rom_read_wlz4_blob_into(const char *path, uint8_t *dst, size_t dst_cap,
                                       size_t *out_csz, uint32_t *out_usz) __attribute__((weak));

// ============================================================================
// Reusable ZSTD_DStream Cache + 64 KiB Emergency Decomp Scratch + Pressure API
// ============================================================================
#define LOADER_DECOMP_SCRATCH_BYTES 65536u
static uint8_t        s_decomp_scratch[LOADER_DECOMP_SCRATCH_BYTES] __attribute__((aligned(64)));
static WiiuFastMutex  s_decomp_scratch_lock;
static bool           s_decomp_scratch_in_use = false;

static WiiuFastMutex  s_zstd_ds_lock;
static ZSTD_DStream  *s_reusable_zstd_ds = NULL;
static bool           s_zstd_ds_in_use   = false;
static volatile int   s_decomp_fastlocks_ready = 0;

static void loader_decomp_fastlocks_ensure(void) {
    if (__builtin_expect(__atomic_load_n(&s_decomp_fastlocks_ready, __ATOMIC_ACQUIRE) == 2, 1)) {
        return;
    }
    int expected = 0;
    if (__atomic_compare_exchange_n(&s_decomp_fastlocks_ready, &expected, 1, false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        wiiu_fast_mutex_init(&s_decomp_scratch_lock, "AcnhDecompScratch");
        wiiu_fast_mutex_init(&s_zstd_ds_lock, "AcnhZstdDStream");
        __atomic_store_n(&s_decomp_fastlocks_ready, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&s_decomp_fastlocks_ready, __ATOMIC_ACQUIRE) != 2) {
            wiiu_thread_yield();
        }
    }
}

static uint8_t *loader_decomp_scratch_acquire(size_t needed, uint32_t site_tag) {
    if (needed == 0u || needed > LOADER_DECOMP_SCRATCH_BYTES) return NULL;
    loader_decomp_fastlocks_ensure();
    wiiu_fast_mutex_lock(&s_decomp_scratch_lock);
    if (s_decomp_scratch_in_use) {
        wiiu_fast_mutex_unlock(&s_decomp_scratch_lock);
        return NULL;
    }
    s_decomp_scratch_in_use = true;
    wiiu_fast_mutex_unlock(&s_decomp_scratch_lock);
    acnh_anomaly_report(FDR_MEM_DECOMP_SCRATCH, FDR_SEV_WARN, ANOM_MEM_DECOMP_SCRATCH,
                        site_tag, (uint32_t)needed, (uint64_t)wiiu_mem2_free_bytes(), false);
    return s_decomp_scratch;
}

static void loader_decomp_scratch_release(uint8_t *buf) {
    if (buf != s_decomp_scratch) return;
    loader_decomp_fastlocks_ensure();
    wiiu_fast_mutex_lock(&s_decomp_scratch_lock);
    s_decomp_scratch_in_use = false;
    wiiu_fast_mutex_unlock(&s_decomp_scratch_lock);
}

static ZSTD_DStream *loader_zstd_acquire_dstream(bool *out_is_reusable) {
    *out_is_reusable = false;
    loader_decomp_fastlocks_ensure();
    wiiu_fast_mutex_lock(&s_zstd_ds_lock);
    if (s_reusable_zstd_ds && !s_zstd_ds_in_use) {
        s_zstd_ds_in_use = true;
        ZSTD_DStream *ds = s_reusable_zstd_ds;
        wiiu_fast_mutex_unlock(&s_zstd_ds_lock);
        *out_is_reusable = true;
        return ds;
    }
    bool slot_empty = (!s_reusable_zstd_ds && !s_zstd_ds_in_use);
    if (slot_empty) {
        s_zstd_ds_in_use = true;
    }
    wiiu_fast_mutex_unlock(&s_zstd_ds_lock);

    ZSTD_DStream *fresh = ZSTD_createDStream();
    if (slot_empty) {
        wiiu_fast_mutex_lock(&s_zstd_ds_lock);
        if (fresh) {
            s_reusable_zstd_ds = fresh;
            *out_is_reusable = true;
        } else {
            s_zstd_ds_in_use = false;
        }
        wiiu_fast_mutex_unlock(&s_zstd_ds_lock);
        return fresh;
    }
    if (fresh) {
        return fresh;
    }
    // Under MEM2 pressure when concurrent core holds s_reusable_zstd_ds, wait briefly (<= 500 ms)
    for (int wait_i = 0; wait_i < 250; wait_i++) {
        wiiu_sleep_ns(2000000ull);
        wiiu_fast_mutex_lock(&s_zstd_ds_lock);
        if (s_reusable_zstd_ds && !s_zstd_ds_in_use) {
            s_zstd_ds_in_use = true;
            ZSTD_DStream *ds = s_reusable_zstd_ds;
            wiiu_fast_mutex_unlock(&s_zstd_ds_lock);
            *out_is_reusable = true;
            return ds;
        }
        wiiu_fast_mutex_unlock(&s_zstd_ds_lock);
    }
    return NULL;
}

static void loader_zstd_release_dstream(ZSTD_DStream *ds, bool is_reusable) {
    if (!ds) return;
    if (is_reusable) {
        wiiu_fast_mutex_lock(&s_zstd_ds_lock);
        s_zstd_ds_in_use = false;
        wiiu_fast_mutex_unlock(&s_zstd_ds_lock);
    } else {
        ZSTD_freeDStream(ds);
    }
}

static bool loader_zstd_free_idle_dstream(void) {
    if (__atomic_load_n(&s_decomp_fastlocks_ready, __ATOMIC_ACQUIRE) != 2) return false;
    wiiu_fast_mutex_lock(&s_zstd_ds_lock);
    ZSTD_DStream *victim = NULL;
    if (s_reusable_zstd_ds && !s_zstd_ds_in_use) {
        victim = s_reusable_zstd_ds;
        s_reusable_zstd_ds = NULL;
    }
    wiiu_fast_mutex_unlock(&s_zstd_ds_lock);
    if (victim) {
        ZSTD_freeDStream(victim);
        return true;
    }
    return false;
}

static AcnhMemPressure loader_check_mem_pressure_ex(const char *site, Cpu *c);
static AcnhMemPressure loader_check_mem_pressure(const char *site);

Module g_modules[MAX_MODULES];
int    g_nmodules = 0;
static uint64_t g_mod_hash[MAX_MODULES];

enum {
    DT_NULL         = 0,
    DT_PLTRELSZ     = 2,
    DT_HASH         = 4,
    DT_STRTAB       = 5,
    DT_SYMTAB       = 6,
    DT_RELA         = 7,
    DT_RELASZ       = 8,
    DT_INIT         = 12,
    DT_FINI         = 13,
    DT_JMPREL       = 23,
    DT_INIT_ARRAY   = 25,
    DT_FINI_ARRAY   = 26,
    DT_INIT_ARRAYSZ = 27,
    DT_FINI_ARRAYSZ = 28,
};

enum {
    R_AARCH64_ABS64     = 257,
    R_AARCH64_GLOB_DAT  = 1025,
    R_AARCH64_JUMP_SLOT = 1026,
    R_AARCH64_RELATIVE  = 1027,
};

typedef struct Elf64Sym {
    uint32_t name;
    uint8_t  info;
    uint8_t  other;
    uint16_t shndx;
    uint64_t value;
    uint64_t size;
} Elf64Sym;

typedef struct Elf64Rela {
    uint64_t off;
    uint64_t info;
    int64_t  addend;
} Elf64Rela;

// Compatibility LZ4 block decompression wrapper for any runtime callers
size_t rt_lz4_decompress(const uint8_t *src, size_t srclen, uint8_t *dst, size_t dstlen) {
    int r = LZ4_decompress_safe((const char *)src, (char *)dst, (int)srclen, (int)dstlen);
    return r >= 0 ? (size_t)r : 0;
}

static void free_nso_buf(uint8_t *buf, size_t len, bool from_arena) {
    if (!buf) return;
    if (buf == s_decomp_scratch) {
        loader_decomp_scratch_release(buf);
        return;
    }
    if (from_arena) {
        // At boot (before svcSetHeapSize), arena-tail staging lies strictly inside
        // [HEAP_BASE, HEAP_BASE + g_heap_max), which svcSetHeapSize immediately zeroes
        // via espresso_memset_zero (dcbz). Skip redundant memset at boot.
        if (kernel_heap_size() != 0ull) {
            memset(buf, 0, len);
        }
    } else {
        wiiu_mem2_free(buf);
    }
}

static uint8_t *alloc_nso_stage(size_t ulen, bool *out_from_arena) {
    *out_from_arena = false;
    if (ulen == 0) return NULL;
    size_t aligned_sz = (ulen + 63u) & ~(size_t)63u;
    // Before any guest code runs, stage compressed NSO segments in the top tail of the
    // guest heap window [HEAP_BASE, HEAP_BASE + g_heap_max) (strictly below VPOOL!)
    // so MEM2 peak stays flat AND svcSetHeapSize dcbz-zeroes it automatically.
    uint64_t heap_end_ga = HEAP_BASE + g_heap_max;
    if (g_guest_arena != NULL &&
        g_heap_max >= (4ull << 20) &&
        heap_end_ga > GUEST_LO &&
        aligned_sz <= (size_t)(g_heap_max / 2ull)) {
        size_t heap_end_off = (size_t)(heap_end_ga - GUEST_LO);
        if (heap_end_off <= g_guest_arena_size &&
            aligned_sz <= heap_end_off &&
            (GUEST_LO + (uint64_t)(heap_end_off - aligned_sz)) >= HEAP_BASE) {
            *out_from_arena = true;
            return g_guest_arena + heap_end_off - aligned_sz;
        }
    }
    // Pad fallback allocation to a 64B multiple for safe direct Cafe OS FSA DMA.
    uint8_t *p = (uint8_t *)wiiu_mem2_alloc(aligned_sz, 64);
    if (!p) {
        p = loader_decomp_scratch_acquire(ulen, 0x4E534F30u);
    }
    return p;
}

static Elf64Sym read_sym(const Module *m, uint64_t idx) {
    uint64_t a = m->symtab + idx * 24ull;
    Elf64Sym s;
    s.name  = g_ld32(a + 0);
    s.info  = g_ld8(a + 4);
    s.other = g_ld8(a + 5);
    s.shndx = g_ld16(a + 6);
    s.value = g_ld64(a + 8);
    s.size  = g_ld64(a + 16);
    return s;
}

static Elf64Rela read_rela(uint64_t base_addr, uint64_t idx) {
    uint64_t a = base_addr + idx * 24ull;
    Elf64Rela r;
    r.off    = g_ld64(a + 0);
    r.info   = g_ld64(a + 8);
    r.addend = (int64_t)g_ld64(a + 16);
    return r;
}

static const char *sym_name(const Module *m, uint32_t name_off) {
    return (const char *)g_cptr(m->strtab + (uint64_t)name_off);
}

// Fast Cafe OS direct FSA NSO reader on __WIIU__ (512 KiB aligned DMA chunks + 4 KiB 64B-aligned
// heap bounce buffer for headers/unaligned tails; zero stack bloat & zero BUFSIZ=1024 overhead),
// with automatic stdio fallback on host or non-FSA paths.
#ifdef __WIIU__
#define NSO_FSA_DIRECT_MAX  524288u  // 512 KiB max single Cafe OS FSReadFileWithPos DMA (matches fs_wiiu.c)
#define NSO_FSA_BOUNCE_SIZE 4096u

typedef struct __attribute__((aligned(64))) NsoFsaCtx {
    FSClient     client;
    FSCmdBlock   cmd;
    uint8_t      bounce[NSO_FSA_BOUNCE_SIZE];
    FSFileHandle fh;
    bool         client_ready;
} NsoFsaCtx;
#endif

typedef struct NsoReader {
    FILE      *fp;
#ifdef __WIIU__
    NsoFsaCtx *fsa;
#endif
    size_t     file_size;
} NsoReader;

static void nso_reader_close(NsoReader *r) {
    if (!r) return;
#ifdef __WIIU__
    if (r->fsa) {
        if (r->fsa->fh && r->fsa->client_ready) {
            FSCloseFile(&r->fsa->client, &r->fsa->cmd, r->fsa->fh, FS_ERROR_FLAG_ALL);
            r->fsa->fh = 0;
        }
        if (r->fsa->client_ready) {
            FSDelClient(&r->fsa->client, FS_ERROR_FLAG_ALL);
            r->fsa->client_ready = false;
        }
        wiiu_mem2_free(r->fsa);
        r->fsa = NULL;
    }
#endif
    if (r->fp) {
        fclose(r->fp);
        r->fp = NULL;
    }
}

static bool nso_reader_open(NsoReader *r, const char *path) {
    memset(r, 0, sizeof(*r));
#ifdef __WIIU__
    NsoFsaCtx *fsa = (NsoFsaCtx *)wiiu_mem2_alloc(sizeof(NsoFsaCtx), 64u);
    if (fsa) {
        memset(fsa, 0, sizeof(*fsa));
        FSInit();
        if (FSAddClient(&fsa->client, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
            FSInitCmdBlock(&fsa->cmd);
            fsa->client_ready = true;
            FSFileHandle fh = 0;
            FSStatus rc = FSOpenFile(&fsa->client, &fsa->cmd, path, "r", &fh, FS_ERROR_FLAG_ALL);
            if ((rc != FS_STATUS_OK || !fh) && strncmp(path, "sd:/", 4) == 0) {
                char fsa_path[512];
                int n = snprintf(fsa_path, sizeof(fsa_path), "/vol/external01/%s", path + 4);
                if (n > 0 && (size_t)n < sizeof(fsa_path)) {
                    rc = FSOpenFile(&fsa->client, &fsa->cmd, fsa_path, "r", &fh, FS_ERROR_FLAG_ALL);
                }
            }
            if (rc == FS_STATUS_OK && fh) {
                FSStat st;
                memset(&st, 0, sizeof(st));
                if (FSGetStatFile(&fsa->client, &fsa->cmd, fh, &st, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
                    fsa->fh = fh;
                    r->fsa = fsa;
                    r->file_size = (size_t)st.size;
                    return true;
                }
                FSCloseFile(&fsa->client, &fsa->cmd, fh, FS_ERROR_FLAG_ALL);
            }
            FSDelClient(&fsa->client, FS_ERROR_FLAG_ALL);
        }
        wiiu_mem2_free(fsa);
    }
#endif
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return false;
    }
    long fsz_l = ftell(f);
    if (fsz_l < 0) {
        fclose(f);
        return false;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return false;
    }
    r->fp = f;
    r->file_size = (size_t)fsz_l;
    return true;
}

static bool nso_reader_read_at(NsoReader *r, uint32_t off, uint8_t *dst, size_t want, bool dst_dma_safe) {
    if (want == 0u) return true;
#ifdef __WIIU__
    if (r->fsa && r->fsa->fh) {
        size_t done = 0u;
        while (done < want) {
            size_t rem = want - done;
            uint8_t *cur_dst = dst + done;
            uint32_t cur_pos = off + (uint32_t)done;
            bool use_direct = dst_dma_safe && ((((uintptr_t)cur_dst) & 63u) == 0u);
            uint32_t chunk = use_direct
                ? (uint32_t)(rem > NSO_FSA_DIRECT_MAX ? NSO_FSA_DIRECT_MAX : rem)
                : (uint32_t)(rem > NSO_FSA_BOUNCE_SIZE ? NSO_FSA_BOUNCE_SIZE : rem);
            FSStatus rc = FSReadFileWithPos(&r->fsa->client, &r->fsa->cmd,
                                            use_direct ? cur_dst : r->fsa->bounce,
                                            1u, chunk, cur_pos,
                                            r->fsa->fh, 0u, FS_ERROR_FLAG_ALL);
            if (rc <= 0) return false;
            size_t got = (size_t)rc;
            if (got > (size_t)chunk) got = (size_t)chunk;
            if (!use_direct) {
                memcpy(cur_dst, r->fsa->bounce, got);
            }
            done += got;
        }
        return done == want;
    }
#else
    (void)dst_dma_safe;
#endif
    if (!r->fp) return false;
    if (fseek(r->fp, (long)off, SEEK_SET) != 0) return false;
    return fread(dst, 1, want, r->fp) == want;
}

static void load_nso(Module *m, const char *path, uint64_t base, uint64_t slot_limit) {
    NsoReader rd;
    if (!nso_reader_open(&rd, path)) FATAL("cannot open NSO0 module: %s", path);
    if (rd.file_size < 0x100u) { nso_reader_close(&rd); FATAL("truncated NSO0 module: %s", path); }
    size_t len = rd.file_size;

    uint8_t nso_hdr[0x100];
    if (!nso_reader_read_at(&rd, 0u, nso_hdr, sizeof(nso_hdr), false) || memcmp(nso_hdr, "NSO0", 4) != 0) {
        nso_reader_close(&rd);
        FATAL("cannot load NSO0 module: %s", path);
    }

    uint32_t flags = le_ld32(nso_hdr + 0x0C);
    uint32_t seg_file[3], seg_mem[3], seg_size[3], seg_csize[3];
    for (int i = 0; i < 3; i++) {
        seg_file[i]  = le_ld32(nso_hdr + 0x10 + (size_t)i * 0x10 + 0);
        seg_mem[i]   = le_ld32(nso_hdr + 0x10 + (size_t)i * 0x10 + 4);
        seg_size[i]  = le_ld32(nso_hdr + 0x10 + (size_t)i * 0x10 + 8);
        seg_csize[i] = le_ld32(nso_hdr + 0x60 + (size_t)i * 4);
    }
    uint32_t bss = le_ld32(nso_hdr + 0x3C);

    // Log 32-byte build ID (at nso_hdr + 0x40)
    char bid[65];
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        uint8_t b = nso_hdr[0x40 + i];
        bid[i * 2]     = hex[b >> 4];
        bid[i * 2 + 1] = hex[b & 0xF];
    }
    bid[64] = '\0';

    uint64_t size = ((uint64_t)seg_mem[2] + (uint64_t)seg_size[2] + (uint64_t)bss + 0x3FFFull) & ~0x3FFFull;
    if (size > slot_limit) {
        nso_reader_close(&rd);
        FATAL("%s size 0x%llx exceeds slot limit 0x%llx", m->name,
              (unsigned long long)size, (unsigned long long)slot_limit);
    }
    bool skip_text = (base + (uint64_t)seg_mem[0] < GUEST_LO);
    uint64_t mapped_lo = (base < GUEST_LO) ? GUEST_LO : base;
    if (skip_text && base + (uint64_t)seg_mem[1] < GUEST_LO) {
        nso_reader_close(&rd);
        FATAL("%s .rodata at 0x%llx is below GUEST_LO 0x%llx", m->name,
              (unsigned long long)(base + (uint64_t)seg_mem[1]), (unsigned long long)GUEST_LO);
    }
    if (base + size < mapped_lo || (base + size - GUEST_LO) > g_guest_arena_size) {
        nso_reader_close(&rd);
        FATAL("%s at 0x%llx..0x%llx outside guest arena (0x%zx)", m->name,
              (unsigned long long)base, (unsigned long long)(base + size), g_guest_arena_size);
    }

    // If .text is below GUEST_LO (reclaimed main .text), seek directly to seg 0 and read ONLY
    // the first <= 4 KiB to partially decompress MOD0 — skipping ~17.6 MiB of dead .text SD I/O!
    uint32_t mod0_off = 0, magic = 0;
    int32_t  dyn_rel = 0;
    bool     have_mod0 = false;
    if (skip_text && seg_size[0] >= 16) {
        uint8_t hdr[256];
        size_t want = seg_size[0] < sizeof(hdr) ? seg_size[0] : sizeof(hdr);
        int got = 0;
        if (flags & 1u) {
            if ((size_t)seg_file[0] + (size_t)seg_csize[0] > len) {
                nso_reader_close(&rd);
                FATAL("%s seg 0 truncated compressed data", m->name);
            }
            uint8_t head_buf[4096];
            size_t head_sz = (seg_csize[0] < sizeof(head_buf)) ? (size_t)seg_csize[0] : sizeof(head_buf);
            if (!nso_reader_read_at(&rd, seg_file[0], head_buf, head_sz, false)) {
                nso_reader_close(&rd);
                FATAL("%s seg 0 head read failed", m->name);
            }
            int target = want < 64 ? (int)want : 64;
            got = LZ4_decompress_safe_partial((const char *)head_buf, (char *)hdr,
                                              (int)head_sz, target, (int)sizeof(hdr));
        } else {
            if ((size_t)seg_file[0] + want > len) {
                nso_reader_close(&rd);
                FATAL("%s seg 0 truncated raw data", m->name);
            }
            if (!nso_reader_read_at(&rd, seg_file[0], hdr, want, false)) {
                nso_reader_close(&rd);
                FATAL("%s seg 0 raw head read failed", m->name);
            }
            got = (int)want;
        }
        if (got < 16) {
            nso_reader_close(&rd);
            FATAL("%s: partial text decompress failed (%d)", m->name, got);
        }
        mod0_off = le_ld32(hdr + 4);
        if ((uint64_t)mod0_off + 8ull <= (uint64_t)got) {
            magic   = le_ld32(hdr + mod0_off);
            dyn_rel = (int32_t)le_ld32(hdr + mod0_off + 4);
            have_mod0 = true;
        }
    }

    // Skip redundant 43.2 MiB zero pass when main_wiiu.c just dcbz-zeroed the 50 MiB boot prefix.
    if (!(g_boot_prefix_zeroed != 0 && mapped_lo >= GUEST_LO && (base + size) <= HEAP_BASE)) {
        g_zero(mapped_lo, (size_t)(base + size - mapped_lo));
    }

    bool raw_from_arena = false;
    for (int i = 0; i < 3; i++) {
        if (seg_size[i] == 0) continue;
        if (i == 0 && skip_text) {
            LOG("[loader] %-5s skipping .text seg 0 (0x%08llx..0x%08llx, %llu.%02llu MiB reclaimed, %llu.%02llu MiB SD read skipped)\n",
                m->name, (unsigned long long)(base + (uint64_t)seg_mem[0]),
                (unsigned long long)(base + (uint64_t)seg_mem[0] + (uint64_t)seg_size[0]),
                (unsigned long long)((uint64_t)seg_size[0] >> 20),
                (unsigned long long)((((uint64_t)seg_size[0] & 0xFFFFFull) * 100ull) >> 20),
                (unsigned long long)((uint64_t)seg_csize[0] >> 20),
                (unsigned long long)((((uint64_t)seg_csize[0] & 0xFFFFFull) * 100ull) >> 20));
            continue;
        }
        if ((uint64_t)seg_mem[i] + (uint64_t)seg_size[i] > size) {
            nso_reader_close(&rd);
            FATAL("%s seg %d overflows image size", m->name, i);
        }
        uint8_t *dst = (uint8_t *)g_ptr(base + (uint64_t)seg_mem[i]);
        if (flags & (1u << i)) {
            if ((size_t)seg_file[i] + (size_t)seg_csize[i] > len) {
                nso_reader_close(&rd);
                FATAL("%s seg %d truncated compressed data", m->name, i);
            }
            bool seg_from_arena = false;
            uint8_t *cbuf = alloc_nso_stage((size_t)seg_csize[i], &seg_from_arena);
            if (!cbuf) {
                nso_reader_close(&rd);
                FATAL("%s seg %d OOM staging %u bytes", m->name, i, seg_csize[i]);
            }
            if (seg_from_arena) raw_from_arena = true;
            if (!nso_reader_read_at(&rd, seg_file[i], cbuf, (size_t)seg_csize[i], true)) {
                free_nso_buf(cbuf, (size_t)seg_csize[i], seg_from_arena);
                nso_reader_close(&rd);
                FATAL("%s seg %d read failed", m->name, i);
            }
            int got = LZ4_decompress_safe((const char *)cbuf, (char *)dst,
                                          (int)seg_csize[i], (int)seg_size[i]);
            free_nso_buf(cbuf, (size_t)seg_csize[i], seg_from_arena);
            if (got != (int)seg_size[i]) {
                nso_reader_close(&rd);
                FATAL("LZ4_decompress_safe %s seg %d failed: got %d != %u", m->name, i, got, seg_size[i]);
            }
        } else {
            if ((size_t)seg_file[i] + (size_t)seg_size[i] > len) {
                nso_reader_close(&rd);
                FATAL("%s seg %d truncated raw data", m->name, i);
            }
            bool raw_dma_safe = ((uint64_t)seg_mem[i] + (((uint64_t)seg_size[i] + 63ull) & ~63ull)) <= size;
            if (!nso_reader_read_at(&rd, seg_file[i], dst, (size_t)seg_size[i], raw_dma_safe)) {
                nso_reader_close(&rd);
                FATAL("%s seg %d raw read failed", m->name, i);
            }
        }
    }
    nso_reader_close(&rd);

    m->base      = base;
    m->size      = size;
    m->text_off  = seg_mem[0];
    m->text_size = seg_size[0];
    m->ro_off    = seg_mem[1];
    m->ro_size   = seg_size[1];
    m->data_off  = seg_mem[2];
    m->data_size = (uint64_t)seg_size[2] + (uint64_t)bss;

    // Parse MOD0 header (endian-safe via g_ld32 or pre-extracted partial text header)
    if (!have_mod0) {
        if (!skip_text) mod0_off = g_ld32(base + 4);
        uint64_t mod_addr = base + (uint64_t)mod0_off;
        if (mod_addr < GUEST_LO) {
            FATAL("%s: MOD0 at 0x%llx below GUEST_LO", m->name, (unsigned long long)mod_addr);
        }
        magic   = g_ld32(mod_addr);
        dyn_rel = (int32_t)g_ld32(mod_addr + 4);
    }
    uint64_t mod = base + (uint64_t)mod0_off;
    if (magic != 0x30444F4Du) {  // "MOD0" in little-endian
        FATAL("%s: bad MOD0 magic 0x%08x at 0x%llx", m->name, magic, (unsigned long long)mod);
    }
    m->dynamic = (uint64_t)((int64_t)mod + (int64_t)dyn_rel);

    ptrdiff_t mod_idx = m - g_modules;
    if (mod_idx >= 0 && mod_idx < MAX_MODULES) g_mod_hash[mod_idx] = 0;

    for (uint64_t dp = m->dynamic; ; dp += 16) {
        uint64_t tag = g_ld64(dp);
        uint64_t val = g_ld64(dp + 8);
        if (tag == DT_NULL) break;
        switch (tag) {
        case DT_SYMTAB:       m->symtab        = base + val; break;
        case DT_STRTAB:       m->strtab        = base + val; break;
        case DT_HASH:
            if (mod_idx >= 0 && mod_idx < MAX_MODULES) g_mod_hash[mod_idx] = base + val;
            m->nsyms = g_ld32(base + val + 4);
            break;
        case DT_INIT:         m->init          = base + val; break;
        case DT_FINI:         m->fini          = base + val; break;
        case DT_INIT_ARRAY:   m->init_array    = base + val; break;
        case DT_INIT_ARRAYSZ: m->init_array_sz = val; break;
        case DT_FINI_ARRAY:   m->fini_array    = base + val; break;
        case DT_FINI_ARRAYSZ: m->fini_array_sz = val; break;
        default: break;
        }
    }

    LOG("[loader] %-5s base=0x%08llx size=0x%07llx (text=0x%llx ro=0x%llx data+bss=0x%llx) syms=%llu%s\n",
        m->name, (unsigned long long)base, (unsigned long long)size,
        (unsigned long long)m->text_size, (unsigned long long)m->ro_size,
        (unsigned long long)m->data_size, (unsigned long long)m->nsyms,
        raw_from_arena ? " [arena-tail]" : "");
    LOG("[loader] %-5s build_id=%s\n", m->name, bid);
}

static uint32_t elf_hash(const char *name) {
    uint32_t h = 0;
    const unsigned char *p = (const unsigned char *)name;
    while (*p) {
        h = (h << 4) + (uint32_t)(*p++);
        uint32_t g = h & 0xF0000000u;
        if (g) h ^= g >> 24;
        h &= ~g;
    }
    return h;
}

uint64_t loader_find_symbol(const char *name) {
    if (!name) return 0;
    uint32_t hv = elf_hash(name);
    for (int mi = 0; mi < g_nmodules; mi++) {
        const Module *m = &g_modules[mi];
        if (!m->symtab || !m->strtab) continue;
        uint64_t htab = g_mod_hash[mi];
        if (htab != 0) {
            uint32_t nbuckets = g_ld32(htab + 0ull);
            uint32_t nchains  = g_ld32(htab + 4ull);
            if (nbuckets > 0u && nchains > 0u) {
                uint64_t buckets = htab + 8ull;
                uint64_t chains  = buckets + (uint64_t)nbuckets * 4ull;
                uint32_t idx = g_ld32(buckets + (uint64_t)(hv % nbuckets) * 4ull);
                uint32_t steps = 0;
                while (idx != 0u && idx < nchains && steps < nchains) {
                    Elf64Sym s = read_sym(m, idx);
                    if (s.shndx != 0 && strcmp(sym_name(m, s.name), name) == 0) {
                        return m->base + s.value;
                    }
                    idx = g_ld32(chains + (uint64_t)idx * 4ull);
                    steps++;
                }
                continue;
            }
        }
        for (uint64_t i = 1; i < m->nsyms; i++) {
            Elf64Sym s = read_sym(m, i);
            if (s.shndx != 0 && strcmp(sym_name(m, s.name), name) == 0) {
                return m->base + s.value;
            }
        }
    }
    return 0;
}

const char *loader_symbol_at(uint64_t addr, uint64_t *offset) {
    const char *best = NULL;
    uint64_t best_addr = 0;
    for (int mi = 0; mi < g_nmodules; mi++) {
        const Module *m = &g_modules[mi];
        if (addr < m->base || addr >= m->base + m->size) continue;
        if (!m->symtab || !m->strtab) continue;
        for (uint64_t i = 1; i < m->nsyms; i++) {
            Elf64Sym s = read_sym(m, i);
            uint64_t a = m->base + s.value;
            if (s.shndx != 0 && (s.info & 0xFu) == 2u && a <= addr && a > best_addr) {
                best = sym_name(m, s.name);
                best_addr = a;
            }
        }
    }
    if (offset) *offset = best ? (addr - best_addr) : 0;
    return best;
}

static uint64_t resolve_sym(const Module *m, uint32_t symidx, int *out_hle_kind) {
    Elf64Sym s = read_sym(m, symidx);
    const char *name = sym_name(m, s.name);
    // Host HLE implementation wins over guest SDK / weak symbols
    if (s.shndx != 0) {
        if (out_hle_kind) *out_hle_kind = 0;
        return m->base + s.value;
    }
    HostFn impl = hle_lookup_impl(name);
    if (impl) {
        if (out_hle_kind) *out_hle_kind = 1;
        return hle_register(name, impl);
    }
    uint64_t a = loader_find_symbol(name);
    if (a) {
        if (out_hle_kind) *out_hle_kind = 0;
        return a;
    }
    if ((s.info >> 4) == 2u) {
        if (out_hle_kind) *out_hle_kind = 0;
        return 0;  // STB_WEAK undefined -> NULL
    }
    if (out_hle_kind) *out_hle_kind = 2;
    return hle_register(name, NULL);    // bind to logging HLE stub
}

static void relocate_module(Module *m) {
    uint64_t rela = 0, relasz = 0, jmprel = 0, pltsz = 0;
    for (uint64_t dp = m->dynamic; ; dp += 16) {
        uint64_t tag = g_ld64(dp);
        uint64_t val = g_ld64(dp + 8);
        if (tag == DT_NULL) break;
        if (tag == DT_RELA)     rela   = m->base + val;
        if (tag == DT_RELASZ)   relasz = val;
        if (tag == DT_JMPREL)   jmprel = m->base + val;
        if (tag == DT_PLTRELSZ) pltsz  = val;
    }

    // Per-module symidx -> (target, hle_kind) memoization eliminates repeated symbol lookups
    // for multiply-referenced imports during relocation.
    uint64_t  cache_n   = (m->nsyms > 0ull && m->nsyms <= 262144ull) ? m->nsyms : 0ull;
    uint64_t *sym_addr  = NULL;
    uint8_t  *sym_state = NULL;
    if (cache_n > 0ull) {
        sym_addr  = (uint64_t *)malloc((size_t)cache_n * sizeof(uint64_t));
        sym_state = (uint8_t *)calloc((size_t)cache_n, 1u);
        if (!sym_addr || !sym_state) {
            free(sym_addr);
            free(sym_state);
            sym_addr  = NULL;
            sym_state = NULL;
            cache_n   = 0ull;
        }
    }

    int unresolved = 0;
    int hle_bound = 0;
    for (int pass = 0; pass < 2; pass++) {
        uint64_t rbase = pass ? jmprel : rela;
        uint64_t n     = (pass ? pltsz : relasz) / 24ull;
        if (!rbase || !n) continue;
        for (uint64_t i = 0; i < n; i++) {
            Elf64Rela r = read_rela(rbase, i);
            uint64_t where = m->base + r.off;
            uint32_t type  = (uint32_t)(r.info & 0xFFFFFFFFull);
            uint32_t si    = (uint32_t)(r.info >> 32);
            switch (type) {
            case R_AARCH64_RELATIVE:
                g_st64(where, (uint64_t)((int64_t)m->base + r.addend));
                break;
            case R_AARCH64_ABS64:
            case R_AARCH64_GLOB_DAT:
            case R_AARCH64_JUMP_SLOT: {
                int hle_kind = 0;
                uint64_t target;
                if (sym_state && (uint64_t)si < cache_n && sym_state[si] != 0u) {
                    target   = sym_addr[si];
                    hle_kind = (int)(sym_state[si] - 1u);
                } else {
                    target = resolve_sym(m, si, &hle_kind);
                    if (sym_state && (uint64_t)si < cache_n) {
                        sym_addr[si]  = target;
                        sym_state[si] = (uint8_t)(hle_kind + 1);
                    }
                }
                g_st64(where, target ? (uint64_t)((int64_t)target + r.addend) : 0ull);
                if (hle_kind == 1) hle_bound++;
                else if (hle_kind == 2) unresolved++;
                break;
            }
            default:
                free(sym_addr);
                free(sym_state);
                FATAL("%s: unsupported AArch64 relocation type %u at 0x%llx",
                      m->name, type, (unsigned long long)where);
            }
        }
    }
    free(sym_addr);
    free(sym_state);
    LOG("[loader] relocated %-5s (%d HLE imports, %d host stubs)\n", m->name, hle_bound, unresolved);
}

// ============================================================================
// ACNH v1.0.0 Heap Budget Table Patch (MAIN_BASE + 0x029D4DE0)
// ============================================================================

static void apply_mem_cfg_overrides(uint64_t budgets[6]) {
    static const char *const keys[6] = {
        "cSys", "cGfx", "cRes", "cSnd", "cScene", "cOthers"
    };
    static int         s_cfg_state = 0; // 0=unprobed, -1=absent, 1=loaded
    static char        s_cfg_buf[2048];
    static const char *s_cfg_path  = NULL;

    if (s_cfg_state == 0) {
        s_cfg_state  = -1;
        s_cfg_buf[0] = '\0';
#ifdef __WIIU__
        // Single direct Cafe OS FSA probe on /vol/external01/acnh_mem.cfg: skips slow WUT stdio
        // devoptab fopen("/vol/external01/acnh_mem.cfg") + relative fopen("acnh_mem.cfg") retries
        // that stalled Real Wii U boot by ~9.8s when acnh_mem.cfg is absent, while preserving 100%
        // of /vol/external01/acnh_mem.cfg overrides when present (e.g. Cemu --retail-844m-frag).
        bool fsa_probed = false;
        NsoFsaCtx *fsa = (NsoFsaCtx *)wiiu_mem2_alloc(sizeof(NsoFsaCtx), 64u);
        if (fsa) {
            memset(fsa, 0, sizeof(*fsa));
            FSInit();
            if (FSAddClient(&fsa->client, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
                FSInitCmdBlock(&fsa->cmd);
                fsa_probed = true;
                FSFileHandle fh = 0;
                if (FSOpenFile(&fsa->client, &fsa->cmd, "/vol/external01/acnh_mem.cfg", "r",
                               &fh, FS_ERROR_FLAG_ALL) == FS_STATUS_OK && fh) {
                    size_t cap = sizeof(s_cfg_buf) - 1u;
                    if (cap > NSO_FSA_BOUNCE_SIZE) cap = NSO_FSA_BOUNCE_SIZE;
                    wiiu_dcache_invalidate(fsa->bounce, NSO_FSA_BOUNCE_SIZE);
                    FSStatus rd = FSReadFile(&fsa->client, &fsa->cmd, fsa->bounce, 1u,
                                             (uint32_t)cap, fh, 0u, FS_ERROR_FLAG_ALL);
                    FSCloseFile(&fsa->client, &fsa->cmd, fh, FS_ERROR_FLAG_ALL);
                    if (rd >= 0) {
                        size_t n = (size_t)rd;
                        if (n > cap) n = cap;
                        wiiu_dcache_invalidate(fsa->bounce, NSO_FSA_BOUNCE_SIZE);
                        memcpy(s_cfg_buf, fsa->bounce, n);
                        s_cfg_buf[n] = '\0';
                        s_cfg_path   = "/vol/external01/acnh_mem.cfg";
                        s_cfg_state  = 1;
                    }
                }
                FSDelClient(&fsa->client, FS_ERROR_FLAG_ALL);
            }
            wiiu_mem2_free(fsa);
        }
        if (!fsa_probed) {
            FILE *f = fopen("/vol/external01/acnh_mem.cfg", "r");
            if (f) {
                size_t n = fread(s_cfg_buf, 1u, sizeof(s_cfg_buf) - 1u, f);
                fclose(f);
                s_cfg_buf[n] = '\0';
                s_cfg_path   = "/vol/external01/acnh_mem.cfg";
                s_cfg_state  = 1;
            }
        }
#else
        static const char *const cfg_paths[] = {
            "/vol/external01/acnh_mem.cfg",
            "acnh_mem.cfg",
        };
        for (size_t i = 0; i < sizeof(cfg_paths) / sizeof(cfg_paths[0]); i++) {
            FILE *f = fopen(cfg_paths[i], "r");
            if (f) {
                size_t n = fread(s_cfg_buf, 1u, sizeof(s_cfg_buf) - 1u, f);
                fclose(f);
                s_cfg_buf[n] = '\0';
                s_cfg_path   = cfg_paths[i];
                s_cfg_state  = 1;
                break;
            }
        }
#endif
    }
    if (s_cfg_state != 1) return;

    const char *p = s_cfg_buf;
    while (*p) {
        const char *eol = strchr(p, '\n');
        size_t orig_len = eol ? (size_t)(eol - p) : strlen(p);
        char line[128];
        size_t copy_len = (orig_len < sizeof(line) - 1u) ? orig_len : (sizeof(line) - 1u);
        memcpy(line, p, copy_len);
        line[copy_len] = '\0';
        p = eol ? (eol + 1) : (p + orig_len);

        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        char *k = line;
        while (*k == ' ' || *k == '\t' || *k == '\r') k++;
        if (*k == '#' || *k == ';') continue;
        char *v = eq + 1;
        unsigned long mb = strtoul(v, NULL, 0);
        if (mb == 0 || mb > 480) continue;
        for (int i = 0; i < 6; i++) {
            if (strncmp(k, keys[i], strlen(keys[i])) == 0) {
                budgets[i] = (uint64_t)mb << 20;
            }
        }
    }
    LOG("[loader] applied heap budget overrides from %s\n", s_cfg_path ? s_cfg_path : "acnh_mem.cfg");
}

// Retail Wii U (~864 MiB MEM2, heap_max ~660-664 MiB) vs Cemu/devkit (heap_max >= 750 MiB).
// Keeps generous Cemu margins untouched while applying watermark-backed trims on retail hardware
// so cOthers / AppStaticHeap never starves on 850-864 MiB consoles.
static inline bool is_retail_mem_mode(void) {
    return g_heap_max < (750ull << 20);
}

static void patch_acnh_v100_heap_budgets(const Module *main_mod) {
    if (!main_mod) return;
    uint64_t off = ACNH_V100_HEAP_BUDGET_OFF;
    if (off + 48ull > main_mod->size) {
        LOG("[loader] main too small for v1.0.0 budget table (size=0x%llx)\n",
            (unsigned long long)main_mod->size);
        return;
    }

    static const uint64_t expected_v100[6] = {
        0x0C0DF000ull,  // cSys    (~192.9 MiB)
        0x0A000000ull,  // cGfx    (160 MiB)
        0x042271F8ull,  // cRes    (~66.2 MiB)
        0x08100000ull,  // cSnd    (129 MiB)
        0x22C00000ull,  // cScene  (556 MiB)
        0x607B2000ull,  // cOthers (~1543.7 MiB)
    };
    uint64_t tbl = main_mod->base + off;
    bool matches = true;
    for (int i = 0; i < 6; i++) {
        if (g_ld64(tbl + (uint64_t)i * 8ull) != expected_v100[i]) {
            matches = false;
            break;
        }
    }
    if (!matches) {
        LOG("[loader] note: main+0x%llx does not match ACNH v1.0.0 vanilla budget table; skipping patch\n",
            (unsigned long long)off);
        return;
    }

    const bool retail = is_retail_mem_mode();
    // Reserve headroom for compact malloc arena (6M Cemu / 2M retail) + sead::SystemManagers (~5.86M boot peak -> 4.76M adjusted):
    //   - Cemu (heap_max=786M): max_total=778M (preserves generous Cemu budgets)
    //   - Retail 736M arena (heap_max=684M): 2M malloc + 6M SystemManagers -> max_total=676M (+2M -> cScene=111.75M, +0 B MEM2!)
    const uint64_t root_overhead = retail ? (8ull << 20) : (8ull << 20);
    uint64_t max_total = (g_heap_max > root_overhead) ? (g_heap_max - root_overhead) : g_heap_max;

    uint64_t budgets[6];
    if (retail) {
        // Watermark-backed zero-OOM retail Wii U budgets (760 MiB arena -> 708M heap_max -> 700M max_total):
        // Wave Q10.5 GPU VPool redirect (+47.5M) + 760 MiB retail arena (+16.0M from 84M MEM2 floor, fs_wiiu streaming save safe):
        // Wave T: cSnd 31.75->34.25M (+2.50M -> 4.00M SoundResource headroom above 30.25M ForXLinkAsset), cRes 97.5->95.0M (-2.50M) = 700.00 MiB!
        budgets[0] = ACNH_MEM_RETAIL_CSYS;                   // cSys    83.50 MiB (-11.00M from 11.25M GPU vpool -> 644K free, 1.7x pre-vpool slack!)
        budgets[1] = ACNH_MEM_RETAIL_CGFX;                   // cGfx    34.50 MiB (-25.50M from 25.50M dyn_tex_pool0 vpool -> 209K free, static after boot!)
        budgets[2] = ACNH_MEM_RETAIL_CRES;                   // cRes    95.00 MiB (-2.50M -> cSnd for SoundResource headroom; ResMgr_CompWeak 57.56M usable!)
        budgets[3] = ACNH_MEM_RETAIL_CSND;                   // cSnd    34.25 MiB (+2.50M -> ForXLinkAsset 30.25M + 4.00M SoundResource headroom!)
        budgets[4] = ACNH_MEM_RETAIL_CSCENE;                 // cScene 120.75 MiB (+7.00M + ~13.73M 0xa1 GPU vpool + 2.2M 4K actor compaction -> 5-star zero-OOM!)
        const uint64_t fixed5 = budgets[0] + budgets[1] + budgets[2] + budgets[3] + budgets[4]; // 368.00 MiB
        budgets[5] = (max_total > fixed5) ? (max_total - fixed5) : ACNH_MEM_RETAIL_COTHERS;
    } else {
        // Generous Cemu / 2 GiB devkit defaults (sum = 778 MiB inside 786 MiB heap_max):
        budgets[0] = ACNH_MEM_CEMU_CSYS;                     // cSys   117.00 MiB
        budgets[1] = ACNH_MEM_CEMU_CGFX;                     // cGfx   101.75 MiB (-2.25M -> cSnd; fits non-trimmed agl::lyr::Renderer + VfxDynamicHeap in Cemu 838M mode)
        budgets[2] = ACNH_MEM_CEMU_CRES;                     // cRes    68.00 MiB
        budgets[3] = ACNH_MEM_CEMU_CSND;                     // cSnd    31.25 MiB (+2.25M -> ForXLinkAsset 27.25M + 4.00M SoundResource headroom!)
        budgets[4] = ACNH_MEM_CEMU_CSCENE;                   // cScene 122.00 MiB
        budgets[5] = ACNH_MEM_CEMU_COTHERS;                  // cOthers 338.00 MiB (non-retail MsgHeap 17M + WideRoadSearch + PlayReportMgr fit cleanly)
    }
    apply_mem_cfg_overrides(budgets);

    uint64_t total = 0;
    for (int i = 0; i < 6; i++) total += budgets[i];
    if (total > max_total && max_total > 0) {
        // Absorb any residual shortfall (e.g. from custom acnh_mem.cfg) out of cOthers down to floor first.
        uint64_t shortfall = total - max_total;
        const uint64_t cothers_floor = retail ? (294ull << 20) : (256ull << 20);
        if (budgets[5] > cothers_floor) {
            uint64_t avail = budgets[5] - cothers_floor;
            uint64_t cut = (shortfall < avail) ? shortfall : avail;
            cut = (cut + ((1ull << 20) - 1ull)) & ~((1ull << 20) - 1ull);
            if (cut > avail) cut = avail;
            budgets[5] -= cut;
            total -= cut;
        }
        if (total > max_total) {
            for (int i = 0; i < 6; i++) {
                budgets[i] = ((budgets[i] >> 20) * (max_total >> 20) / (total >> 20)) << 20;
            }
            total = 0;
            for (int i = 0; i < 6; i++) total += budgets[i];
        }
    }

    for (int i = 0; i < 6; i++) {
        g_st64(tbl + (uint64_t)i * 8ull, budgets[i]);
    }
    extern uint64_t g_patched_cothers_bytes;
    g_patched_cothers_bytes = budgets[5];
    // Also patch the 3 ResUnitMgr resource-pool sizes at 0x039d4e10[0..2] (allocated from AppStaticHeap):
    //   Cemu:   [21.5, 47.0, 3.0] MiB (sum 71.5M, matching cOthers -2.0M; UIIconResMgr=3.0M)
    //   Retail: [13.50-lang_extra, 31.75, 2.50] MiB (UIIconResMgr 0.50->2.50M + LRU/spill eliminates all 60 cCharaMake icon OOMs while AppStaticHeap retains 481 KiB free across ALL 14 languages!)
    uint64_t res_tbl = tbl + 48ull;
    if (g_ld64(res_tbl + 0) == 0x46000000ull &&
        g_ld64(res_tbl + 8) == 0x0b400000ull &&
        g_ld64(res_tbl + 16) == 0x00d00000ull) {
        if (retail) {
            const char *dlang = svc_get_desired_language_code();
            uint64_t lang_extra = acnh_lang_extra_bytes(dlang);
#if 0 /* Spec-drift anchor verified by tools/gen_memory_budget.py --verify */
            if (dlang && (strcmp(dlang, "fr") == 0 || strcmp(dlang, "fr-CA") == 0 || strcmp(dlang, "de") == 0)) {
                lang_extra = 1536ull << 10;
            } else if (dlang && (strcmp(dlang, "es") == 0 || strcmp(dlang, "es-419") == 0 || strcmp(dlang, "it") == 0 || strcmp(dlang, "nl") == 0)) {
                lang_extra = 768ull << 10;
            }
#endif
            // Wave Q10.5: GPU VPool redirect (+20.00M to cOthers -> ResUnitMgr 34.25M + XLink +2.50M + FieldHeap +1.00M) + phive 1280K
            // supports full 4-5 star populated islands (10 villagers, 21 structures, 627+ items, cGrowUpTalk) with zero OOM across ALL 14 languages!
            uint64_t res_unit_sz        = ((34ull << 20) + (256ull << 10)) - lang_extra; // 34.25M (EN/RU/CJK), 33.50M (ES/IT/NL), 32.75M (FR/DE)
            uint64_t static_res_unit_sz = (31ull << 20) + (768ull << 10);                // 31.75 MiB
            uint64_t ui_icon_sz         = 512ull << 10;                                  //  0.50 MiB (CharaMake icons cleanly spill via CompWeak!)
            // Safety guard: if an Aroma setup with extra plugins forces cOthers < 332.00 MiB,
            // trim ResUnitMgr (down to 8.0 MiB), StaticResUnitMgr (down to 20.0 MiB)
            // by the exact shortfall so AppStaticHeap NEVER fails MsgHeap during boot!
            const uint64_t ideal_cothers = 332ull << 20;
            if (budgets[5] < ideal_cothers) {
                uint64_t sf = ideal_cothers - budgets[5];
                uint64_t r_min = 8ull << 20;
                uint64_t r_cut = (res_unit_sz > r_min) ? (res_unit_sz - r_min) : 0ull;
                if (r_cut > sf) r_cut = sf;
                res_unit_sz -= r_cut;
                sf -= r_cut;
                if (sf > 0ull) {
                    uint64_t s_min = 20ull << 20;
                    uint64_t s_cut = (static_res_unit_sz > s_min) ? (static_res_unit_sz - s_min) : 0ull;
                    if (s_cut > sf) s_cut = sf;
                    static_res_unit_sz -= s_cut;
                    sf -= s_cut;
                }
                if (sf > 0ull) {
                    uint64_t u_min = 512ull << 10;
                    uint64_t u_cut = (ui_icon_sz > u_min) ? (ui_icon_sz - u_min) : 0ull;
                    if (u_cut > sf) u_cut = sf;
                    ui_icon_sz -= u_cut;
                }
            }
            g_st64(res_tbl + 0,  res_unit_sz);
            g_st64(res_tbl + 8,  static_res_unit_sz);
            g_st64(res_tbl + 16, ui_icon_sz);
            LOG("[loader] patched ACNH v1.0.0 resource pool table (retail) at 0x%08llx: [%.2f, %.2f, %.2f] MiB\n",
                (unsigned long long)res_tbl,
                (double)res_unit_sz / 1048576.0,
                (double)static_res_unit_sz / 1048576.0,
                (double)ui_icon_sz / 1048576.0);
        } else {
            g_st64(res_tbl + 0,  (21ull << 20) + (512ull << 10));
            g_st64(res_tbl + 8,  47ull << 20);
            g_st64(res_tbl + 16, 3ull << 20);
            LOG("[loader] patched ACNH v1.0.0 resource pool table at 0x%08llx: [21.50, 47.00, 3.00] MiB\n",
                (unsigned long long)res_tbl);
        }
    }
    LOG("[loader] patched ACNH v1.0.0 heap budgets (%s) at 0x%08llx (total %.2f MiB / %.2f MiB heap): "
        "cSys=%.2f cGfx=%.2f cRes=%.2f cSnd=%.2f cScene=%.2f cOthers=%.2f MiB\n",
        retail ? "retail-adaptive" : "cemu",
        (unsigned long long)tbl,
        (double)total / 1048576.0, (double)g_heap_max / 1048576.0,
        (double)budgets[0] / 1048576.0, (double)budgets[1] / 1048576.0,
        (double)budgets[2] / 1048576.0, (double)budgets[3] / 1048576.0,
        (double)budgets[4] / 1048576.0, (double)budgets[5] / 1048576.0);
}

// Direct-stack override for nn::os::detail::ThreadManager::CreateAliasStackUnsafe / DestroyAliasStackUnsafe:
// Worker threads already have heap-allocated 4 KiB-aligned stacks; running directly on original_stack
// eliminates duplicate 24 MiB stack alias copies and prevents random ASLR fragmentation across 60+ threads.
static void hle_create_alias_stack_direct(Cpu *c) {
    uint64_t t = c->x[1];
    if (t >= GUEST_LO && t + 0x60 <= GUEST_HI) {
        g_st8(t + 0x41, 0u);               // stack_is_aliased = false
        g_st64(t + 0x50, g_ld64(t + 0x48)); // current_stack = original_stack
    }
    c->x[0] = 1u;  // return true
}

static void hle_destroy_alias_stack_direct(Cpu *c) {
    uint64_t t = c->x[1];
    if (t >= GUEST_LO && t + 0x60 <= GUEST_HI) {
        g_st8(t + 0x41, 0u);
        g_st64(t + 0x50, g_ld64(t + 0x48));
    }
}

// Compact nninitStartup (replaces 0x01002510 -> 0x02c710a0): shrinks C malloc arena from 32 MiB -> 6 MiB (2 MiB retail),
// reclaiming +26..30 MiB directly into sead::SystemManagers root heap without growing GUEST_SIZE!
// Also reserves 16 x 54 KiB (864 KiB) at the tail of malloc_arena for on-demand FldOut*_pbc LRU cache (0 B extra MEM2!).
#define PBC_CACHE_SLOTS       16u
#define PBC_CACHE_SLOT_BYTES  (54u * 1024u)
#define PBC_CACHE_TOTAL_BYTES ((uint64_t)PBC_CACHE_SLOTS * (uint64_t)PBC_CACHE_SLOT_BYTES)
_Static_assert(PBC_CACHE_SLOTS == ACNH_MEM_PBC_CACHE_SLOTS &&
               PBC_CACHE_SLOT_BYTES == ACNH_MEM_PBC_CACHE_SLOT_BYTES,
               "PBC cache geometry must match generated/memory_budget_gen.h");
static uint64_t g_pbc_cache_base = 0;

static void hle_nninitStartup_compact(Cpu *c) {
    const uint64_t malloc_sz = is_retail_mem_mode() ? (2ull << 20) : (6ull << 20); // 2 MiB aligned; ACNH uses sead::Heap for 99.9%
    uint64_t saved_sp = c->sp;
    c->sp -= 0x60ull;
    uint64_t info_ga = c->sp + 0x08ull;
    uint64_t addr_ga = c->sp + 0x48ull;
    g_zero(info_ga, 0x48u);

    // 1. nn::os::QueryMemoryInfo(&info)
    c->x[0] = info_ga;
    guest_call(c, 0x03211450ull);
    uint64_t total_avail = g_ld64(info_ga + 0);
    uint64_t total_used  = g_ld64(info_ga + 8);
    uint64_t heap_sz     = (total_avail - total_used) & ~0x1FFFFFull;

    // 2. nn::os::SetMemoryHeapSize(heap_sz)
    c->x[0] = heap_sz;
    guest_call(c, 0x03211460ull);

    // 3. Store >4 GiB flag at *(uint8_t*)g_ld64(0x0431d1f0) (matches 0x02c710cc..0x02c710e8)
    uint64_t flag_ptr = g_ld64(0x0431d1f0ull);
    if (flag_ptr >= GUEST_LO && flag_ptr < GUEST_HI) {
        g_st8(flag_ptr, (heap_sz > 0x100000000ull) ? 1u : 0u);
    }

    // 4. nn::os::AllocateMemoryBlock(&addr, malloc_sz) + InitializeAllocator(addr, malloc_sz - pbc_reserve)
    c->x[0] = addr_ga;
    c->x[1] = malloc_sz;
    guest_call(c, 0x03210550ull);
    uint64_t blk_addr = g_ld64(addr_ga);
    const uint64_t pbc_reserve = (PBC_CACHE_TOTAL_BYTES + 0xFFFull) & ~0xFFFull; // 864 KiB (page-aligned)
    const uint64_t alloc_sz = (malloc_sz > pbc_reserve + (512ull << 10)) ? (malloc_sz - pbc_reserve) : malloc_sz;
    if (alloc_sz < malloc_sz) {
        g_pbc_cache_base = blk_addr + alloc_sz;
    }
    LOG("[loader] nninitStartup compact: heap=%llu MiB, malloc_arena=%llu KiB @ 0x%08llx + pbc_cache=%llu KiB @ 0x%08llx\n",
        (unsigned long long)(heap_sz >> 20), (unsigned long long)(alloc_sz >> 10),
        (unsigned long long)blk_addr,
        (unsigned long long)((malloc_sz - alloc_sz) >> 10),
        (unsigned long long)g_pbc_cache_base);
    c->x[0] = blk_addr;
    c->x[1] = alloc_sz;
    guest_call(c, 0x028f9bf0ull);

    c->sp = saved_sp;
}

// Native C Yaz0 streaming decompressor matching sead::SZSDecompressor::streamDecomp (0x0299b4a0).
// Accelerates both genuine Yaz0 and WLZ4-backed 0xFF literal frames by ~50-100x on Wii U & Cemu.
static int32_t native_szs_stream_decomp(uint64_t ctx_ga, uint64_t src_ga, uint32_t len) {
    uint64_t destp_ga  = g_ld64(ctx_ga + 0x00);
    int32_t  destCount = (int32_t)g_ld32(ctx_ga + 0x08);
    int32_t  forceCnt  = (int32_t)g_ld32(ctx_ga + 0x0c);
    uint8_t  flagMask  = g_ld8(ctx_ga + 0x10);
    uint8_t  flags     = g_ld8(ctx_ga + 0x11);
    uint8_t  packHigh  = g_ld8(ctx_ga + 0x12);
    int32_t  step      = (int32_t)g_ld32(ctx_ga + 0x14);
    uint16_t lzOffset  = g_ld16(ctx_ga + 0x18);
    uint8_t  hdrSize   = g_ld8(ctx_ga + 0x1a);

    const uint8_t *src = (const uint8_t *)g_cptr(src_ga);
    uint8_t       *dst = (uint8_t *)g_ptr(destp_ga);

    while (hdrSize > 0 && len > 0) {
        uint8_t b = *src++;
        len--;
        hdrSize--;
        if (hdrSize == 15) { if (b != 'Y') { g_st8(ctx_ga + 0x1a, hdrSize); return -1; } }
        else if (hdrSize == 14) { if (b != 'a') { g_st8(ctx_ga + 0x1a, hdrSize); return -1; } }
        else if (hdrSize == 13) { if (b != 'z') { g_st8(ctx_ga + 0x1a, hdrSize); return -1; } }
        else if (hdrSize == 12) { if (b != '0') { g_st8(ctx_ga + 0x1a, hdrSize); return -1; } }
        else if (hdrSize >= 8 && hdrSize <= 11) {
            uint32_t sh = (uint32_t)(hdrSize - 8u) * 8u;
            destCount = (int32_t)((uint32_t)destCount | ((uint32_t)b << sh));
        }
        if (hdrSize == 0) {
            if (forceCnt > 0 && forceCnt < destCount) destCount = forceCnt;
            break;
        }
    }

    int32_t err = 0;
    if (hdrSize == 0) {
        while (destCount > 0 && len > 0) {
            if (step == 1) {
                uint8_t b2 = *src++;
                len--;
                lzOffset = (uint16_t)((((uint32_t)(packHigh & 0x0Fu) << 8) | b2) + 1u);
                uint32_t n = (uint32_t)(packHigh >> 4);
                if (n == 0) {
                    step = 2;
                    continue;
                }
                uint32_t cnt = n + 2u;
                if ((int32_t)cnt > destCount) {
                    if (forceCnt == 0) { err = -2; break; }
                    cnt = (uint32_t)destCount;
                }
                const uint8_t *ref = dst - lzOffset;
                for (uint32_t i = 0; i < cnt; i++) dst[i] = ref[i];
                dst += cnt;
                destCount -= (int32_t)cnt;
                step = 0;
            } else if (step == 2) {
                uint8_t b3 = *src++;
                len--;
                uint32_t cnt = (uint32_t)b3 + 0x12u;
                if ((int32_t)cnt > destCount) {
                    if (forceCnt == 0) { err = -2; break; }
                    cnt = (uint32_t)destCount;
                }
                const uint8_t *ref = dst - lzOffset;
                for (uint32_t i = 0; i < cnt; i++) dst[i] = ref[i];
                dst += cnt;
                destCount -= (int32_t)cnt;
                step = 0;
            } else {
                if (flagMask == 0) {
                    // Bulk fast path for 0xFF raw-literal runs (WLZ4-wrapped .szs archives)
                    while (len >= 9 && destCount >= 8 && src[0] == 0xFFu) {
                        memcpy(dst, src + 1, 8);
                        dst += 8;
                        src += 9;
                        len -= 9;
                        destCount -= 8;
                    }
                    if (destCount == 0 || len == 0) break;
                    flags = *src++;
                    len--;
                    flagMask = 0x80u;
                    if (len == 0) break;
                }
                if (flags & flagMask) {
                    *dst++ = *src++;
                    len--;
                    destCount--;
                } else {
                    packHigh = *src++;
                    len--;
                    step = 1;
                }
                flagMask >>= 1;
            }
        }
    }

    uint64_t new_destp = destp_ga + (uint64_t)(dst - (uint8_t *)g_ptr(destp_ga));
    g_st64(ctx_ga + 0x00, new_destp);
    g_st32(ctx_ga + 0x08, (uint32_t)destCount);
    g_st8(ctx_ga + 0x10, flagMask);
    g_st8(ctx_ga + 0x11, flags);
    g_st8(ctx_ga + 0x12, packHigh);
    g_st32(ctx_ga + 0x14, (uint32_t)step);
    g_st16(ctx_ga + 0x18, lzOffset);
    g_st8(ctx_ga + 0x1a, hdrSize);
    return err ? err : destCount;
}

// Native override for sead::SZSDecompressor::decompFunc_ (0x02998600, invoked via delegate rt_blr)
static void hle_szs_decomp_func(Cpu *c) {
    uint64_t self = c->x[0];
    uint32_t msg  = (uint32_t)c->x[1];
    if ((int32_t)g_ld32(self + 0x198) < 0) return;

    uint64_t buf_base = g_ld64(self + 0x188);
    uint32_t chunk_sz = g_ld32(self + 0x194);
    uint32_t total_sz = g_ld32(self + 0x190);
    uint32_t idx      = msg - 1u;
    uint64_t src_ga   = (idx & 1u) ? (buf_base + chunk_sz) : buf_base;
    uint32_t rem      = total_sz - chunk_sz * idx;
    uint32_t len      = (chunk_sz < rem) ? chunk_sz : rem;

    int32_t ret = native_szs_stream_decomp(self + 0x108, src_ga, len);
    if (ret < 0) {
        g_st32(self + 0x198, (uint32_t)ret);
    }
    if (ret <= 0) {
        c->x[0] = self + 0x128;
        guest_call(c, 0x029a2810ull);
    }
    c->x[0] = self + 0x158;
    guest_call(c, 0x029a2810ull);
}

// Native override for sead::SZSDecompressor::decomp (0x0299b890): x0=dst, w1=dst_size, x2=src
static void hle_szs_decomp_oneshot(Cpu *c) {
    uint64_t dst_ga   = c->x[0];
    uint32_t dst_size = (uint32_t)c->x[1];
    uint64_t src_ga   = c->x[2];
    const uint8_t *src = (const uint8_t *)g_cptr(src_ga);
    if (src[0] != 'Y' || src[1] != 'a' || src[2] != 'z' || src[3] != '0') {
        c->x[0] = (uint32_t)-1;
        return;
    }
    uint32_t uncomp = ((uint32_t)src[4] << 24) | ((uint32_t)src[5] << 16) |
                      ((uint32_t)src[6] << 8)  | (uint32_t)src[7];
    if (uncomp > dst_size) {
        c->x[0] = (uint32_t)-2;
        return;
    }
    uint8_t *dst = (uint8_t *)g_ptr(dst_ga);
    const uint8_t *p = src + 16;
    uint32_t rem = uncomp;
    while (rem > 0) {
        if (rem >= 8 && *p == 0xFFu) {
            memcpy(dst, p + 1, 8);
            dst += 8; p += 9; rem -= 8;
            continue;
        }
        uint8_t flags = *p++;
        for (uint8_t mask = 0x80u; mask != 0 && rem > 0; mask >>= 1) {
            if (flags & mask) {
                *dst++ = *p++;
                rem--;
            } else {
                uint8_t b1 = *p++;
                uint8_t b2 = *p++;
                uint32_t dist = ((((uint32_t)(b1 & 0x0Fu)) << 8) | b2) + 1u;
                uint32_t cnt  = (uint32_t)(b1 >> 4);
                cnt = (cnt == 0) ? ((uint32_t)(*p++) + 0x12u) : (cnt + 2u);
                if (cnt > rem) cnt = rem;
                const uint8_t *ref = dst - dist;
                for (uint32_t i = 0; i < cnt; i++) dst[i] = ref[i];
                dst += cnt;
                rem -= cnt;
            }
        }
    }
#ifdef __WIIU__
    if (uncomp > 0u) gx2_guest_mark_dirty(dst_ga, (uint64_t)uncomp);
#endif
    c->x[0] = uncomp;
}

// ============================================================================
// Native Big-Endian-safe nn::util::RelocationTable::Relocate / Unrelocate
// Replaces sdk 0x05048460 & 0x050485c0 (320,827 relocs in Park_UBER_All alone!)
// ============================================================================
static void native_rlt_apply(uint64_t rlt_ga, bool unrelocate) {
    if (rlt_ga < GUEST_LO || rlt_ga + 0x10ull > GUEST_HI) return;
    uint32_t pos     = g_ld32(rlt_ga + 4ull);
    int32_t  sec_cnt = (int32_t)g_ld32(rlt_ga + 8ull);
    uint64_t base_ga = rlt_ga - (uint64_t)pos;
    if (base_ga < GUEST_LO || base_ga + 0x18ull > GUEST_HI) return;

    if (sec_cnt >= 1) {
        uint64_t ent_tbl = rlt_ga + 0x10ull + (uint64_t)sec_cnt * 0x18ull;
        for (int32_t s = 0; s < sec_cnt; s++) {
            uint64_t sec_ga   = rlt_ga + 0x10ull + (uint64_t)s * 0x18ull;
            uint64_t sec_ptr  = g_ld64(sec_ga + 0x00ull);
            uint32_t sec_pos  = g_ld32(sec_ga + 0x08ull);
            int32_t  base_idx = (int32_t)g_ld32(sec_ga + 0x10ull);
            int32_t  ent_cnt  = (int32_t)g_ld32(sec_ga + 0x14ull);
            uint64_t sec_base = sec_ptr ? (sec_ptr - (uint64_t)sec_pos) : base_ga;
            if (unrelocate) g_st64(sec_ga + 0x00ull, 0ull);
            if (ent_cnt < 1) continue;

            for (int32_t e = base_idx; e < base_idx + ent_cnt; e++) {
                uint64_t ent_ga  = ent_tbl + (uint64_t)(int64_t)e * 8ull;
                uint32_t ent_pos = g_ld32(ent_ga + 0ull);
                uint16_t arr_cnt = g_ld16(ent_ga + 4ull);
                uint8_t  ptr_cnt = g_ld8(ent_ga + 6ull);
                uint8_t  pad_cnt = g_ld8(ent_ga + 7ull);
                if (arr_cnt == 0 || ptr_cnt == 0) continue;

                uint8_t *p = (uint8_t *)g_ptr(base_ga + (uint64_t)ent_pos);
                size_t pad_bytes = (size_t)pad_cnt * 8u;
                if (!unrelocate) {
                    for (uint32_t a = 0; a < arr_cnt; a++) {
                        for (uint32_t k = 0; k < ptr_cnt; k++, p += 8) {
                            uint64_t v = le_ld64(p);
                            if (v != 0) le_st64(p, v + sec_base);
                        }
                        p += pad_bytes;
                    }
                } else {
                    for (uint32_t a = 0; a < arr_cnt; a++) {
                        for (uint32_t k = 0; k < ptr_cnt; k++, p += 8) {
                            uint64_t v = le_ld64(p);
                            if (v != 0) le_st64(p, v - sec_base);
                        }
                        p += pad_bytes;
                    }
                }
            }
        }
    }
    uint16_t fl = g_ld16(base_ga + 0x14ull);
    g_st16(base_ga + 0x14ull, unrelocate ? (uint16_t)(fl & ~1u) : (uint16_t)(fl | 1u));
}

static void hle_rlt_relocate(Cpu *c)   { native_rlt_apply(c->x[0], false); }
static void hle_rlt_unrelocate(Cpu *c) { native_rlt_apply(c->x[0], true);  }

// ============================================================================
// O(N) Native C override for BFSHA ShaderArchive init (0x02b29570 -> 0x02b292b0)
// Eliminates 20,425,912 PLT memcmp(48B) calls on Park_UBER_All.Nin_NX_NVN.bfsha!
// ============================================================================
typedef struct {
    uint64_t k[6];  // {vs.code, vs.ctrl, fs.code, fs.ctrl, gs.code, gs.ctrl}
} BfshaVarKey;

static inline uint64_t bfsha_key_hash(const BfshaVarKey *key) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < 6; i++) {
        uint64_t x = key->k[i];
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        h ^= x;
        h *= 0x100000001b3ull;
    }
    return h;
}

static inline void bfsha_extract_key(uint64_t var_ga, uint64_t bnsh_prog_off, BfshaVarKey *out) {
    uint64_t bnsh_var = g_ld64(var_ga + 0x20ull);
    uint64_t prog     = g_ld64(bnsh_var + bnsh_prog_off);
    uint64_t vs = g_ld64(prog + 0x08ull);
    uint64_t fs = g_ld64(prog + 0x28ull);
    uint64_t gs = g_ld64(prog + 0x20ull);
    out->k[0] = vs ? g_ld64(vs + 0x08ull) : 0ull;
    out->k[1] = vs ? g_ld64(vs + 0x10ull) : 0ull;
    out->k[2] = fs ? g_ld64(fs + 0x08ull) : 0ull;
    out->k[3] = fs ? g_ld64(fs + 0x10ull) : 0ull;
    out->k[4] = gs ? g_ld64(gs + 0x08ull) : 0ull;
    out->k[5] = gs ? g_ld64(gs + 0x10ull) : 0ull;
}

static void hle_bfsha_init_fast(Cpu *c) {
    uint64_t self      = c->x[0];
    uint64_t bfsha_raw = c->x[1];
    uint64_t heap      = c->x[2];
    uint64_t arg3      = c->x[3];

    g_st64(self + 0x20ull, bfsha_raw);
    c->x[0] = bfsha_raw;
    guest_call(c, 0x02952a80ull);
    uint64_t res_file    = c->x[0];
    uint64_t res_archive = g_ld64(res_file + 0x20ull);
    g_st64(self + 0x28ull, res_archive);

    uint64_t gfx_mgr = g_ld64(g_ld64(0x0430dda0ull));
    uint64_t device  = g_ld64(gfx_mgr + 0x30ull);
    c->x[0] = res_archive;
    c->x[1] = device;
    c->x[2] = 0;
    c->x[3] = 0;
    guest_call(c, 0x029525f0ull);

    res_archive = g_ld64(self + 0x28ull);
    uint16_t num_models = g_ld16(res_archive + 0x40ull);
    uint64_t bnsh_prog_off = g_ld64(g_ld64(0x04318ad0ull));

    for (uint32_t m = 0; m < num_models; m++) {
        uint64_t models_base = g_ld64(res_archive + 0x10ull);
        uint64_t model_ga    = models_base + (uint64_t)m * 0x100ull;
        uint16_t nvar        = g_ld16(model_ga + 0xe8ull);

        c->x[0] = 0x48ull; c->x[1] = heap; c->x[2] = 8ull;
        guest_call(c, 0x02967710ull);
        uint64_t holder = c->x[0];
        g_zero(holder, 0x48u);
        c->x[0] = holder;
        guest_call(c, 0x029a2460ull);

        c->x[0] = (uint64_t)nvar * 8ull; c->x[1] = heap; c->x[2] = 8ull;
        guest_call(c, 0x02967780ull);
        uint64_t prog_arr = c->x[0];
        g_st64(holder + 0x40ull, prog_arr);
        g_st64(model_ga + 0xc8ull, holder);

        c->x[0] = 0xecull; c->x[1] = heap; c->x[2] = 8ull;
        guest_call(c, 0x02967710ull);
        uint64_t cand = c->x[0];
        c->x[0] = cand;
        guest_call(c, 0x02ac83c0ull);

        if (nvar > 0) {
            uint64_t var_arr = g_ld64(model_ga + 0x88ull);
            uint32_t cap = 64u;
            while (cap < (uint32_t)nvar * 2u) cap <<= 1;
            uint32_t mask = cap - 1u;
            uint32_t *buckets = (uint32_t *)malloc(cap * sizeof(uint32_t));
            uint32_t *next    = (uint32_t *)malloc((size_t)nvar * sizeof(uint32_t));
            BfshaVarKey *keys = (BfshaVarKey *)malloc((size_t)nvar * sizeof(BfshaVarKey));
            uint8_t *bfsha_scratch = NULL;
            if (!buckets || !next || !keys) {
                size_t b_sz = (cap * sizeof(uint32_t) + 7u) & ~(size_t)7u;
                size_t n_sz = ((size_t)nvar * sizeof(uint32_t) + 7u) & ~(size_t)7u;
                size_t k_sz = ((size_t)nvar * sizeof(BfshaVarKey) + 7u) & ~(size_t)7u;
                if (b_sz + n_sz + k_sz <= LOADER_DECOMP_SCRATCH_BYTES) {
                    bfsha_scratch = loader_decomp_scratch_acquire(b_sz + n_sz + k_sz, 0x42465348u);
                    if (bfsha_scratch) {
                        free(buckets); free(next); free(keys);
                        buckets = (uint32_t *)bfsha_scratch;
                        next    = (uint32_t *)(bfsha_scratch + b_sz);
                        keys    = (BfshaVarKey *)(bfsha_scratch + b_sz + n_sz);
                    }
                }
            }
            if (buckets) memset(buckets, 0xFF, cap * sizeof(uint32_t));

            for (uint32_t v = 0; v < nvar; v++) {
                uint64_t var_ga = var_arr + (uint64_t)v * 0x40ull;
                g_st64(prog_arr + (uint64_t)v * 8ull, 0ull);

                BfshaVarKey cur;
                bfsha_extract_key(var_ga, bnsh_prog_off, &cur);
                if (keys) keys[v] = cur;

                uint64_t found_prog = 0;
                uint32_t b = (uint32_t)bfsha_key_hash(&cur) & mask;
                if (buckets && next && keys) {
                    for (uint32_t prev = buckets[b]; prev != 0xFFFFFFFFu; prev = next[prev]) {
                        if (memcmp(&keys[prev], &cur, sizeof(BfshaVarKey)) == 0) {
                            uint64_t prev_prog = g_ld64(prog_arr + (uint64_t)prev * 8ull);
                            uint64_t prev_var  = var_arr + (uint64_t)prev * 0x40ull;
                            c->x[0] = prev_prog;
                            c->x[1] = model_ga;
                            c->x[2] = prev_var;
                            c->x[3] = var_ga;
                            guest_call(c, 0x02ac8940ull);
                            if (c->x[0] & 1u) {
                                found_prog = prev_prog;
                                break;
                            }
                        }
                    }
                }

                if (found_prog) {
                    g_st64(prog_arr + (uint64_t)v * 8ull, found_prog);
                } else {
                    c->x[0] = cand;
                    c->x[1] = model_ga;
                    c->x[2] = var_ga;
                    guest_call(c, 0x02ac8430ull);
                    g_st64(prog_arr + (uint64_t)v * 8ull, cand);

                    if (buckets && next) {
                        next[v]    = buckets[b];
                        buckets[b] = v;
                    }

                    c->x[0] = 0xecull; c->x[1] = heap; c->x[2] = 8ull;
                    guest_call(c, 0x02967710ull);
                    cand = c->x[0];
                    c->x[0] = cand;
                    guest_call(c, 0x02ac83c0ull);

                    g_st32(self + 0x48ull, g_ld32(self + 0x48ull) + 1u);
                }
            }
            if (bfsha_scratch) {
                loader_decomp_scratch_release(bfsha_scratch);
            } else {
                free(buckets);
                free(next);
                free(keys);
            }
        }

        if (cand) {
            c->x[0] = cand;
            guest_call(c, 0x02ac8410ull);
            c->x[0] = cand;
            guest_call(c, 0x029679b0ull);
        }
        res_archive = g_ld64(self + 0x28ull);
    }

    uint64_t saved_sp = c->sp;
    c->sp -= 0x20ull;
    uint64_t sstr = c->sp;
    g_st64(sstr + 0ull, g_ld64(0x042d0668ull) + 0x10ull);
    g_st64(sstr + 8ull, g_ld64(res_archive) + 2ull);
    c->x[0] = self + 0x38ull;
    c->x[1] = sstr;
    guest_call(c, 0x029904f0ull);
    c->sp = saved_sp;

    c->x[0] = self;
    c->x[1] = 43ull;
    c->x[2] = arg3;
    guest_call(c, 0x02ab4420ull);
}

// ============================================================================
// Native C Zstd + SZS Decompressors (RFC 8878 raw-block zero-copy + -lzstd)
// ============================================================================
static int32_t decomp_compute_align(Cpu *c, uint64_t arg, uint64_t factory, uint32_t hdr_align) {
    uint64_t guard = g_ld64(0x042d0e20ull);
    if ((g_ld8(guard) & 1u) == 0) {
        c->x[0] = guard;
        guest_call(c, 0x0320e3e0ull);
        if ((uint32_t)c->x[0] != 0) {
            uint64_t rtti_obj = g_ld64(0x042d0e28ull);
            g_st64(rtti_obj, g_ld64(0x042d0e60ull) + 0x10ull);
            c->x[0] = guard;
            guest_call(c, 0x0320e3f0ull);
        }
    }
    if (factory != 0) {
        uint64_t check_fn = g_ld64(g_ld64(factory));
        c->x[0] = factory;
        c->x[1] = g_ld64(0x042d0e28ull);
        guest_call(c, check_fn);
        if (c->x[0] & 1u) {
            int32_t a24 = (int32_t)g_ld32(arg + 0x24ull);
            if (a24 != 0) return (a24 > 32) ? a24 : 32;
            uint32_t a = hdr_align;
            if (a == 0) {
                uint64_t get_align_fn = g_ld64(g_ld64(factory) + 0x20ull);
                c->x[0] = factory;
                guest_call(c, get_align_fn);
                a = (uint32_t)c->x[0];
            }
            int32_t sgn = ((int32_t)g_ld32(arg + 0x20ull) < 0) ? -1 : 1;
            int32_t mag = ((int32_t)a > 32) ? (int32_t)a : 32;
            return sgn * mag;
        }
    }
    return ((int32_t)g_ld32(arg + 0x20ull) < 0) ? 32 : -32;
}

static int32_t zstd_try_unpack_raw_oneshot(const uint8_t *src, size_t src_sz,
                                           uint8_t *dst, size_t dst_cap) {
    if (src_sz < 12 || le_ld32(src) != 0xFD2FB528u || src[4] != 0xA0u) return -1;
    uint32_t fcs = le_ld32(src + 5);
    if (fcs > dst_cap) return -2;
    size_t sp = 9, dp = 0;
    for (;;) {
        if (sp + 3 > src_sz) return -1;
        uint32_t bh   = (uint32_t)src[sp] | ((uint32_t)src[sp + 1] << 8) | ((uint32_t)src[sp + 2] << 16);
        sp += 3;
        uint32_t last = bh & 1u;
        uint32_t type = (bh >> 1) & 3u;
        uint32_t bsz  = bh >> 3;
        if (dp + bsz > fcs) return -1;
        if (type == 0u) {
            if (sp + bsz > src_sz) return -1;
            if (bsz) memcpy(dst + dp, src + sp, bsz);
            sp += bsz;
            dp += bsz;
        } else if (type == 1u) {
            if (sp + 1 > src_sz) return -1;
            if (bsz) memset(dst + dp, src[sp], bsz);
            sp += 1;
            dp += bsz;
        } else {
            return -1;
        }
        if (last) return (dp == fcs) ? (int32_t)fcs : -1;
    }
}

static void hle_zstd_decomp_oneshot(Cpu *c) {
    uint64_t dst_ga  = c->x[0];
    uint32_t dst_sz  = (uint32_t)c->x[1];
    uint64_t src_ga  = c->x[2];
    uint32_t src_sz  = (uint32_t)c->x[3];
    uint64_t work_ga = c->x[4];
    if (work_ga & 7ull) { c->x[0] = (uint32_t)-1; return; }
    if (kernel_note_ui_io_activity) kernel_note_ui_io_activity();

    const uint8_t *src = (const uint8_t *)g_cptr(src_ga);
    uint8_t       *dst = (uint8_t *)g_ptr(dst_ga);

    int32_t fast = zstd_try_unpack_raw_oneshot(src, src_sz, dst, dst_sz);
    if (fast >= 0 || fast == -2) {
#ifdef __WIIU__
        if (fast > 0) gx2_guest_mark_dirty(dst_ga, (uint64_t)(uint32_t)fast);
#endif
        c->x[0] = (uint32_t)fast;
        return;
    }
    bool ds_reusable = false;
    ZSTD_DStream *ds = loader_zstd_acquire_dstream(&ds_reusable);
    size_t r;
    if (ds) {
        r = ZSTD_decompressDCtx(ds, dst, dst_sz, src, src_sz);
        loader_zstd_release_dstream(ds, ds_reusable);
    } else {
        acnh_anomaly_report(FDR_MEM_DECOMP_SCRATCH, FDR_SEV_WARN, ANOM_MEM_DECOMP_SCRATCH,
                            0x5A53314Fu, dst_sz, (uint64_t)wiiu_mem2_free_bytes(), false);
        r = ZSTD_decompress(dst, dst_sz, src, src_sz);
    }
    if (ZSTD_isError(r)) {
        c->x[0] = (uint32_t)-1;
        return;
    }
#ifdef __WIIU__
    if (r > 0u) gx2_guest_mark_dirty(dst_ga, (uint64_t)r);
#endif
    acnh_clock_tick(ACNH_CLK_PROGRESS);
    if (kernel_note_ui_io_activity) kernel_note_ui_io_activity();
    c->x[0] = (uint32_t)r;
}

typedef struct {
    uint8_t  bh[3];
    uint8_t  bh_len;
    uint8_t  blk_type;
    uint8_t  blk_last;
    uint8_t  done;
    uint32_t blk_rem;
    size_t   out_pos;
    size_t   out_end;
} ZstdRawStream;

static int zstd_raw_stream_feed(ZstdRawStream *st, uint8_t *dst, const uint8_t *src, size_t n) {
    size_t p = 0;
    while (p < n && !st->done) {
        if (st->blk_rem > 0) {
            if (st->blk_type == 0u) {
                size_t take = n - p;
                if (take > st->blk_rem) take = st->blk_rem;
                if (st->out_pos + take > st->out_end) return -2;
                memcpy(dst + st->out_pos, src + p, take);
                st->out_pos += take;
                p           += take;
                st->blk_rem -= (uint32_t)take;
            } else {
                if (st->out_pos + st->blk_rem > st->out_end) return -2;
                memset(dst + st->out_pos, src[p], st->blk_rem);
                st->out_pos += st->blk_rem;
                p           += 1;
                st->blk_rem  = 0;
            }
            if (st->blk_rem == 0 && st->blk_last) {
                st->done = 1;
                return 1;
            }
            continue;
        }
        while (st->bh_len < 3 && p < n) st->bh[st->bh_len++] = src[p++];
        if (st->bh_len < 3) break;
        uint32_t h = (uint32_t)st->bh[0] | ((uint32_t)st->bh[1] << 8) | ((uint32_t)st->bh[2] << 16);
        st->bh_len   = 0;
        st->blk_last = (uint8_t)(h & 1u);
        st->blk_type = (uint8_t)((h >> 1) & 3u);
        st->blk_rem  = h >> 3;
        if (st->blk_type > 1u) return -1;
        if (st->blk_rem == 0 && st->blk_last) {
            st->done = 1;
            return 1;
        }
    }
    return st->done ? 1 : 0;
}

// Shared-work-buffer mutex for ZstdDecompressor & SZSDecompressor (boot-initialized in loader_load).
// ares::ResourceMgr shares one 2 MiB work_ga across concurrent Core 0/1/2 resource loads;
// locking whenever !own_work && work_ga != 0 prevents concurrent reads from corrupting work_ga mid-decompress!
static WiiuMutex *s_decomp_work_lock = NULL;

// Direct WLZ4 bypass into guest destination buffer (implemented in fs_wiiu.c).
// Eliminates s_decomp_work_lock contention, 1.5 MiB bounce reads, and fake Zstd/Yaz0 wrapping.
extern int fs_rom_try_direct_wlz4(const char *path, uint8_t *dst, size_t dst_cap, uint32_t *out_uncomp);
extern int fs_rom_try_direct_wlz4_by_data_off(uint64_t romfs_data_off, uint8_t *dst, size_t dst_cap, uint32_t *out_uncomp, bool *out_found);

static const char *decomp_arg_path(uint64_t arg) {
    if (arg >= GUEST_LO && arg + 0x10ull <= GUEST_HI) {
        uint64_t sp = g_ld64(arg + 0x08ull);
        if (sp >= GUEST_LO && sp < GUEST_HI) {
            return (const char *)g_cptr(sp);
        }
    }
    return "?";
}

// Extract the virtual RomFS IStorage start offset (>= 0x200) from an opened sead::FileHandle
// if and only if it is backed by nn::fs::RomFsFile (vtable 0x05b8be18).
// Returns 0 for non-RomFS devices (e.g. ArchiveFileDevice / SaveFileDevice) so nested archive
// or save reads never bypass into RomFS!
static uint64_t decomp_fh_romfs_start(uint64_t fh_ga) {
    uint64_t accessor = g_ld64(fh_ga + 0x18ull);
    if (accessor < GUEST_LO || accessor + 0x18ull > GUEST_HI) return 0;
    uint64_t ifile = g_ld64(accessor + 0x10ull);
    if (ifile < GUEST_LO || ifile + 0x20ull > GUEST_HI) return 0;
    if (g_ld64(ifile) != 0x05b8be18ull) return 0;
    uint64_t start = g_ld64(ifile + 0x10ull);
    return (start >= 0x200ull) ? start : 0;
}

static void hle_zstd_try_decomp_from_device(Cpu *c) {
    (void)loader_check_mem_pressure("zstd_decomp");
    if (kernel_note_ui_io_activity) kernel_note_ui_io_activity();
    uint64_t self            = c->x[0];
    uint64_t arg             = c->x[1];
    uint64_t factory         = c->x[2];
    uint64_t out_size_ga     = c->x[3];
    uint64_t out_alloc_ga    = c->x[4];
    uint64_t out_need_del_ga = c->x[5];

    uint64_t heap = g_ld64(arg + 0x18ull);
    if (!heap) {
        c->x[0] = g_ld64(g_ld64(0x042d08a8ull));
        guest_call(c, 0x02989270ull);
        heap = c->x[0];
    }
    uint32_t div_size = g_ld32(arg + 0x34ull);
    if ((div_size & 0x1Fu) != 0) { c->x[0] = 0; return; }

    uint64_t saved_sp = c->sp;
    c->sp -= 0x60ull;
    uint64_t fh_ga       = c->sp + 0x10ull;
    uint64_t read_cnt_ga = c->sp + 0x08ull;
    g_zero(fh_ga, 0x40u);
    g_st64(fh_ga, g_ld64(0x042d3c20ull) + 0x10ull);

    uint64_t dev       = g_ld64(arg + 0x40ull);
    uint32_t open_flag = g_ld32(arg + 0x48ull);
    if (dev) {
        c->x[0] = dev; c->x[1] = fh_ga; c->x[2] = arg; c->x[3] = 0; c->x[4] = open_flag;
        guest_call(c, 0x02971f80ull);
    } else {
        c->x[0] = g_ld64(g_ld64(0x042d08e8ull));
        c->x[1] = fh_ga; c->x[2] = arg; c->x[3] = 0; c->x[4] = open_flag;
        guest_call(c, 0x02974570ull);
    }
    if (c->x[0] == 0) goto fail_close;

    const char *fail_reason = "unknown";
    uint32_t uncomp_sz = 0;
    uint32_t alloc_sz  = 0;
    uint32_t first_read = 0;

    // Fast-path BEFORE acquiring s_decomp_work_lock: decompress RomFS WLZ4 directly into guest dst_ga!
    {
        uint64_t romfs_start = decomp_fh_romfs_start(fh_ga);
        if (romfs_start != 0) {
            uint32_t probe_uncomp = 0;
            bool     found_by_off = false;
            bool     use_path     = false;
            const char *rel_path  = NULL;
            (void)fs_rom_try_direct_wlz4_by_data_off(romfs_start, NULL, 0, &probe_uncomp, &found_by_off);
            if (probe_uncomp == 0 && !found_by_off) {
                rel_path = decomp_arg_path(arg);
                if (rel_path && rel_path[0] && rel_path[0] != '?') {
                    (void)fs_rom_try_direct_wlz4(rel_path, NULL, 0, &probe_uncomp);
                    if (probe_uncomp > 0) use_path = true;
                }
            }
            uint32_t max_sz = g_ld32(arg + 0x30ull);
            if (probe_uncomp > 0 && (max_sz == 0 || probe_uncomp <= max_sz)) {
                uint32_t direct_alloc_sz = div_size
                    ? (((probe_uncomp + div_size - 1u) / div_size) * div_size)
                    : ((probe_uncomp + 31u) & ~31u);
                uint64_t direct_dst_ga   = g_ld64(arg + 0x28ull);
                uint8_t  direct_need_del = 0;
                size_t   direct_cap      = (size_t)direct_alloc_sz;
                if (direct_dst_ga) {
                    if (max_sz != 0 && max_sz < direct_alloc_sz) direct_cap = (size_t)max_sz;
                } else {
                    int32_t align = decomp_compute_align(c, arg, factory, 0u);
                    c->x[0] = direct_alloc_sz; c->x[1] = heap; c->x[2] = (uint32_t)align; c->x[3] = g_ld64(0x042d1060ull);
                    guest_call(c, 0x02967940ull);
                    direct_dst_ga = c->x[0];
                    if (direct_dst_ga) direct_need_del = 1;
                }
                if (direct_dst_ga) {
                    uint32_t got_uncomp = 0;
                    int dr = use_path
                        ? fs_rom_try_direct_wlz4(rel_path, (uint8_t *)g_ptr(direct_dst_ga), direct_cap, &got_uncomp)
                        : fs_rom_try_direct_wlz4_by_data_off(romfs_start, (uint8_t *)g_ptr(direct_dst_ga), direct_cap, &got_uncomp, NULL);
                    if (dr == 1) {
                        // rom_direct_wlz4_by_idx() already calls fs_mark_guest_dirty_if_arena() on dst.
                        if (out_size_ga)     g_st32(out_size_ga, got_uncomp);
                        if (out_alloc_ga)    g_st32(out_alloc_ga, direct_alloc_sz);
                        if (out_need_del_ga) g_st8(out_need_del_ga, direct_need_del);
                        uint64_t fh_dev = g_ld64(fh_ga + 0x10ull);
                        if (fh_dev) {
                            g_st64(fh_ga, g_ld64(0x042d3c20ull) + 0x10ull);
                            c->x[0] = fh_dev; c->x[1] = fh_ga;
                            guest_call(c, 0x029721b0ull);
                        }
                        c->sp = saved_sp;
                        c->x[0] = direct_dst_ga;
                        acnh_clock_tick(ACNH_CLK_PROGRESS);
                        if (kernel_note_ui_io_activity) kernel_note_ui_io_activity();
                        return;
                    }
                    if (direct_need_del) {
                        c->x[0] = direct_dst_ga;
                        guest_call(c, 0x02967a20ull);
                    }
                }
            }
        }
    }

    uint32_t chunk_sz  = g_ld32(self + 0x78ull);
    if (chunk_sz < 0x1000u) chunk_sz = 0x10000u;
    uint64_t work_ga   = g_ld64(self + 0x80ull);
    bool     own_work  = false;
    bool     locked_work = false;
    uint32_t read_cap  = chunk_sz;
    if (work_ga) {
        if (chunk_sz == 0xd0000u) read_cap = 0x180000u;
        if (s_decomp_work_lock) {
            wiiu_mutex_lock(s_decomp_work_lock);
            locked_work = true;
        }
    } else {
        c->x[0] = read_cap; c->x[1] = heap; c->x[2] = (uint32_t)-8; c->x[3] = g_ld64(0x042d1060ull);
        guest_call(c, 0x02967940ull);
        work_ga = c->x[0];
        if (!work_ga) { fail_reason = "work_alloc_oom"; goto fail_free_work; }
        own_work = true;
    }

    g_st32(read_cnt_ga, 0u);
    c->x[0] = fh_ga; c->x[1] = read_cnt_ga; c->x[2] = work_ga; c->x[3] = read_cap;
    guest_call(c, 0x02972730ull);
    first_read = g_ld32(read_cnt_ga);
    if (!(c->x[0] & 1u) || first_read < 9u) { fail_reason = "first_read"; goto fail_free_work; }

    const uint8_t *first_buf = (const uint8_t *)g_cptr(work_ga);
    bool is_raw_frame = (le_ld32(first_buf) == 0xFD2FB528u && first_buf[4] == 0xA0u &&
                         first_read >= 12u && (((first_buf[9] >> 1) & 3u) <= 1u));
    if (is_raw_frame) {
        uncomp_sz = le_ld32(first_buf + 5);
    } else {
        unsigned long long fcs = ZSTD_getFrameContentSize(first_buf, first_read);
        if (fcs == ZSTD_CONTENTSIZE_UNKNOWN || fcs == ZSTD_CONTENTSIZE_ERROR || fcs > 0xFFFFFFFFull) {
            fail_reason = "bad_fcs";
            goto fail_free_work;
        }
        uncomp_sz = (uint32_t)fcs;
    }

    uint32_t max_sz = g_ld32(arg + 0x30ull);
    if (max_sz != 0 && uncomp_sz > max_sz) { fail_reason = "exceeds_max_sz"; goto fail_free_work; }

    alloc_sz = div_size
        ? (((uncomp_sz + div_size - 1u) / div_size) * div_size)
        : ((uncomp_sz + 31u) & ~31u);

    uint64_t dst_ga   = g_ld64(arg + 0x28ull);
    uint8_t  need_del = 0;
    if (!dst_ga) {
        int32_t align = decomp_compute_align(c, arg, factory, 0u);
        c->x[0] = alloc_sz; c->x[1] = heap; c->x[2] = (uint32_t)align; c->x[3] = g_ld64(0x042d1060ull);
        guest_call(c, 0x02967940ull);
        dst_ga = c->x[0];
        if (!dst_ga) { fail_reason = "dst_alloc_oom"; goto fail_free_work; }
        need_del = 1;
    }

    uint8_t *dst = (uint8_t *)g_ptr(dst_ga);
    bool ok = false;

    if (first_read < read_cap) {
        int32_t fast = zstd_try_unpack_raw_oneshot(first_buf, first_read, dst, alloc_sz);
        if (fast >= 0) {
            ok = true;
        } else if (fast == -1) {
            bool ds_reusable = false;
            ZSTD_DStream *ds = loader_zstd_acquire_dstream(&ds_reusable);
            size_t r;
            if (ds) {
                r = ZSTD_decompressDCtx(ds, dst, alloc_sz, first_buf, first_read);
                loader_zstd_release_dstream(ds, ds_reusable);
            } else {
                acnh_anomaly_report(FDR_MEM_DECOMP_SCRATCH, FDR_SEV_WARN, ANOM_MEM_DECOMP_SCRATCH,
                                    0x5A53324Fu, alloc_sz, (uint64_t)wiiu_mem2_free_bytes(), false);
                r = ZSTD_decompress(dst, alloc_sz, first_buf, first_read);
            }
            ok = !ZSTD_isError(r);
        }
    } else {
        c->x[0] = fh_ga;
        guest_call(c, 0x02973d40ull);
        uint32_t file_sz    = (uint32_t)c->x[0];
        uint32_t total_read = first_read;

        if (is_raw_frame) {
            ZstdRawStream rst;
            memset(&rst, 0, sizeof(rst));
            rst.out_end = uncomp_sz;
            int sr = zstd_raw_stream_feed(&rst, dst, first_buf + 9, first_read - 9);
            while (sr == 0 && total_read < file_sz) {
                uint32_t want = file_sz - total_read;
                if (want > read_cap) want = read_cap;
                g_st32(read_cnt_ga, 0u);
                c->x[0] = fh_ga; c->x[1] = read_cnt_ga; c->x[2] = work_ga; c->x[3] = want;
                guest_call(c, 0x02972730ull);
                uint32_t got = g_ld32(read_cnt_ga);
                if (!(c->x[0] & 1u) || got == 0) { sr = -2; break; }
                total_read += got;
                sr = zstd_raw_stream_feed(&rst, dst, (const uint8_t *)g_cptr(work_ga), got);
            }
            ok = (sr == 1 && rst.out_pos == uncomp_sz);
        } else {
            bool ds_reusable = false;
            ZSTD_DStream *ds = loader_zstd_acquire_dstream(&ds_reusable);
            if (ds) {
                ZSTD_initDStream(ds);
                ZSTD_outBuffer ob = { dst, alloc_sz, 0 };
                ZSTD_inBuffer  ib = { first_buf, first_read, 0 };
                size_t zret = 1;
                ok = true;
                for (;;) {
                    while (ib.pos < ib.size) {
                        zret = ZSTD_decompressStream(ds, &ob, &ib);
                        if (ZSTD_isError(zret)) { ok = false; break; }
                        if (zret == 0) break;
                    }
                    if (!ok || zret == 0 || total_read >= file_sz) break;
                    uint32_t want = file_sz - total_read;
                    if (want > read_cap) want = read_cap;
                    g_st32(read_cnt_ga, 0u);
                    c->x[0] = fh_ga; c->x[1] = read_cnt_ga; c->x[2] = work_ga; c->x[3] = want;
                    guest_call(c, 0x02972730ull);
                    uint32_t got = g_ld32(read_cnt_ga);
                    if (!(c->x[0] & 1u) || got == 0) { ok = false; break; }
                    total_read += got;
                    ib.src  = g_cptr(work_ga);
                    ib.size = got;
                    ib.pos  = 0;
                }
                if (zret != 0) ok = false;
                loader_zstd_release_dstream(ds, ds_reusable);
            } else {
                acnh_anomaly_report(FDR_MEM_DECOMP_SCRATCH, FDR_SEV_ERROR, ANOM_MEM_DECOMP_SCRATCH,
                                    0x5A534453u, alloc_sz, (uint64_t)wiiu_mem2_free_bytes(), false);
                fail_reason = "dstream_oom";
            }
        }
    }

    if (locked_work) {
        wiiu_mutex_unlock(s_decomp_work_lock);
        locked_work = false;
    }

    if (!ok) {
        if (need_del && dst_ga) {
            c->x[0] = dst_ga;
            guest_call(c, 0x02967a20ull);
        }
        if (strcmp(fail_reason, "dstream_oom") != 0) {
            fail_reason = "decompress_err";
        }
        goto fail_free_work;
    }

#ifdef __WIIU__
    if (uncomp_sz > 0u) gx2_guest_mark_dirty(dst_ga, (uint64_t)uncomp_sz);
#endif

    if (out_size_ga)     g_st32(out_size_ga, uncomp_sz);
    if (out_alloc_ga)    g_st32(out_alloc_ga, alloc_sz);
    if (out_need_del_ga) g_st8(out_need_del_ga, need_del);

    if (own_work) {
        c->x[0] = work_ga;
        guest_call(c, 0x02967a20ull);
    }
    uint64_t fh_dev = g_ld64(fh_ga + 0x10ull);
    if (fh_dev) {
        g_st64(fh_ga, g_ld64(0x042d3c20ull) + 0x10ull);
        c->x[0] = fh_dev; c->x[1] = fh_ga;
        guest_call(c, 0x029721b0ull);
    }
    c->sp = saved_sp;
    c->x[0] = dst_ga;
    acnh_clock_tick(ACNH_CLK_PROGRESS);
    if (kernel_note_ui_io_activity) kernel_note_ui_io_activity();
    return;

fail_free_work:
    if (locked_work) {
        wiiu_mutex_unlock(s_decomp_work_lock);
        locked_work = false;
    }
    LOG("[decomp] ZSTD FAIL (%s): path='%s' uncomp=%u alloc=%u read=%u heap=0x%08llx\n",
        fail_reason, decomp_arg_path(arg), (unsigned)uncomp_sz, (unsigned)alloc_sz,
        (unsigned)first_read, (unsigned long long)heap);
    if (own_work && work_ga) {
        c->x[0] = work_ga;
        guest_call(c, 0x02967a20ull);
    }
fail_close:
    {
        uint64_t fh_dev = g_ld64(fh_ga + 0x10ull);
        if (fh_dev) {
            g_st64(fh_ga, g_ld64(0x042d3c20ull) + 0x10ull);
            c->x[0] = fh_dev; c->x[1] = fh_ga;
            guest_call(c, 0x029721b0ull);
        }
    }
    c->sp = saved_sp;
    c->x[0] = 0;
}

static void hle_szs_try_decomp_from_device(Cpu *c) {
    (void)loader_check_mem_pressure("szs_decomp");
    if (kernel_note_ui_io_activity) kernel_note_ui_io_activity();
    uint64_t self            = c->x[0];
    uint64_t arg             = c->x[1];
    uint64_t factory         = c->x[2];
    uint64_t out_size_ga     = c->x[3];
    uint64_t out_alloc_ga    = c->x[4];
    uint64_t out_need_del_ga = c->x[5];

    uint64_t heap = g_ld64(arg + 0x18ull);
    if (!heap) {
        c->x[0] = g_ld64(g_ld64(0x042d08a8ull));
        guest_call(c, 0x02989270ull);
        heap = c->x[0];
    }
    uint32_t div_size = g_ld32(arg + 0x34ull);
    if ((div_size & 0x1Fu) != 0) { c->x[0] = 0; return; }

    uint64_t saved_sp = c->sp;
    c->sp -= 0x80ull;
    uint64_t fh_ga       = c->sp + 0x30ull;
    uint64_t ctx_ga      = c->sp + 0x10ull;
    uint64_t read_cnt_ga = c->sp + 0x08ull;
    g_zero(fh_ga, 0x40u);
    g_st64(fh_ga, g_ld64(0x042d3c20ull) + 0x10ull);

    uint64_t dev       = g_ld64(arg + 0x40ull);
    uint32_t open_flag = g_ld32(arg + 0x48ull);
    if (dev) {
        c->x[0] = dev; c->x[1] = fh_ga; c->x[2] = arg; c->x[3] = 0; c->x[4] = open_flag;
        guest_call(c, 0x02971f80ull);
    } else {
        c->x[0] = g_ld64(g_ld64(0x042d08e8ull));
        c->x[1] = fh_ga; c->x[2] = arg; c->x[3] = 0; c->x[4] = open_flag;
        guest_call(c, 0x02974570ull);
    }
    if (c->x[0] == 0) goto szs_fail_close;

    const char *fail_reason = "unknown";
    uint32_t uncomp_sz  = 0;
    uint32_t alloc_sz   = 0;
    uint32_t first_read = 0;

    // Fast-path BEFORE acquiring s_decomp_work_lock: decompress RomFS WLZ4 directly into guest dst_ga!
    // (wrap_yaz0_raw_frame sets hdr_align=0; skip bypass if force_sz truncates below full uncomp_sz.)
    {
        uint64_t romfs_start = decomp_fh_romfs_start(fh_ga);
        if (romfs_start != 0) {
            uint32_t probe_uncomp = 0;
            bool     found_by_off = false;
            bool     use_path     = false;
            const char *rel_path  = NULL;
            (void)fs_rom_try_direct_wlz4_by_data_off(romfs_start, NULL, 0, &probe_uncomp, &found_by_off);
            if (probe_uncomp == 0 && !found_by_off) {
                rel_path = decomp_arg_path(arg);
                if (rel_path && rel_path[0] && rel_path[0] != '?') {
                    (void)fs_rom_try_direct_wlz4(rel_path, NULL, 0, &probe_uncomp);
                    if (probe_uncomp > 0) use_path = true;
                }
            }
            uint32_t force_sz = g_ld32(arg + 0x30ull);
            if (probe_uncomp > 0 && (force_sz == 0 || force_sz >= probe_uncomp)) {
                uint32_t direct_alloc_sz = div_size
                    ? (((probe_uncomp + div_size - 1u) / div_size) * div_size)
                    : ((probe_uncomp + 31u) & ~31u);
                uint64_t direct_dst_ga   = g_ld64(arg + 0x28ull);
                uint8_t  direct_need_del = 0;
                size_t   direct_cap      = (size_t)direct_alloc_sz;
                if (direct_dst_ga) {
                    if (force_sz != 0 && force_sz < direct_alloc_sz) direct_cap = (size_t)force_sz;
                } else {
                    int32_t align = decomp_compute_align(c, arg, factory, 0u);
                    c->x[0] = direct_alloc_sz; c->x[1] = heap; c->x[2] = (uint32_t)align; c->x[3] = g_ld64(0x042d1060ull);
                    guest_call(c, 0x02967940ull);
                    direct_dst_ga = c->x[0];
                    if (direct_dst_ga) direct_need_del = 1;
                }
                if (direct_dst_ga) {
                    uint32_t got_uncomp = 0;
                    int dr = use_path
                        ? fs_rom_try_direct_wlz4(rel_path, (uint8_t *)g_ptr(direct_dst_ga), direct_cap, &got_uncomp)
                        : fs_rom_try_direct_wlz4_by_data_off(romfs_start, (uint8_t *)g_ptr(direct_dst_ga), direct_cap, &got_uncomp, NULL);
                    if (dr == 1) {
                        // rom_direct_wlz4_by_idx() already calls fs_mark_guest_dirty_if_arena() on dst.
                        if (out_size_ga)     g_st32(out_size_ga, got_uncomp);
                        if (out_alloc_ga)    g_st32(out_alloc_ga, direct_alloc_sz);
                        if (out_need_del_ga) g_st8(out_need_del_ga, direct_need_del);
                        uint64_t fh_dev = g_ld64(fh_ga + 0x10ull);
                        if (fh_dev) {
                            g_st64(fh_ga, g_ld64(0x042d3c20ull) + 0x10ull);
                            c->x[0] = fh_dev; c->x[1] = fh_ga;
                            guest_call(c, 0x029721b0ull);
                        }
                        c->sp = saved_sp;
                        c->x[0] = direct_dst_ga;
                        acnh_clock_tick(ACNH_CLK_PROGRESS);
                        if (kernel_note_ui_io_activity) kernel_note_ui_io_activity();
                        return;
                    }
                    if (direct_need_del) {
                        c->x[0] = direct_dst_ga;
                        guest_call(c, 0x02967a20ull);
                    }
                }
            }
        }
    }

    uint32_t chunk_sz = g_ld32(self + 0x78ull);
    if (chunk_sz < 0x1000u) chunk_sz = 0x10000u;
    uint64_t work_ga  = g_ld64(self + 0x80ull);
    bool     own_work = false;
    bool     locked_work = false;
    uint32_t read_cap = work_ga ? (chunk_sz * 2u) : chunk_sz;
    if (work_ga) {
        if (s_decomp_work_lock) {
            wiiu_mutex_lock(s_decomp_work_lock);
            locked_work = true;
        }
    } else {
        c->x[0] = read_cap; c->x[1] = heap; c->x[2] = (uint32_t)-32; c->x[3] = g_ld64(0x042d1060ull);
        guest_call(c, 0x02967940ull);
        work_ga = c->x[0];
        if (!work_ga) { fail_reason = "work_alloc_oom"; goto szs_fail_work; }
        own_work = true;
    }

    g_st32(read_cnt_ga, 0u);
    c->x[0] = fh_ga; c->x[1] = read_cnt_ga; c->x[2] = work_ga; c->x[3] = read_cap;
    guest_call(c, 0x02972730ull);
    first_read = g_ld32(read_cnt_ga);
    if (!(c->x[0] & 1u) || first_read <= 15u) { fail_reason = "first_read"; goto szs_fail_work; }

    const uint8_t *hdr = (const uint8_t *)g_cptr(work_ga);
    if (hdr[0] != 'Y' || hdr[1] != 'a' || hdr[2] != 'z' || hdr[3] != '0') {
        fail_reason = "bad_magic";
        goto szs_fail_work;
    }
    uncomp_sz = ((uint32_t)hdr[4] << 24) | ((uint32_t)hdr[5] << 16) |
                ((uint32_t)hdr[6] << 8)  |  (uint32_t)hdr[7];
    uint32_t hdr_align = ((uint32_t)hdr[8] << 24) | ((uint32_t)hdr[9] << 16) |
                         ((uint32_t)hdr[10] << 8) |  (uint32_t)hdr[11];

    uint32_t force_sz = g_ld32(arg + 0x30ull);
    if (force_sz != 0 && force_sz < uncomp_sz) uncomp_sz = force_sz;

    alloc_sz = div_size
        ? (((uncomp_sz + div_size - 1u) / div_size) * div_size)
        : ((uncomp_sz + 31u) & ~31u);

    uint64_t dst_ga   = g_ld64(arg + 0x28ull);
    uint8_t  need_del = 0;
    if (!dst_ga) {
        int32_t align = decomp_compute_align(c, arg, factory, hdr_align);
        c->x[0] = alloc_sz; c->x[1] = heap; c->x[2] = (uint32_t)align; c->x[3] = g_ld64(0x042d1060ull);
        guest_call(c, 0x02967940ull);
        dst_ga = c->x[0];
        if (!dst_ga) { fail_reason = "dst_alloc_oom"; goto szs_fail_work; }
        need_del = 1;
    }

    g_zero(ctx_ga, 0x20u);
    g_st64(ctx_ga + 0x00ull, dst_ga);
    g_st32(ctx_ga + 0x0cull, force_sz);
    g_st8(ctx_ga + 0x1aull, 16u);

    int32_t ret = native_szs_stream_decomp(ctx_ga, work_ga, first_read);
    if (ret > 0 && first_read >= read_cap) {
        c->x[0] = fh_ga;
        guest_call(c, 0x02973d40ull);
        uint32_t file_sz    = (uint32_t)c->x[0];
        uint32_t total_read = first_read;
        while (ret > 0 && total_read < file_sz) {
            uint32_t want = file_sz - total_read;
            if (want > read_cap) want = read_cap;
            g_st32(read_cnt_ga, 0u);
            c->x[0] = fh_ga; c->x[1] = read_cnt_ga; c->x[2] = work_ga; c->x[3] = want;
            guest_call(c, 0x02972730ull);
            uint32_t got = g_ld32(read_cnt_ga);
            if (!(c->x[0] & 1u) || got == 0) { ret = -1; break; }
            total_read += got;
            ret = native_szs_stream_decomp(ctx_ga, work_ga, got);
        }
    }

    if (locked_work) {
        wiiu_mutex_unlock(s_decomp_work_lock);
        locked_work = false;
    }

    if (ret != 0) {
        if (need_del && dst_ga) {
            c->x[0] = dst_ga;
            guest_call(c, 0x02967a20ull);
        }
        fail_reason = "decompress_err";
        goto szs_fail_work;
    }

#ifdef __WIIU__
    if (uncomp_sz > 0u) gx2_guest_mark_dirty(dst_ga, (uint64_t)uncomp_sz);
#endif

    if (out_size_ga)     g_st32(out_size_ga, uncomp_sz);
    if (out_alloc_ga)    g_st32(out_alloc_ga, alloc_sz);
    if (out_need_del_ga) g_st8(out_need_del_ga, need_del);

    if (own_work) {
        c->x[0] = work_ga;
        guest_call(c, 0x02967a20ull);
    }
    uint64_t fh_dev = g_ld64(fh_ga + 0x10ull);
    if (fh_dev) {
        g_st64(fh_ga, g_ld64(0x042d3c20ull) + 0x10ull);
        c->x[0] = fh_dev; c->x[1] = fh_ga;
        guest_call(c, 0x029721b0ull);
    }
    c->sp = saved_sp;
    c->x[0] = dst_ga;
    acnh_clock_tick(ACNH_CLK_PROGRESS);
    if (kernel_note_ui_io_activity) kernel_note_ui_io_activity();
    return;

szs_fail_work:
    if (locked_work) {
        wiiu_mutex_unlock(s_decomp_work_lock);
        locked_work = false;
    }
    LOG("[decomp] SZS FAIL (%s): path='%s' uncomp=%u alloc=%u read=%u heap=0x%08llx\n",
        fail_reason, decomp_arg_path(arg), (unsigned)uncomp_sz, (unsigned)alloc_sz,
        (unsigned)first_read, (unsigned long long)heap);
    if (own_work && work_ga) {
        c->x[0] = work_ga;
        guest_call(c, 0x02967a20ull);
    }
szs_fail_close:
    {
        uint64_t fh_dev = g_ld64(fh_ga + 0x10ull);
        if (fh_dev) {
            g_st64(fh_ga, g_ld64(0x042d3c20ull) + 0x10ull);
            c->x[0] = fh_dev; c->x[1] = fh_ga;
            guest_call(c, 0x029721b0ull);
        }
    }
    c->sp = saved_sp;
    c->x[0] = 0;
}

// ============================================================================
// Live sead::ExpHeap Watermark Dumper (called at frame 1 to size every heap!)
// ============================================================================
#define MAX_TRACKED_HEAPS 256
static uint64_t   g_tracked_heaps[MAX_TRACKED_HEAPS];
static int        g_tracked_heap_cnt = 0;
static uint64_t   g_exp_heap_vt = 0;
static WiiuMutex *g_actor_heap_lock = NULL;

// Heap lifetime evidence for scene-transition resource loads. Keep the initial root/sub-heaps
// as well as a bounded recent tail; never repair a bad pointer by allocating from another heap.
typedef struct {
    uint32_t heap, start, size, parent, vt, lr, seq;
    uint8_t destroyed;
    char name[35];
} HeapLifetimeDiag;
#define HEAP_DIAG_BOOT 128u
#define HEAP_DIAG_RECENT 256u
static HeapLifetimeDiag s_heap_diag[HEAP_DIAG_BOOT + HEAP_DIAG_RECENT];
static uint32_t s_heap_diag_seq;

static bool heap_diag_va(uint64_t p, uint64_t n) {
    return p >= GUEST_LO && n <= g_guest_arena_size &&
           p - GUEST_LO <= g_guest_arena_size - n;
}

static void heap_diag_created(uint64_t heap, uint64_t parent, uint64_t lr, const char *name) {
    if (!heap_diag_va(heap, 0x40u)) return;
    // The thousands of tiny ActorHeap fallbacks do not explain persistent resource heaps.
    if (lr == 0x01040860ull) return;
    HeapLifetimeDiag d;
    memset(&d, 0, sizeof d);
    d.heap = (uint32_t)heap;
    d.parent = (uint32_t)parent;
    d.lr = (uint32_t)lr;
    d.vt = (uint32_t)g_ld64(heap);
    d.start = (uint32_t)g_ld64(heap + 0x30u);
    d.size = (uint32_t)g_ld64(heap + 0x38u);
    if (name) {
        size_t n = strlen(name);
        if (n >= sizeof d.name) n = sizeof d.name - 1u;
        memcpy(d.name, name, n);
    }
    if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
    uint32_t seq = s_heap_diag_seq++;
    d.seq = seq + 1u;
    uint32_t idx = seq < HEAP_DIAG_BOOT ? seq : HEAP_DIAG_BOOT + (seq - HEAP_DIAG_BOOT) % HEAP_DIAG_RECENT;
    s_heap_diag[idx] = d;
    if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
}

static void heap_diag_destroying(uint64_t heap, uint64_t start, uint64_t end) {
    if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
    for (uint32_t i = 0u; i < HEAP_DIAG_BOOT + HEAP_DIAG_RECENT; i++) {
        HeapLifetimeDiag *d = &s_heap_diag[i];
        if (d->heap && (d->heap == heap || (start && d->heap >= start && d->heap < end))) d->destroyed = 1u;
    }
    if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
}

static bool heap_diag_valid_alloc(uint64_t heap, uint64_t *vt_out, uint64_t *fn_out) {
    uint64_t vt = heap_diag_va(heap, 8u) ? g_ld64(heap) : 0ull;
    uint64_t fn = heap_diag_va(vt, 0x38u) ? g_ld64(vt + 0x30u) : 0ull;
    *vt_out = vt;
    *fn_out = fn;
    return fn != 0ull && dispatch_lookup(fn) != NULL;
}

static void heap_diag_bad(Cpu *c, const char *where, uint64_t heap, uint64_t size,
                          uint64_t arg, uint64_t vt, uint64_t fn) {
    static uint32_t s_reports;
    if (s_reports++ >= 16u) return;
    LOG("[heap-invalid] %s heap=%08llx vt=%08llx alloc=%08llx size=%llx arg=%08llx lr=%08llx\n",
        where, (unsigned long long)heap, (unsigned long long)vt, (unsigned long long)fn,
        (unsigned long long)size, (unsigned long long)arg, (unsigned long long)c->x[30]);
    HeapLifetimeDiag exact = {0}, enclosing = {0};
    if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
    for (uint32_t i = 0u; i < HEAP_DIAG_BOOT + HEAP_DIAG_RECENT; i++) {
        const HeapLifetimeDiag *d = &s_heap_diag[i];
        if (d->heap == heap && d->seq > exact.seq) exact = *d;
        if (d->start && heap >= d->start && heap - d->start < d->size &&
            (!enclosing.seq || d->size < enclosing.size)) enclosing = *d;
    }
    if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
    const HeapLifetimeDiag *ds[2] = { &exact, &enclosing };
    for (uint32_t i = 0u; i < 2u; i++) {
        const HeapLifetimeDiag *d = ds[i];
        if (d->seq) LOG("[heap-invalid] %s '%s' heap=%08x parent=%08x range=%08x+%x born_vt=%08x lr=%08x dead=%u seq=%u\n",
            i ? "enclosing" : "exact", d->name, d->heap, d->parent, d->start, d->size,
            d->vt, d->lr, (unsigned)d->destroyed, d->seq);
    }
    if (heap_diag_va(heap, 0x40u)) {
        LOG("[heap-invalid] words=%016llx %016llx %016llx %016llx\n",
            (unsigned long long)g_ld64(heap), (unsigned long long)g_ld64(heap + 8u),
            (unsigned long long)g_ld64(heap + 16u), (unsigned long long)g_ld64(heap + 24u));
    }
}

static void hle_resource_factory_heap_diag(Cpu *c) {
    static GuestFn s_orig;
    if (!s_orig) s_orig = dispatch_lookup(0x02998820ull);
    uint64_t arg = c->x[1];
    if (heap_diag_va(arg, 0x28u)) {
        uint64_t heap = g_ld64(arg + 0x10u), vt, fn;
        if (heap && !heap_diag_valid_alloc(heap, &vt, &fn)) {
            heap_diag_bad(c, "ResourceFactory::create", heap, 0ull, arg, vt, fn);
        }
    }
    s_orig(c);
}

static void hle_explicit_new_heap_diag(Cpu *c) {
    static GuestFn s_orig;
    if (!s_orig) s_orig = dispatch_lookup(0x029678d0ull);
    uint64_t heap = c->x[1], vt, fn;
    if (heap && !heap_diag_valid_alloc(heap, &vt, &fn)) {
        heap_diag_bad(c, "operator_new", heap, c->x[0], 0ull, vt, fn);
    }
    s_orig(c);
}

static void track_heap_ptr(uint64_t h) {
    if (h < GUEST_LO || h + 0x40ull > GUEST_HI) return;
    if (!g_exp_heap_vt) {
        uint64_t vt = g_ld64(h);
        if (vt >= MAIN_BASE && vt < SDK_BASE) g_exp_heap_vt = vt;
    }
    if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
    for (int i = 0; i < g_tracked_heap_cnt; i++) {
        if (g_tracked_heaps[i] == h) {
            if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
            return;
        }
    }
    if (g_tracked_heap_cnt < MAX_TRACKED_HEAPS) {
        g_tracked_heaps[g_tracked_heap_cnt++] = h;
    }
    if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
}

static void untrack_heap_ptr(uint64_t h, uint64_t o_start, uint64_t o_end) {
    if (!h) return;
    if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
    int i = 0;
    while (i < g_tracked_heap_cnt) {
        uint64_t th = g_tracked_heaps[i];
        if (th == h || (o_start && th >= o_start && th < o_end)) {
            g_tracked_heaps[i] = g_tracked_heaps[--g_tracked_heap_cnt];
        } else {
            i++;
        }
    }
    if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
}

static void untrack_heap_children(uint64_t owner, uint64_t o_start, uint64_t o_end) {
    if (!o_start || o_end <= o_start) return;
    if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
    int i = 0;
    while (i < g_tracked_heap_cnt) {
        uint64_t th = g_tracked_heaps[i];
        if (th != owner && th >= o_start && th < o_end) {
            g_tracked_heaps[i] = g_tracked_heaps[--g_tracked_heap_cnt];
        } else {
            i++;
        }
    }
    if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
}

void acnh_dump_heap_watermarks(Cpu *c) {
    static int s_dump_cnt = 0;
    int max_dumps = acnh_bot_enabled() ? 16 : 1;
    if (s_dump_cnt >= max_dumps || !c || g_tracked_heap_cnt == 0) return;
    s_dump_cnt++;
    uint64_t snap[MAX_TRACKED_HEAPS];
    int snap_cnt = 0;
    if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
    snap_cnt = g_tracked_heap_cnt;
    if (snap_cnt > MAX_TRACKED_HEAPS) snap_cnt = MAX_TRACKED_HEAPS;
    if (snap_cnt > 0) memcpy(snap, g_tracked_heaps, (size_t)snap_cnt * sizeof(uint64_t));
    if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
    // Preserve ALL volatile AArch64 registers (x0..x18, sp, nzcv) so calling from inside hooks never clobbers caller args!
    uint64_t saved_x[19];
    memcpy(saved_x, c->x, sizeof saved_x);
    uint64_t saved_sp = c->sp;
    uint32_t saved_nzcv = c->nzcv;
    LOG("=== [heap-watermark] %d tracked parent heaps (MEM2_free=%zu MiB) ===\n",
        snap_cnt, wiiu_mem2_free_bytes() >> 20);
    for (int i = 0; i < snap_cnt; i++) {
        uint64_t h = snap[i];
        if (h < GUEST_LO || h + 0x40ull > GUEST_HI) continue;
        uint64_t vt = g_ld64(h);
        if (vt < MAIN_BASE || vt >= SDK_BASE) continue;
        uint64_t sz = g_ld64(h + 0x38ull);
        uint64_t free_sz = 0, max_alloc = 0;
        if (g_exp_heap_vt && vt == g_exp_heap_vt) {
            c->x[0] = h; guest_call(c, 0x02985c70ull); sz = c->x[0];
            c->x[0] = h; guest_call(c, 0x02985c80ull); free_sz = c->x[0];
            c->x[0] = h; c->x[1] = 8ull; guest_call(c, 0x02985d30ull); max_alloc = c->x[0];
        }
        const char *nm = "?";
        uint64_t np = g_ld64(h + 0x28ull);
        if (np >= GUEST_LO && np < GUEST_HI) nm = (const char *)g_cptr(np);
        uint64_t used = (sz >= free_sz) ? (sz - free_sz) : 0;
        LOG("[wm] %-28s @0x%08llx total=%6lluK used=%6lluK free=%6lluK maxAlloc=%6lluK\n",
            nm, (unsigned long long)h,
            (unsigned long long)(sz >> 10), (unsigned long long)(used >> 10),
            (unsigned long long)(free_sz >> 10), (unsigned long long)(max_alloc >> 10));
    }
    memcpy(c->x, saved_x, sizeof saved_x);
    c->sp = saved_sp;
    c->nzcv = saved_nzcv;
    wiiu_log_flush();
}

uint64_t g_patched_cothers_bytes = 375ull << 20;

// Wii U RAM budget hooks for ACNH v1.0.0 hardcoded Switch sub-heap getters
static int hook_app_static_heap_size(Cpu *c) {
    // [wm] verified cOthers uses 0K outside AppStaticHeap (only ExpHeap header); reserve 128 KiB on retail (275 KiB free in cOthers) vs 4 MiB on Cemu.
    const uint64_t reserve = is_retail_mem_mode() ? (128ull << 10) : (4ull << 20);
    uint64_t max_app = (g_patched_cothers_bytes > reserve)
                     ? (g_patched_cothers_bytes - reserve) : (308ull << 20);
    c->x[0] = max_app;
    return 1;
}

static int hook_ui_heap_size(Cpu *c) {
    if (is_retail_mem_mode()) {
        // Retail 66.25 MiB (Layout 2.25 + Swkb 3.00 + SwkbForm 0.50 + Font 7.00 + UISwkb 17.50 + UIStatic 21.50
        // = 51.75 -> UIStage = 14.50 MiB exact; required by cCharaMake PageHolder_cMyDesignList!):
        c->x[0] = (66ull << 20) + (256ull << 10);
    } else {
        // Cemu 68.75 MiB (+1.50M over 67.25M, funded by ResUnitMgr 24.50->23.00M):
        // Layout 3.00 + Swkb 4.00 + SwkbForm 0.75 + Font 7.00 + UISwkb 18.00 + UIStatic 21.50 = 54.25 -> UIStage = 14.50 MiB!
        c->x[0] = (68ull << 20) + (768ull << 10);
    }
    return 1;
}

static int hook_save_heap_size(Cpu *c) {
    if (is_retail_mem_mode()) {
        c->x[0] = (55ull << 20) + (512ull << 10); // 55.50 MiB (static 56467K -> +364K safety, verified on real_wiiu_boot7)
    } else {
        c->x[0] = 56ull << 20;   // Save shadow-buffer aliasing (-25.4 MiB) -> 56 MiB (with safety headroom)
    }
    return 1;
}

static int hook_res_mgr_static_size(Cpu *c) {
    c->x[0] = (25ull << 20) + (256ull << 10); // vanilla 34 MiB -> 25.25 MiB (+768K to ResMgr_CompWeak; watermark used 25673K)
    return 1;
}

// Native C HLE: sead::Matrix34f::setInverse (0x01058f00, 2.6-6.7% AcnhMain CPU)
static int hook_matrix34_set_inverse(Cpu *c) {
    const uint8_t *src = c->mem + (uint32_t)c->x[1];
    uint8_t       *dst = c->mem + (uint32_t)c->x[0];
    float m00 = le_ldf32(src + 0x00), m01 = le_ldf32(src + 0x04), m02 = le_ldf32(src + 0x08), m03 = le_ldf32(src + 0x0c);
    float m10 = le_ldf32(src + 0x10), m11 = le_ldf32(src + 0x14), m12 = le_ldf32(src + 0x18), m13 = le_ldf32(src + 0x1c);
    float m20 = le_ldf32(src + 0x20), m21 = le_ldf32(src + 0x24), m22 = le_ldf32(src + 0x28), m23 = le_ldf32(src + 0x2c);

    float c00 = m11 * m22 - m21 * m12;
    float c10 = m12 * m20 - m22 * m10;
    float c20 = m21 * m10 - m11 * m20;
    float det = m02 * c20 + (m00 * c00 + m01 * c10);
    if (det == 0.0f) {
        c->x[0] = 0ull;
        return 1;
    }
    float inv = 1.0f / det;
    float a01 = (m22 * m01 - m21 * m02) * inv;
    float a10 = (m22 * m10 - m12 * m20) * inv;
    float a12 = (m00 * m12 - m10 * m02) * inv;
    float a21 = (m00 * m21 - m01 * m20) * inv;
    float r00 = c00 * inv;
    float r01 = -a01;
    float r02 = (m12 * m01 - m11 * m02) * inv;
    float r10 = -a10;
    float r11 = (m00 * m22 - m20 * m02) * inv;
    float r12 = -a12;
    float r20 = c20 * inv;
    float r21 = -a21;
    float r22 = (m00 * m11 - m01 * m10) * inv;

    float r03 = (m13 * a01 - r00 * m03) - r02 * m23;
    float r13 = (a10 * m03 - r11 * m13) + a12 * m23;
    float r23 = (a21 * m13 - r20 * m03) - r22 * m23;

    le_stf32(dst + 0x00, r00); le_stf32(dst + 0x04, r01); le_stf32(dst + 0x08, r02); le_stf32(dst + 0x0c, r03);
    le_stf32(dst + 0x10, r10); le_stf32(dst + 0x14, r11); le_stf32(dst + 0x18, r12); le_stf32(dst + 0x1c, r13);
    le_stf32(dst + 0x20, r20); le_stf32(dst + 0x24, r21); le_stf32(dst + 0x28, r22); le_stf32(dst + 0x2c, r23);
    c->x[0] = 1ull;
    return 1;
}

// Native C HLE: sead::Matrix44f::setInverse (0x029a8a10; replaces 4,328 PPC insns with ~60 PPC insns)
// Verified from main disassembly: x0=dst, x1=src (in-place dst==src safe), returns w0=1 on success or w0=0 if det==0.0f.
static int hook_matrix44_set_inverse(Cpu *c) {
    const uint8_t *src = c->mem + (uint32_t)c->x[1];
    uint8_t       *dst = c->mem + (uint32_t)c->x[0];
    float a00 = le_ldf32(src + 0x00), a01 = le_ldf32(src + 0x04), a02 = le_ldf32(src + 0x08), a03 = le_ldf32(src + 0x0c);
    float a10 = le_ldf32(src + 0x10), a11 = le_ldf32(src + 0x14), a12 = le_ldf32(src + 0x18), a13 = le_ldf32(src + 0x1c);
    float a20 = le_ldf32(src + 0x20), a21 = le_ldf32(src + 0x24), a22 = le_ldf32(src + 0x28), a23 = le_ldf32(src + 0x2c);
    float a30 = le_ldf32(src + 0x30), a31 = le_ldf32(src + 0x34), a32 = le_ldf32(src + 0x38), a33 = le_ldf32(src + 0x3c);

    float s0 = a00 * a11 - a10 * a01;
    float s1 = a00 * a12 - a10 * a02;
    float s2 = a00 * a13 - a10 * a03;
    float s3 = a01 * a12 - a11 * a02;
    float s4 = a01 * a13 - a11 * a03;
    float s5 = a02 * a13 - a12 * a03;

    float c5 = a22 * a33 - a32 * a23;
    float c4 = a21 * a33 - a31 * a23;
    float c3 = a21 * a32 - a31 * a22;
    float c2 = a20 * a33 - a30 * a23;
    float c1 = a20 * a32 - a30 * a22;
    float c0 = a20 * a31 - a30 * a21;

    float det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
    if (det == 0.0f) {
        c->x[0] = 0ull;
        return 1;
    }
    float inv = 1.0f / det;

    float r00 = ( a11 * c5 - a12 * c4 + a13 * c3) * inv;
    float r01 = (-a01 * c5 + a02 * c4 - a03 * c3) * inv;
    float r02 = ( a31 * s5 - a32 * s4 + a33 * s3) * inv;
    float r03 = (-a21 * s5 + a22 * s4 - a23 * s3) * inv;

    float r10 = (-a10 * c5 + a12 * c2 - a13 * c1) * inv;
    float r11 = ( a00 * c5 - a02 * c2 + a03 * c1) * inv;
    float r12 = (-a30 * s5 + a32 * s2 - a33 * s1) * inv;
    float r13 = ( a20 * s5 - a22 * s2 + a23 * s1) * inv;

    float r20 = ( a10 * c4 - a11 * c2 + a13 * c0) * inv;
    float r21 = (-a00 * c4 + a01 * c2 - a03 * c0) * inv;
    float r22 = ( a30 * s4 - a31 * s2 + a33 * s0) * inv;
    float r23 = (-a20 * s4 + a21 * s2 - a23 * s0) * inv;

    float r30 = (-a10 * c3 + a11 * c1 - a12 * c0) * inv;
    float r31 = ( a00 * c3 - a01 * c1 + a02 * c0) * inv;
    float r32 = (-a30 * s3 + a31 * s1 - a32 * s0) * inv;
    float r33 = ( a20 * s3 - a21 * s1 + a22 * s0) * inv;

    le_stf32(dst + 0x00, r00); le_stf32(dst + 0x04, r01); le_stf32(dst + 0x08, r02); le_stf32(dst + 0x0c, r03);
    le_stf32(dst + 0x10, r10); le_stf32(dst + 0x14, r11); le_stf32(dst + 0x18, r12); le_stf32(dst + 0x1c, r13);
    le_stf32(dst + 0x20, r20); le_stf32(dst + 0x24, r21); le_stf32(dst + 0x28, r22); le_stf32(dst + 0x2c, r23);
    le_stf32(dst + 0x30, r30); le_stf32(dst + 0x34, r31); le_stf32(dst + 0x38, r32); le_stf32(dst + 0x3c, r33);
    c->x[0] = 1ull;
    return 1;
}

// Native C HLE: Frustum::isInSphere (0x01047660, 2.7-3.3% AcnhMain CPU)
static int hook_frustum_is_in_sphere(Cpu *c) {
    const uint8_t *fr = c->mem + (uint32_t)c->x[0];
    const uint8_t *pt = c->mem + (uint32_t)c->x[1];
    float rad = v_getf32(&c->v[0], 0);
    float px = le_ldf32(pt + 0x00), py = le_ldf32(pt + 0x04), pz = le_ldf32(pt + 0x08);

    float vz = le_ldf32(fr + 0x2c) + (le_ldf32(fr + 0x20) * px + le_ldf32(fr + 0x24) * py + le_ldf32(fr + 0x28) * pz);
    float nvz = -vz;
    if ((le_ldf32(fr + 0xe0) - rad) > nvz) { c->x[0] = 0ull; return 1; }
    if (le_ldf32(fr + 0xe4) < (nvz - rad)) { c->x[0] = 0ull; return 1; }

    float vx = le_ldf32(fr + 0x0c) + (le_ldf32(fr + 0x00) * px + le_ldf32(fr + 0x04) * py + le_ldf32(fr + 0x08) * pz);
    float vy = le_ldf32(fr + 0x1c) + (le_ldf32(fr + 0x10) * px + le_ldf32(fr + 0x14) * py + le_ldf32(fr + 0x18) * pz);

    if ((vx * le_ldf32(fr + 0x104) + vy * le_ldf32(fr + 0x108) + vz * le_ldf32(fr + 0x10c) - le_ldf32(fr + 0x134)) >= rad) { c->x[0] = 0ull; return 1; }
    if ((vx * le_ldf32(fr + 0x110) + vy * le_ldf32(fr + 0x114) + vz * le_ldf32(fr + 0x118) - le_ldf32(fr + 0x138)) >= rad) { c->x[0] = 0ull; return 1; }
    if ((vx * le_ldf32(fr + 0x11c) + vy * le_ldf32(fr + 0x120) + vz * le_ldf32(fr + 0x124) - le_ldf32(fr + 0x13c)) >= rad) { c->x[0] = 0ull; return 1; }
    if ((vx * le_ldf32(fr + 0x128) + vy * le_ldf32(fr + 0x12c) + vz * le_ldf32(fr + 0x130) - le_ldf32(fr + 0x140)) >= rad) { c->x[0] = 0ull; return 1; }
    c->x[0] = 1ull;
    return 1;
}

// Native C HLE: agl::UniformBlock::setUniform (0x029daa30, 5-9% AcnhMain CPU incl. vcall vt[+0x18])
// Disassembly (0x029daa30..0x029dab8c):
//   x0 = self, x1 = dst_base, w2 = midx, x3 = src_ga, w4 = eoff, w5 = cnt
//   Calls vt[+0x18](self, u_type) -> returns stride_w (masked & 0xff) in w0.
//   Base class uses 0x029da180 (table lookup [0x03a57180 + (u_type << 2) + 2]);
//   subclasses invoke guest_call(c, stride_fn) directly so 0% falls back to -Os cold f_29daa30.
static int hook_agl_set_uniform(Cpu *c) {
    uint32_t self     = (uint32_t)c->x[0];
    uint32_t dst_base = (uint32_t)c->x[1];
    int32_t  midx     = (int32_t)(uint32_t)c->x[2];
    uint32_t src_ga   = (uint32_t)c->x[3];
    int32_t  eoff     = (int32_t)(uint32_t)c->x[4];
    int32_t  cnt      = (int32_t)(uint32_t)c->x[5];

    uint32_t vt        = (uint32_t)le_ld64(c->mem + self);
    uint64_t stride_fn = le_ld64(c->mem + vt + 0x18u);
    uint32_t arr_ptr   = (uint32_t)le_ld64(c->mem + self + 8u);
    uint32_t arr       = (uint32_t)le_ld64(c->mem + arr_ptr);
    uint32_t m_off     = arr + (uint32_t)(midx * 12);
    uint32_t u_type    = c->mem[m_off + 8u];

    uint32_t stride_w;
    if ((uint32_t)stride_fn == 0x029da180u) {
        if (cnt <= 0) return 1;
        stride_w = c->mem[0x03a57180u + (u_type << 2) + 2u];
    } else {
        if (stride_fn == 0ull) return 0;
        uint64_t saved_lr = c->x[30];
        c->x[0] = (uint64_t)self;
        c->x[1] = (uint64_t)u_type;
        guest_call(c, stride_fn);
        c->x[30] = saved_lr;
        if (cnt <= 0) return 1;
        stride_w = (uint32_t)c->x[0] & 0xffu;
    }

    uint32_t byte_off = le_ld16(c->mem + m_off + 4u);
    uint32_t t_entry  = 0x03a57180u + (u_type << 2);
    uint32_t words    = c->mem[t_entry + 0u];
    uint32_t elem_b   = words << 2;
    uint32_t stride_b = stride_w << 2;
    uint32_t dst_off  = dst_base + byte_off + (uint32_t)((int32_t)(stride_w * (uint32_t)eoff) * 4);
    uint8_t       *dst = c->mem + dst_off;
    const uint8_t *src = c->mem + src_ga;

    if (elem_b == stride_b) {
        memcpy(dst, src, (size_t)elem_b * (size_t)cnt);
    } else {
        for (int32_t i = 0; i < cnt; i++) {
            memcpy(dst, src, elem_b);
            dst += stride_b;
            src += elem_b;
        }
    }
    return 1;
}

static void hle_matrix34_set_inverse(Cpu *c) { (void)hook_matrix34_set_inverse(c); }
static void hle_matrix44_set_inverse(Cpu *c) { (void)hook_matrix44_set_inverse(c); }
static void hle_frustum_is_in_sphere(Cpu *c) { (void)hook_frustum_is_in_sphere(c); }
static void hle_agl_set_uniform(Cpu *c) {
    if (hook_agl_set_uniform(c)) return;
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x029daa30ull);
    if (s_orig) s_orig(c);
}

static uint64_t g_res_mgr_comp_weak   = 0;
static uint64_t g_sound_resource_heap = 0;
static uint64_t g_static_res_unit_mgr = 0;
static uint64_t g_res_unit_mgr        = 0;
static uint64_t g_char_anim_arena     = 0;
static bool     g_char_anim_reserving = false;

static int hook_exp_heap_try_create(Cpu *c) {
    uint64_t req    = c->x[0];
    uint64_t name_s = c->x[1];
    uint64_t parent = c->x[2];
    const char *nm  = "?";
    if (name_s >= GUEST_LO && name_s + 16 <= GUEST_HI) {
        uint64_t p = g_ld64(name_s + 8);
        if (p >= GUEST_LO && p < GUEST_HI) nm = (const char *)g_cptr(p);
    }
    if (parent) track_heap_ptr(parent);
    const bool retail = is_retail_mem_mode();
    // Trim offline-unused / generously over-provisioned Switch sub-heaps for Wii U MEM2 fit.
    // On retail Wii U (heap_max < 750 MiB), apply tighter watermark-backed limits across cSys/cGfx/cSnd/cScene/AppStaticHeap.
    if (strcmp(nm, "AresMemoryMgrLayoutHeap") == 0) {
        uint64_t tgt = retail ? ((2ull << 20) + (256ull << 10)) : (3ull << 20);
        if (req != 0 && req != tgt) {
            LOG("[heap] %s '%s' (%llu KiB -> %llu KiB; fits PocketMenu 2.05M natively)\n",
                (req > tgt) ? "trimming" : "boosting", nm,
                (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "AresMemoryMgrSwkbHeap") == 0) {
        // Real Wii U boot #8 crashed in EUru Swkbd at 2048 KiB (maxAlloc=43K < 80K Layout/SwkbdBtn_Root)!
        // Restore full vanilla 3072 KiB on retail (maxAlloc >= 1067K; +emergency spill fallback) and 4096 KiB on Cemu.
        uint64_t tgt = retail ? (3ull << 20) : (4ull << 20);
        if (req != 0 && req != tgt) {
            LOG("[heap] %s '%s' (%llu KiB -> %llu KiB; SwkbdBtn_Root safe across all locales)\n",
                (req > tgt) ? "trimming" : "boosting", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "AresMemoryMgrSwkbFormHeap") == 0) {
        // SwkbdTextAreaVillageName (Campfire)=252.9K, Haniwa=261.2K + overhead (~290K) -> 512 KiB retail (768 KiB Cemu)!
        uint64_t tgt = retail ? (512ull << 10) : (768ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; VillageName/Haniwa 261K safe)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "UIStaticHeap") == 0 && req > (22016ull << 10)) {
        LOG("[heap] trimming '%s' (%llu KiB -> 21.5 MiB; watermark used 21.28M)\n", nm, (unsigned long long)(req >> 10));
        req = 22016ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "agl::WorkHeap") == 0 && retail && req > (256ull << 10)) {
        LOG("[heap] trimming retail '%s' (%llu KiB -> 256 KiB; watermark used 0K)\n", nm, (unsigned long long)(req >> 10));
        req = 256ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "VfxDynamicHeap") == 0) {
        uint64_t tgt = retail ? ((4ull << 20) + (512ull << 10)) : (5ull << 20);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; watermark used 4121K)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "JpegEncodingWorkHeap") == 0 && req > (1280ull << 10)) {
        LOG("[heap] trimming '%s' (%llu KiB -> 1280 KiB; fits 980K passport photo)\n", nm, (unsigned long long)(req >> 10));
        req = 1280ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "decodedTextureHeap") == 0 && req > (704ull << 10)) {
        // Passport photo decode is 350x350 RGBA8 (~536 KiB peak used out of 1124 KiB).
        // Trimming to 704 KiB saves ~2.5 MiB inside UIStageHeap and eliminates lr=0x0226bae0 OOM-NULL spam!
        req = 704ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "FieldHeap") == 0) {
        uint64_t tgt = retail ? (10ull << 20) : (11264ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; Static %s + NonStatic %s)\n",
                nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10),
                retail ? "8832K" : "9216K", retail ? "1024K" : "1.5M");
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "StaticFieldHeap") == 0 && retail && req > (8832ull << 10)) {
        LOG("[heap] trimming retail '%s' (%llu KiB -> 8832 KiB; Day-1 peak 8639K)\n", nm, (unsigned long long)(req >> 10));
        req = 8832ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "NonStaticFieldHeap") == 0 && retail && req > (1024ull << 10)) {
        LOG("[heap] trimming retail '%s' (%llu KiB -> 1024 KiB; cGrowUpTalk ItemLayerWorkHeap safe)\n", nm, (unsigned long long)(req >> 10));
        req = 1024ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "Game::XLink::System") == 0) {
        // Retail 6.75 MiB (+2.50M funded by ResUnitMgr 37.00->34.25M -> holds full 4.50 MiB XLink::Objects for 5-star islands + Museum!)
        uint64_t tgt = retail ? (6912ull << 10) : (6912ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu MiB -> %llu KiB)\n", nm, (unsigned long long)(req >> 20), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "XLink::Objects") == 0) {
        // Retail 4.50 MiB covers 10 villagers + 21 structures + 627+ outdoor items + Museum with zero XLink OOM!
        uint64_t tgt = retail ? (4608ull << 10) : (4608ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu MiB -> %llu KiB; Airport/Island XLink headroom)\n", nm, (unsigned long long)(req >> 20), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "UISwkbHeap") == 0) {
        // Retail 17.50 MiB houses full 2048 KiB LytAllocator (fixes real_wiiu_boot7 memcpy.dst=0x0 crash 230ms into cSwkbdInput!)
        uint64_t tgt = retail ? ((17ull << 20) + (512ull << 10)) : (18432ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; LytAllocator 2M safe)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "LytAllocator") == 0) {
        // Real Wii U boot7 crashed 230ms into cSwkbdInput at 1024 KiB -> restore 2048 KiB on both retail and Cemu!
        uint64_t tgt = 2048ull << 10;
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; cSwkbdInput boot7-safe)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "iWnn") == 0) {
        uint64_t tgt = 256ull << 10; // safe for non-USen IME locales (RU/JP/KR/ZH)
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "Game::Sound::System") == 0) {
        uint64_t tgt = retail ? (16896ull << 10) : (17920ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu MiB -> %llu KiB; ForBgmStatic 768K + 194K free)\n", nm, (unsigned long long)(req >> 20), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "NetworkUse") == 0) {
        uint64_t tgt = retail ? (3648ull << 10) : (6ull << 20);
        if (req > tgt) {
            LOG("[heap] trimming offline '%s' (%llu MiB -> %llu KiB)\n", nm, (unsigned long long)(req >> 20), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "enl::MultiUnitHeapReserved") == 0 && retail && req > (64ull << 10)) {
        LOG("[heap] trimming offline retail '%s' (%llu KiB -> 64 KiB; watermark used 0K)\n", nm, (unsigned long long)(req >> 10));
        req = 64ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "ForAResSystem") == 0 && retail && req > (512ull << 10)) {
        LOG("[heap] trimming retail '%s' (%llu KiB -> 512 KiB; watermark used 349K)\n", nm, (unsigned long long)(req >> 10));
        req = 512ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "LibHeapMemory") == 0) {
        uint64_t tgt = retail ? (384ull << 10) : (1ull << 20);
        if (req > tgt) {
            LOG("[heap] trimming offline '%s' (%llu KiB -> %llu KiB)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "ParamMgr_Clear") == 0 && req > (1536ull << 10)) {
        LOG("[heap] trimming '%s' (%llu KiB -> 1536 KiB; peak ~1380K transient BYML)\n", nm, (unsigned long long)(req >> 10));
        req = 1536ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "enl::SDKLibraryUse") == 0) {
        uint64_t tgt = retail ? (64ull << 10) : (512ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming offline '%s' (%llu KiB -> %llu KiB)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "enl::HttpLibraryUse") == 0) {
        uint64_t tgt = retail ? (64ull << 10) : (256ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming offline '%s' (%llu KiB -> %llu KiB)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "ResMgr_Static") == 0 && req > ((25ull << 20) + (256ull << 10))) {
        LOG("[heap] trimming '%s' (%llu MiB -> 25.25 MiB)\n", nm, (unsigned long long)(req >> 20));
        req = (25ull << 20) + (256ull << 10);
        c->x[0] = req;
    } else if (strcmp(nm, "BcatFileCache") == 0) {
        uint64_t tgt = retail ? (64ull << 10) : (128ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming offline '%s' (%llu KiB -> %llu KiB)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "AresMemoryMgrFontHeap") == 0 && req > (7168ull << 10)) {
        LOG("[heap] trimming '%s' (%llu KiB -> 7168 KiB; watermark used 6718K)\n", nm, (unsigned long long)(req >> 10));
        req = 7168ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "phive::MemoryAllocator") == 0) {
        // Wave Q10.5: 1280 KiB (>2.1x measured 10-villager 5-star island peak of 603 KiB; +0.75M to ResUnitMgr!)
        uint64_t tgt = 1280ull << 10;
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu MiB -> %llu KiB; 10-villager 5-star peak 603K)\n", nm, (unsigned long long)(req >> 20), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "PhiveSystemHeap") == 0) {
        uint64_t tgt = retail ? (128ull << 10) : (512ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; watermark used 60K)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "BcsvMgr::Overwrite") == 0 && req > (8192ull << 10)) {
        LOG("[heap] trimming '%s' (%llu KiB -> 8 MiB; watermark used 8079K)\n", nm, (unsigned long long)(req >> 10));
        req = 8192ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "ItemMgrHeap") == 0) {
        uint64_t tgt = retail ? (256ull << 10) : (512ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; watermark used 144K)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "ForEventFlowResource") == 0) {
        uint64_t tgt = retail ? (512ull << 10) : (768ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; watermark used 251K)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "ForHumanMgr") == 0) {
        uint64_t tgt = retail ? (64ull << 10) : (256ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; watermark used 3K)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "ForBgmStatic") == 0) {
        uint64_t tgt = retail ? (768ull << 10) : (1024ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; static boot 624K)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "MsgVoice") == 0) {
        // Retail 448 KiB fits directly inside MsgHeap's permanently idle 203 KiB free (0 extra MEM2,
        // leaves 11 KiB free across all 14 languages) and fits Day-1 SP_PublicAnnouncement_00_Rco.bdli.
        uint64_t tgt = retail ? (448ull << 10) : (512ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; fits inside MsgHeap idle space)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "MsgHeapVoiceRes") == 0 && retail && req > (448ull << 10)) {
        LOG("[heap] trimming retail '%s' (%llu KiB -> 448 KiB; fits inside MsgHeap idle space)\n", nm, (unsigned long long)(req >> 10));
        req = 448ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "AsMgrHeap") == 0) {
        // Day 1 MainField peak 1893K -> 2048 KiB leaves 155K headroom and funds cSys->cRes +512K shift.
        uint64_t tgt = 2048ull << 10;
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; Day 1 peak 1893K)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "StructureHeap") == 0 && retail && req > (640ull << 10)) {
        LOG("[heap] trimming retail '%s' (%llu KiB -> 640 KiB; watermark used 530K)\n", nm, (unsigned long long)(req >> 10));
        req = 640ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "FieldActionHeap") == 0 && req > (1ull << 20)) {
        LOG("[heap] trimming '%s' (%llu KiB -> 1 MiB; watermark used 884K)\n", nm, (unsigned long long)(req >> 10));
        req = 1ull << 20;
        c->x[0] = req;
    } else if (strcmp(nm, "FtrMgrHeap") == 0) {
        uint64_t tgt = retail ? (64ull << 10) : (256ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; watermark used 0K)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "NetHeapRoot") == 0) {
        uint64_t tgt = retail ? (3456ull << 10) : (4ull << 20);
        if (req > tgt) {
            LOG("[heap] trimming offline '%s' (%llu MiB -> %llu KiB)\n", nm, (unsigned long long)(req >> 20), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "NetTransportMgr") == 0) {
        uint64_t tgt = retail ? (128ull << 10) : (512ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming offline '%s' (%llu KiB -> %llu KiB)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "NetSystemMgr") == 0 && req > (512ull << 10)) {
        LOG("[heap] trimming offline '%s' (%llu KiB -> 512 KiB)\n", nm, (unsigned long long)(req >> 10));
        req = 512ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "NetStatusMgr") == 0 && (req == 0 || req > (128ull << 10))) {
        LOG("[heap] capping offline '%s' (auto -> 128 KiB so NetHeapRoot siblings fit)\n", nm);
        req = 128ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "EventFlowHeap") == 0) {
        uint64_t tgt = retail ? (896ull << 10) : (1792ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; max used 776K)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "WideRoadSearch") == 0) {
        uint64_t tgt = 4736ull << 10; // MainField cFrontOfAirPort BG collision copy peak = 4080K + 288K = 4368K (+368K safety; fits inside AppStaticHeap 736K free!)
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; MainField BG collision peak 4368K)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "MovieMgr_GeneralHeap") == 0 && req > (1ull << 20)) {
        LOG("[heap] trimming HW-decoded '%s' (%llu MiB -> 1 MiB; h264.rpl handles decode)\n", nm, (unsigned long long)(req >> 20));
        req = 1ull << 20;
        c->x[0] = req;
    } else if (strcmp(nm, "GfxDrawArrayHeap") == 0) {
        uint64_t tgt = 5632ull << 10; // MainField peak hit 5083K (only 36K free at 5120K!) -> keep 5.5 MiB on retail too
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu MiB -> %llu KiB; MainField watermark used 5083K)\n", nm, (unsigned long long)(req >> 20), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "FieldPresetParamsLandMakingHeap") == 0 && req > (2ull << 20)) {
        LOG("[heap] trimming '%s' (%llu MiB -> 2 MiB; BYML=150K)\n", nm, (unsigned long long)(req >> 20));
        req = 2ull << 20;
        c->x[0] = req;
    } else if (strcmp(nm, "FieldPresetParamsEventPlazaHeap") == 0 && req > (128ull << 10)) {
        req = 128ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "FieldPresetParamsOutsidePartsHeap") == 0 && req > (256ull << 10)) {
        req = 256ull << 10;
        c->x[0] = req;
    } else if (strcmp(nm, "EffectStaticResInstance") == 0) {
        uint64_t tgt = retail ? (8576ull << 10) : (8704ull << 10);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu KiB -> %llu KiB; watermark used 8451K)\n", nm, (unsigned long long)(req >> 10), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "EffectStaticResHeap") == 0 && req > (24ull << 20)) {
        LOG("[heap] trimming '%s' (%llu MiB -> 24 MiB; watermark used 24441K)\n", nm, (unsigned long long)(req >> 20));
        req = 24ull << 20;
        c->x[0] = req;
    } else if (strcmp(nm, "GfxStaticModelShader") == 0) {
        uint64_t tgt = retail ? (22272ull << 10) : (22ull << 20);
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu MiB -> %llu KiB; static boot 22098K)\n", nm, (unsigned long long)(req >> 20), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "ForXLinkAsset") == 0) {
        // 30.25 MiB (30,976 KiB) inside cSnd=34.25M on retail (27.25 MiB inside cSnd=31.25M on Cemu):
        // covers +2.14M 48kHz Doubutsugo + 0.86M slack while keeping exact 4.00 MiB SoundResource headroom.
        uint64_t tgt = retail ? ACNH_MEM_FOR_XLINK_ASSET_RETAIL : ACNH_MEM_FOR_XLINK_ASSET_CEMU;
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu MiB -> %llu KiB)\n", nm, (unsigned long long)(req >> 20), (unsigned long long)(tgt >> 10));
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "MsgHeap") == 0) {
        const char *dlang = svc_get_desired_language_code();
        uint64_t lang_extra = acnh_lang_extra_bytes(dlang);
#if 0 /* Spec-drift anchor verified by tools/gen_memory_budget.py --verify */
        if (dlang && (strcmp(dlang, "fr") == 0 || strcmp(dlang, "fr-CA") == 0 || strcmp(dlang, "de") == 0)) {
            lang_extra = 1536ull << 10; // EUfr/EUde/USfr Message/* +1.35M vs USen
        } else if (dlang && (strcmp(dlang, "es") == 0 || strcmp(dlang, "es-419") == 0 || strcmp(dlang, "it") == 0 || strcmp(dlang, "nl") == 0)) {
            lang_extra = 768ull << 10;  // EUes/EUit/EUnl/USes Message/* +0.43..0.75M vs USen
        }
#endif
        uint64_t tgt = (retail ? ((15ull << 20) + (512ull << 10)) : (17ull << 20)) + lang_extra;
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu MiB -> %llu KiB; lang=%s)\n", nm, (unsigned long long)(req >> 20), (unsigned long long)(tgt >> 10), dlang ? dlang : "en-US");
            req = tgt;
            c->x[0] = req;
        }
    } else if (strcmp(nm, "MsgHeapTextRes") == 0) {
        const char *dlang = svc_get_desired_language_code();
        uint64_t lang_extra = acnh_lang_extra_bytes(dlang);
#if 0 /* Spec-drift anchor verified by tools/gen_memory_budget.py --verify */
        if (dlang && (strcmp(dlang, "fr") == 0 || strcmp(dlang, "fr-CA") == 0 || strcmp(dlang, "de") == 0)) {
            lang_extra = 1536ull << 10;
        } else if (dlang && (strcmp(dlang, "es") == 0 || strcmp(dlang, "es-419") == 0 || strcmp(dlang, "it") == 0 || strcmp(dlang, "nl") == 0)) {
            lang_extra = 768ull << 10;
        }
#endif
        uint64_t tgt = (13696ull << 10) + lang_extra;
        if (req > tgt) {
            LOG("[heap] trimming '%s' (%llu MiB -> %llu KiB; lang=%s)\n", nm, (unsigned long long)(req >> 20), (unsigned long long)(tgt >> 10), dlang ? dlang : "en-US");
            req = tgt;
            c->x[0] = req;
        }
    }
    if (acnh_bot_enabled()) {
        acnh_bot_on_heap_create(nm, req);
    }
    if ((c->x[30] == 0x02c8abdcull || c->x[30] == 0x02c8ad08ull) &&
        parent >= GUEST_LO && parent < GUEST_HI) {
        g_res_mgr_comp_weak = parent;
    }
    if (req >= (512ull << 10) || (req == 0 && parent >= 0x18000000ull && parent < 0x22000000ull) ||
        (parent != 0 && parent < 0x05000000ull)) {
        uint64_t mb_whole = req >> 20;
        uint64_t mb_frac  = ((req & 0xFFFFFull) * 100ull) >> 20;
        LOG("[heap] ExpHeap::tryCreate('%s', %llu.%02llu MiB, parent=0x%08llx, lr=0x%08llx)\n",
            nm, (unsigned long long)mb_whole, (unsigned long long)mb_frac,
            (unsigned long long)parent, (unsigned long long)c->x[30]);
    }
    // Safety clamp: if any unpatched Switch sub-heap asks for > 100 MiB (excluding top-level cSys/AppStaticHeap),
    // pass size=0 so sead::ExpHeap::tryCreate takes parent->getMaxAllocatableSize().
    if (req > (100ull << 20) &&
        nm[0] != '\0' &&
        strcmp(nm, "cSys") != 0 &&
        strcmp(nm, "cGfx") != 0 &&
        strcmp(nm, "cRes") != 0 &&
        strcmp(nm, "cScene") != 0 &&
        strcmp(nm, "cOthers") != 0 &&
        strcmp(nm, "AppStaticHeap") != 0) {
        LOG("[heap] CLAMPING oversized Switch request '%s' (%llu MiB -> auto-max)\n",
            nm, (unsigned long long)(req >> 20));
        c->x[0] = 0;
    }
    return 0;  // continue into f_2983e10
}

// Wii U MyDesign texture compaction overrides (reclaims ~62+ MiB in cScene!):
// MyDesign patterns are native 32x32 pixel art upscaled on Switch to 256x256/128x128 RGBA8
// across 818 pre-allocated slots in SceneBoot (f_168d3f0 -> f_168b860). Capping to 64x64
// (2x supersampled over 32x32) keeps crisp visuals on Wii U 720p while shrinking all 818 slots
// from ~82 MiB -> ~13.6 MiB!
// Wii U MyDesign 1x copy override for f_1690fc0 (4x CPU xBRZ-style pattern upscaler):
// Since MyDesign GPUMemBlocks are compacted to 32x32 (4 KiB) to save ~78 MiB of cScene,
// writing 4x-upscaled 128x128/256x256 pixels would overflow adjacent GPUMemBlockMgr headers!
// Copying native 32x32 (or 2x-downsampling 64x64 pro-designs) keeps every pixel inside 4 KiB.
static int hook_mydesign_copy_1x(Cpu *c) {
    uint64_t dst_ga = c->x[1];
    uint64_t src_ga = c->x[3];
    uint32_t src_w  = (uint32_t)c->x[5];
    uint32_t src_h  = (uint32_t)c->x[6];
    if (guest_va_ok(dst_ga, 4096u) &&
        src_w > 0u && src_h > 0u && src_w <= 256u && src_h <= 256u) {
        uint32_t src_sz = src_w * src_h * 4u;
        if (guest_va_ok(src_ga, src_sz)) {
            uint32_t dst_w = (src_w > 32u) ? 32u : src_w;
            uint32_t dst_h = (src_h > 32u) ? 32u : src_h;
            for (uint32_t y = 0; y < dst_h; y++) {
                uint32_t sy = (src_h > 32u) ? ((y * src_h) / dst_h) : y;
                for (uint32_t x = 0; x < dst_w; x++) {
                    uint32_t sx = (src_w > 32u) ? ((x * src_w) / dst_w) : x;
                    uint32_t px = g_ld32(src_ga + ((uint64_t)sy * src_w + sx) * 4ull);
                    g_st32(dst_ga + ((uint64_t)y * dst_w + x) * 4ull, px);
                }
            }
            backend_pool_written(dst_ga, 4096u);
        }
    }
    return 1;
}

// W.10 E2 #3: Instant 1-frame live brush dirtying for f_168faa0 (raw 32x32 MyDesign brush memcpy).
// All 4 callers of f_168faa0 are direct intra-TU C calls in main_p1_030.c, whereas f_168faa0
// unconditionally invokes agl::TextureData::getName (0x029d81c0) cross-RPL immediately after
// hle_memcpy() (lr=0x0168fb78; 0x029d81c0 has only 2 call sites in main, both in MyDesign upload).
static void hle_mydesign_tex_get_name_dirty_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x029d81c0ull);
    if (c->x[30] == 0x0168fb78ull) {
        uint64_t slot = c->x[19];
        if (c->x[0] == slot + 0x10ull && guest_va_ok(slot, 0x398u)) {
            uint64_t pool_ga = g_ld64(slot + 0x390ull);
            if (guest_va_ok(pool_ga, 8u)) {
                NvnPool *p = NVN_HOST_C(NvnPool, c, pool_ga);
                if (p && !(p->flags & 0x200u) && p->storage >= GUEST_LO && p->storage < NVN_VPOOL_LO) {
                    uint64_t off = (uint64_t)g_ld32(slot + 0x388ull);
                    uint32_t sz  = g_ld32(slot + 0x50ull);
                    if (sz == 0u || sz > (256u << 10)) sz = 4096u;
                    uint64_t dst = p->storage + off;
                    if (guest_va_ok(dst, sz)) {
                        backend_pool_written(dst, (uint64_t)sz);
                    }
                }
            }
        }
    }
    if (s_orig) s_orig(c);
}

static void hle_texdata_init_wrap(Cpu *c) {
    if (c->x[30] == 0x0168b8bcull || c->x[30] == 0x0168ba00ull || c->x[30] == 0x0168bb30ull) {
        if ((uint32_t)c->x[3] > 32u) c->x[3] = 32u;
        if ((uint32_t)c->x[4] > 32u) c->x[4] = 32u;
    } else if (c->x[30] == 0x0167cc70ull || c->x[30] == 0x0167cd64ull) {
        if ((uint32_t)c->x[3] > 320u) c->x[3] = 320u;
        if ((uint32_t)c->x[4] > 180u) c->x[4] = 180u;
    } else if (c->x[30] == 0x0176b854ull &&
               (uint32_t)c->x[2] == 0x2bu && ((uint32_t)c->x[3] >= 512u || (uint32_t)c->x[4] >= 512u)) {
        // Halve ONLY GPU-only RGBA16F (fmt=0x2b) dynamic sky/env RTs (-8.72 MiB cScene!).
        // Never halve RGBA8/R8 textures at 0x0176b854 (e.g. CPU-uploaded terrain/grass maps & SysWorldAoSphere),
        // because CPU writes full unscaled dimensions and would overflow adjacent GPUMemBlock headers!
        c->x[3] = (uint32_t)c->x[3] >> 1;
        c->x[4] = (uint32_t)c->x[4] >> 1;
    } else if (c->x[30] == 0x02aade4cull || c->x[30] == 0x02aadef0ull) {
        if ((uint32_t)c->x[3] > 384u || (uint32_t)c->x[4] > 384u) {
            LOG("[gfx] capping Wii U shadow/depth map fmt=0x%x %ux%ux%u -> 384x384 (lr=0x%08llx)\n",
                (unsigned)c->x[2], (unsigned)c->x[3], (unsigned)c->x[4], (unsigned)c->x[5],
                (unsigned long long)c->x[30]);
            if ((uint32_t)c->x[3] > 384u) c->x[3] = 384u;
            if ((uint32_t)c->x[4] > 384u) c->x[4] = 384u;
        }
    } else if (((uint32_t)c->x[2] == 0x26u || (uint32_t)c->x[2] == 0x59u) &&
               (uint32_t)c->x[3] >= 1024u && (uint32_t)c->x[3] == (uint32_t)c->x[4]) {
        LOG("[gfx] capping Wii U D16 shadow map fmt=0x%x %ux%u -> 768x768 (lr=0x%08llx)\n",
            (unsigned)c->x[2], (unsigned)c->x[3], (unsigned)c->x[4], (unsigned long long)c->x[30]);
        c->x[3] = 768u;
        c->x[4] = 768u;
    } else if ((uint32_t)c->x[3] >= 512u || (uint32_t)c->x[4] >= 512u) {
        static int s_big_tex_log = 0;
        if (s_big_tex_log < 30) {
            LOG("[gfx] big tex fmt=0x%x %ux%ux%u mips=%u (lr=0x%08llx)\n",
                (unsigned)c->x[2], (unsigned)c->x[3], (unsigned)c->x[4], (unsigned)c->x[5],
                (unsigned)c->x[6], (unsigned long long)c->x[30]);
            s_big_tex_log++;
        }
    }
    hle_game_029d7540(c);
}

extern void hle_nn_os_lock_mutex(Cpu *c);
extern void hle_nn_os_unlock_mutex(Cpu *c);

// P4 Fix: Zero-idle-cost wrapper for nn::hid::VibrationNode::Update (0x0535cec0):
// When no VibrationPlayer is playing and no VibrationWriter has non-zero amplitude, skip
// running guest VibrationNode::Update entirely (and do NOT advance 0x0625cf58 while idle).
// On active -> idle transition, run ONE final guest tick to decay motors cleanly to zero.
static void hle_hid_vibration_node_update(Cpu *c) {
    if ((g_ld8(0x0625cf60ull) & 1u) == 0u) return;

    c->x[0] = 0x05bada70ull;
    hle_nn_os_lock_mutex(c);

    bool active = false;
    uint64_t cur = g_ld64(0x0625cf70ull);
    uint32_t steps = 0u;
    while (cur != 0ull && cur != 0x0625cf68ull && steps < 256u) {
        steps++;
        if (cur < GUEST_LO + 8ull || cur + 0x10ull > GUEST_HI) {
            active = true;
            break;
        }
        uint64_t node = cur - 8ull;
        if (node + 0x40ull > GUEST_HI) {
            active = true;
            break;
        }
        uint64_t vptr = g_ld64(node);
        if (vptr == 0x05badac0ull || vptr == 0x041c4850ull) {
            // VibrationPlayer::mIsPlaying
            if (g_ld8(node + 0x3aull) != 0u) {
                active = true;
                break;
            }
        } else if (vptr == 0x05badb80ull) {
            // VibrationWriter amplitude non-zero
            if (g_ldf32(node + 0x18ull) > 0.0f || g_ldf32(node + 0x20ull) > 0.0f) {
                active = true;
                break;
            }
        } else if (vptr != 0x05bad9a8ull && vptr != 0x05bad948ull &&
                   vptr != 0x041c4828ull && vptr != 0x05badb20ull) {
            // Unknown custom VibrationNode subclass -> conservative active
            active = true;
            break;
        }
        cur = g_ld64(cur + 8ull);
    }
    if (steps >= 256u) {
        // Safety cap reached -> conservatively run guest VibrationNode::Update
        active = true;
    }

    c->x[0] = 0x05bada70ull;
    hle_nn_os_unlock_mutex(c);

    static uint32_t s_vib_was_active = 0u;
    if (!active) {
        if (__atomic_load_n(&s_vib_was_active, __ATOMIC_ACQUIRE) == 0u) {
            return;
        }
        __atomic_store_n(&s_vib_was_active, 0u, __ATOMIC_RELEASE);
    } else {
        __atomic_store_n(&s_vib_was_active, 1u, __ATOMIC_RELEASE);
    }

    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x0535cec0ull);
    if (s_orig) s_orig(c);
}

// P4 Fix: Zero-IPC HLE for nn::hid::detail::SendVibrationValues (0x05350c10):
// Directly forwards (handles=x0, values=x1, count=w2) to wiiu_rumble_send() without
// marshaling HID IPC cmd 206 through the kernel/service layer.
static void hle_hid_detail_send_vibration_values(Cpu *c) {
    uint64_t handles_ga = c->x[0];
    uint64_t values_ga  = c->x[1];
    int32_t  raw_cnt    = (int32_t)(uint32_t)c->x[2];
    uint32_t count      = (raw_cnt > 0) ? (uint32_t)raw_cnt : 0u;
    if (count > 64u) count = 64u;
    if (count > 0u &&
        handles_ga >= GUEST_LO && handles_ga + (uint64_t)count * 4ull <= GUEST_HI &&
        values_ga  >= GUEST_LO && values_ga  + (uint64_t)count * 16ull <= GUEST_HI) {
        for (uint32_t i = 0u; i < count; i++) {
            uint32_t h  = g_ld32(handles_ga + (uint64_t)i * 4ull);
            uint64_t va = values_ga + (uint64_t)i * 16ull;
            WiiuRumbleValue v = {
                g_ldf32(va),
                g_ldf32(va + 4ull),
                g_ldf32(va + 8ull),
                g_ldf32(va + 12ull),
            };
            wiiu_rumble_send(h, &v);
        }
    }
    c->x[0] = 0ull; // ResultSuccess
}

// Reclaim 31.5 MiB in cSys: cap Framework swapchain 1920x1080 -> 1024x576,
// shrink dead nv::InitializeGraphics buffer 16 MiB -> 4 KiB (-16 MiB), and trim cmdbuf 4M -> 2M (1M retail).
static void hle_configure_framework_create_arg(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x0100bf50ull);
    uint64_t arg = c->x[1];
    s_orig(c);
    if (arg >= GUEST_LO && arg + 0x40ull <= GUEST_HI) {
        uint32_t orig_w = g_ld32(arg + 0x14ull);
        uint32_t orig_h = g_ld32(arg + 0x18ull);
        uint32_t orig_cb = g_ld32(arg + 0x28ull);
        uint32_t orig_nv = g_ld32(arg + 0x30ull);
        uint32_t cb_cap = is_retail_mem_mode() ? (1u << 20) : (2u << 20);
        if (orig_w > 1024u) g_st32(arg + 0x14ull, 1024u);
        if (orig_h > 576u)  g_st32(arg + 0x18ull, 576u);
        if (orig_cb > cb_cap) g_st32(arg + 0x28ull, cb_cap);
        if (orig_nv > 0x1000u)    g_st32(arg + 0x30ull, 0x1000u);
        LOG("[loader] configureFrameworkCreateArg: %ux%u->%ux%u cmdbuf=%uK->%uK nv_gfx=%uK->%uK\n",
            orig_w, orig_h, g_ld32(arg + 0x14ull), g_ld32(arg + 0x18ull),
            orig_cb >> 10, g_ld32(arg + 0x28ull) >> 10,
            orig_nv >> 10, g_ld32(arg + 0x30ull) >> 10);
    }
}

// Retail-only trim of ares::System decomp work buffer in AppPreSysHeap (0x0109ad60, virtual via vtable):
// Vanilla allocates 20 MiB (0x1400000) via operator new[] (lr=0x0109ada0); RomFS .szs/.zs decompression
// is already handled by our native C streaming decompressors (256 KiB scratch), so shrinking to 2 MiB
// (and updating mSize at [self+0x10]) safely reclaims +18 MiB inside cSys on retail 864 MiB hardware.
static volatile bool s_retail_shrink_ares_workbuf = false;

static void hle_ares_workbuf_init_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x0109ad60ull);
    uint64_t self = c->x[0];
    bool retail = is_retail_mem_mode();
    if (retail) s_retail_shrink_ares_workbuf = true;
    s_orig(c);
    if (retail) {
        s_retail_shrink_ares_workbuf = false;
        if (self >= GUEST_LO && self + 0x20ull <= GUEST_HI &&
            g_ld32(self + 0x10ull) == 0x1400000u) {
            g_st32(self + 0x10ull, 2u << 20);
            LOG("[heap] retail ares workbuf (0x0109ad60): 20 MiB -> 2 MiB (-18 MiB cSys, ptr=0x%08llx)\n",
                (unsigned long long)g_ld64(self + 0x18ull));
        }
    }
}

// W23/Wave K: Expand SaveMgr RWLWrap thread slot table (0x02669960) from 4 -> 16 slots
// (costs 384 bytes total in Save heap) so concurrent AcnhMain + SupportWorker Sub1/2 +
// SaveProc + ActorLoad/workers can NEVER overflow slots[4] -> NULL (prevents real Wii U
// DSI at 0x0e44b00c and Cemu silent mReadCount leak -> post-tent mWriteSem deadlock!).
static void hle_rwlwrap_ctor_expand(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02669960ull);
    if ((uint32_t)c->x[1] < 16u) {
        c->x[1] = 16ull;
    }
    if (s_orig) s_orig(c);
}

// Alias SaveMgr::init (0x01f30220) write-back shadow copies to their primary POD buffers (-25.4 MiB!).
// Copy #2 is strictly a memcpy snapshot for async SaveProc serialization; libc_hle memcpy short-circuits dst==src.
static uint64_t s_save_main_ptr = 0;
static uint64_t s_save_arch_ptr = 0;
static uint64_t s_save_pers_ptr = 0;

static void hle_op_new_save_alias(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02967710ull);
    uint64_t lr = c->x[30];
    if (lr == 0x01f30290ull && s_save_main_ptr) {
        LOG("[heap] SaveMgr: aliasing main.dat shadow copy (-10.75 MiB) -> 0x%08llx\n", (unsigned long long)s_save_main_ptr);
        c->x[0] = s_save_main_ptr;
        return;
    }
    if (lr == 0x01f30438ull && s_save_arch_ptr) {
        LOG("[heap] SaveMgr: aliasing archive shadow copy (-11.27 MiB) -> 0x%08llx\n",
            (unsigned long long)s_save_arch_ptr);
        c->x[0] = s_save_arch_ptr;
        if (!acnh_bot_enabled()) {
            hle_unoverride(0x02967710ull);
            hle_unoverride(0x02967940ull);
        }
        return;
    }
    s_orig(c);
    if (lr == 0x01f30274ull) {
        s_save_main_ptr = c->x[0];
        if (acnh_bot_enabled()) acnh_bot_set_save_ptrs(s_save_main_ptr, s_save_pers_ptr);
    } else if (lr == 0x01f3041cull) s_save_arch_ptr = c->x[0];
}

static void hle_op_new_arr_save_alias(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02967940ull);
    uint64_t lr = c->x[30];
    if (lr == 0x0109ada0ull && s_retail_shrink_ares_workbuf && c->x[0] == 0x1400000ull) {
        c->x[0] = 2ull << 20;
    }
    if (lr == 0x01f30368ull && s_save_pers_ptr) {
        LOG("[heap] SaveMgr: aliasing personal[8] shadow copy (-3.37 MiB) -> 0x%08llx\n", (unsigned long long)s_save_pers_ptr);
        c->x[0] = s_save_pers_ptr;
        return;
    }
    s_orig(c);
    if (lr == 0x01f302b4ull) {
        s_save_pers_ptr = c->x[0];
        if (acnh_bot_enabled()) acnh_bot_set_save_ptrs(s_save_main_ptr, s_save_pers_ptr);
    }
}

// W23: Synchronous Save-Write Dispatch on AcnhMain to eliminate TOCTOU main.dat Region #2 hash
// corruption when SaveMgr shadow buffers are aliased (shadow == live). Save-loads (bits [2:0])
// remain async on SaveProcThread, while save-writes (bits [5:3]) run SaveProc::executeSave
// (0x01fb3010) synchronously on AcnhMain (fs_wiiu.c already commits writes asynchronously on Core 2).
static void hle_save_thread_push_job(Cpu *c) {
    if (__builtin_expect(c->x[30] != 0x01faf278ull, 1)) {
        hle_game_010d45c0(c);
        return;
    }
    uint64_t job_ga = c->x[1];
    if (job_ga >= GUEST_LO && job_ga + 0x10ull <= GUEST_HI) {
        uint64_t del_ga = g_ld64(job_ga + 0x08ull);
        if (del_ga >= GUEST_LO && del_ga + 0x18ull <= GUEST_HI) {
            uint64_t save_proc_ga = g_ld64(del_ga + 0x08ull);
            uint64_t method_ga    = g_ld64(del_ga + 0x10ull);
            if (method_ga == 0x01fb2f10ull &&
                save_proc_ga >= GUEST_LO && save_proc_ga + 0x10ull <= GUEST_HI) {
                uint64_t req_ga = g_ld64(save_proc_ga + 0x08ull);
                if (req_ga >= GUEST_LO && req_ga + 0x08ull <= GUEST_HI) {
                    uint64_t req_flags = g_ld64(req_ga);
                    if ((req_flags & 0x38ull) != 0ull) {
                        static GuestFn s_exec_save = NULL;
                        if (!s_exec_save) s_exec_save = dispatch_lookup(0x01fb3010ull);
                        if (s_exec_save) {
                            LOG("[save] sync write on AcnhMain req_flags=0x%llx\n",
                                (unsigned long long)req_flags);
                            uint64_t saved_lr = c->x[30];
                            uint64_t saved_x0 = c->x[0];
                            c->x[0] = save_proc_ga;
                            s_exec_save(c);
                            c->x[0]  = saved_x0;
                            c->x[30] = saved_lr;
                            return;
                        }
                    }
                }
            }
        }
    }
    hle_game_010d45c0(c);
}
static void hle_sead_thread_ctor_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x029a2aa0ull);
    uint32_t stack_sz = (uint32_t)c->x[6];
    uint64_t lr = c->x[30];
    // Never clamp core sead::TaskMgr / DelegateThread stacks inside cSys (lr=0x029a3404 / 0x029b7220):
    // clamping those 1 MiB -> 256 KiB overflows into adjacent heap/malloc_arena during boot!
    // Still clamp oversized (> 512 KiB) non-cSys worker stacks (e.g. ares workers lr=0x031ffac8 in AppStaticHeap, saving 1.5 MiB).
    if (lr != 0x029a3404ull && lr != 0x029b7220ull && stack_sz > 0x80000u && stack_sz <= 0x400000u) {
        uint32_t cap = (lr == 0x02ca7284ull) ? 0x80000u : 0x40000u;
        LOG("[heap] clamping sead::Thread stack %u KiB -> %u KiB (heap=0x%08llx, lr=0x%08llx)\n",
            stack_sz >> 10, cap >> 10, (unsigned long long)c->x[2], (unsigned long long)lr);
        c->x[6] = cap;
    }
    s_orig(c);
}

static void hle_gpumemblock_alloc_wrap(Cpu *c);

// ============================================================================
// O(15000) cached override for ItemFilterSet::applyPredicate (0x011af3a0)
// Eliminates 120x redundant recomputation of ItemInfo + ItemKind in f_1a1bb10
// (1,800,000 -> 15,000 item evaluations; ~31s saved on Cemu 2.6 / Wii U).
// ============================================================================
static void hle_item_filter_apply_fast(Cpu *c) {
    uint64_t set_ga  = c->x[0];
    uint64_t pred_ga = c->x[1];

    // Fast-path only for standard ItemBitFlagSet (vtable 0x040c61e8) +
    // ItemKindPredicate (vtable 0x040c62a8 -> f_1a10170). Fallback otherwise.
    if (set_ga < GUEST_LO || pred_ga < GUEST_LO ||
        g_ld64(set_ga)  != 0x040c61e8ull ||
        g_ld64(pred_ga) != 0x040c62a8ull) {
        GuestFn orig = dispatch_lookup(0x011af3a0ull);
        orig(c);
        return;
    }

    static int16_t  s_kind_cache[15000];
    static bool     s_kind_ready      = false;
    static uint64_t s_cached_param    = 0;
    static uint64_t s_cached_kind_arr = 0;
    static uint32_t s_cached_kind_cnt = 0;

    uint64_t item_param = g_ld64(g_ld64(0x042f3f40ull)); // *(u64*)0x0454cdc8
    uint64_t kind_tbl   = g_ld64(0x042f0a60ull);         // 0x0450a1a0
    uint32_t kind_cnt   = kind_tbl ? g_ld32(kind_tbl) : 0u;
    uint64_t kind_arr   = kind_tbl ? g_ld64(kind_tbl + 8ull) : 0ull;

    if (!s_kind_ready ||
        item_param != s_cached_param ||
        kind_arr   != s_cached_kind_arr ||
        kind_cnt   != s_cached_kind_cnt) {
        uint64_t saved_sp = c->sp;
        c->sp = (saved_sp - 0x40ull) & ~0xFull;
        uint64_t ref_ga  = c->sp + 0x00ull; // 8-byte ItemRef
        uint64_t info_ga = c->sp + 0x10ull; // 24-byte ItemInfo

        for (uint32_t i = 0; i < 15000u; i++) {
            c->x[0] = set_ga;
            c->x[1] = i;
            c->x[8] = ref_ga;
            guest_call(c, 0x01a0f5e0ull);

            c->x[0] = ref_ga;
            guest_call(c, 0x01f58d00ull);
            if ((c->x[0] & 1ull) == 0) {
                s_kind_cache[i] = -1;
                continue;
            }

            c->x[0] = info_ga;
            c->x[1] = ref_ga;
            guest_call(c, 0x01a9c290ull);

            uint64_t row = g_ld64(info_ga + 0x10ull);
            uint16_t k;
            if (!row) {
                k = 0x71u;
            } else {
                c->x[0] = row;
                guest_call(c, 0x02665ea0ull);
                uint32_t row_idx = (uint32_t)c->x[0];
                if (row_idx < kind_cnt && kind_arr) {
                    uint16_t raw_k = g_ld16(kind_arr + (uint64_t)row_idx * 2ull);
                    k = (raw_k <= 0x77u) ? raw_k : 0u;
                } else {
                    k = 0u;
                }
            }
            s_kind_cache[i] = (int16_t)k;
        }

        c->sp             = saved_sp;
        s_cached_param    = item_param;
        s_cached_kind_arr = kind_arr;
        s_cached_kind_cnt = kind_cnt;
        s_kind_ready      = true;
    }

    uint32_t target_kind = g_ld32(pred_ga + 8ull);
    uint64_t bits_ga     = set_ga + 8ull;
    for (uint32_t w = 0; w < 15000u; w += 32u) {
        uint32_t end = (w + 32u <= 15000u) ? (w + 32u) : 15000u;
        uint32_t clr_mask = 0u, set_mask = 0u;
        for (uint32_t i = w; i < end; i++) {
            int16_t k = s_kind_cache[i];
            uint32_t bit = 1u << (i & 31u);
            if (k < 0) clr_mask |= bit;
            else if ((uint32_t)k == target_kind) set_mask |= bit;
        }
        if (clr_mask | set_mask) {
            uint64_t word_ga = bits_ga + ((uint64_t)(w >> 5) << 2);
            g_st32(word_ga, (g_ld32(word_ga) & ~clr_mask) | set_mask);
        }
    }
}

// ============================================================================
// Wii U 720p GsysCreateArg wrapper for App::System::configureGsysCreateArg
// (0x01009540, called virtually via vtable+0xe0 from f_2c74760).
// 1) Caps Docked/max display size from 1920x1080 -> 1280x720 (Wii U native TV),
//    saving ~13.8 MiB on the 3 swapchain buffers + 2.25x on all dynamic RTs.
// 2) Clamps DynamicTextureAllocator pool 0 (76 MiB -> 24 MiB) and pool 1
//    (32 MiB -> 8 MiB) so pool 0 ACTUALLY SUCCEEDS inside cGfx (fixing the 100%
//    NULL agl::RenderDisplay(color) dereference at guest_va=0x84!).
// ============================================================================
static void dyn_tex_scale_dims_to_wiiu(uint32_t fmt, uint32_t *w_io, uint32_t *h_io,
                                     uint64_t lr, const char *tag) {
    uint32_t w = *w_io;
    uint32_t h = *h_io;
    uint32_t nw = w;
    uint32_t nh = h;
    if (w == 1280u && h == 720u) {
        nw = 1024u;
        nh = 576u;
    } else if (w == 640u && h == 360u) {
        nw = 512u;
        nh = 288u;
    } else if (w == 320u && h == 180u) {
        nw = 256u;
        nh = 144u;
    } else if ((fmt == 0x26u || fmt == 0x59u) && w >= 1024u && w == h) {
        // Wave V3.2: Scale >=1024x1024 D16 dynamic DepthShadow maps (1536x1536, 2048x2048; agl fmt 0x26 & 0x59) -> 768x768
        // (12x12 Latte 64x64 macrotiles = 1,152 KiB in MEM1 eDRAM: 2x sharper linear / 4x texels vs 384x384 at 0.00 ms CPU!).
        nw = 768u;
        nh = 768u;
    } else if (fmt == 0x5au &&
               ((w == 720u && h == 720u) ||
                ((w >= 512u || h >= 512u) &&
                 (lr == 0x01665ba4ull || lr == 0x01665e3cull || lr == 0x0179fd64ull)))) {
        // Match FieldUnitMapDepth (768->384, lr=0x01665ba4), FieldUnitUIMapDepth
        // (640->320 / 720->360, lr=0x01665e3c), and WoroldAoDepth (512->256, lr=0x0179fd64)
        // to their already-halved RGBA16F color targets (hle_texdata_init_wrap lr=0x0176b854):
        // fixes 2x CB vs DB+HiZ mismatch on Latte, cuts peak transient RT demand by -3.69 MiB,
        // and shrinks FieldUnitMapDepth 2304 -> 576 KiB so it fits RT_RECYCLE_MAX_BYTES (2 MiB).
        nw = w >> 1;
        nh = h >> 1;
    } else if (w > 1024u && h > 576u && (w * 9u == h * 16u)) {
        // Scale any larger 16:9 RT (e.g. 1920x1080) consistently to 1024x576;
        // leave square shadow maps, UI atlases, and non-16:9 textures untouched.
        nw = 1024u;
        nh = 576u;
    }
    if (nw != w || nh != h) {
        static int s_log = 0;
        if (s_log < 24) {
            LOG("[gfx] %s: scaling %ux%u -> %ux%u (fmt=%u lr=0x%08llx)\n",
                tag, (unsigned)w, (unsigned)h, (unsigned)nw, (unsigned)nh,
                (unsigned)fmt, (unsigned long long)lr);
            s_log++;
        }
        *w_io = nw;
        *h_io = nh;
    }
}

static void dyn_tex_check_pool_oom(const Cpu *c, const char *tag,
                                   uint32_t w, uint32_t h, uint32_t fmt, uint32_t type, uint64_t lr) {
    uint64_t tex = c->x[0];
    bool oom = (tex == 0ull) ||
               (tex >= GUEST_LO && tex + 0xa8ull <= GUEST_HI && g_ld64(tex + 0xa0ull) == 0ull);
    if (oom) {
        static int s_fail = 0;
        if (s_fail < 24) {
            LOG("[gfx] %s POOL0 OOM! tex=0x%08llx w=%u h=%u fmt=%u type=%u lr=0x%08llx\n",
                tag, (unsigned long long)tex, (unsigned)w, (unsigned)h,
                (unsigned)fmt, (unsigned)type, (unsigned long long)lr);
            s_fail++;
        }
    }
}

static inline uint32_t loader_atomic_inc_u32(volatile uint32_t *ptr);
static inline uint32_t loader_atomic_dec_u32(volatile uint32_t *ptr);

// Per-core no-TLS guard so Movie NV12 transient texture allocations
// (lr == 0x017350b0 Y plane 1280x720 fmt=1, lr == 0x017350fc UV plane 640x360 fmt=0xa)
// stay unscaled through DynamicTextureAllocator::alloc -> allocImpl (lr == 0x02a08344),
// matching unscaled nvnCommandBufferCopyBufferToTexture regions.
static volatile uint32_t s_dyn_tex_skip_scale_core[3];

static inline uint32_t dyn_tex_core_slot(void) {
#ifdef __WIIU__
    uint32_t core = (uint32_t)wiiu_current_core();
    return (core < 3u) ? core : 0u;
#else
    return 0u;
#endif
}

static inline bool dyn_tex_is_movie_nv12_lr(uint64_t lr) {
    return lr == 0x017350b0ull || lr == 0x017350fcull;
}

static void hle_dyn_tex_alloc_wrap(Cpu *c) {
    uint32_t w = (uint32_t)c->x[4], h = (uint32_t)c->x[5], fmt = (uint32_t)c->x[3];
    uint64_t lr = c->x[30];
    bool skip_scale = dyn_tex_is_movie_nv12_lr(lr);
    uint32_t core = 0u;
    if (skip_scale) {
        core = dyn_tex_core_slot();
        loader_atomic_inc_u32(&s_dyn_tex_skip_scale_core[core]);
    } else {
        dyn_tex_scale_dims_to_wiiu(fmt, &w, &h, lr, "DynTexAlloc");
        c->x[4] = w;
        c->x[5] = h;
    }
    hle_game_02a08280(c);
    if (skip_scale) {
        loader_atomic_dec_u32(&s_dyn_tex_skip_scale_core[core]);
    }
    dyn_tex_check_pool_oom(c, "DynTexAlloc", w, h, fmt, 1u, lr);
}

// Intercepts DynamicTextureAllocator::allocImpl (0x02a08370), called cross-RPL by ALL 6 overloads
// (0x02a087e0, 0x02a088d0, 0x02a089b0, 0x02a08a20, 0x02a08a90, 0x02a08b00):
// x4 = fmt, w5 = tex_type, w6 = width, w7 = height -> returns TextureData* with mBlock at +0xa0.
static void hle_dyn_tex_alloc_impl_wrap(Cpu *c) {
    uint32_t fmt = (uint32_t)c->x[4], type = (uint32_t)c->x[5];
    uint32_t w   = (uint32_t)c->x[6], h    = (uint32_t)c->x[7];
    uint64_t lr  = c->x[30];
    uint32_t core = dyn_tex_core_slot();
    bool skip_scale = dyn_tex_is_movie_nv12_lr(lr) ||
                      (s_dyn_tex_skip_scale_core[core] != 0u);
    if (!skip_scale) {
        dyn_tex_scale_dims_to_wiiu(fmt, &w, &h, lr, "DynTexAllocImpl");
        c->x[6] = w;
        c->x[7] = h;
    }
    hle_game_02a08370(c);
    dyn_tex_check_pool_oom(c, "DynTexAllocImpl", w, h, fmt, type, lr);
}

// Defensive guard on agl::detail::MemoryPool::free (0x02a23130), called cross-RPL by
// DynamicTextureAllocator::free (0x02a08b90 -> lr=0x02a08c64): if Pool0 OOM left tex->mBlock == 0,
// passing x1 == 0 into f_2a23130 inserts bogus node 0x68 into mFreeList and hangs forever (or DSI on Wii U).
static void hle_agl_mempool_free_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02a23130ull);
    uint64_t blk = c->x[1];
    if (blk < GUEST_LO || blk >= GUEST_HI) {
        static int s_guard_log = 0;
        if (s_guard_log < 16) {
            LOG("[gfx] GUARD: MemoryPool::free(bad_blk=0x%08llx) skipped (pool=0x%08llx lr=0x%08llx)\n",
                (unsigned long long)blk, (unsigned long long)c->x[0], (unsigned long long)c->x[30]);
            s_guard_log++;
        }
        return;
    }
    s_orig(c);
}

// Intercepts cross-RPL shadow map DynamicTextureAllocator wrapper at 0x02a6dbc0
// (called from acnh_main_7:0x02b26150 -> 0x02aa11d0 -> 0x02a6dbc0, which otherwise
// calls 0x02a08280 directly inside acnh_main_6 bypassing hle_override(0x02a08280)).
// Scales 1536x1536 D16 dynamic shadow map -> 768x768 (4,608 KiB -> 1,152 KiB: 12x12 Latte macrotiles in MEM1 eDRAM!).
static void hle_shadow_dyntex_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    static int s_logged = 0;
    if (!s_orig) s_orig = dispatch_lookup(0x02a6dbc0ull);
    uint64_t obj = c->x[0];
    if (obj >= GUEST_LO && obj + 0x100ull <= GUEST_HI) {
        uint32_t w = g_ld32(obj + 0x68ull);
        uint32_t h = g_ld32(obj + 0x88ull);
        if ((w == 1536u || w == 2048u) && w == h) {
            g_st32(obj + 0x68ull, 768u);
            g_st32(obj + 0x88ull, 768u);
            if (s_logged < 8) {
                LOG("[gfx] DepthShadow(0x02a6dbc0): scaled %ux%u -> 768x768 (obj=0x%08llx lr=0x%08llx)\n",
                    (unsigned)w, (unsigned)h, (unsigned long long)obj, (unsigned long long)c->x[30]);
                s_logged++;
            }
        }
    }
    s_orig(c);
}

// Intercepts gsys::ModelSceneShadow::setShadowSize (0x02b23d80) early so shadow config dims
// are scaled 1536x1536 -> 768x768 before shadow matrices/viewports/filters are derived,
// preventing shadow "focus-defocus" pulsing (0x02a6dbc0 remains as fallback safety net).
static void hle_model_scene_shadow_set_size_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    static int s_logged = 0;
    if (!s_orig) s_orig = dispatch_lookup(0x02b23d80ull);
    uint64_t mss = c->x[0];
    if (mss >= GUEST_LO && mss < GUEST_HI && mss + 0x10ull <= GUEST_HI) {
        uint64_t cfg = g_ld64(mss + 0x8ull);
        if (cfg >= GUEST_LO && cfg < GUEST_HI && cfg + 0x17e4ull <= GUEST_HI) {
            uint32_t w = g_ld32(cfg + 0x17c0ull);
            uint32_t h = g_ld32(cfg + 0x17e0ull);
            if ((w == 1536u || w == 2048u) && w == h) {
                g_st32(cfg + 0x17c0ull, 768u);
                g_st32(cfg + 0x17e0ull, 768u);
                if (s_logged < 8) {
                    LOG("[gfx] ModelSceneShadow::setShadowSize(0x02b23d80): cfg %ux%u -> 768x768 (cfg=0x%08llx)\n",
                        (unsigned)w, (unsigned)h, (unsigned long long)cfg);
                    s_logged++;
                }
            }
        }
    }
    s_orig(c);
}

// Retail-only trim of agl::lyr::Renderer::initialize (0x02a2a130, cross-RPL from 0x02b4dc04):
// Vanilla CreateArg requests cmd_size=4 MiB ([arg+0x98], x2 displays x3 buffers = 24 MiB) and
// ctrl_size=1 MiB ([arg+0xa0], x3 = 3 MiB) = 27 MiB inside cGfx. Peak NVN command memory per frame
// is ~330 KiB and nvnCommandBufferAddControlMemory is a verified NO-OP, so capping to 1 MiB cmd
// (6 MiB total) + 16 KiB ctrl (48 KiB total) safely reclaims +20.95 MiB in cGfx on retail hardware.
static void hle_agl_renderer_init_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02a2a130ull);
    uint64_t arg = c->x[1];
    if (is_retail_mem_mode() && arg >= GUEST_LO && arg + 0xb0ull <= GUEST_HI) {
        uint64_t orig_cmd  = g_ld64(arg + 0x98ull);
        uint64_t orig_ctrl = g_ld64(arg + 0xa0ull);
        if (orig_cmd > (1ull << 20))     g_st64(arg + 0x98ull, 1ull << 20);
        if (orig_ctrl > (16ull << 10))   g_st64(arg + 0xa0ull, 16ull << 10);
        LOG("[gfx] retail agl::lyr::Renderer::init: cmd=%lluK->%lluK ctrl=%lluK->%lluK (-20.95 MiB cGfx)\n",
            (unsigned long long)(orig_cmd >> 10), (unsigned long long)(g_ld64(arg + 0x98ull) >> 10),
            (unsigned long long)(orig_ctrl >> 10), (unsigned long long)(g_ld64(arg + 0xa0ull) >> 10));
    }
    s_orig(c);
}

static void hle_configure_gsys_create_arg(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x01009540ull);
    uint64_t arg = c->x[1];
    s_orig(c);
    if (arg >= GUEST_LO && arg + 0x100ull <= GUEST_HI) {
        const bool retail = is_retail_mem_mode();
        uint32_t w0 = g_ld32(arg + 0x20ull), h0 = g_ld32(arg + 0x24ull);
        uint32_t w1 = g_ld32(arg + 0x60ull), h1 = g_ld32(arg + 0x64ull);
        uint64_t p_work = g_ld64(arg + 0xa0ull);
        uint64_t p0     = g_ld64(arg + 0xa8ull);
        uint64_t p1     = g_ld64(arg + 0xb0ull);
        LOG("[gfx] configureGsysCreateArg vanilla: disp0=%ux%u disp1=%ux%u work=%lluM pool0=%lluM pool1=%lluM\n",
            w0, h0, w1, h1,
            (unsigned long long)(p_work >> 20),
            (unsigned long long)(p0 >> 20),
            (unsigned long long)(p1 >> 20));
        if (w1 > 1024u) g_st32(arg + 0x60ull, 1024u);
        if (h1 > 576u)  g_st32(arg + 0x64ull, 576u);
        if (w0 > 1024u) g_st32(arg + 0x20ull, 1024u);
        if (h0 > 576u)  g_st32(arg + 0x24ull, 576u);
        // Retail: agl::WorkHeap watermark used = 0K (8M -> 256K); Cemu: 2M cap (+6M headroom for agl::detail::ShaderHolder inside cGfx=92M!).
        // DynTex pool0=25.50M retail (+2.0M over 23.5M so cCharaMake 512x288x2 fmt=25 + 3D preview+icons NEVER exhaust pool0!).
        uint64_t work_cap = retail ? (256ull << 10) : (2ull << 20);
        uint64_t p0_cap   = retail ? ((25ull << 20) + (512ull << 10)) : (30ull << 20);
        if (p_work > work_cap) g_st64(arg + 0xa0ull, work_cap);
        if (p0 > p0_cap)       g_st64(arg + 0xa8ull, p0_cap);
        if (p1 > (6ull << 20)) g_st64(arg + 0xb0ull, 6ull << 20);
        LOG("[gfx] configureGsysCreateArg Wii U 576p+CAS (%s): disp0=%ux%u disp1=%ux%u work=%.2fM pool0=%.2fM pool1=%.2fM\n",
            retail ? "retail" : "cemu",
            g_ld32(arg + 0x20ull), g_ld32(arg + 0x24ull),
            g_ld32(arg + 0x60ull), g_ld32(arg + 0x64ull),
            (double)g_ld64(arg + 0xa0ull) / 1048576.0,
            (double)g_ld64(arg + 0xa8ull) / 1048576.0,
            (double)g_ld64(arg + 0xb0ull) / 1048576.0);
    }
}

// ============================================================================
// Wii U UnitHeap clamp for sead::UnitHeap::tryCreateWithBlockNum (0x0298a750,
// called cross-RPL via rt_call from ActorHeapMgr::init f_1040390 in main_p0).
// Vanilla Switch reserves 640*384K (240M) + 64*128K (8M) + 56*1M (56M) = 304M
// inside cScene! Clamping to 32/16/8 blocks (22M total) lets EventFlowSystemActorMgr
// and all scene actors spawn cleanly inside Wii U cScene (62 MiB).
// ============================================================================
// Global monotonic heap-destruction epoch (declared in rt.h; bumped via wiiu_atomic_lock(63u)
// with zero inline lwarx/stwcx. on every ExpHeap::destroy, ~ExpHeap D2/D0, ExpHeap::freeAll,
// actor_heap_reset, and ares::HeapMgr::finalize).
volatile uint32_t g_heap_destroy_epoch = 1u;

uint32_t rt_bump_heap_destroy_epoch(void) {
    wiiu_atomic_lock(63u);
    uint32_t next = g_heap_destroy_epoch + 1u;
    if (next == 0u) next = 1u;
    __atomic_store_n(&g_heap_destroy_epoch, next, __ATOMIC_RELEASE);
    wiiu_atomic_unlock(63u);
    return next;
}

// Wave T A1: Scene-level monotonic heap-destruction epoch (declared in rt.h).
// Bumps ONLY on major Scene / UIStageHeap / StageUI / >=2 MiB heap tears, actor_heap_reset,
// and ares::HeapMgr::finalize so perf-hook caches never thrash on tiny transient actor heaps.
volatile uint32_t g_scene_destroy_epoch = 1u;

uint32_t rt_bump_scene_destroy_epoch(void) {
    wiiu_atomic_lock(63u);
    uint32_t next = g_scene_destroy_epoch + 1u;
    if (next == 0u) next = 1u;
    __atomic_store_n(&g_scene_destroy_epoch, next, __ATOMIC_RELEASE);
    wiiu_atomic_unlock(63u);
    return next;
}

static uint32_t          g_current_scene_heap       = 0u;
static uint32_t          g_ui_stage_heap            = 0u;
static uint32_t          g_ui_stage_parent_heap     = 0u; // UIStageHeap (~12.8 MiB idle on MainField!)
static uint32_t          g_ui_stage_draining_heap   = 0u; // UIStageHeap draining ResUnitMgr tail spills before destroy
static volatile uint32_t g_ui_res_fallback_inflight = 0u; // concurrent ResUnitMgr -> UIStageHeap tail fallback allocs
static uint64_t          g_xlink_objects_heap       = 0;
static uint64_t          g_large_unit_heap          = 0;

static void hle_unit_heap_try_create_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x0298a750ull);

    uint32_t block_size = (uint32_t)c->x[0];
    uint32_t block_num  = (uint32_t)c->x[1];
    uint64_t name_ss    = c->x[2];
    uint64_t parent     = c->x[4];

    char nm[64];
    nm[0] = '\0';
    if (name_ss >= GUEST_LO && name_ss + 16ull <= GUEST_HI) {
        uint64_t sptr = g_ld64(name_ss + 8ull);
        if (sptr >= GUEST_LO && sptr + 64ull <= GUEST_HI) {
            const char *src = (const char *)g_cptr(sptr);
            size_t n = 0;
            while (n < sizeof(nm) - 1 && src[n]) { nm[n] = src[n]; n++; }
            nm[n] = '\0';
        }
    }

    uint32_t orig_size = block_size;
    uint32_t orig_num  = block_num;
    if (strcmp(nm, "Main") == 0 && block_size == 0x60000u && block_num > 1u) {
        if (parent >= GUEST_LO && parent < GUEST_HI) __atomic_store_n(&g_current_scene_heap, (uint32_t)parent, __ATOMIC_RELEASE);
        block_size = 0x10000u; // 64 KiB (first plaza/demo actors use <16 KiB; overflow spills to Scene -> saves +1.44 MiB!)
        block_num  = 1u;
    } else if (strcmp(nm, "Small") == 0 && block_size == 0x20000u && block_num > 1u) {
        block_size = 0x8000u;  // 32 KiB (saves +224 KiB straight back into Scene!)
        block_num  = 1u;
    } else if (strcmp(nm, "Large") == 0 && block_size == 0x100000u && block_num > 1u) {
        block_size = 0x20000u; // 128 KiB (NpcActorMgr 10-villager peak is 72 KiB -> fits with 0 spills, saves +896 KiB!)
        block_num  = 1u;
    } else if (is_retail_mem_mode() && nm[0] == '\0' && parent == 0) {
        // Offline enl::NetworkUse multiplayer packet UnitHeaps (3.85 MiB -> ~1.3 MiB on retail, letting NetworkUse fit in 4.5M with 1M reserved)
        if (block_num == 700u && block_size >= 1024u && block_size <= 2048u)      block_num = 128u;
        else if (block_num == 70u && block_size >= 8192u && block_size <= 12288u) block_num = 24u;
        else if (block_num == 10u && block_size >= 65536u && block_size <= 81920u) block_num = 4u;
        else if (block_num == 5u && block_size >= 300000u && block_size <= 360000u) block_num = 2u;
    } else if ((uint64_t)block_size * (uint64_t)block_num > (32ull << 20) && block_size > 0) {
        block_num = (uint32_t)((16ull << 20) / block_size);
        if (block_num < 4u) block_num = 4u;
    }

    if (block_num != orig_num || block_size != orig_size) {
        LOG("[heap] clamping UnitHeap '%s' (%u x %u KiB = %llu MiB -> %u x %u KiB = %llu.%02llu MiB, parent=0x%08llx)\n",
            nm, orig_num, orig_size >> 10,
            (unsigned long long)(((uint64_t)orig_size * orig_num) >> 20),
            block_num, block_size >> 10,
            (unsigned long long)(((uint64_t)block_size * block_num) >> 20),
            (unsigned long long)((((uint64_t)block_size * block_num) & 0xFFFFFull) * 100ull >> 20),
            (unsigned long long)parent);
        c->x[0] = block_size;
        c->x[1] = block_num;
    } else if ((uint64_t)block_size * (uint64_t)block_num >= (512ull << 10)) {
        LOG("[heap] UnitHeap::tryCreateWithBlockNum('%s', %u x %u KiB = %llu.%02llu MiB, parent=0x%08llx)\n",
            nm, block_num, block_size >> 10,
            (unsigned long long)(((uint64_t)block_size * block_num) >> 20),
            (unsigned long long)((((uint64_t)block_size * block_num) & 0xFFFFFull) * 100ull >> 20),
            (unsigned long long)parent);
    }

    s_orig(c);
    if (strcmp(nm, "Large") == 0 && c->x[0] >= GUEST_LO && c->x[0] < GUEST_HI) {
        g_large_unit_heap = c->x[0];
    }
}

// Track ActorHeap sub-heaps created by ActorHeapMgr (lr=0x01040860) in the active Scene
// so compact Wii U actor sub-heaps (e.g. 64 KiB FieldActor) never waste 15+ MiB of empty space
// yet transparently spill any oversized allocation (e.g. 10-submesh river/cliff tiles) into Scene!
#define MAX_ACTOR_HEAPS 4096
static uint64_t g_actor_heaps[MAX_ACTOR_HEAPS];
static uint32_t g_actor_heap_cnt = 0;

// Track every ActorAlloc / StageUI block that spilled into g_current_scene_heap,
// g_ui_stage_parent_heap, or g_ui_stage_heap using:
//  - compact dense array (20B/entry = 1.09 MiB) storing [ptr, ptr+size), owner_heap, scene_heap, dying_tag
//  - O(1) open-addressed 131072-slot hash index (256 KiB, backward-shift deletion -> zero tombstones, O(1) free/resize)
//  - O(log N) ptr-sorted dense index (112 KiB) for exact + interior-pointer [ptr, ptr+size) findContainHeap lookup
//    so embedded sead::IDisposer members inside spilled objects attach to owner_heap, never Scene!
#define MAX_SCENE_SPILLS    57344u
#define SCENE_SPILL_HT_CAP  131072u
#define SCENE_SPILL_HT_MASK (SCENE_SPILL_HT_CAP - 1u)

typedef struct {
    uint32_t scene_heap;
    uint32_t owner_heap;
    uint32_t ptr;
    uint32_t size;
    uint32_t dying_tag;
} SceneSpillEntry;

static SceneSpillEntry g_scene_spills[MAX_SCENE_SPILLS];
static uint16_t        g_spill_ht[SCENE_SPILL_HT_CAP];     // 0 = empty, else dense_idx + 1
static uint16_t        g_spill_sorted[MAX_SCENE_SPILLS];   // dense indices sorted ascending by ptr
static uint32_t        g_scene_spill_cnt = 0;
static uint32_t        g_scene_spill_freed_total = 0;
static uint32_t        g_spill_destroy_tag = 0u;
static uint32_t        g_spill_min_ga = ~0u;
static uint32_t        g_spill_max_end_ga = 0u;

// 8 KiB lock-free exact-ptr page/bucket filter (4096 x uint16_t; MAX_SCENE_SPILLS=57344 < 65535
// so uint16_t can never overflow). Prevents widened [g_spill_min_ga, g_spill_max_end_ga) from
// forcing non-spilled ExpHeap::free() / resizeFront() calls to acquire global g_actor_heap_lock.
#define SPILL_PAGE_BUCKETS 4096u
#define SPILL_PAGE_MASK    (SPILL_PAGE_BUCKETS - 1u)
static uint16_t        g_spill_page_cnt[SPILL_PAGE_BUCKETS];

static inline uint32_t spill_page_idx(uint32_t ptr) {
    return ((ptr >> 10) ^ (ptr >> 22)) & SPILL_PAGE_MASK;
}

// All writers hold g_actor_heap_lock, so aligned 16-bit atomic stores (plain `sth` on PowerPC,
// zero libatomic dependency) are race-free and release-ordered via g_scene_spill_cnt.
static inline void spill_page_inc_locked(uint32_t ptr) {
    uint32_t b = spill_page_idx(ptr);
    uint16_t cur = g_spill_page_cnt[b];
    __atomic_store_n(&g_spill_page_cnt[b], (uint16_t)(cur + 1u), __ATOMIC_RELAXED);
}

static inline void spill_page_dec_locked(uint32_t ptr) {
    uint32_t b = spill_page_idx(ptr);
    uint16_t cur = g_spill_page_cnt[b];
    if (cur > 0u) {
        __atomic_store_n(&g_spill_page_cnt[b], (uint16_t)(cur - 1u), __ATOMIC_RELAXED);
    }
}

static inline uint32_t spill_hash(uint32_t ptr) {
    uint32_t h = (ptr >> 4) ^ (ptr >> 15);
    return (h * 2654435761u) & SCENE_SPILL_HT_MASK;
}

// Caller holds g_actor_heap_lock. Returns first pos in [0, cnt] with ptr >= key.
static uint32_t spill_sorted_lower_bound_locked(uint32_t key_ptr, uint32_t cnt) {
    uint32_t lo = 0u, hi = cnt;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (g_scene_spills[g_spill_sorted[mid]].ptr < key_ptr) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

// Caller holds g_actor_heap_lock. Inserts dense `idx` into g_spill_sorted[0..cnt-1] (cnt == idx).
static void spill_sorted_insert_locked(uint32_t idx, uint32_t ptr) {
    uint32_t pos = spill_sorted_lower_bound_locked(ptr, idx);
    if (pos < idx) {
        memmove(&g_spill_sorted[pos + 1u], &g_spill_sorted[pos],
                (size_t)(idx - pos) * sizeof(uint16_t));
    }
    g_spill_sorted[pos] = (uint16_t)idx;
}

// Caller holds g_actor_heap_lock. Removes hash slot `hole` via Knuth backward-shift deletion.
static void spill_ht_delete_slot_locked(uint32_t hole) {
    uint32_t cur = (hole + 1u) & SCENE_SPILL_HT_MASK;
    while (g_spill_ht[cur] != 0u) {
        uint32_t cur_ptr = g_scene_spills[g_spill_ht[cur] - 1u].ptr;
        uint32_t home = spill_hash(cur_ptr);
        if (((cur - home) & SCENE_SPILL_HT_MASK) >= ((cur - hole) & SCENE_SPILL_HT_MASK)) {
            g_spill_ht[hole] = g_spill_ht[cur];
            hole = cur;
        }
        cur = (cur + 1u) & SCENE_SPILL_HT_MASK;
    }
    g_spill_ht[hole] = 0u;
}

// Caller holds g_actor_heap_lock. Removes dense index `idx` (whose hash slot is `ht_slot`).
static void scene_spill_erase_idx_locked(uint32_t idx, uint32_t ht_slot) {
    uint32_t cnt = g_scene_spill_cnt;
    if (cnt == 0u) return;
    uint32_t last = cnt - 1u;
    uint32_t del_ptr = g_scene_spills[idx].ptr;

    // 1. Remove `idx` from g_spill_sorted BEFORE mutating g_scene_spills[idx].
    uint32_t del_pos = spill_sorted_lower_bound_locked(del_ptr, cnt);
    if (del_pos < cnt && g_spill_sorted[del_pos] == (uint16_t)idx) {
        if (del_pos < last) {
            memmove(&g_spill_sorted[del_pos], &g_spill_sorted[del_pos + 1u],
                    (size_t)(last - del_pos) * sizeof(uint16_t));
        }
    }

    // 2. Remove `ht_slot` from hash table via Knuth backward-shift deletion.
    spill_ht_delete_slot_locked(ht_slot);

    // 3. Move dense `last` into `idx` and update BOTH g_spill_ht and g_spill_sorted.
    if (idx != last) {
        uint32_t moved_ptr = g_scene_spills[last].ptr;
        g_scene_spills[idx] = g_scene_spills[last];
        uint32_t p = spill_hash(moved_ptr);
        while (g_spill_ht[p] != 0u) {
            if (g_spill_ht[p] == (uint16_t)(last + 1u)) {
                g_spill_ht[p] = (uint16_t)(idx + 1u);
                break;
            }
            p = (p + 1u) & SCENE_SPILL_HT_MASK;
        }
        uint32_t mpos = spill_sorted_lower_bound_locked(moved_ptr, last);
        if (mpos < last && g_spill_sorted[mpos] == (uint16_t)last) {
            g_spill_sorted[mpos] = (uint16_t)idx;
        }
    }

    // Decrement exact-ptr page filter before release-publishing decremented count.
    spill_page_dec_locked(del_ptr);

    // Publish with release so concurrent free()/findContainHeap() acquire preserves prior bounds.
    __atomic_store_n(&g_scene_spill_cnt, last, __ATOMIC_RELEASE);
    if (last == 0u) {
        __atomic_store_n(&g_spill_min_ga, ~0u, __ATOMIC_RELAXED);
        __atomic_store_n(&g_spill_max_end_ga, 0u, __ATOMIC_RELAXED);
    }
}

#define SPILL_BATCH_ERASE_MAX  128u
#define SPILL_SORTED_TOMBSTONE 0xFFFFu

// Caller holds g_actor_heap_lock.
// Erases `nfree` entries whose dense indices are in `del_idx[0..nfree)` (strictly ascending,
// 0 < nfree <= SPILL_BATCH_ERASE_MAX, all < g_scene_spill_cnt) using a 1-to-1 tail bijection
// + Knuth backward-shift hash deletion + ONE single O(N) compaction sweep over g_spill_sorted
// (zero per-entry memmoves!).
static void scene_spill_erase_batch_locked(const uint16_t *del_idx, uint32_t nfree) {
    uint32_t orig_cnt = g_scene_spill_cnt;
    if (nfree == 0u || orig_cnt == 0u) return;
    if (nfree > SPILL_BATCH_ERASE_MAX) nfree = SPILL_BATCH_ERASE_MAX;
    if (nfree > orig_cnt) nfree = orig_cnt;

    uint16_t del_spos[SPILL_BATCH_ERASE_MAX];
    uint16_t move_src[SPILL_BATCH_ERASE_MAX];
    uint16_t move_dst[SPILL_BATCH_ERASE_MAX];
    uint16_t move_spos[SPILL_BATCH_ERASE_MAX];

    // 1. Snapshot exact g_spill_sorted positions for all deleted entries AND all surviving
    //    tail entries in [new_cnt .. orig_cnt) BEFORE mutating g_scene_spills or g_spill_sorted.
    uint32_t new_cnt = orig_cnt - nfree;
    uint32_t m = 0u; // number of deleted slots in [0 .. new_cnt)
    for (uint32_t k = 0u; k < nfree; k++) {
        uint32_t idx = (uint32_t)del_idx[k];
        if (idx < new_cnt) m++;
        uint32_t pos = spill_sorted_lower_bound_locked(g_scene_spills[idx].ptr, orig_cnt);
        del_spos[k] = (pos < orig_cnt && g_spill_sorted[pos] == (uint16_t)idx)
                    ? (uint16_t)pos : SPILL_SORTED_TOMBSTONE;
    }

    // Surviving entries in [new_cnt .. orig_cnt) map 1-to-1 onto deleted slots del_idx[0 .. m).
    uint32_t dk = m;
    uint32_t mv = 0u;
    for (uint32_t src = new_cnt; src < orig_cnt; src++) {
        if (dk < nfree && (uint32_t)del_idx[dk] == src) {
            dk++;
            continue;
        }
        uint32_t pos = spill_sorted_lower_bound_locked(g_scene_spills[src].ptr, orig_cnt);
        move_src[mv]  = (uint16_t)src;
        move_dst[mv]  = del_idx[mv];
        move_spos[mv] = (pos < orig_cnt && g_spill_sorted[pos] == (uint16_t)src)
                      ? (uint16_t)pos : SPILL_SORTED_TOMBSTONE;
        mv++;
    }

    // 2. Delete all `nfree` entries from g_spill_ht (and page filter) while g_scene_spills is still
    //    untouched so Knuth backward-shift reads exact ptrs for every remaining entry.
    for (uint32_t k = 0u; k < nfree; k++) {
        uint32_t idx     = (uint32_t)del_idx[k];
        uint32_t del_ptr = g_scene_spills[idx].ptr;
        spill_page_dec_locked(del_ptr);
        uint32_t p       = spill_hash(del_ptr);
        uint32_t probe   = 0u;
        while (g_spill_ht[p] != 0u && probe++ < SCENE_SPILL_HT_CAP) {
            if (g_spill_ht[p] == (uint16_t)(idx + 1u)) {
                spill_ht_delete_slot_locked(p);
                break;
            }
            p = (p + 1u) & SCENE_SPILL_HT_MASK;
        }
    }

    // 3. Apply the `mv` disjoint 1-to-1 tail moves (dst < new_cnt <= src) and update g_spill_ht
    //    and g_spill_sorted in place.
    for (uint32_t j = 0u; j < mv; j++) {
        uint32_t src = (uint32_t)move_src[j];
        uint32_t dst = (uint32_t)move_dst[j];
        uint32_t moved_ptr = g_scene_spills[src].ptr;
        g_scene_spills[dst] = g_scene_spills[src];
        uint32_t p = spill_hash(moved_ptr);
        uint32_t probe = 0u;
        while (g_spill_ht[p] != 0u && probe++ < SCENE_SPILL_HT_CAP) {
            if (g_spill_ht[p] == (uint16_t)(src + 1u)) {
                g_spill_ht[p] = (uint16_t)(dst + 1u);
                break;
            }
            p = (p + 1u) & SCENE_SPILL_HT_MASK;
        }
        if (move_spos[j] != SPILL_SORTED_TOMBSTONE) {
            g_spill_sorted[move_spos[j]] = (uint16_t)dst;
        }
    }

    // 4. Tombstone all `nfree` deleted slots in g_spill_sorted, then compact in ONE O(N) sweep.
    for (uint32_t k = 0u; k < nfree; k++) {
        if (del_spos[k] != SPILL_SORTED_TOMBSTONE) {
            g_spill_sorted[del_spos[k]] = SPILL_SORTED_TOMBSTONE;
        }
    }
    uint32_t write_idx = 0u;
    for (uint32_t j = 0u; j < orig_cnt; j++) {
        uint16_t v = g_spill_sorted[j];
        if (v != SPILL_SORTED_TOMBSTONE) {
            g_spill_sorted[write_idx++] = v;
        }
    }

    // 5. Publish with release so concurrent free()/findContainHeap() acquire preserves prior bounds.
    __atomic_store_n(&g_scene_spill_cnt, new_cnt, __ATOMIC_RELEASE);
    if (new_cnt == 0u) {
        __atomic_store_n(&g_spill_min_ga, ~0u, __ATOMIC_RELAXED);
        __atomic_store_n(&g_spill_max_end_ga, 0u, __ATOMIC_RELAXED);
    }
}

static void scene_spill_record(uint64_t scene_heap, uint64_t owner_heap, uint64_t ptr, uint64_t size) {
    if (!scene_heap || !owner_heap || !ptr || !g_actor_heap_lock) return;
    uint32_t sh32  = (uint32_t)scene_heap;
    uint32_t oh32  = (uint32_t)owner_heap;
    uint32_t p32   = (uint32_t)ptr;
    uint32_t sz32  = (size > 0ull && size <= 0x7FFFFFFFull) ? (uint32_t)size : 1u;
    uint32_t end32 = (p32 <= (~0u - sz32)) ? (p32 + sz32) : ~0u;
    wiiu_mutex_lock(g_actor_heap_lock);
    uint32_t slot = spill_hash(p32);
    while (g_spill_ht[slot] != 0u) {
        uint32_t existing = (uint32_t)g_spill_ht[slot] - 1u;
        if (g_scene_spills[existing].ptr == p32) {
            g_scene_spills[existing].scene_heap = sh32;
            g_scene_spills[existing].owner_heap = oh32;
            g_scene_spills[existing].size       = sz32;
            g_scene_spills[existing].dying_tag  = 0u;
            if (end32 > g_spill_max_end_ga) {
                __atomic_store_n(&g_spill_max_end_ga, end32, __ATOMIC_RELAXED);
                __atomic_thread_fence(__ATOMIC_RELEASE);
            }
            wiiu_mutex_unlock(g_actor_heap_lock);
            return;
        }
        slot = (slot + 1u) & SCENE_SPILL_HT_MASK;
    }
    if (g_scene_spill_cnt < MAX_SCENE_SPILLS) {
        uint32_t idx = g_scene_spill_cnt;
        g_scene_spills[idx].scene_heap = sh32;
        g_scene_spills[idx].owner_heap = oh32;
        g_scene_spills[idx].ptr        = p32;
        g_scene_spills[idx].size       = sz32;
        g_scene_spills[idx].dying_tag  = 0u;
        g_spill_ht[slot] = (uint16_t)(idx + 1u);
        spill_sorted_insert_locked(idx, p32);
        // Update page filter and expand [g_spill_min_ga, g_spill_max_end_ga) BEFORE release-publishing
        // incremented count so lock-free fast-paths in free()/lookup_exact()/findContainHeap()
        // can never miss a freshly spilled ptr.
        spill_page_inc_locked(p32);
        if (p32 < g_spill_min_ga)       __atomic_store_n(&g_spill_min_ga, p32, __ATOMIC_RELAXED);
        if (end32 > g_spill_max_end_ga) __atomic_store_n(&g_spill_max_end_ga, end32, __ATOMIC_RELAXED);
        __atomic_store_n(&g_scene_spill_cnt, idx + 1u, __ATOMIC_RELEASE);
    }
    wiiu_mutex_unlock(g_actor_heap_lock);
}

static bool heap_contains_ptr(uint64_t h, uint64_t p);

// Atomically verify that `ptr` is a tracked spill belonging to `heap` (either logical owner_heap,
// an ancestor heap containing owner_heap, or backing scene_heap), erase its tracking entry, and
// return the backing destination heap. Never redirects untracked pointers or unrelated heaps!
static bool scene_spill_take_for_free(uint64_t heap, uint64_t ptr, uint64_t *out_dst_heap) {
    if (!ptr || !g_actor_heap_lock) return false;
    if (__builtin_expect(__atomic_load_n(&g_scene_spill_cnt, __ATOMIC_ACQUIRE) == 0u, 1)) return false;
    uint32_t p32 = (uint32_t)ptr;
    uint32_t lo  = __atomic_load_n(&g_spill_min_ga, __ATOMIC_RELAXED);
    uint32_t hi  = __atomic_load_n(&g_spill_max_end_ga, __ATOMIC_RELAXED);
    if (p32 < lo || p32 >= hi) return false;
    if (__builtin_expect(__atomic_load_n(&g_spill_page_cnt[spill_page_idx(p32)], __ATOMIC_RELAXED) == 0u, 1)) {
        return false;
    }
    uint32_t h32 = (uint32_t)heap;
    bool matched = false;
    uint64_t dst = 0ull;
    wiiu_mutex_lock(g_actor_heap_lock);
    uint32_t slot = spill_hash(p32);
    while (g_spill_ht[slot] != 0u) {
        uint32_t idx = (uint32_t)g_spill_ht[slot] - 1u;
        if (g_scene_spills[idx].ptr == p32) {
            if (h32 == g_scene_spills[idx].owner_heap || h32 == g_scene_spills[idx].scene_heap ||
                heap_contains_ptr(heap, (uint64_t)g_scene_spills[idx].owner_heap)) {
                dst = (uint64_t)g_scene_spills[idx].scene_heap;
                scene_spill_erase_idx_locked(idx, slot);
                matched = true;
            }
            break;
        }
        slot = (slot + 1u) & SCENE_SPILL_HT_MASK;
    }
    wiiu_mutex_unlock(g_actor_heap_lock);
    if (matched && out_dst_heap) *out_dst_heap = dst;
    return matched;
}

// Look up an exact spilled block base pointer `ptr` belonging to `heap` (owner_heap, ancestor, or scene_heap).
static bool scene_spill_lookup_exact(uint64_t heap, uint64_t ptr,
                                     uint64_t *out_dst_heap, uint32_t *out_size) {
    if (!ptr || !g_actor_heap_lock) return false;
    if (__builtin_expect(__atomic_load_n(&g_scene_spill_cnt, __ATOMIC_ACQUIRE) == 0u, 1)) return false;
    uint32_t p32 = (uint32_t)ptr;
    uint32_t lo  = __atomic_load_n(&g_spill_min_ga, __ATOMIC_RELAXED);
    uint32_t hi  = __atomic_load_n(&g_spill_max_end_ga, __ATOMIC_RELAXED);
    if (p32 < lo || p32 >= hi) return false;
    if (__builtin_expect(__atomic_load_n(&g_spill_page_cnt[spill_page_idx(p32)], __ATOMIC_RELAXED) == 0u, 1)) {
        return false;
    }
    uint32_t h32 = (uint32_t)heap;
    bool matched = false;
    uint64_t dst = 0ull;
    uint32_t sz  = 0u;
    wiiu_mutex_lock(g_actor_heap_lock);
    uint32_t slot = spill_hash(p32);
    while (g_spill_ht[slot] != 0u) {
        uint32_t idx = (uint32_t)g_spill_ht[slot] - 1u;
        if (g_scene_spills[idx].ptr == p32) {
            if (h32 == g_scene_spills[idx].owner_heap || h32 == g_scene_spills[idx].scene_heap ||
                heap_contains_ptr(heap, (uint64_t)g_scene_spills[idx].owner_heap)) {
                dst = (uint64_t)g_scene_spills[idx].scene_heap;
                sz  = g_scene_spills[idx].size;
                matched = true;
            }
            break;
        }
        slot = (slot + 1u) & SCENE_SPILL_HT_MASK;
    }
    wiiu_mutex_unlock(g_actor_heap_lock);
    if (matched) {
        if (out_dst_heap) *out_dst_heap = dst;
        if (out_size)     *out_size     = sz;
    }
    return matched;
}

// Update a spilled block's base pointer and/or size after ExpHeap::resizeFront moves it forward.
static void scene_spill_relocate_ptr(uint64_t old_ptr, uint64_t new_ptr, uint32_t new_size) {
    if (!old_ptr || !new_ptr || !g_actor_heap_lock) return;
    uint32_t op32  = (uint32_t)old_ptr;
    uint32_t np32  = (uint32_t)new_ptr;
    uint32_t sz32  = (new_size > 0u) ? new_size : 1u;
    uint32_t end32 = (np32 <= (~0u - sz32)) ? (np32 + sz32) : ~0u;
    wiiu_mutex_lock(g_actor_heap_lock);
    uint32_t slot = spill_hash(op32);
    while (g_spill_ht[slot] != 0u) {
        uint32_t idx = (uint32_t)g_spill_ht[slot] - 1u;
        if (g_scene_spills[idx].ptr == op32) {
            if (np32 == op32) {
                g_scene_spills[idx].size = sz32;
                if (end32 > g_spill_max_end_ga) {
                    __atomic_store_n(&g_spill_max_end_ga, end32, __ATOMIC_RELAXED);
                    __atomic_thread_fence(__ATOMIC_RELEASE);
                }
            } else {
                uint32_t sh32 = g_scene_spills[idx].scene_heap;
                uint32_t oh32 = g_scene_spills[idx].owner_heap;
                uint32_t dtag = g_scene_spills[idx].dying_tag;
                scene_spill_erase_idx_locked(idx, slot);
                uint32_t nslot = spill_hash(np32);
                bool updated = false;
                while (g_spill_ht[nslot] != 0u) {
                    uint32_t ex = (uint32_t)g_spill_ht[nslot] - 1u;
                    if (g_scene_spills[ex].ptr == np32) {
                        g_scene_spills[ex].scene_heap = sh32;
                        g_scene_spills[ex].owner_heap = oh32;
                        g_scene_spills[ex].size       = sz32;
                        g_scene_spills[ex].dying_tag  = dtag;
                        updated = true;
                        break;
                    }
                    nslot = (nslot + 1u) & SCENE_SPILL_HT_MASK;
                }
                if (!updated && g_scene_spill_cnt < MAX_SCENE_SPILLS) {
                    uint32_t nidx = g_scene_spill_cnt;
                    g_scene_spills[nidx].scene_heap = sh32;
                    g_scene_spills[nidx].owner_heap = oh32;
                    g_scene_spills[nidx].ptr        = np32;
                    g_scene_spills[nidx].size       = sz32;
                    g_scene_spills[nidx].dying_tag  = dtag;
                    g_spill_ht[nslot] = (uint16_t)(nidx + 1u);
                    spill_sorted_insert_locked(nidx, np32);
                    spill_page_inc_locked(np32);
                    if (np32 < g_spill_min_ga)      __atomic_store_n(&g_spill_min_ga, np32, __ATOMIC_RELAXED);
                    if (end32 > g_spill_max_end_ga) __atomic_store_n(&g_spill_max_end_ga, end32, __ATOMIC_RELAXED);
                    __atomic_store_n(&g_scene_spill_cnt, nidx + 1u, __ATOMIC_RELEASE);
                } else if (updated) {
                    if (np32 < g_spill_min_ga)      __atomic_store_n(&g_spill_min_ga, np32, __ATOMIC_RELAXED);
                    if (end32 > g_spill_max_end_ga) __atomic_store_n(&g_spill_max_end_ga, end32, __ATOMIC_RELAXED);
                    __atomic_thread_fence(__ATOMIC_RELEASE);
                }
            }
            break;
        }
        slot = (slot + 1u) & SCENE_SPILL_HT_MASK;
    }
    wiiu_mutex_unlock(g_actor_heap_lock);
}

// Find the logical owner_heap for ANY pointer `ptr` falling inside a spilled allocation [P, P+size).
// Lock-free fast-path rejects non-spilled pointers in ~5 instructions.
static uint64_t scene_spill_find_owner(uint64_t ptr) {
    if (ptr < GUEST_LO || ptr >= GUEST_HI || !g_actor_heap_lock) return 0ull;
    if (__builtin_expect(__atomic_load_n(&g_scene_spill_cnt, __ATOMIC_ACQUIRE) == 0u, 1)) return 0ull;
    uint32_t q32 = (uint32_t)ptr;
    uint32_t lo  = __atomic_load_n(&g_spill_min_ga, __ATOMIC_RELAXED);
    uint32_t hi  = __atomic_load_n(&g_spill_max_end_ga, __ATOMIC_RELAXED);
    if (q32 < lo || q32 >= hi) return 0ull;
    uint64_t cur_sc = (uint64_t)__atomic_load_n(&g_current_scene_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_ui = (uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE);
    if (cur_ui == 0ull) cur_ui = (uint64_t)__atomic_load_n(&g_ui_stage_draining_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_st = (uint64_t)__atomic_load_n(&g_ui_stage_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_cw = g_res_mgr_comp_weak;
    if (!heap_contains_ptr(cur_sc, ptr) &&
        !heap_contains_ptr(cur_ui, ptr) &&
        !heap_contains_ptr(cur_st, ptr) &&
        !heap_contains_ptr(cur_cw, ptr)) {
        return 0ull;
    }
    uint64_t owner = 0ull;
    wiiu_mutex_lock(g_actor_heap_lock);
    uint32_t cnt = g_scene_spill_cnt;
    if (cnt > 0u) {
        // Upper bound: first entry with ptr > q32, then inspect predecessor interval [ptr, ptr+size).
        uint32_t l = 0u, r = cnt;
        while (l < r) {
            uint32_t mid = l + ((r - l) >> 1);
            if (g_scene_spills[g_spill_sorted[mid]].ptr <= q32) l = mid + 1u;
            else r = mid;
        }
        if (l > 0u) {
            const SceneSpillEntry *e = &g_scene_spills[g_spill_sorted[l - 1u]];
            if (q32 >= e->ptr && (q32 - e->ptr) < e->size) {
                owner = (uint64_t)e->owner_heap;
            }
        }
    }
    wiiu_mutex_unlock(g_actor_heap_lock);
    return owner;
}

static void scene_spill_drop_target_heap(uint64_t target_heap) {
    if (!target_heap || !g_actor_heap_lock) return;
    if (__atomic_load_n(&g_scene_spill_cnt, __ATOMIC_ACQUIRE) == 0u) return;
    uint32_t target32 = (uint32_t)target_heap;
    uint16_t del_idx[SPILL_BATCH_ERASE_MAX];
    wiiu_mutex_lock(g_actor_heap_lock);
    for (;;) {
        uint32_t ndel = 0u;
        uint32_t cnt  = g_scene_spill_cnt;
        for (uint32_t i = 0u; i < cnt && ndel < SPILL_BATCH_ERASE_MAX; i++) {
            if (g_scene_spills[i].scene_heap == target32) {
                del_idx[ndel++] = (uint16_t)i;
            }
        }
        if (ndel == 0u) break;
        scene_spill_erase_batch_locked(del_idx, ndel);
        if (ndel < SPILL_BATCH_ERASE_MAX) break;
    }
    wiiu_mutex_unlock(g_actor_heap_lock);
}

static void actor_heap_reset(void) {
    if (g_actor_heap_lock) {
        uint32_t cur_st = __atomic_load_n(&g_ui_stage_heap, __ATOMIC_ACQUIRE);
        uint32_t cur_cw = (uint32_t)g_res_mgr_comp_weak;
        uint16_t del_idx[SPILL_BATCH_ERASE_MAX];
        wiiu_mutex_lock(g_actor_heap_lock);
        g_actor_heap_cnt = 0;
        if (cur_st == 0u && cur_cw == 0u) {
            __atomic_store_n(&g_scene_spill_cnt, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_spill_min_ga, ~0u, __ATOMIC_RELAXED);
            __atomic_store_n(&g_spill_max_end_ga, 0u, __ATOMIC_RELAXED);
            memset(g_spill_ht, 0, sizeof(g_spill_ht));
            memset(g_spill_page_cnt, 0, sizeof(g_spill_page_cnt));
        } else {
            for (;;) {
                uint32_t ndel = 0u;
                uint32_t cnt  = g_scene_spill_cnt;
                for (uint32_t i = 0u; i < cnt && ndel < SPILL_BATCH_ERASE_MAX; i++) {
                    uint32_t sh = g_scene_spills[i].scene_heap;
                    if ((cur_st == 0u || sh != cur_st) && (cur_cw == 0u || sh != cur_cw)) {
                        del_idx[ndel++] = (uint16_t)i;
                    }
                }
                if (ndel == 0u) break;
                scene_spill_erase_batch_locked(del_idx, ndel);
                if (ndel < SPILL_BATCH_ERASE_MAX) break;
            }
        }
        wiiu_mutex_unlock(g_actor_heap_lock);
    }
    rt_bump_heap_destroy_epoch();
    rt_bump_scene_destroy_epoch();
}

static void actor_heap_register(uint64_t h) {
    if (!h || !g_actor_heap_lock) return;
    wiiu_mutex_lock(g_actor_heap_lock);
    for (uint32_t i = 0; i < g_actor_heap_cnt; i++) {
        if (g_actor_heaps[i] == h) {
            wiiu_mutex_unlock(g_actor_heap_lock);
            return;
        }
    }
    if (g_actor_heap_cnt < MAX_ACTOR_HEAPS) {
        g_actor_heaps[g_actor_heap_cnt++] = h;
    }
    wiiu_mutex_unlock(g_actor_heap_lock);
}

static void actor_heap_unregister(uint64_t h, uint64_t o_start, uint64_t o_end) {
    if (!h || !g_actor_heap_lock) return;
    wiiu_mutex_lock(g_actor_heap_lock);
    uint32_t i = 0;
    while (i < g_actor_heap_cnt) {
        uint64_t ah = g_actor_heaps[i];
        if (ah == h || (o_start && ah >= o_start && ah < o_end)) {
            g_actor_heaps[i] = g_actor_heaps[--g_actor_heap_cnt];
        } else {
            i++;
        }
    }
    wiiu_mutex_unlock(g_actor_heap_lock);
}

static void actor_heap_unregister_children(uint64_t owner, uint64_t o_start, uint64_t o_end) {
    if (!o_start || o_end <= o_start || !g_actor_heap_lock) return;
    wiiu_mutex_lock(g_actor_heap_lock);
    uint32_t i = 0;
    while (i < g_actor_heap_cnt) {
        uint64_t ah = g_actor_heaps[i];
        if (ah != owner && ah >= o_start && ah < o_end) {
            g_actor_heaps[i] = g_actor_heaps[--g_actor_heap_cnt];
        } else {
            i++;
        }
    }
    wiiu_mutex_unlock(g_actor_heap_lock);
}

static bool actor_heap_is_tracked(uint64_t h) {
    if (!h || !g_actor_heap_lock) return false;
    wiiu_mutex_lock(g_actor_heap_lock);
    bool found = false;
    for (uint32_t i = 0; i < g_actor_heap_cnt; i++) {
        if (g_actor_heaps[i] == h) { found = true; break; }
    }
    wiiu_mutex_unlock(g_actor_heap_lock);
    return found;
}

static bool heap_contains_ptr(uint64_t h, uint64_t p) {
    if (!h || !p || h < GUEST_LO || h + 0x40ull > GUEST_HI) return false;
    uint64_t s = g_ld64(h + 0x30ull);
    uint64_t z = g_ld64(h + 0x38ull);
    return (p >= s && p < s + z);
}

static bool heap_is_model_res_unit(uint64_t h) {
    if (h < GUEST_LO || h + 0x30ull > GUEST_HI) return false;
    uint64_t np = g_ld64(h + 0x28ull);
    if (np < GUEST_LO || np >= GUEST_HI) return false;
    uint64_t max_len = GUEST_HI - np;
    if (max_len > 32ull) max_len = 32ull;
    const char *s = (const char *)g_cptr(np);
    // Recognize any RomFS ares::ResourceUnit path (Model/*, Image/*, Layout/*, Icon/*, UI/*, etc.)
    // hosted in UIStageHeap so UIIconResMgr / ResUnitMgr tail spills are never mistaken for ActorHeaps.
    for (uint64_t i = 0; i < max_len && s[i] != '\0'; i++) {
        if (s[i] == '/') return true;
    }
    return false;
}

// Share Scene's single GPUMemBlockMgr across all compact ActorHeaps so 500+ actors pack 1-2 KiB UBOs
// into shared 16 KiB pools instead of each ActorHeap wasting its own 16 KiB 4096B-aligned pool (~8-10 MiB saved!).
// Also retry in UIStageHeap if Scene is full so ModelUnit::initialize never gets NULL mMemory -> memcpy(0x200).
static void hle_gpumemblock_alloc_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    static int s_logged = 0;
    static int s_big_logged = 0;
    static uint32_t s_shared_cnt = 0;
    if (!s_orig) s_orig = dispatch_lookup(0x029c3d10ull);
    uint64_t block = c->x[0];
    uint64_t size  = c->x[1];
    uint64_t heap  = c->x[2];
    uint64_t align = c->x[3];
    uint64_t attr  = c->x[4];
    uint64_t lr    = c->x[30];
    if (lr == 0x0168b928ull && s_logged < 2) {
        LOG("[gpu-mem] MyDesign GPUMemBlock::alloc size=0x%llx heap=0x%llx align=0x%llx attr=0x%llx\n",
            (unsigned long long)size, (unsigned long long)heap,
            (unsigned long long)align, (unsigned long long)attr);
        s_logged++;
    } else if (size >= (512ull << 10) && s_big_logged < 40) {
        LOG("[gpu-mem] BIG alloc size=%llu KiB (0x%llx) heap=0x%llx align=0x%llx attr=0x%llx lr=0x%08llx\n",
            (unsigned long long)(size >> 10), (unsigned long long)size,
            (unsigned long long)heap, (unsigned long long)align,
            (unsigned long long)attr, (unsigned long long)lr);
        s_big_logged++;
    }
    uint64_t cur_scene    = (uint64_t)__atomic_load_n(&g_current_scene_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_stage_ui = (uint64_t)__atomic_load_n(&g_ui_stage_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_ui       = (uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE);
    uint64_t eff_heap = heap;
    if (eff_heap == 0ull && cur_scene != 0) {
        // Resolve implicit sead::HeapMgr::getCurrentHeap() so heap==0 actor callers (e.g. UniformBlock::start
        // lr=0x029da3f8) also share Scene's single GPUMemBlockMgr instead of allocating per-ActorHeap 16 KiB pools!
        uint64_t hm_ptr = g_ld64(0x042d08a8ull);
        uint64_t hm = (hm_ptr >= GUEST_LO && hm_ptr + 8ull <= GUEST_HI) ? g_ld64(hm_ptr) : 0ull;
        if (hm >= GUEST_LO && hm < GUEST_HI) {
            Cpu saved_cpu = *c;
            c->x[0] = hm;
            guest_call(c, 0x02989270ull);
            eff_heap = c->x[0];
            *c = saved_cpu;
        }
    }
    uint64_t used_heap = heap;
    if (cur_scene != 0 && eff_heap != 0 &&
        eff_heap != cur_scene && eff_heap != cur_stage_ui && eff_heap != cur_ui &&
        !(cur_stage_ui != 0 && heap_contains_ptr(cur_stage_ui, eff_heap))) {
        bool is_actor_sub = actor_heap_is_tracked(eff_heap) ||
                            ((heap_contains_ptr(cur_scene, eff_heap) ||
                              (cur_ui != 0 && heap_contains_ptr(cur_ui, eff_heap) &&
                               !heap_is_model_res_unit(eff_heap))) &&
                             eff_heap >= GUEST_LO && eff_heap + 0x40ull <= GUEST_HI &&
                             g_ld64(eff_heap + 0x38ull) <= (256ull << 10));
        if (is_actor_sub) {
            used_heap = cur_scene;
            c->x[2] = used_heap;
            s_shared_cnt++;
            if (s_shared_cnt == 1u || (s_shared_cnt % 500u) == 0u) {
                LOG("[gpu-mem] shared Scene GPUMemBlockMgr #%u (actor_heap=0x%08llx orig=0x%08llx size=0x%llx -> Scene 0x%08llx)\n",
                    (unsigned)s_shared_cnt, (unsigned long long)eff_heap, (unsigned long long)heap,
                    (unsigned long long)size, (unsigned long long)used_heap);
            }
        }
    }
    s_orig(c);
    if (size > 0ull && block >= GUEST_LO && block + 0x10ull <= GUEST_HI &&
        g_ld64(block + 0x08ull) == 0ull) {
        if (cur_ui != 0 && used_heap != cur_ui) {
            c->x[0] = block;
            c->x[1] = size;
            c->x[2] = cur_ui;
            c->x[3] = align;
            c->x[4] = attr;
            s_orig(c);
            used_heap = cur_ui;
        }
        if (g_ld64(block + 0x08ull) == 0ull) {
            LOG("[gpu-mem] OOM size=0x%llx heap=0x%08llx used=0x%08llx align=0x%llx attr=0x%llx lr=0x%08llx\n",
                (unsigned long long)size, (unsigned long long)heap, (unsigned long long)used_heap,
                (unsigned long long)align, (unsigned long long)attr, (unsigned long long)lr);
            wiiu_log_flush();
        }
    }
}

// Drain and free all spill records whose `scene_heap == target_heap` using stack-local 128-entry
// batches, NEVER holding `g_actor_heap_lock` while invoking guest `sead::ExpHeap::free`!
static void scene_spill_drain_target_heap(Cpu *c, GuestFn orig_free, uint64_t target_heap) {
    if (!target_heap || !orig_free || !g_actor_heap_lock ||
        __atomic_load_n(&g_scene_spill_cnt, __ATOMIC_ACQUIRE) == 0u) return;
    uint32_t target32 = (uint32_t)target_heap;
    uint64_t batch_p[SPILL_BATCH_ERASE_MAX];
    uint16_t del_idx[SPILL_BATCH_ERASE_MAX];
    for (;;) {
        uint32_t nfree = 0u;
        wiiu_mutex_lock(g_actor_heap_lock);
        uint32_t cnt = g_scene_spill_cnt;
        for (uint32_t i = 0u; i < cnt && nfree < SPILL_BATCH_ERASE_MAX; i++) {
            if (g_scene_spills[i].scene_heap == target32) {
                batch_p[nfree] = (uint64_t)g_scene_spills[i].ptr;
                del_idx[nfree] = (uint16_t)i;
                nfree++;
            }
        }
        if (nfree > 0u) {
            scene_spill_erase_batch_locked(del_idx, nfree);
            g_scene_spill_freed_total += nfree;
        }
        wiiu_mutex_unlock(g_actor_heap_lock);
        if (nfree == 0u) break;
        for (uint32_t k = 0; k < nfree; k++) {
            if (heap_contains_ptr(target_heap, batch_p[k])) {
                c->x[0] = target_heap;
                c->x[1] = batch_p[k];
                orig_free(c);
            }
        }
    }
}

// PowerPC Espresso & Cemu-2.6-safe 32-bit atomic inc/dec (rA=0 hardcoded, "=&b" excludes r0 for addi).
static inline uint32_t loader_atomic_inc_u32(volatile uint32_t *ptr) {
#ifdef __WIIU__
    uint32_t tmp;
    __asm__ __volatile__(
        "lwsync\n"
        "1: lwarx  %0, 0, %2\n"
        "   addi   %0, %0, 1\n"
        "   stwcx. %0, 0, %2\n"
        "   bne-   1b\n"
        "   isync\n"
        : "=&b"(tmp), "+m"(*ptr)
        : "b"(ptr)
        : "cc", "memory");
    return tmp;
#else
    return __atomic_add_fetch(ptr, 1u, __ATOMIC_ACQ_REL);
#endif
}

static inline uint32_t loader_atomic_dec_u32(volatile uint32_t *ptr) {
#ifdef __WIIU__
    uint32_t tmp;
    __asm__ __volatile__(
        "lwsync\n"
        "1: lwarx  %0, 0, %2\n"
        "   addi   %0, %0, -1\n"
        "   stwcx. %0, 0, %2\n"
        "   bne-   1b\n"
        "   isync\n"
        : "=&b"(tmp), "+m"(*ptr)
        : "b"(ptr)
        : "cc", "memory");
    return tmp;
#else
    return __atomic_sub_fetch(ptr, 1u, __ATOMIC_ACQ_REL);
#endif
}

// Redirect verified CPU_NO_ACCESS GPU-only NVN memory pools (agl::GPUMemBlockMgrHeapEx::alloc
// lr=0x029c75dc with flags&1 && !(flags&6): dyn_tex_pool0 25.5M in cGfx, ~13.7M 0xa1 in cScene,
// 3.75M 0xa1 in cSys; plus sead::GraphicsNvn swapchain pool lr=0x0297f5a4 7.50M in cSys) into
// the 0-RAM GPU virtual pool [0x80000000, 0xC0000000) (reclaims ~50.5 MiB guest RAM!).
extern uint64_t nvn_vpool_alloc(uint64_t size, uint64_t align);

static bool try_redirect_gpu_vpool_alloc(Cpu *c) {
    uint64_t lr = c->x[30];
    uint64_t sz = c->x[1];
    if (sz == 0) return false;
    if (lr == 0x029c75dcull) {
        uint64_t pf_ga = c->x[25];
        if (pf_ga >= GUEST_LO && pf_ga + 4ull <= GUEST_HI) {
            uint32_t pf = g_ld32(pf_ga);
            if ((pf & 0x01u) && !(pf & 0x06u)) {
                int32_t a32 = (int32_t)c->x[2];
                uint64_t al = (a32 == INT32_MIN) ? 0x10000ull : (uint64_t)((a32 < 0) ? -a32 : a32);
                uint64_t va = nvn_vpool_alloc(sz, al);
                static uint32_t s_vp_cnt = 0;
                uint32_t n = ++s_vp_cnt;
                if (sz >= (1ull << 20) || n <= 8u) {
                    LOG("[gpu-vpool] redirected #%u %.2f MiB (flags=0x%x) -> 0x%08llx\n",
                        n, (double)sz / 1048576.0, pf, (unsigned long long)va);
                }
                c->x[0] = va;
                return true;
            }
        }
    } else if (lr == 0x0297f5a4ull) {
        uint64_t va = nvn_vpool_alloc(sz, 0x10000ull);
        LOG("[gpu-vpool] redirected swapchain %.2f MiB (lr=0x0297f5a4) -> 0x%08llx\n",
            (double)sz / 1048576.0, (unsigned long long)va);
        c->x[0] = va;
        return true;
    }
    return false;
}

static void hle_frame_heap_try_alloc_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02986fb0ull);
    if (try_redirect_gpu_vpool_alloc(c)) return;
    s_orig(c);
}

static void hle_exp_heap_try_alloc_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x029847e0ull);
    if (try_redirect_gpu_vpool_alloc(c)) return;
    uint64_t heap  = c->x[0];
    uint64_t sz    = c->x[1];
    uint64_t align = c->x[2];
    uint64_t lr    = c->x[30];
    // Head/tail size segregation in ResUnitMgr & ResMgr_CompWeak to prevent multi-hour fragmentation:
    // medium/large (>= 192 KiB) -> positive alignment (head); tiny (< 192 KiB) -> negative alignment (tail).
    // Skip lr == 0x02983ee4 (ExpHeap::tryCreate internal backing alloc), which already encodes direction.
    if (lr != 0x02983ee4ull && sz > 0ull &&
        ((g_res_unit_mgr != 0 && heap == g_res_unit_mgr) ||
         (g_res_mgr_comp_weak != 0 && heap == g_res_mgr_comp_weak))) {
        int32_t a32 = (int32_t)align;
        if (a32 != INT32_MIN) {
            int32_t mag = (a32 < 0) ? -a32 : a32;
            if (mag == 0) mag = 8;
            int32_t seg_a = (sz >= (192ull << 10)) ? mag : -mag;
            align = (uint64_t)(int64_t)seg_a;
            c->x[2] = align;
        }
    }
    s_orig(c);
    if (c->x[0] != 0) return;
    // Never silently spill child ExpHeap/StandardAllocatorHeap::tryCreate backing buffers
    // (lr == 0x02983ee4 / 0x029833e0) into a different heap while leaving child->mParent
    // pointing at the original heap!
    if (lr == 0x02983ee4ull || lr == 0x029833e0ull) return;
    // Wave T Fix 1: Leak-free SoundResource -> ResMgr_CompWeak reverse-tail spill safety net.
    // Even with >= 4.00 MiB SoundResource headroom, if simultaneous UI .bars bursts ever exhaust
    // SoundResource, spill cleanly to ResMgr_CompWeak's tail (negative alignment) and record via
    // scene_spill_record so ResMgr::unload (isInclude @ lr=0x02c8b968 + ExpHeap::free) reclaims
    // it with zero leak across scene transitions!
    if (g_sound_resource_heap != 0 && heap == g_sound_resource_heap && g_res_mgr_comp_weak != 0) {
        int32_t a32 = (int32_t)align;
        int32_t abs_align = (a32 == INT32_MIN) ? 8 : ((a32 < 0) ? -a32 : a32);
        if (abs_align == 0) abs_align = 8;
        c->x[0] = g_res_mgr_comp_weak;
        c->x[1] = sz;
        c->x[2] = (uint64_t)(int64_t)(-abs_align);
        s_orig(c);
        if (c->x[0] != 0) {
            scene_spill_record(g_res_mgr_comp_weak, g_sound_resource_heap, c->x[0], sz);
            static uint32_t s_snd_spill_cnt = 0u;
            s_snd_spill_cnt++;
            if (s_snd_spill_cnt <= 8u || (s_snd_spill_cnt % 100u) == 0u) {
                LOG("[mem/snd-spill] #%u SoundResource -> ResMgr_CompWeak req=%u align=%d ptr=0x%08llx lr=0x%08llx\n",
                    (unsigned)s_snd_spill_cnt, (unsigned)sz, (int)(-abs_align),
                    (unsigned long long)c->x[0], (unsigned long long)lr);
            }
            return;
        }
    }
    // Never spill app-lifetime XLink::Objects (or its sub-heaps) into transient Scene/UIStageHeap
    // (guaranteed UAF on Scene::destroy!).
    bool is_xlink_obj = (g_xlink_objects_heap != 0 &&
                         (heap == g_xlink_objects_heap || heap_contains_ptr(g_xlink_objects_heap, heap)));
    uint64_t cur_stage_ui = (uint64_t)__atomic_load_n(&g_ui_stage_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_scene    = (uint64_t)__atomic_load_n(&g_current_scene_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_ui       = (uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE);
    // Spill StageUI child sub-heaps ONLY into StageUI itself (keeps nn::ui2d isInclude() valid,
    // and record in spill table so free()/resizeFront()/findContainHeap() stay exact!).
    if (cur_stage_ui != 0 && heap != cur_stage_ui && heap_contains_ptr(cur_stage_ui, heap)) {
        c->x[0] = cur_stage_ui;
        c->x[1] = sz;
        c->x[2] = align;
        s_orig(c);
        if (c->x[0] != 0) {
            scene_spill_record(cur_stage_ui, heap, c->x[0], sz);
            return;
        }
    } else if (!is_xlink_obj && cur_scene != 0 &&
        (heap == cur_scene ||
         heap_contains_ptr(cur_scene, heap) ||
         (cur_ui != 0 && heap != cur_ui &&
          heap_contains_ptr(cur_ui, heap) &&
          !heap_is_model_res_unit(heap) &&
          !(cur_stage_ui != 0 && (heap == cur_stage_ui || heap_contains_ptr(cur_stage_ui, heap)))) ||
         actor_heap_is_tracked(heap))) {
        // Check O(1) lock-free heap_contains_ptr() BEFORE actor_heap_is_tracked()!
        static uint32_t s_spill_cnt = 0;
        static uint64_t s_spill_bytes = 0;
        uint64_t dst_heap = 0;
        if (heap != cur_scene) {
            c->x[0] = cur_scene;
            c->x[1] = sz;
            c->x[2] = align;
            s_orig(c);
            if (c->x[0] != 0) dst_heap = cur_scene;
        }
        // On MainField, UIStageHeap has ~12.8 MiB completely idle (only CharaMake uses it!).
        // If Scene itself fills up (e.g. building 3 Tents + Campfire + 600+ island actors),
        // transparently borrow from idle UIStageHeap and return cleanly on free()/destroy()!
        if (c->x[0] == 0 && cur_ui != 0 && heap != cur_ui) {
            c->x[0] = cur_ui;
            c->x[1] = sz;
            c->x[2] = align;
            s_orig(c);
            if (c->x[0] != 0) dst_heap = cur_ui;
        }
        if (c->x[0] != 0 && dst_heap != 0) {
            if (dst_heap != heap) {
                scene_spill_record(dst_heap, heap, c->x[0], sz);
            }
            s_spill_cnt++;
            s_spill_bytes += sz;
            if (s_spill_cnt <= 8u || (s_spill_cnt % 2000u) == 0u) {
                LOG("[heap] ActorAlloc spill #%u (active=%u freed=%u total=%llu.%02lluM -> %s)\n",
                    (unsigned)s_spill_cnt, (unsigned)g_scene_spill_cnt,
                    (unsigned)g_scene_spill_freed_total,
                    (unsigned long long)(s_spill_bytes >> 20),
                    (unsigned long long)((s_spill_bytes & 0xFFFFFull) * 100ull >> 20),
                    (dst_heap == cur_ui) ? "UIStageHeap" : "Scene");
            }
            return;
        }
    } else if (cur_ui != 0 && heap == cur_ui) {
        // W.10 P1 Fix A (H3 + H2 #5): Leak-free UIStageHeap self-overflow fallback (e.g.
        // post-adjust() operator new(136, UIStageHeap) @ lr=0x0254d62c): spill directly to
        // app-lifetime ResMgr_CompWeak reverse tail (negative align) — NEVER into shorter-lived
        // Scene, preventing dangling pointers on Scene::destroy! Recorded in g_scene_spills so
        // free()/isInclude()/UIStageHeap::destroy() reclaim 100% with 0 B leaked.
        if (g_res_mgr_comp_weak != 0 && g_res_mgr_comp_weak != cur_ui) {
            int32_t a32 = (int32_t)align;
            int32_t abs_align = (a32 == INT32_MIN) ? 8 : ((a32 < 0) ? -a32 : a32);
            if (abs_align == 0) abs_align = 8;
            c->x[0] = g_res_mgr_comp_weak;
            c->x[1] = sz;
            c->x[2] = (uint64_t)(int64_t)(-abs_align);
            s_orig(c);
            if (c->x[0] != 0) {
                scene_spill_record(g_res_mgr_comp_weak, cur_ui, c->x[0], sz);
                static uint32_t s_ui_self_spill_cnt = 0u;
                s_ui_self_spill_cnt++;
                if (s_ui_self_spill_cnt <= 8u || (s_ui_self_spill_cnt % 100u) == 0u) {
                    LOG("[heap] UIStageHeap self-spill #%u req=%u ptr=0x%08llx -> ResMgr_CompWeak (lr=0x%08llx)\n",
                        (unsigned)s_ui_self_spill_cnt, (unsigned)sz, (unsigned long long)c->x[0],
                        (unsigned long long)lr);
                }
                return;
            }
        }
    }
    if (c->x[0] == 0 && sz > 0ull && lr != 0x02983ee4ull && lr != 0x029833e0ull && heap >= GUEST_LO && heap + 0x30ull <= GUEST_HI) {
        uint64_t np = g_ld64(heap + 0x28ull);
        const char *nm = (np >= GUEST_LO && np < GUEST_HI) ? (const char *)g_cptr(np) : "";
        if (nm[0] != '\0' && strcmp(nm, "ResMgr_CompWeak") != 0) {
            static volatile uint32_t s_oom_null_cnt = 0u;
            uint32_t n = loader_atomic_inc_u32(&s_oom_null_cnt);
            if (n <= 48u) {
                LOG("[heap] tryAlloc OOM-NULL heap='%s' req=%u align=%d lr=0x%08x\n",
                    nm, (unsigned)sz, (int)(int32_t)align, (unsigned)lr);
                wiiu_log_flush();
            }
        }
    }
}

// Event-driven font atlas sync: nn::font::TextureCache writes glyph bitmaps directly into the
// 2-8 MiB linear atlas in UpdateTextureCache (0x029076f0) & commits them in CompleteTextureCache
// (0x02908200) without calling nvnMemoryPoolFlushMappedRange. gx2_tex_notify_font_atlas_updated()
// flushes Core 2's D-cache (DCFlushRange) on the atlas before bumping s_font_atlas_write_gen,
// eliminating 100% of per-frame hashing (lsync: 4.7ms -> 0.00ms Cemu / 32.1ms -> 0.00ms Wii U)
// and preventing stale Core 2 cache lines from leaving newly plotted Cyrillic glyphs blank!
extern void gx2_tex_notify_font_atlas_updated(void);
extern void gx2_tex_notify_font_atlas_range(const void *atlas_ptr, uint32_t off, uint32_t len) __attribute__((weak));
extern void gx2_tex_set_font_atlas_hook_active(void);
extern void gx2_tex_mark_font_atlas_dirty_noflush(void);
extern void fontll_hle_bump_epoch(void);

// Track active UpdateTextureCache batches so GetGlyph & CompleteTextureCache NEVER clear
// FlagMask_Plotting (0x02) after charWidth (+0x4c) is written but BEFORE leftBearing (+0x4e),
// ascent (+0x50), atlas pixels, and DCFlushRange/gx2_tex_notify_font_atlas_updated() finish!
static WiiuMutex        *s_font_update_mtx        = NULL;
static WiiuCond         *s_font_update_cv         = NULL;
static volatile uint32_t s_font_update_in_flight  = 0u;
static volatile uint32_t s_font_update_epoch      = 0u;
static volatile uint32_t s_font_update_flush_seq  = 0u;
static volatile uint32_t s_font_complete_seen_seq = 0u;
static volatile uint32_t s_font_wait_yield_only  = 0u;
static uint32_t          s_font_wait_count       = 0u;
static uint32_t          s_font_wait_wakes       = 0u;
static uint32_t          s_font_wait_timeouts    = 0u;
static uint64_t          s_font_wait_total_ns    = 0ull;
static uint64_t          s_font_wait_max_ns      = 0ull;

// Wave W.4: Per-core non-TLS SPACE-substitution tracker (ZERO __thread / R_PPC_TLS!)
// and TextureCache update epoch export so s_t30_tb_print_cache never freezes
// Frame-1 SPACE-substituted glyphs (e.g. missing 'О' in "ПАСП РТ").
static volatile uint32_t s_loader_font_space_sub[3] = { 0u, 0u, 0u };

uint32_t loader_font_update_epoch(void) {
    return __atomic_load_n(&s_font_update_epoch, __ATOMIC_ACQUIRE);
}

void loader_font_space_sub_reset(uint32_t core) {
    uint32_t slot = (core < 3u) ? core : 0u;
    __atomic_store_n(&s_loader_font_space_sub[slot], 0u, __ATOMIC_RELEASE);
}

bool loader_font_space_sub_occurred(uint32_t core) {
    uint32_t slot = (core < 3u) ? core : 0u;
    return __atomic_load_n(&s_loader_font_space_sub[slot], __ATOMIC_ACQUIRE) != 0u;
}

static inline bool loader_font_is_whitespace_cp(uint32_t cp) {
    return cp <= 0x20u || cp == 0x00a0u || cp == 0x3000u ||
           (cp >= 0x2000u && cp <= 0x200bu) || cp == 0xfeffu;
}

static inline uint64_t font_guest_hi(void) {
    return (g_guest_arena_size > 0u &&
            (uint64_t)GUEST_LO + (uint64_t)g_guest_arena_size < (uint64_t)GUEST_HI)
         ? ((uint64_t)GUEST_LO + (uint64_t)g_guest_arena_size)
         : (uint64_t)GUEST_HI;
}

static bool font_node_in_need_plot_list(uint64_t tc, uint64_t nd) {
    uint64_t guest_hi = font_guest_hi();
    if (nd < GUEST_LO || nd > guest_hi - 0x10ull) return false;
    // nn::util::IntrusiveList unlink self-links node->prev = node->next = node (O(1) fast path).
    if (g_ld64(nd) == nd && g_ld64(nd + 8ull) == nd) return false;
    if (tc < GUEST_LO || tc > guest_hi - 0x60ull) return false;
    uint64_t sent = tc + 0x50ull;
    uint64_t cur  = g_ld64(sent + 8ull);
    for (uint32_t g = 0u; cur != sent && cur >= GUEST_LO && cur <= guest_hi - 0x10ull && g < 8192u; g++) {
        if (cur == nd) return true;
        cur = g_ld64(cur + 8ull);
    }
    return false;
}

static bool font_node_plot_done(uint64_t tc, uint64_t nd) {
    if (__atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE) != 0u) return false;
    if (g_ld16(nd + 0x4cu) == 0u) return false;
    if (font_node_in_need_plot_list(tc, nd)) return false;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    // Re-check in_flight after reading node state to close the TOCTOU window where
    // UpdateTextureCache started mid-check and wrote charWidth before bearing/ascent/pixels.
    if (__atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE) != 0u) return false;
    return true;
}

static void font_wait_update_in_flight_bounded(uint64_t timeout_ns) {
    if (__builtin_expect(__atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE) == 0u, 1)) {
        return;
    }
    if (timeout_ns > 8000000ull) timeout_ns = 8000000ull;

    // Short yield spin (~8 yields) catches near-complete Core-2 batches without mutex/condvar overhead.
    for (uint32_t s = 0u; s < 8u; s++) {
        wiiu_thread_yield();
        if (__atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE) == 0u) {
            loader_atomic_inc_u32(&s_font_wait_yield_only);
            return;
        }
    }

    uint64_t t0 = wiiu_time_ns();
    kernel_block_begin();
    if (s_font_update_mtx && s_font_update_cv) {
        wiiu_mutex_lock(s_font_update_mtx);
        while (__atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE) != 0u) {
            uint64_t elapsed = wiiu_time_ns() - t0;
            if (elapsed >= timeout_ns) break;
            wiiu_cond_timedwait_ns(s_font_update_cv, s_font_update_mtx, timeout_ns - elapsed);
        }
        bool woke_clean = (__atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE) == 0u);
        uint64_t dt = wiiu_time_ns() - t0;
        s_font_wait_count++;
        if (woke_clean) s_font_wait_wakes++; else s_font_wait_timeouts++;
        s_font_wait_total_ns += dt;
        if (dt > s_font_wait_max_ns) s_font_wait_max_ns = dt;
        uint32_t cnt    = s_font_wait_count;
        uint32_t wakes  = s_font_wait_wakes;
        uint32_t tos    = s_font_wait_timeouts;
        uint64_t tot_ns = s_font_wait_total_ns;
        uint64_t max_ns = s_font_wait_max_ns;
        wiiu_mutex_unlock(s_font_update_mtx);
        kernel_sched_point();
        if (cnt > 100u && (cnt == 101u || (cnt % 100u) == 0u)) {
            uint32_t yonly = __atomic_load_n(&s_font_wait_yield_only, __ATOMIC_RELAXED);
            LOG("[font] condwait stats: waits=%u wakes=%u timeouts=%u yield_only=%u total=%llu.%02llums max=%llu.%02llums\n",
                (unsigned)cnt, (unsigned)wakes, (unsigned)tos, (unsigned)yonly,
                (unsigned long long)(tot_ns / 1000000ull),
                (unsigned long long)((tot_ns % 1000000ull) / 10000ull),
                (unsigned long long)(max_ns / 1000000ull),
                (unsigned long long)((max_ns % 1000000ull) / 10000ull));
        }
        return;
    }
    while (__atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE) != 0u &&
           (wiiu_time_ns() - t0) < timeout_ns) {
        wiiu_thread_yield();
    }
    kernel_sched_point();
}

static void hle_font_update_tex_cache_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x029076f0ull);
    uint64_t tc       = c->x[0];
    uint64_t guest_hi = font_guest_hi();
    bool     tc_ok    = (tc >= GUEST_LO && guest_hi >= GUEST_LO + 0x1ea0ull &&
                         tc <= guest_hi - 0x1ea0ull);
    if (s_font_update_mtx) {
        wiiu_mutex_lock(s_font_update_mtx);
        loader_atomic_inc_u32(&s_font_update_in_flight);
        wiiu_mutex_unlock(s_font_update_mtx);
    } else {
        loader_atomic_inc_u32(&s_font_update_in_flight);
    }

    // Inspect nn::font::TextureCache need_plot intrusive list (sentinel at tc+0x50,
    // head at tc+0x58, GlyphNode::next at node+0x08) BEFORE s_orig(c) unlinks nodes.
    uint32_t node_vas[256];
    uint32_t node_cnt   = 0u;
    bool     need_full  = !tc_ok;
    bool     empty_list = false;
    if (tc_ok) {
        uint64_t sent = tc + 0x50ull;
        uint64_t cur  = g_ld64(tc + 0x58ull);
        if (cur == sent) {
            empty_list = true;
        } else {
            while (cur != sent) {
                if (node_cnt >= 256u || cur < GUEST_LO || cur > guest_hi - 0x52ull) {
                    need_full = true;
                    break;
                }
                node_vas[node_cnt++] = (uint32_t)cur;
                cur = g_ld64(cur + 0x08ull);
            }
        }
    }

    s_orig(c);

    bool did_flush = false;
    if (empty_list) {
        // Zero bytes written by UpdateTextureCache — skip DCStoreRange & dirty bump!
    } else if (need_full || !gx2_tex_notify_font_atlas_range) {
        gx2_tex_notify_font_atlas_updated();
        did_flush = true;
    } else {
        // Resolve atlas dimensions & host pointer via:
        // tc+0x1e90 -> pool_wrap (nn::gfx::MemoryPool) -> nvn_pool_ga (NVNmemoryPool)
        //           -> NvnPool* -> storage + tc+0x1e98
        uint32_t atlas_w   = g_ld32(tc + 0x28ull);
        uint32_t atlas_h   = g_ld32(tc + 0x2cull);
        uint32_t num_lines = g_ld32(tc + 0x1880ull);
        const void *atlas_ptr = NULL;
        bool range_ok = (atlas_w > 0u && atlas_w <= 8192u &&
                         atlas_h > 0u && atlas_h <= 8192u &&
                         num_lines <= 0x100u);
        if (range_ok) {
            uint64_t pool_wrap = g_ld64(tc + 0x1e90ull);
            if (pool_wrap >= GUEST_LO && pool_wrap <= guest_hi - 8ull) {
                uint64_t nvn_pool_ga = g_ld64(pool_wrap);
                if (nvn_pool_ga >= GUEST_LO && nvn_pool_ga <= guest_hi - 8ull) {
                    uint64_t pool_raw = g_ld64(nvn_pool_ga);
#if UINTPTR_MAX == 0xFFFFFFFFu
                    bool ptr_ok = (pool_raw != 0ull && pool_raw <= 0xFFFFFFFFull &&
                                   (pool_raw & 3ull) == 0ull);
#else
                    bool ptr_ok = (pool_raw != 0ull && (pool_raw & 3ull) == 0ull);
#endif
                    if (ptr_ok) {
                        const NvnPool *pool = (const NvnPool *)(uintptr_t)pool_raw;
                        uint64_t pool_off    = g_ld64(tc + 0x1e98ull);
                        uint64_t atlas_bytes = (uint64_t)atlas_w * (uint64_t)atlas_h;
                        if (!(pool->flags & 0x200u) &&
                            pool->storage >= GUEST_LO &&
                            pool->storage < NVN_VPOOL_LO &&
                            pool->storage < guest_hi &&
                            pool_off <= pool->size &&
                            pool->size - pool_off >= atlas_bytes) {
                            uint64_t atlas_ga = pool->storage + pool_off;
                            if (atlas_ga >= GUEST_LO && atlas_ga <= guest_hi &&
                                guest_hi - atlas_ga >= atlas_bytes) {
                                atlas_ptr = g_cptr(atlas_ga);
                            }
                        }
                    }
                }
            }
            if (!atlas_ptr) range_ok = false;
        }

        uint32_t plotted = 0u;
        uint32_t y_min   = atlas_h;
        uint32_t y_max   = 0u;
        if (range_ok) {
            for (uint32_t i = 0u; i < node_cnt; i++) {
                uint64_t nd    = (uint64_t)node_vas[i];
                uint8_t  flags = g_ld8(nd + 0x38ull);
                if ((flags & 0x40u) != 0u) continue;
                uint32_t line_idx = (uint32_t)g_ld8(nd + 0x3bull);
                uint32_t gy       = (uint32_t)g_ld16(nd + 0x42ull);
                uint32_t gh       = (uint32_t)g_ld16(nd + 0x46ull);
                if (line_idx >= num_lines || gy >= atlas_h || gh > atlas_h) {
                    range_ok = false;
                    break;
                }
                uint32_t line_y = (uint32_t)g_ld16(tc + 0x80ull + (uint64_t)line_idx * 0x18ull + 0x10ull);
                if (line_y >= atlas_h) {
                    range_ok = false;
                    break;
                }
                uint32_t top = (gy < line_y) ? gy : line_y;
                uint32_t bot = ((gy > line_y) ? gy : line_y) + ((gh > 0u) ? gh : 1u);
                if (bot > atlas_h) bot = atlas_h;
                if (top < y_min) y_min = top;
                if (bot > y_max) y_max = bot;
                plotted++;
            }
        }

        if (!range_ok) {
            gx2_tex_notify_font_atlas_updated();
            did_flush = true;
        } else if (plotted == 0u) {
            // All queued nodes failed rasterization (flags & 0x40) — zero atlas writes!
        } else {
            // Generous ±4 row safety margin clamped to [0, atlas_h], then convert
            // logical top-down [y0, y1) to bottom-up atlas byte span:
            // offset(x, y) = x + (atlas_h - 1 - y) * atlas_w
            // => rows y in [y0, y1) occupy memory rows [atlas_h - y1, atlas_h - y0).
            uint32_t y0 = (y_min > 4u) ? (y_min - 4u) : 0u;
            uint32_t y1 = (y_max + 4u <= atlas_h) ? (y_max + 4u) : atlas_h;
            if (y1 <= y0) {
                gx2_tex_notify_font_atlas_updated();
            } else {
                uint32_t byte_off = (atlas_h - y1) * atlas_w;
                uint32_t byte_len = (y1 - y0) * atlas_w;
                gx2_tex_notify_font_atlas_range(atlas_ptr, byte_off, byte_len);
            }
            did_flush = true;
        }
    }

    if (did_flush) {
        loader_atomic_inc_u32(&s_font_update_flush_seq);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        loader_atomic_inc_u32(&s_font_update_epoch);
        fontll_hle_bump_epoch();
    }
    if (s_font_update_mtx && s_font_update_cv) {
        wiiu_mutex_lock(s_font_update_mtx);
        uint32_t rem = loader_atomic_dec_u32(&s_font_update_in_flight);
        if (rem == 0u) {
            wiiu_cond_broadcast(s_font_update_cv);
        }
        wiiu_mutex_unlock(s_font_update_mtx);
    } else {
        loader_atomic_dec_u32(&s_font_update_in_flight);
    }
}

// W22/W23/Wave2A: CompleteTextureCache's tail 0x02904170 clears FlagMask_Plotting (0x02) on EVERY
// glyph node, including nodes still queued on the need-plot list (tc+0x50) OR already unlinked
// by an in-flight UpdateTextureCache. Wait briefly (condvar-backed, 8 ms cap, 0-cost fast path
// when idle) for any active UpdateTextureCache batch to finish rasterizing & flushing before
// completing; only re-wait after s_orig(c) if a new batch started mid-call (4 ms cap), then
// re-mark still-queued nodes as Plotting under s_font_update_mtx.
static void hle_font_complete_tex_cache_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    static uint32_t s_last_notified_epoch = 0u;
    if (!s_orig) s_orig = dispatch_lookup(0x02908200ull);
    uint64_t tc = c->x[0];
    if (__builtin_expect(__atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE) != 0u, 0)) {
        font_wait_update_in_flight_bounded(8000000ull);
    }
    s_orig(c);
    if (__builtin_expect(__atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE) != 0u, 0)) {
        font_wait_update_in_flight_bounded(4000000ull);
    }
    bool nodes_modified = false;
    uint64_t guest_hi = font_guest_hi();
    // Guard the tc+0x50 walk & *f |= 0x02u under s_font_update_mtx (matching
    // hle_font_update_tex_cache_wrap) so Core 2 UpdateTextureCache cannot start mutating
    // the intrusive list or node flags concurrently during our walk.
    if (s_font_update_mtx) wiiu_mutex_lock(s_font_update_mtx);
    if (__atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE) == 0u &&
        tc >= GUEST_LO && tc <= guest_hi - 0x80ull) {
        uint64_t sent = tc + 0x50u;
        uint64_t n    = g_ld64(sent + 8u);
        for (uint32_t g = 0u; n != sent && n >= GUEST_LO && n <= guest_hi - 0x40ull && g < 8192u; g++) {
            if (__builtin_expect(__atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE) != 0u, 0)) {
                break;
            }
            uint8_t *f = (uint8_t *)g_cptr(n + 0x38u);
            if ((*f & 0x02u) == 0u) {
                *f = (uint8_t)(*f | 0x02u);
                nodes_modified = true;
            }
            n = g_ld64(n + 8u);
        }
    }
    if (s_font_update_mtx) wiiu_mutex_unlock(s_font_update_mtx);
    uint32_t cur_epoch = __atomic_load_n(&s_font_update_epoch, __ATOMIC_ACQUIRE);
    if (cur_epoch != s_last_notified_epoch || nodes_modified) {
        s_last_notified_epoch = cur_epoch;
        uint32_t flush_seq = __atomic_load_n(&s_font_update_flush_seq, __ATOMIC_ACQUIRE);
        uint32_t seen_seq  = __atomic_load_n(&s_font_complete_seen_seq, __ATOMIC_RELAXED);
        if (flush_seq != seen_seq) {
            // UpdateTextureCache ALREADY flushed the 8 MiB atlas to DDR3 on Core 2:
            // mark dirty & re-arm GX2Invalidate without a duplicate Core-1 8 MiB DCFlushRange!
            __atomic_store_n(&s_font_complete_seen_seq, flush_seq, __ATOMIC_RELEASE);
            gx2_tex_mark_font_atlas_dirty_noflush();
        } else {
            // Direct CompleteTextureCache path without a preceding UpdateTextureCache flush:
            // do the full DCFlushRange + dirty bump for 100% safety.
            gx2_tex_notify_font_atlas_updated();
        }
        fontll_hle_bump_epoch();
    }
}


// W22/W23: ScalableFont::GetGlyph (0x02904a70) substitutes SPACE (returns 1) for any glyph node still
// flagged Plotting (0x02). On Wii U the Core-2 rasterizer lags the Switch by frames, and nn::font never
// retries, so whole pages lost letters. Wait until s_font_update_in_flight == 0 AND the node is fully
// rasterized & atlas-flushed (never clearing 0x02 merely because charWidth +0x4c became non-zero while
// UpdateTextureCache is still writing leftBearing/ascent/pixels/DCFlushRange), then clear 0x02 & retry.
static void hle_font_get_glyph_w22(Cpu *c) {
    static GuestFn s_orig = NULL;
    static uint32_t s_fixed = 0u, s_waited = 0u, s_failed = 0u;
    static uint64_t s_budget_win_ns = 0ull, s_budget_used_ns = 0ull;
    if (!s_orig) s_orig = dispatch_lookup(0x02904a70ull);
    uint64_t a0 = c->x[0], a1 = c->x[1], a2 = c->x[2], a3 = c->x[3], lr = c->x[30];
    s_orig(c);
    uint64_t ret = c->x[0];
    uint32_t cp  = (uint32_t)a2;
    if (__builtin_expect(ret == 0u || cp <= 0x20u, 1)) {
        return;
    }
    uint64_t guest_hi = font_guest_hi();
    uint64_t self = a0;
    uint64_t tc = (self >= GUEST_LO && self <= guest_hi - 0x34ull) ? g_ld64(self + 0x10ull) : 0ull;
    uint32_t nd = 0u;
    if (tc >= GUEST_LO && tc <= guest_hi - 0x80ull) {
        c->x[0] = tc; c->x[1] = cp; c->x[2] = g_ld32(self + 0x18ull); c->x[3] = g_ld16(self + 0x32ull);
        hle_font_tc_find_glyph_node(c);
        nd = (uint32_t)c->x[0];
    }
    bool retried = false;
    uint32_t epoch0 = __atomic_load_n(&s_font_update_epoch, __ATOMIC_ACQUIRE);
    if (nd >= GUEST_LO && (uint64_t)nd <= guest_hi - 0x52ull) {
        volatile uint8_t *fl = (volatile uint8_t *)g_cptr(nd + 0x38u);
        if ((*fl & 0x40u) == 0u && (*fl & 0x02u) != 0u) {
            if (!font_node_plot_done(tc, (uint64_t)nd)) {
                uint64_t now = wiiu_time_ns();
                if (now - s_budget_win_ns > 33000000ull) { s_budget_win_ns = now; s_budget_used_ns = 0ull; }
                uint32_t infl0 = __atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE);
                // If no UpdateTextureCache batch is in flight and this node is still queued in tc+0x50,
                // Core 2 cannot even be woken until this UI thread returns from eui::Calc -> skip the
                // pointless 12 ms self-wait so MessageTextBox/ScalableFontTextBoxEx triggers Core 2 immediately.
                if (infl0 != 0u || (!font_node_in_need_plot_list(tc, (uint64_t)nd) && s_budget_used_ns < 24000000ull)) {
                    uint64_t t0 = now;
                    kernel_block_begin();
                    while ((*fl & 0x40u) == 0u) {
                        if (font_node_plot_done(tc, (uint64_t)nd)) break;
                        uint32_t infl = __atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE);
                        if ((*fl & 0x02u) == 0u && infl == 0u) break;
                        if (infl == 0u && font_node_in_need_plot_list(tc, (uint64_t)nd)) break;
                        uint64_t elapsed = wiiu_time_ns() - t0;
                        // Give an actively running UpdateTextureCache up to 50 ms to finish completely;
                        // if no batch has started yet, bound idle wait to 12 ms so we never stall/deadlock.
                        if (infl != 0u) {
                            if (elapsed >= 50000000ull) break;
                        } else {
                            if (elapsed >= 12000000ull) break;
                        }
                        wiiu_sleep_ns(200000ull);
                    }
                    kernel_sched_point();
                    s_budget_used_ns += wiiu_time_ns() - t0;
                    s_waited++;
                }
            }
            bool ready = ((*fl & 0x40u) == 0u) &&
                         (font_node_plot_done(tc, (uint64_t)nd) ||
                          ((*fl & 0x02u) == 0u &&
                           __atomic_load_n(&s_font_update_in_flight, __ATOMIC_ACQUIRE) == 0u));
            if (ready) {
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                if ((*fl & 0x02u) != 0u) {
                    *fl = (uint8_t)(*fl & ~0x02u);
                }
                c->x[0] = a0; c->x[1] = a1; c->x[2] = a2; c->x[3] = a3; c->x[30] = lr;
                s_orig(c);
                ret = c->x[0];
                retried = true;
                if (ret == 0u) s_fixed++; else s_failed++;
            } else {
                s_failed++;
            }
        }
    }
    if ((uint32_t)ret != 0u && !loader_font_is_whitespace_cp(cp)) {
        uint32_t core = dyn_tex_core_slot();
        __atomic_store_n(&s_loader_font_space_sub[core], 1u, __ATOMIC_RELEASE);
    }
    if ((s_fixed + s_failed) <= 8u || ((s_fixed + s_failed) % 200u) == 0u) {
        uint32_t epoch1 = __atomic_load_n(&s_font_update_epoch, __ATOMIC_ACQUIRE);
        LOG("[font] W23 glyph U+%04X retried=%u ret=%u node=%08x fl=%02x nw=%u ep=%u->%u infl=%u fixed=%u waited=%u failed=%u\n", cp,
            (unsigned)retried, (unsigned)ret, nd, (nd >= GUEST_LO && (uint64_t)nd <= guest_hi - 0x50ull) ? (unsigned)g_ld8(nd + 0x38u) : 0xffu,
            (nd >= GUEST_LO && (uint64_t)nd <= guest_hi - 0x50ull) ? (unsigned)g_ld16(nd + 0x4cu) : 0u,
            (unsigned)epoch0, (unsigned)epoch1,
            (unsigned)__atomic_load_n(&s_font_update_in_flight, __ATOMIC_RELAXED),
            (unsigned)s_fixed, (unsigned)s_waited, (unsigned)s_failed);
    }
    c->x[0] = ret; c->x[1] = a1; c->x[2] = a2; c->x[3] = a3; c->x[30] = lr;
}

static void hle_exp_heap_free_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02985370ull);
    uint64_t heap = c->x[0];
    uint64_t ptr  = c->x[1];
    if (ptr >= 0x80000000ull && ptr < 0xC0000000ull) return; // recycled in nvnMemoryPoolFinalize
    // ONLY redirect free() to a spill backing heap if `ptr` is ACTUALLY tracked in g_scene_spills
    // for `heap` (never blindly redirect non-contained Scene/UIStageHeap child pointers!).
    if (ptr) {
        uint64_t spill_dst = 0ull;
        if (scene_spill_take_for_free(heap, ptr, &spill_dst) && spill_dst != heap) {
            c->x[0] = spill_dst;
        }
    }
    s_orig(c);
}

static void hle_exp_heap_free_and_get_allocatable_size_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02984310ull);
    uint64_t heap = c->x[0];
    uint64_t ptr  = c->x[1];
    if (ptr >= 0x80000000ull && ptr < 0xC0000000ull) { c->x[0] = 0; return; }
    if (ptr) {
        uint64_t spill_dst = 0ull;
        if (scene_spill_take_for_free(heap, ptr, &spill_dst) && spill_dst != heap) {
            c->x[0] = spill_dst;
        }
    }
    s_orig(c);
}

static void hle_exp_heap_resize_front_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02985720ull);
    uint64_t heap   = c->x[0];
    uint64_t ptr    = c->x[1];
    uint64_t new_sz = c->x[2];
    if (ptr) {
        uint64_t spill_dst = 0ull;
        uint32_t old_sz    = 0u;
        if (scene_spill_lookup_exact(heap, ptr, &spill_dst, &old_sz)) {
            if (spill_dst != heap) c->x[0] = spill_dst;
            s_orig(c);
            uint64_t new_ptr = c->x[0];
            if (new_ptr != 0ull) {
                uint32_t rem_sz;
                if (new_ptr >= ptr && (new_ptr - ptr) < (uint64_t)old_sz) {
                    rem_sz = old_sz - (uint32_t)(new_ptr - ptr);
                } else {
                    rem_sz = (new_sz > 0ull && new_sz <= 0x7FFFFFFFull) ? (uint32_t)new_sz : 1u;
                }
                scene_spill_relocate_ptr(ptr, new_ptr, rem_sz);
            }
            return;
        }
    }
    s_orig(c);
}

static void hle_heap_mgr_find_contain_heap_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02988e90ull);
    uint64_t owner = scene_spill_find_owner(c->x[1]);
    if (__builtin_expect(owner != 0ull, 0)) {
        c->x[0] = owner;
        return;
    }
    // W.10 P1 Fix C (H3 + H2 #5): Validate current sead::Thread::mFindContainHeapCache (thr+0xb0)
    // before sead::HeapMgr::findContainHeap (0x02988e90) dereferences cache->vtable[+0x88] or
    // passes a dangling cache to sead::Heap::findContainHeap_ (fatal-guard 0x02988088).
    if (__builtin_expect(guest_va_ok(0x042d1f90ull, 8u), 1)) {
        uint64_t tm_slot = g_ld64(0x042d1f90ull);
        if (__builtin_expect(guest_va_ok(tm_slot, 8u), 1)) {
            uint64_t tmgr = g_ld64(tm_slot);
            if (__builtin_expect(guest_va_ok(tmgr, 0x6cu) && guest_va_ok(c->tpidrro, 0x200u), 1)) {
                uint32_t tls_slot = g_ld32(tmgr + 0x68ull);
                uint64_t ttype = g_ld64(c->tpidrro + 0x1f8ull);
                uint64_t tls_ea = ttype + 0x80ull + ((uint64_t)tls_slot << 3);
                if (__builtin_expect(tls_slot < 64u && guest_va_ok(ttype, 0x80u) && guest_va_ok(tls_ea, 8u), 1)) {
                    uint64_t thr = g_ld64(tls_ea);
                    if (__builtin_expect(guest_va_ok(thr, 0xb8u), 1)) {
                        uint64_t cache = g_ld64(thr + 0xb0ull);
                        // S1 Defect 3A: f_2988e90 uses bit 0 of thr+0xb0 as an ldxr/orr #1/stxr
                        // atomic lock bit; if bit 0 is set, skip validation and pass through to
                        // s_orig(c) without ever writing 0 to thr+0xb0.
                        if (cache != 0ull && (cache & 1ull) == 0ull) {
                            bool bad = false;
                            uint64_t vt = 0ull, vfn = 0ull;
                            if (!guest_va_ok(cache, 0x60u) || (cache & 7ull) != 0ull) {
                                bad = true;
                            } else {
                                vt = g_ld64(cache);
                                if (vt < 0x0401c000ull || vt + 0x90ull > 0x0433e000ull || (vt & 7ull) != 0ull) {
                                    bad = true;
                                } else {
                                    vfn = g_ld64(vt + 0x88ull);
                                    if (__builtin_expect(vfn != 0x02984520ull, 0)) {
                                        if (vfn == 0ull || dispatch_lookup(vfn) == NULL) {
                                            bad = true;
                                        }
                                    }
                                }
                            }
                            if (__builtin_expect(bad, 0)) {
                                g_st64(thr + 0xb0ull, 0ull);
                                static volatile uint32_t s_bad_cache_logged = 0u;
                                if (loader_atomic_inc_u32(&s_bad_cache_logged) == 1u) {
                                    LOG("[heap] cleared corrupt mFindContainHeapCache=0x%08llx (thr=0x%08llx vt=0x%08llx vfn=0x%08llx ptr=0x%08llx)\n",
                                        (unsigned long long)cache, (unsigned long long)thr,
                                        (unsigned long long)vt, (unsigned long long)vfn,
                                        (unsigned long long)c->x[1]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    s_orig(c);
}

static uint64_t g_res_unit_ares_hm  = 0;
static uint64_t g_ui_icon_ares_hm   = 0;
static uint64_t g_ui_layout_ares_hm = 0;
static uint32_t ares_hm_drain_unused(Cpu *c, uint64_t hm, uint32_t max_iters);

static __attribute__((noinline)) uint32_t exp_heap_stamp_spills(
        uint64_t owner, uint64_t o_start, uint64_t o_end,
        uint64_t cur_scene, uint64_t cur_ui, uint64_t cur_stage_ui,
        uint64_t exclude_dst_heap) {
    if (!owner || !g_actor_heap_lock) return 0u;
    uint32_t cur_cw32 = (uint32_t)g_res_mgr_comp_weak;
    if (cur_scene == 0ull && cur_ui == 0ull && cur_stage_ui == 0ull && cur_cw32 == 0u) return 0u;
    if (__atomic_load_n(&g_scene_spill_cnt, __ATOMIC_ACQUIRE) == 0u) return 0u;
    uint32_t cur_scene32 = (uint32_t)cur_scene;
    uint32_t cur_ui32    = (uint32_t)cur_ui;
    uint32_t cur_st32    = (uint32_t)cur_stage_ui;
    uint32_t excl32      = (uint32_t)exclude_dst_heap;
    uint32_t owner32     = (uint32_t)owner;
    uint32_t os32        = (uint32_t)o_start;
    uint32_t oe32        = (uint32_t)o_end;
    wiiu_mutex_lock(g_actor_heap_lock);
    uint32_t tag = 0u;
    for (uint32_t i = 0u; i < g_scene_spill_cnt; i++) {
        if (g_scene_spills[i].dying_tag != 0u) continue;
        uint32_t sh = g_scene_spills[i].scene_heap;
        if (excl32 != 0u && sh == excl32) continue;
        uint32_t oh = g_scene_spills[i].owner_heap;
        if (((cur_scene32 != 0u && sh == cur_scene32) ||
             (cur_ui32 != 0u && sh == cur_ui32) ||
             (cur_st32 != 0u && sh == cur_st32) ||
             (cur_cw32 != 0u && sh == cur_cw32)) &&
            (oh == owner32 || (os32 != 0u && oh >= os32 && oh < oe32))) {
            if (tag == 0u) {
                tag = ++g_spill_destroy_tag;
                if (tag == 0u) tag = ++g_spill_destroy_tag;
            }
            g_scene_spills[i].dying_tag = tag;
        }
    }
    wiiu_mutex_unlock(g_actor_heap_lock);
    return tag;
}

static __attribute__((noinline)) void exp_heap_free_tagged_spills(
        Cpu *c, GuestFn orig_free, uint32_t my_tag) {
    if (my_tag == 0u || !g_actor_heap_lock || !orig_free) return;
    // Collect ONLY spill pointers stamped with my_tag into a stack-local batch and UNLOCK
    // g_actor_heap_lock BEFORE invoking guest orig_free(c) (prevents AB-BA deadlock with
    // ExpHeap's CS AND prevents TOCTOU UAF on concurrently reallocated heaps!).
    uint64_t batch_h[SPILL_BATCH_ERASE_MAX];
    uint64_t batch_p[SPILL_BATCH_ERASE_MAX];
    uint16_t del_idx[SPILL_BATCH_ERASE_MAX];
    for (;;) {
        uint32_t nfree = 0u;
        bool scan_complete = true;
        wiiu_mutex_lock(g_actor_heap_lock);
        uint32_t cnt = g_scene_spill_cnt;
        for (uint32_t i = 0u; i < cnt; i++) {
            if (g_scene_spills[i].dying_tag == my_tag) {
                if (nfree == SPILL_BATCH_ERASE_MAX) {
                    scan_complete = false;
                    break;
                }
                batch_h[nfree] = (uint64_t)g_scene_spills[i].scene_heap;
                batch_p[nfree] = (uint64_t)g_scene_spills[i].ptr;
                del_idx[nfree] = (uint16_t)i;
                nfree++;
            }
        }
        if (nfree > 0u) {
            scene_spill_erase_batch_locked(del_idx, nfree);
            g_scene_spill_freed_total += nfree;
        }
        wiiu_mutex_unlock(g_actor_heap_lock);
        if (nfree == 0u) break;
        uint64_t live_sc = (uint64_t)__atomic_load_n(&g_current_scene_heap, __ATOMIC_ACQUIRE);
        uint64_t live_ui = (uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE);
        uint64_t live_st = (uint64_t)__atomic_load_n(&g_ui_stage_heap, __ATOMIC_ACQUIRE);
        uint64_t live_cw = g_res_mgr_comp_weak;
        for (uint32_t k = 0u; k < nfree; k++) {
            uint64_t dst_h = batch_h[k];
            if ((dst_h == live_sc || dst_h == live_ui || dst_h == live_st ||
                 (live_cw != 0ull && dst_h == live_cw)) &&
                heap_contains_ptr(dst_h, batch_p[k])) {
                c->x[0] = dst_h;
                c->x[1] = batch_p[k];
                orig_free(c);
            }
        }
        if (scan_complete) break;
    }
}

static __attribute__((noinline)) uint64_t exp_heap_query_max_allocatable_size(
        Cpu *c, uint64_t heap, uint32_t align) {
    if (heap < GUEST_LO || heap + 0x40ull > GUEST_HI) return 0ull;
    uint64_t vt = g_ld64(heap);
    uint64_t fn = (vt >= GUEST_LO && vt + 0x88ull <= GUEST_HI) ? g_ld64(vt + 0x80ull) : 0ull;
    if (fn == 0ull || dispatch_lookup(fn) == NULL) return 0ull;
    Cpu saved_cpu = *c;
    c->x[0] = heap;
    c->x[1] = (uint64_t)(align ? align : 8u);
    guest_call(c, fn);
    uint64_t max_sz = c->x[0];
    *c = saved_cpu;
    return max_sz;
}

static bool exp_heap_is_ui_child(uint64_t owner, uint64_t owner_parent,
                                 uint64_t o_start, uint64_t o_size, uint64_t o_end,
                                 uint64_t cur_ui, uint64_t cur_stage_ui,
                                 bool is_ui_self, bool is_stage_ui_self) {
    if (owner == 0ull || is_ui_self || is_stage_ui_self) return false;
    if (owner_parent != 0ull &&
        ((cur_ui != 0ull && owner_parent == cur_ui) ||
         (cur_stage_ui != 0ull && owner_parent == cur_stage_ui))) {
        return true;
    }
    if (o_start >= GUEST_LO && o_size > 0ull && o_end >= o_start) {
        uint64_t ui_parents[2] = { cur_ui, cur_stage_ui };
        for (int i = 0; i < 2; i++) {
            uint64_t uh = ui_parents[i];
            if (uh >= GUEST_LO && uh + 0x40ull <= GUEST_HI) {
                uint64_t ui_start = g_ld64(uh + 0x30ull);
                uint64_t ui_size  = g_ld64(uh + 0x38ull);
                uint64_t ui_end   = ui_start + ui_size;
                if (ui_start >= GUEST_LO && ui_size > 0ull && ui_end >= ui_start &&
                    o_start >= ui_start && o_end <= ui_end) {
                    return true;
                }
            }
        }
    }
    return false;
}

#ifdef __WIIU__
static inline bool exp_heap_is_ui_name(uint64_t owner) {
    if (owner < GUEST_LO || owner + 0x30ull > GUEST_HI) return false;
    uint64_t onp = g_ld64(owner + 0x28ull);
    if (onp < GUEST_LO || onp + 16ull > GUEST_HI) return false;
    const char *onm = (const char *)g_cptr(onp);
    return (onm[0] == 'c' ||
            strncmp(onm, "PageHolder_", 11) == 0 ||
            strncmp(onm, "Layout/", 7) == 0 ||
            strncmp(onm, "UIStageHeap", 12) == 0 ||
            strncmp(onm, "StageUI", 8) == 0 ||
            strncmp(onm, "Scene", 6) == 0);
}
#endif

static void hle_exp_heap_destroy_wrap(Cpu *c) {
    static GuestFn s_orig_destroy = NULL;
    static GuestFn s_orig_free    = NULL;
    if (!s_orig_destroy) s_orig_destroy = dispatch_lookup(0x02984220ull);
    if (!s_orig_free)    s_orig_free    = dispatch_lookup(0x02985370ull);
    uint64_t owner        = c->x[0];
    uint32_t destroy_al   = (uint32_t)c->x[1];
    uint64_t lr           = c->x[30];
    uint64_t ares_hm_arg  = c->x[20];
    uint64_t cur_scene    = (uint64_t)__atomic_load_n(&g_current_scene_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_ui       = (uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_stage_ui = (uint64_t)__atomic_load_n(&g_ui_stage_heap, __ATOMIC_ACQUIRE);
    uint64_t o_start = 0, o_size = 0, o_end = 0, owner_parent = 0;
    bool is_ui_icon_app_destroy = false;
    if (owner >= GUEST_LO && owner + 0x48ull <= GUEST_HI) {
        o_start      = g_ld64(owner + 0x30ull);
        o_size       = g_ld64(owner + 0x38ull);
        o_end        = o_start + o_size;
        owner_parent = g_ld64(owner + 0x40ull);
        uint64_t onp = g_ld64(owner + 0x28ull);
        if (onp >= GUEST_LO && onp + 16ull <= GUEST_HI) {
            const char *onm = (const char *)g_cptr(onp);
            if (strncmp(onm, "cPost", 5) == 0 ||
                strncmp(onm, "cMenuRecipe", 11) == 0 ||
                strncmp(onm, "cSonkatsu", 9) == 0 ||
                strncmp(onm, "cShop", 5) == 0 ||
                strncmp(onm, "cCatalog", 8) == 0 ||
                strncmp(onm, "cLostList", 9) == 0 ||
                strncmp(onm, "cWorkCraft", 10) == 0 ||
                strncmp(onm, "cBoard", 6) == 0) {
                is_ui_icon_app_destroy = true;
            }
        }
    }
    bool is_scene_destroy    = (owner != 0 && owner == cur_scene);
    bool is_ui_destroy       = (owner != 0 && owner == cur_ui);
    bool is_stage_ui_destroy = (owner != 0 && owner == cur_stage_ui);
    bool is_cw_destroy       = (owner != 0 && owner == g_res_mgr_comp_weak);
    bool is_ui_child_heap    = exp_heap_is_ui_child(owner, owner_parent, o_start, o_size, o_end,
                                                    cur_ui, cur_stage_ui,
                                                    is_ui_destroy, is_stage_ui_destroy);

#ifdef __WIIU__
    // Wave W.10.3-safe UI Teardown Join Guard: ensure no in-flight async eui::Calc
    // can race UIStageHeap / Scene / UIStageHeap-child / c* / PageHolder_* teardown.
    if (wiiu_current_core() == WIIU_CORE_MAIN &&
        (is_ui_destroy || is_stage_ui_destroy || is_scene_destroy ||
         is_ui_child_heap || exp_heap_is_ui_name(owner))) {
        if (t12_eui_calc_join_if_pending) {
            t12_eui_calc_join_if_pending();
        }
    }
#endif

    // BUG #5: Building door entries/exits bypass 0x01304f80; trigger fast 2-frame
    // 3D -> LOAD worker switch on full UIStageHeap / Scene stage teardown (never on
    // child UI app heaps like cMyDesignEdit / cMyDesignList / PageHolder_*).
    if ((is_ui_destroy || is_scene_destroy) && kernel_notify_stage_loading) {
        kernel_notify_stage_loading();
    }

    heap_diag_destroying(owner, o_start, o_end);

    // Clear global heap pointers BEFORE destroying the heap so concurrent allocators/frees
    // on other cores never target a heap that is mid-destruction!
    if (owner) {
        if (is_scene_destroy)    __atomic_store_n(&g_current_scene_heap, 0u, __ATOMIC_RELEASE);
        if (is_stage_ui_destroy) __atomic_store_n(&g_ui_stage_heap, 0u, __ATOMIC_RELEASE);
        if (is_ui_destroy) {
            // Keep UIStageHeap visible to hle_exp_heap_is_include_wrap() during pre-drain while
            // immediately blocking any new fallback allocations into this dying UIStageHeap.
            __atomic_store_n(&g_ui_stage_draining_heap, (uint32_t)owner, __ATOMIC_RELEASE);
            __atomic_store_n(&g_ui_stage_parent_heap, 0u, __ATOMIC_RELEASE);
        }
        if (is_cw_destroy) g_res_mgr_comp_weak = 0;
        if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
        if (owner == g_char_anim_arena) g_char_anim_arena = 0;
        if (owner == g_sound_resource_heap ||
            (o_start != 0ull && g_sound_resource_heap >= o_start && g_sound_resource_heap < o_end)) {
            g_sound_resource_heap = 0;
        }
        if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
    }

    // Drain any unused ResUnitMgr / UIIconResMgr / AresMemoryMgrLayout tail sub-heaps hosted inside
    // UIStageHeap BEFORE s_orig_destroy(c) tears down UIStageHeap (g_actor_heap_lock is NOT held here!).
    if (is_ui_destroy) {
        if (__atomic_load_n(&g_ui_res_fallback_inflight, __ATOMIC_ACQUIRE) > 0u) {
            uint64_t t0 = wiiu_time_ns();
            kernel_block_begin();
            while (__atomic_load_n(&g_ui_res_fallback_inflight, __ATOMIC_ACQUIRE) > 0u) {
                if (wiiu_time_ns() - t0 >= 50000000ull) break;
                wiiu_sleep_ns(100000ull);
            }
            kernel_sched_point();
        }
        uint64_t drain_hms[3]    = { g_res_unit_ares_hm, g_ui_icon_ares_hm, g_ui_layout_ares_hm };
        uint32_t drained_cnts[3] = { 0u, 0u, 0u };
        for (int di = 0; di < 3; di++) {
            uint64_t hm = drain_hms[di];
            if (hm < GUEST_LO || hm + 0xc0ull > GUEST_HI) continue;
            Cpu saved_cpu = *c;
            bool cs_locked = false;
            uint64_t t0 = 0ull;
            for (;;) {
                c->x[0] = hm + 0x70ull;
                guest_call(c, 0x029a25b0ull); // sead::CriticalSection::tryLock
                if ((c->x[0] & 1ull) != 0ull) {
                    cs_locked = true;
                    break;
                }
                if (t0 == 0ull) t0 = wiiu_time_ns();
                else if (wiiu_time_ns() - t0 >= 50000000ull) break;
                kernel_block_begin();
                wiiu_sleep_ns(100000ull);
                kernel_sched_point();
            }
            drained_cnts[di] = ares_hm_drain_unused(c, hm, 512u);
            if (cs_locked) {
                c->x[0] = hm + 0x70ull;
                guest_call(c, 0x029a25c0ull); // sead::CriticalSection::unlock
            }
            *c = saved_cpu;
        }
        if (drained_cnts[0] > 0u || drained_cnts[1] > 0u || drained_cnts[2] > 0u) {
            LOG("[heap] UIStageHeap destroy pre-drain: ResUnitMgr=-%u UIIconResMgr=-%u Layout=-%u unused entries\n",
                (unsigned)drained_cnts[0], (unsigned)drained_cnts[1], (unsigned)drained_cnts[2]);
        }
        __atomic_store_n(&g_ui_stage_draining_heap, 0u, __ATOMIC_RELEASE);
    }

    // BEFORE s_orig_destroy(c) (while [o_start, o_end) is still exclusively owned and cannot
    // be reallocated by another core!):
    //  1. Reclaim any zombie NVN cmdbuf overflow nodes anchored inside [o_start, o_end).
    //  2. Remove destroyed heap (and any sub-heaps in [o_start, o_end)) from tracking tables.
    //  3. Stamp a unique dying_tag on active spill entries owned by this heap / [o_start, o_end)
    //     so post-destroy cleanup ONLY frees blocks from THIS dying heap and NEVER frees blocks
    //     from a freshly reallocated heap at the same address on another core (TOCTOU UAF fix!).
    if (o_start >= GUEST_LO && o_size > 0ull && o_size <= (GUEST_HI - o_start)) {
        nvn_cmdbuf_free_overflow_range(o_start, o_size);
    }
    if (owner) {
        actor_heap_unregister(owner, o_start, o_end);
        untrack_heap_ptr(owner, o_start, o_end);
    }

    uint32_t my_tag = 0u;
    if (is_ui_destroy) {
        // R2 Fix 1.3: Stamp spills owned by UIStageHeap (or its children in [o_start, o_end))
        // that landed in Scene or ResMgr_CompWeak (excluding UIStageHeap itself) for 0-leak cleanup.
        my_tag = exp_heap_stamp_spills(owner, o_start, o_end, cur_scene, 0ull, 0ull, owner);
    } else if (!is_scene_destroy && !is_stage_ui_destroy && !is_cw_destroy) {
        my_tag = exp_heap_stamp_spills(owner, o_start, o_end, cur_scene, cur_ui, cur_stage_ui, 0ull);
    }

    // Run ~ExpHeap() & IDisposer destructors FIRST while all spilled blocks are still valid!
    // Explicitly freed blocks are removed by scene_spill_take_for_free; any newly reallocated heap
    // on another core after [o_start, o_end) is returned gets dying_tag = 0u.
    s_orig_destroy(c);
    uint64_t ret = c->x[0];
    rt_bump_heap_destroy_epoch();
    if (is_scene_destroy || is_ui_destroy || is_stage_ui_destroy ||
        (!is_ui_child_heap && o_size >= (2ull << 20))) {
        rt_bump_scene_destroy_epoch();
    }

    // Fix ares::HeapMgr::tryEvictUnused (0x031eb230) early-stop on spilled resource heaps:
    // ares::HeapMgr::destroyHeap (f_31eb320, lr=0x031eb3bc) stores this return value into
    // [ares_hm+0xb0] and compares it to req_bytes. When a spilled unit (e.g. a ForXLinkAsset
    // .bars or ResUnitMgr model living in ResMgr_CompWeak) is destroyed, s_orig_destroy returns
    // ResMgr_CompWeak's allocatable size (10+ MiB) instead of ares_hm->mHeap's allocatable size,
    // causing f_31eb230 to stop LRU eviction early without freeing space in ForXLinkAsset!
    if (lr == 0x031eb3bcull &&
        ares_hm_arg >= GUEST_LO && ares_hm_arg + 0xc0ull <= GUEST_HI) {
        uint64_t hm_heap = g_ld64(ares_hm_arg + 0x20ull);
        if (hm_heap >= GUEST_LO && hm_heap + 0x40ull <= GUEST_HI &&
            owner_parent != 0ull && owner_parent != hm_heap) {
            ret = exp_heap_query_max_allocatable_size(c, hm_heap, destroy_al);
        }
    }

#ifdef __WIIU__
    // Mark pages dirty on Wii U for zero-hash ATTRIBUTE_BUFFER tracking after ~ExpHeap writes.
    if (o_start >= GUEST_LO && o_size > 0ull && o_size <= (GUEST_HI - o_start)) {
        gx2_guest_mark_dirty(o_start, o_size);
    }
#endif

    if (is_scene_destroy) {
        // Scene is destroyed: free ALL spills that borrowed from persistent UIStageHeap so it NEVER leaks!
        if (cur_ui != 0 && cur_ui != owner &&
            __atomic_load_n(&g_scene_spill_cnt, __ATOMIC_ACQUIRE) > 0u) {
            scene_spill_drain_target_heap(c, s_orig_free, cur_ui);
        }
        actor_heap_reset();
        acnh_clock_tick(ACNH_CLK_PROGRESS);
        (void)loader_check_mem_pressure("scene_destroy");
    } else {
        if (is_ui_destroy || is_stage_ui_destroy || is_cw_destroy) {
            // UIStageHeap / StageUI / ResMgr_CompWeak itself was destroyed: drop stale spill records targeting it without freeing into it.
            scene_spill_drop_target_heap(owner);
        }
        if (my_tag != 0u) {
            exp_heap_free_tagged_spills(c, s_orig_free, my_tag);
        }
    }
    if (is_ui_icon_app_destroy && g_ui_icon_ares_hm >= GUEST_LO &&
        g_ui_icon_ares_hm + 0xc0ull <= GUEST_HI &&
        g_ld32(g_ui_icon_ares_hm + 0x68ull) > 0u) {
        uint32_t dr_icon = ares_hm_drain_unused(c, g_ui_icon_ares_hm, 512u);
        if (dr_icon > 0u) {
            LOG("[heap] UI app destroy LRU drain: UIIconResMgr=-%u unused icons\n",
                (unsigned)dr_icon);
        }
    }
    c->x[0] = ret;
}

static void exp_heap_dtor_wrap_common(Cpu *c, GuestFn s_orig) {
    static GuestFn s_orig_free = NULL;
    if (!s_orig_free) s_orig_free = dispatch_lookup(0x02985370ull);
    uint64_t owner        = c->x[0];
    uint64_t cur_scene    = (uint64_t)__atomic_load_n(&g_current_scene_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_ui       = (uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_stage_ui = (uint64_t)__atomic_load_n(&g_ui_stage_heap, __ATOMIC_ACQUIRE);
    uint64_t o_start = 0, o_size = 0, o_end = 0, owner_parent = 0;
    if (owner >= GUEST_LO && owner + 0x40ull <= GUEST_HI) {
        o_start = g_ld64(owner + 0x30ull);
        o_size  = g_ld64(owner + 0x38ull);
        o_end   = o_start + o_size;
        if (owner + 0x48ull <= GUEST_HI) {
            owner_parent = g_ld64(owner + 0x40ull);
        }
    }
    bool is_scene_destroy    = (owner != 0 && owner == cur_scene);
    bool is_ui_destroy       = (owner != 0 && owner == cur_ui);
    bool is_stage_ui_destroy = (owner != 0 && owner == cur_stage_ui);
    bool is_cw_destroy       = (owner != 0 && owner == g_res_mgr_comp_weak);
    bool is_ui_child_heap    = exp_heap_is_ui_child(owner, owner_parent, o_start, o_size, o_end,
                                                    cur_ui, cur_stage_ui,
                                                    is_ui_destroy, is_stage_ui_destroy);

#ifdef __WIIU__
    // Wave W.10.3-safe UI Teardown Join Guard: ensure no in-flight async eui::Calc
    // can race direct ~ExpHeap D2/D0 teardown of UIStageHeap / Scene / UI child / c* / PageHolder_*.
    if (wiiu_current_core() == WIIU_CORE_MAIN &&
        (is_ui_destroy || is_stage_ui_destroy || is_scene_destroy ||
         is_ui_child_heap || exp_heap_is_ui_name(owner))) {
        if (t12_eui_calc_join_if_pending) {
            t12_eui_calc_join_if_pending();
        }
    }
#endif

    // Note: when called from ExpHeap::destroyAndGetAllocatableSize (0x02984220), globals were
    // already cleared and spills were already stamped with dying_tag != 0u, so these operations
    // are clean no-ops and my_tag == 0u; when ~ExpHeap D2/D0 is invoked directly, this performs
    // full spill/tracking purge!
    if (owner) {
        heap_diag_destroying(owner, o_start, o_end);
        if (is_scene_destroy)    __atomic_store_n(&g_current_scene_heap, 0u, __ATOMIC_RELEASE);
        if (is_stage_ui_destroy) __atomic_store_n(&g_ui_stage_heap, 0u, __ATOMIC_RELEASE);
        if (is_ui_destroy)       __atomic_store_n(&g_ui_stage_parent_heap, 0u, __ATOMIC_RELEASE);
        if (is_cw_destroy)       g_res_mgr_comp_weak = 0;
        if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
        if (owner == g_char_anim_arena) g_char_anim_arena = 0;
        if (owner == g_sound_resource_heap ||
            (o_start != 0ull && g_sound_resource_heap >= o_start && g_sound_resource_heap < o_end)) {
            g_sound_resource_heap = 0;
        }
        if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
        if (o_start >= GUEST_LO && o_size > 0ull && o_size <= (GUEST_HI - o_start)) {
            nvn_cmdbuf_free_overflow_range(o_start, o_size);
        }
        actor_heap_unregister(owner, o_start, o_end);
        untrack_heap_ptr(owner, o_start, o_end);
    }

    uint32_t my_tag = 0u;
    if (is_ui_destroy) {
        my_tag = exp_heap_stamp_spills(owner, o_start, o_end, cur_scene, 0ull, 0ull, owner);
    } else if (!is_scene_destroy && !is_stage_ui_destroy && !is_cw_destroy) {
        my_tag = exp_heap_stamp_spills(owner, o_start, o_end, cur_scene, cur_ui, cur_stage_ui, 0ull);
    }

    s_orig(c);
    uint64_t ret = c->x[0];
    rt_bump_heap_destroy_epoch();
    if (is_scene_destroy || is_ui_destroy || is_stage_ui_destroy ||
        (!is_ui_child_heap && o_size >= (2ull << 20))) {
        rt_bump_scene_destroy_epoch();
    }

#ifdef __WIIU__
    if (o_start >= GUEST_LO && o_size > 0ull && o_size <= (GUEST_HI - o_start)) {
        gx2_guest_mark_dirty(o_start, o_size);
    }
#endif

    if (is_scene_destroy) {
        if (cur_ui != 0 && cur_ui != owner &&
            __atomic_load_n(&g_scene_spill_cnt, __ATOMIC_ACQUIRE) > 0u) {
            scene_spill_drain_target_heap(c, s_orig_free, cur_ui);
        }
        actor_heap_reset();
    } else {
        if (is_ui_destroy || is_stage_ui_destroy || is_cw_destroy) {
            scene_spill_drop_target_heap(owner);
        }
        if (my_tag != 0u) {
            exp_heap_free_tagged_spills(c, s_orig_free, my_tag);
        }
    }
    c->x[0] = ret;
}

static void hle_exp_heap_dtor_d2_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02983d80ull);
    exp_heap_dtor_wrap_common(c, s_orig);
}

static void hle_exp_heap_dtor_d0_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02983dc0ull);
    exp_heap_dtor_wrap_common(c, s_orig);
}

static void hle_exp_heap_free_all_wrap(Cpu *c) {
    static GuestFn s_orig      = NULL;
    static GuestFn s_orig_free = NULL;
    if (!s_orig)      s_orig      = dispatch_lookup(0x02984570ull);
    if (!s_orig_free) s_orig_free = dispatch_lookup(0x02985370ull);
    uint64_t owner        = c->x[0];
    uint64_t cur_scene    = (uint64_t)__atomic_load_n(&g_current_scene_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_ui       = (uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_stage_ui = (uint64_t)__atomic_load_n(&g_ui_stage_heap, __ATOMIC_ACQUIRE);
    uint64_t o_start = 0, o_size = 0, o_end = 0, owner_parent = 0;
    if (owner >= GUEST_LO && owner + 0x40ull <= GUEST_HI) {
        o_start = g_ld64(owner + 0x30ull);
        o_size  = g_ld64(owner + 0x38ull);
        o_end   = o_start + o_size;
        if (owner + 0x48ull <= GUEST_HI) {
            owner_parent = g_ld64(owner + 0x40ull);
        }
    }
    bool is_scene_fa    = (owner != 0 && owner == cur_scene);
    bool is_ui_fa       = (owner != 0 && owner == cur_ui);
    bool is_stage_ui_fa = (owner != 0 && owner == cur_stage_ui);
    bool is_cw_fa       = (owner != 0 && owner == g_res_mgr_comp_weak);
    bool is_ui_child_heap = exp_heap_is_ui_child(owner, owner_parent, o_start, o_size, o_end,
                                                 cur_ui, cur_stage_ui,
                                                 is_ui_fa, is_stage_ui_fa);

    // freeAll() keeps `owner` itself alive, so unregister only strict child heaps in (o_start, o_end)
    // and stamp active spills owned by `owner`/children that live in OTHER destination heaps.
    if (o_start >= GUEST_LO && o_size > 0ull && o_size <= (GUEST_HI - o_start)) {
        if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
        if (g_sound_resource_heap > o_start && g_sound_resource_heap < o_end) {
            g_sound_resource_heap = 0;
        }
        if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
        nvn_cmdbuf_free_overflow_range(o_start, o_size);
        actor_heap_unregister_children(owner, o_start, o_end);
        untrack_heap_children(owner, o_start, o_end);
    }
    uint32_t my_tag = exp_heap_stamp_spills(owner, o_start, o_end,
                                            cur_scene, cur_ui, cur_stage_ui, owner);

    s_orig(c);
    uint64_t ret = c->x[0];
    rt_bump_heap_destroy_epoch();
    if (is_scene_fa || is_ui_fa || is_stage_ui_fa ||
        (!is_ui_child_heap && o_size >= (2ull << 20))) {
        rt_bump_scene_destroy_epoch();
    }

#ifdef __WIIU__
    if (o_start >= GUEST_LO && o_size > 0ull && o_size <= (GUEST_HI - o_start)) {
        gx2_guest_mark_dirty(o_start, o_size);
    }
#endif

    if (is_scene_fa || is_ui_fa || is_stage_ui_fa || is_cw_fa) {
        scene_spill_drop_target_heap(owner);
    }
    if (my_tag != 0u) {
        exp_heap_free_tagged_spills(c, s_orig_free, my_tag);
    }
    c->x[0] = ret;
}

static uint64_t g_for_xlink_asset     = 0;
static uint64_t g_for_xlink_ares_hm   = 0;
static uint64_t g_ui_icon_res_mgr     = 0;
static uint64_t g_for_eventflow_res     = 0;
static uint64_t g_for_eventflow_ares_hm = 0;
static uint64_t g_ares_swkb_heap        = 0;
static uint64_t g_ares_swkb_form_heap = 0;
static uint64_t g_ares_layout_heap    = 0;
static uint64_t g_ui_swkb_ares_hm     = 0;

// Allow ares::ResourceMgr::destroyHeap (lr=0x031f3d08) to recognize ResourceUnit ExpHeaps that spilled
// from StaticResUnitMgr/ResUnitMgr/ForXLinkAsset/UIIconResMgr/ForEventFlowResource/AresMemoryMgr* into
// ResMgr_CompWeak (or StaticResUnitMgr -> ResUnitMgr, or ForXLinkAsset -> SoundResource/StaticResUnitMgr,
// or ResUnitMgr/UIIconResMgr -> ForXLinkAsset/StaticResUnitMgr/AresMemoryMgrLayout/AresMemoryMgrSwkb/
// UIStageHeap tail) so they are properly destroyed on unload instead of leaking across scenes!
static void hle_exp_heap_is_include_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02984520ull);
    uint64_t self = c->x[0];
    uint64_t ptr  = c->x[1];
    uint64_t lr   = c->x[30];
    // Handle direct intra-hot_0 calls from sead::HeapMgr::findContainHeap (0x02988e90) and
    // sead::Heap::findContainHeap_ (0x02988060) for spilled ActorHeap blocks so embedded
    // sead::IDisposer objects constructed via direct hot_0 calls attach to owner_heap, not Scene!
    if (__builtin_expect(
            lr == 0x02988fb0ull || lr == 0x02988ff8ull ||
            lr == 0x02988088ull || lr == 0x029880bcull || lr == 0x029880f4ull, 0)) {
        uint64_t owner = scene_spill_find_owner(ptr);
        if (__builtin_expect(owner != 0ull, 0)) {
            if (lr == 0x02988fb0ull || lr == 0x02988ff8ull) {
                c->x[0] = (self == owner) ? 1ull : 0ull;
            } else {
                c->x[0] = (self == owner || heap_contains_ptr(self, owner)) ? 1ull : 0ull;
            }
            return;
        }
    }
    s_orig(c);
    // R2 Fix 1.1 + Wave T Fix 1: Recognize ANY tracked spilled block (PageHolder_* in f_2cefbd0 /
    // f_2cf0ac0, UIStageHeap self-spills, SoundResource -> CompWeak in ResMgr::unload, etc.) for
    // both its exact owner_heap and any ancestor heap containing owner_heap (0 leaks, no 5-LR limit!).
    if ((c->x[0] & 1ull) == 0) {
        uint64_t spill_owner = scene_spill_find_owner(ptr);
        if (__builtin_expect(spill_owner != 0ull &&
                             (self == spill_owner || heap_contains_ptr(self, spill_owner)), 0)) {
            c->x[0] = 1ull;
            return;
        }
    }
    if ((c->x[0] & 1ull) == 0 && lr == 0x031f3d08ull) {
        uint64_t ui_h  = __atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE);
        uint64_t ui_dr = __atomic_load_n(&g_ui_stage_draining_heap, __ATOMIC_ACQUIRE);
        bool is_res_or_icon = ((g_res_unit_mgr != 0 && self == g_res_unit_mgr) ||
                               (g_ui_icon_res_mgr != 0 && self == g_ui_icon_res_mgr));
        bool is_layout_ares = (g_ares_layout_heap != 0 && self == g_ares_layout_heap);
        if ((g_res_mgr_comp_weak != 0 &&
             ((g_static_res_unit_mgr != 0 && self == g_static_res_unit_mgr) ||
              is_res_or_icon ||
              (g_for_xlink_asset != 0 && self == g_for_xlink_asset) ||
              (g_for_eventflow_res != 0 && self == g_for_eventflow_res) ||
              (g_ares_swkb_heap != 0 && self == g_ares_swkb_heap) ||
              (g_ares_swkb_form_heap != 0 && self == g_ares_swkb_form_heap) ||
              is_layout_ares) &&
             heap_contains_ptr(g_res_mgr_comp_weak, ptr)) ||
            (g_res_unit_mgr != 0 && g_static_res_unit_mgr != 0 &&
             self == g_static_res_unit_mgr &&
             heap_contains_ptr(g_res_unit_mgr, ptr)) ||
            (g_for_xlink_asset != 0 && g_res_unit_mgr != 0 &&
             self == g_res_unit_mgr &&
             heap_contains_ptr(g_for_xlink_asset, ptr)) ||
            (g_for_xlink_asset != 0 && self == g_for_xlink_asset &&
             ((g_sound_resource_heap != 0 && heap_contains_ptr(g_sound_resource_heap, ptr)) ||
              (g_static_res_unit_mgr != 0 && heap_contains_ptr(g_static_res_unit_mgr, ptr)))) ||
            (g_for_eventflow_res != 0 && self == g_for_eventflow_res &&
             ((g_sound_resource_heap != 0 && heap_contains_ptr(g_sound_resource_heap, ptr)) ||
              (g_static_res_unit_mgr != 0 && heap_contains_ptr(g_static_res_unit_mgr, ptr)) ||
              (g_ares_swkb_heap != 0 && heap_contains_ptr(g_ares_swkb_heap, ptr)))) ||
            (g_static_res_unit_mgr != 0 && is_res_or_icon &&
             heap_contains_ptr(g_static_res_unit_mgr, ptr)) ||
            (g_ares_layout_heap != 0 && is_res_or_icon &&
             heap_contains_ptr(g_ares_layout_heap, ptr)) ||
            (g_ares_swkb_heap != 0 && is_res_or_icon &&
             heap_contains_ptr(g_ares_swkb_heap, ptr)) ||
            (ui_h != 0 && (is_res_or_icon || is_layout_ares) &&
             heap_contains_ptr(ui_h, ptr)) ||
            (ui_dr != 0 && (is_res_or_icon || is_layout_ares) &&
             heap_contains_ptr(ui_dr, ptr))) {
            c->x[0] = 1ull;
        }
    }
}

static uint64_t g_res_mgr          = 0;
static uint64_t g_static_ares_hm   = 0;

static volatile uint32_t s_ares_cs_leak_fixes    = 0u;
static volatile uint32_t s_ares_busy_evict_skips = 0u;

// Exact mc::Job::isFinished (0x03200f80) complement: returns true when job has an active pool
// and mState ([job+0x40]) is NOT in {0, 1, 6} (0x43 bitmask), so 0x031ff3e0 would cancel/wait.
static inline bool ares_mc_job_is_busy(uint64_t job_ga) {
    if (job_ga < GUEST_LO || job_ga + 0x44ull > GUEST_HI) return false;
    uint64_t pool = g_ld64(job_ga + 0x20ull);
    if (pool == 0ull) return false;
    uint32_t st = g_ld32(job_ga + 0x40ull);
    return !(st <= 6u && ((0x43u >> st) & 1u));
}

// Returns true if synchronously evicting `unit` while holding ares_hm+0x70 would either:
//  - observe mRefCount ([unit+0x90]) > 0 (still referenced),
//  - collide with an already-in-progress unload ([unit+0x0e] & 1),
//  - block in mc::JobPool::cancelOrWait (0x031ff3e0 -> sead::Event::wait) on unit+0x1f8/+0x160/+0x0c8, or
//  - block in sead::Event::wait(unit+0x2d8) when status ([unit+0x10]) is 10 or 13 and event unsignaled.
static inline bool ares_unit_is_busy_for_evict(uint64_t unit, int32_t *out_ref, uint32_t *out_jstate) {
    if (unit < GUEST_LO || unit + 0x300ull > GUEST_HI) {
        if (out_ref) *out_ref = 0;
        if (out_jstate) *out_jstate = 0xFFu;
        return true;
    }
    int32_t ref = (int32_t)g_ld32(unit + 0x90ull);
    if (out_ref) *out_ref = ref;
    if (ref > 0) {
        if (out_jstate) *out_jstate = g_ld32(unit + 0x1f8ull + 0x40ull);
        return true;
    }
    if ((g_ld8(unit + 0x0eull) & 1u) != 0u) {
        if (out_jstate) *out_jstate = 0x800u;
        return true;
    }
    if (ares_mc_job_is_busy(unit + 0x1f8ull)) {
        if (out_jstate) *out_jstate = g_ld32(unit + 0x1f8ull + 0x40ull);
        return true;
    }
    if (ares_mc_job_is_busy(unit + 0x160ull)) {
        if (out_jstate) *out_jstate = g_ld32(unit + 0x160ull + 0x40ull) | 0x100u;
        return true;
    }
    if (ares_mc_job_is_busy(unit + 0x0c8ull)) {
        if (out_jstate) *out_jstate = g_ld32(unit + 0x0c8ull + 0x40ull) | 0x200u;
        return true;
    }
    uint32_t status = g_ld32(unit + 0x10ull);
    if ((status == 10u || status == 13u) && g_ld32(unit + 0x2d8ull + 0x20ull) != 2u) {
        if (out_jstate) *out_jstate = status | 0x400u;
        return true;
    }
    if (out_jstate) *out_jstate = 0u;
    return false;
}

// Fix Bug #1 (CRITICAL): Replaces ares::ResourceUnit::tryUnlinkFromMgr (0x031fc9e0).
// Original Switch ARM64 locks the global ares CS (*0x043320e8 via 0x031f8680), checks
// (int32_t)[unit+0x90] > 0, and returns 0 IMMEDIATELY WITHOUT calling 0x031f8690 (unlock),
// permanently leaking *0x043320e8 on a persistent worker thread and freezing all ares loading!
static void hle_ares_try_unlink_unit_safe(Cpu *c) {
    uint64_t unit     = c->x[0];
    uint64_t saved_lr = c->x[30];
    if (unit < GUEST_LO || unit + 0x94ull > GUEST_HI) {
        c->x[0]  = 0ull;
        c->x[30] = saved_lr;
        return;
    }
    guest_call(c, 0x031f8680ull); // (*0x043320e8)->lock()
    int32_t ref = (int32_t)g_ld32(unit + 0x90ull);
    if (ref > 0) {
        guest_call(c, 0x031f8690ull); // FIX: always unlock *0x043320e8 before returning 0!
        uint32_t n = loader_atomic_inc_u32(&s_ares_cs_leak_fixes);
        if (n <= 16u || (n % 64u) == 0u) {
            LOG("[ares-guard] fixed f_31fc9e0 CS leak #%u (unit=0x%08llx ref=%d lr=0x%08llx)\n",
                (unsigned)n, (unsigned long long)unit, (int)ref, (unsigned long long)saved_lr);
        }
        c->x[0]  = 0ull;
        c->x[30] = saved_lr;
        return;
    }
    uint64_t mgr = g_ld64(unit + 0x80ull);
    if (mgr != 0ull) {
        c->x[0] = mgr;
        c->x[1] = unit;
        guest_call(c, 0x031f84f0ull);
    }
    guest_call(c, 0x031f8690ull); // (*0x043320e8)->unlock()
    c->x[0]  = 1ull;
    c->x[30] = saved_lr;
}

// Fix Bug #2 (CRITICAL): Replaces ares::HeapMgr::tryEvictUnused (0x031eb230).
// Walks hm->mUnusedList (+0x58) under hm+0x70 without popping busy/referenced units, checks
// ares_unit_is_busy_for_evict under global ares CS (*0x043320e8) BEFORE unlinking from the
// hash tree / mUnusedList / calling f_31f3310, so it NEVER blocks in sead::Event::wait(job+0x58)
// while holding hm+0x70 (eliminating AB-BA deadlock + mState==5 lost wakeup).
static void hle_ares_hm_try_evict_unused_safe(Cpu *c) {
    uint64_t hm       = c->x[0];
    uint64_t req      = c->x[1];
    uint64_t saved_sp = c->sp;
    uint64_t saved_lr = c->x[30];
    if (hm < GUEST_LO || hm + 0xc0ull > GUEST_HI) {
        c->x[0]  = 0ull;
        c->x[30] = saved_lr;
        return;
    }

    uint64_t slot_ga = (saved_sp - 0x20ull) & ~0xFull;
    c->sp = slot_ga;
    g_st64(slot_ga, 0ull);

    c->x[0] = hm + 0x70ull;
    guest_call(c, 0x029a25a0ull); // sead::CriticalSection::lock

    uint64_t rsys_ptr = g_ld64(0x042d3d50ull);
    uint64_t ret_val  = 0ull;

    if (g_ld32(hm + 0x68ull) > 0u) {
        uint64_t sent  = hm + 0x58ull;
        int64_t  noff  = (int64_t)(int32_t)g_ld32(hm + 0x6cull);
        uint64_t node  = g_ld64(hm + 0x60ull);
        uint32_t steps = 0u;
        while (node != sent && node >= GUEST_LO && node + 0x10ull <= GUEST_HI && steps++ < 4096u) {
            uint64_t next_node = g_ld64(node + 8ull);
            uint64_t unit = (uint64_t)((int64_t)node - noff);
            if (unit == 0ull) break;
            if (unit < GUEST_LO || unit + 0x300ull > GUEST_HI) {
                node = next_node;
                continue;
            }

            guest_call(c, 0x031f8680ull); // (*0x043320e8)->lock()
            // Exact 0x031fa4e0 check FIRST: (g_ld8(unit + 0xd) >> 7) & 1.
            // Re-acquired units clear bit 7 while lazily remaining in mUnusedList until
            // popped/erased here; erase them cleanly just like stock f_31eb230!
            bool cached_bit = ((g_ld8(unit + 0x0dull) >> 7) & 1u) != 0u;
            if (!cached_bit) {
                guest_call(c, 0x031f8690ull);
                c->x[0] = node;
                guest_call(c, 0x02967c60ull); // sead::ListNode::erase_
                uint32_t cnt = g_ld32(hm + 0x68ull);
                if (cnt > 0u) g_st32(hm + 0x68ull, cnt - 1u);
                node = next_node;
                continue;
            }

            int32_t  u_ref    = 0;
            uint32_t u_jstate = 0u;
            if (ares_unit_is_busy_for_evict(unit, &u_ref, &u_jstate)) {
                guest_call(c, 0x031f8690ull); // unlock; leave busy/racing unit in mUnusedList!
                uint32_t sk = loader_atomic_inc_u32(&s_ares_busy_evict_skips);
                if (sk <= 24u || (sk % 64u) == 0u) {
                    LOG("[ares-guard] skipped busy/ref unit in tryEvictUnused #%u (hm=0x%08llx unit=0x%08llx ref=%d jst=0x%x)\n",
                        (unsigned)sk, (unsigned long long)hm, (unsigned long long)unit,
                        (int)u_ref, (unsigned)u_jstate);
                }
                node = next_node;
                continue;
            }

            // Unit is genuinely idle (ref <= 0 && all jobs finished). Unlink from hash tree
            // while holding *0x043320e8 so no concurrent thread can look it up and raise refcount.
            c->x[0] = unit;
            guest_call(c, 0x031fa570ull);
            guest_call(c, 0x031f8690ull);

            // Remove node from hm->mUnusedList (we hold hm+0x70 CS).
            c->x[0] = node;
            guest_call(c, 0x02967c60ull);
            uint32_t cnt = g_ld32(hm + 0x68ull);
            if (cnt > 0u) g_st32(hm + 0x68ull, cnt - 1u);

            uint64_t rsys = (rsys_ptr >= GUEST_LO && rsys_ptr + 8ull <= GUEST_HI) ? g_ld64(rsys_ptr) : 0ull;
            if (rsys >= GUEST_LO && rsys < GUEST_HI) {
                c->x[0] = rsys;
                c->x[1] = unit;
                guest_call(c, 0x031f3100ull);
                g_st64(hm + 0xb0ull, 0ull);
                g_st64(slot_ga, unit);
                rsys = g_ld64(rsys_ptr);
                c->x[0] = rsys;
                c->x[1] = slot_ga;
                c->x[2] = 1ull;
                c->x[3] = 0ull;
                guest_call(c, 0x031f3310ull);
                if (g_ld64(hm + 0xb0ull) >= req) {
                    ret_val = 1ull;
                    break;
                }
            }
            if (next_node != sent && (next_node < GUEST_LO || next_node + 0x10ull > GUEST_HI ||
                (g_ld64(next_node) == 0ull && g_ld64(next_node + 8ull) == 0ull))) {
                break;
            }
            node = next_node;
        }
    }

    c->x[0] = hm + 0x70ull;
    guest_call(c, 0x029a25c0ull); // sead::CriticalSection::unlock
    c->sp    = saved_sp;
    c->x[30] = saved_lr;
    c->x[0]  = ret_val;
}

// Fix Bug #2 (scene-transition cache clear path): Replaces ares::HeapMgr::clearUnused (0x031ead90),
// called by 0x031f00f0 / 0x031f0280 during scene transitions (e.g. cFrontOfAirPort).
// Same busy/ref skip protection under hm+0x70 so scene clear never unlinks live units or
// deadlocks in sead::Event::wait(job+0x58) while holding hm+0x70.
static void hle_ares_hm_clear_unused_safe(Cpu *c) {
    uint64_t hm       = c->x[0];
    int32_t  count    = (int32_t)(uint32_t)c->x[1];
    uint32_t flag     = (uint32_t)c->x[2] & 1u;
    uint64_t saved_sp = c->sp;
    uint64_t saved_lr = c->x[30];
    if (hm < GUEST_LO || hm + 0xc0ull > GUEST_HI) {
        c->x[0]  = 0ull;
        c->x[30] = saved_lr;
        return;
    }
    bool threshold_mode = (count == 0);
    if (threshold_mode && g_ld64(hm + 0x28ull) == 0ull) {
        c->x[0]  = 0ull;
        c->x[30] = saved_lr;
        return;
    }

    uint64_t slot_ga = (saved_sp - 0x20ull) & ~0xFull;
    c->sp = slot_ga;
    g_st64(slot_ga, 0ull);

    c->x[0] = hm + 0x70ull;
    guest_call(c, 0x029a25a0ull); // sead::CriticalSection::lock

    if (threshold_mode) {
        uint64_t heap = g_ld64(hm + 0x20ull);
        if (heap >= GUEST_LO && heap + 0xf0ull <= GUEST_HI) {
            uint64_t fsent = heap + 0xd8ull;
            uint64_t fnode = g_ld64(heap + 0xe0ull);
            if (fnode == fsent) {
                g_st8(hm + 0x18ull, (uint8_t)(g_ld8(hm + 0x18ull) | 0x40u));
            } else {
                int64_t  fnoff = (int64_t)(int32_t)g_ld32(heap + 0xecull);
                uint64_t lo_th = g_ld64(hm + 0x28ull);
                uint64_t hi_th = g_ld64(hm + 0x30ull);
                bool all_below_hi = true;
                bool found_ge_lo  = false;
                uint32_t fsteps   = 0u;
                while (fnode != fsent && fnode >= GUEST_LO && fnode + 0x10ull <= GUEST_HI && fsteps++ < 8192u) {
                    uint64_t felem = (uint64_t)((int64_t)fnode - fnoff);
                    if (felem < GUEST_LO || felem + 0x20ull > GUEST_HI) break;
                    uint64_t bsz = g_ld64(felem + 0x18ull);
                    all_below_hi = all_below_hi && (bsz < hi_th);
                    if (bsz >= lo_th) {
                        found_ge_lo = true;
                        break;
                    }
                    fnode = g_ld64(fnode + 8ull);
                }
                uint8_t fl = g_ld8(hm + 0x18ull);
                if (all_below_hi) fl |= 0x40u;
                else              fl &= (uint8_t)~0x40u;
                g_st8(hm + 0x18ull, fl);
                if (found_ge_lo) {
                    g_st8(hm + 0x18ull, (uint8_t)(fl | 0x20u));
                    c->x[0] = hm + 0x70ull;
                    guest_call(c, 0x029a25c0ull);
                    c->sp    = saved_sp;
                    c->x[30] = saved_lr;
                    c->x[0]  = 0ull;
                    return;
                }
            }
        }
    }

    uint64_t rsys_ptr = g_ld64(0x042d3d50ull);
    int32_t  evicted  = 0;
    bool     met_low  = false;

    if (g_ld32(hm + 0x68ull) > 0u) {
        uint64_t sent  = hm + 0x58ull;
        int64_t  noff  = (int64_t)(int32_t)g_ld32(hm + 0x6cull);
        uint64_t node  = g_ld64(hm + 0x60ull);
        uint32_t steps = 0u;
        while (node != sent && node >= GUEST_LO && node + 0x10ull <= GUEST_HI && steps++ < 4096u) {
            uint64_t next_node = g_ld64(node + 8ull);
            uint64_t unit = (uint64_t)((int64_t)node - noff);
            if (unit == 0ull) break;
            if (unit < GUEST_LO || unit + 0x300ull > GUEST_HI) {
                node = next_node;
                continue;
            }

            guest_call(c, 0x031f8680ull);
            bool cached_bit = ((g_ld8(unit + 0x0dull) >> 7) & 1u) != 0u;
            if (!cached_bit) {
                guest_call(c, 0x031f8690ull);
                c->x[0] = node;
                guest_call(c, 0x02967c60ull);
                uint32_t cnt = g_ld32(hm + 0x68ull);
                if (cnt > 0u) g_st32(hm + 0x68ull, cnt - 1u);
                node = next_node;
                continue;
            }

            int32_t  u_ref    = 0;
            uint32_t u_jstate = 0u;
            if (ares_unit_is_busy_for_evict(unit, &u_ref, &u_jstate)) {
                guest_call(c, 0x031f8690ull);
                uint32_t sk = loader_atomic_inc_u32(&s_ares_busy_evict_skips);
                if (sk <= 24u || (sk % 64u) == 0u) {
                    LOG("[ares-guard] skipped busy/ref unit in clearUnused #%u (hm=0x%08llx unit=0x%08llx ref=%d jst=0x%x)\n",
                        (unsigned)sk, (unsigned long long)hm, (unsigned long long)unit,
                        (int)u_ref, (unsigned)u_jstate);
                }
                node = next_node;
                continue;
            }

            c->x[0] = unit;
            guest_call(c, 0x031fa570ull);
            guest_call(c, 0x031f8690ull);

            c->x[0] = node;
            guest_call(c, 0x02967c60ull);
            uint32_t cnt = g_ld32(hm + 0x68ull);
            if (cnt > 0u) g_st32(hm + 0x68ull, cnt - 1u);

            uint64_t rsys = (rsys_ptr >= GUEST_LO && rsys_ptr + 8ull <= GUEST_HI) ? g_ld64(rsys_ptr) : 0ull;
            if (rsys >= GUEST_LO && rsys < GUEST_HI) {
                c->x[0] = rsys;
                c->x[1] = unit;
                guest_call(c, 0x031f3100ull);
                g_st64(hm + 0xb0ull, 0ull);
                g_st64(slot_ga, unit);
                rsys = g_ld64(rsys_ptr);
                c->x[0] = rsys;
                c->x[1] = slot_ga;
                c->x[2] = 1ull;
                c->x[3] = (uint64_t)flag;
                guest_call(c, 0x031f3310ull);
                evicted++;
                if (count > 0) {
                    if (evicted >= count) break;
                } else if (threshold_mode) {
                    uint64_t freed = g_ld64(hm + 0xb0ull);
                    if (freed > g_ld64(hm + 0x30ull)) {
                        g_st8(hm + 0x18ull, (uint8_t)(g_ld8(hm + 0x18ull) & ~0x40u));
                    }
                    if (freed > g_ld64(hm + 0x28ull)) {
                        g_st8(hm + 0x18ull, (uint8_t)(g_ld8(hm + 0x18ull) | 0x20u));
                        met_low = true;
                        break;
                    }
                }
            }
            if (next_node != sent && (next_node < GUEST_LO || next_node + 0x10ull > GUEST_HI ||
                (g_ld64(next_node) == 0ull && g_ld64(next_node + 8ull) == 0ull))) {
                break;
            }
            node = next_node;
        }
    }

    if (threshold_mode && !met_low && g_ld64(hm + 0x28ull) != 0ull) {
        g_st8(hm + 0x18ull, (uint8_t)(g_ld8(hm + 0x18ull) & ~0x20u));
    }

    c->x[0] = hm + 0x70ull;
    guest_call(c, 0x029a25c0ull); // sead::CriticalSection::unlock
    c->sp    = saved_sp;
    c->x[30] = saved_lr;
    c->x[0]  = threshold_mode ? 0ull : (uint64_t)(uint32_t)evicted;
}

// W23: Invoke safe ares::HeapMgr::tryEvictUnused (0x031eb230) on a target ares::HeapMgr while
// preserving complete guest Cpu state across nested calls. When try_lock is true (used for
// cross-manager sibling eviction while the caller holds its own ares_hm+0x70 CS), acquire
// hm+0x70 via non-blocking tryLock (0x029a25b0) so AB-BA deadlock is impossible.
static bool ares_hm_evict_unused_once(Cpu *c, uint64_t hm, uint64_t req_bytes, bool try_lock) {
    if (hm < GUEST_LO || hm + 0xc0ull > GUEST_HI) return false;
    if (g_ld32(hm + 0x68ull) == 0u) return false; // unused list empty
    Cpu saved_cpu = *c;
    if (try_lock) {
        c->x[0] = hm + 0x70ull;
        guest_call(c, 0x029a25b0ull); // sead::CriticalSection::tryLock
        if ((c->x[0] & 1ull) == 0ull) {
            *c = saved_cpu;
            return false;
        }
    }
    c->x[0] = hm;
    c->x[1] = req_bytes;
    hle_ares_hm_try_evict_unused_safe(c);
    if (try_lock) {
        c->x[0] = hm + 0x70ull;
        guest_call(c, 0x029a25c0ull); // sead::CriticalSection::unlock
    }
    *c = saved_cpu;
    return true;
}

static uint32_t ares_hm_drain_unused(Cpu *c, uint64_t hm, uint32_t max_iters) {
    if (hm < GUEST_LO || hm + 0xc0ull > GUEST_HI) return 0u;
    uint32_t evicted = 0u;
    for (uint32_t it = 0u; it < max_iters; it++) {
        uint32_t before_cnt = g_ld32(hm + 0x68ull);
        if (before_cnt == 0u) break;
        if (!ares_hm_evict_unused_once(c, hm, 0x10000000ull, true)) break;
        uint32_t after_cnt = g_ld32(hm + 0x68ull);
        if (after_cnt >= before_cnt) break; // remaining entries are still referenced
        evicted += (before_cnt - after_cnt);
    }
    return evicted;
}

// Non-blocking (tryLock) bounded LRU eviction of at most `max_entries` unused units.
static uint32_t ares_hm_drain_unused_bounded(Cpu *c, uint64_t hm, uint32_t max_entries) {
    if (hm < GUEST_LO || hm + 0xc0ull > GUEST_HI || max_entries == 0u) return 0u;
    if (g_ld32(hm + 0x68ull) == 0u) return 0u;
    Cpu saved_cpu = *c;
    c->x[0] = hm + 0x70ull;
    guest_call(c, 0x029a25b0ull); // sead::CriticalSection::tryLock
    if ((c->x[0] & 1ull) == 0ull) {
        *c = saved_cpu;
        return 0u;
    }
    c->x[0] = hm;
    c->x[1] = (uint64_t)max_entries;
    c->x[2] = 0ull;
    hle_ares_hm_clear_unused_safe(c);
    uint32_t evicted = (uint32_t)c->x[0];
    c->x[0] = hm + 0x70ull;
    guest_call(c, 0x029a25c0ull); // sead::CriticalSection::unlock
    *c = saved_cpu;
    return evicted;
}

static uint64_t exp_heap_free_size(Cpu *c, uint64_t heap) {
    if (heap < GUEST_LO || heap + 0x40ull > GUEST_HI) return 0ull;
    Cpu saved_cpu = *c;
    c->x[0] = heap;
    guest_call(c, 0x02985c80ull); // sead::ExpHeap::getFreeSize
    uint64_t free_sz = c->x[0];
    *c = saved_cpu;
    return free_sz;
}

// Live resident archives in ResMgr_CompWeak (decompressed SARCs/DBs/fonts/shaders stored in-place
// under their original .szs/.xtx keys) must NEVER be evicted under memory pressure; only genuinely
// redundant compressed copies (e.g. Shader/Park_UBER_All.Nin_NX_NVN.szs) or transient caches may be.
static bool res_mgr_weak_name_evictable(const char *name) {
    if (!name || !name[0]) return false;
    if (strncmp(name, "System/", 7u) == 0 ||
        strncmp(name, "Pack/", 5u) == 0 ||
        strncmp(name, "SLink2/", 7u) == 0 ||
        strncmp(name, "ELink2/", 7u) == 0 ||
        strncmp(name, "Shader/Park_Proc", 16u) == 0) {
        return false;
    }
    if (strncmp(name, "Shader/", 7u) != 0) return true;
    size_t n = strlen(name);
    return (n >= 4u && strcmp(name + n - 4u, ".szs") == 0) ||
           (n >= 3u && strcmp(name + n - 3u, ".zs") == 0);
}

// Invoke ResMgr::clearCache(res_mgr, table_idx=2 [ResMgr_CompWeak], &SafeString(target_name), NULL)
// at 0x02c8b740 (acquires/releases ResMgr+0x23e0 CriticalSection natively in guest code).
static void res_mgr_evict_comp_weak_name(Cpu *c, uint64_t res_mgr, uint64_t nm_ss, const char *target_name) {
    if (!res_mgr || !res_mgr_weak_name_evictable(target_name)) return;
    if (nm_ss < GUEST_LO || nm_ss + 8ull > GUEST_HI) return;
    uint64_t saved_sp = c->sp;
    uint64_t ss_addr  = (saved_sp - 128ull) & ~15ull;
    if (ss_addr < GUEST_LO || saved_sp > GUEST_HI) return;

    uint64_t ss_vtable = g_ld64(nm_ss);
    if (ss_vtable < GUEST_LO || ss_vtable >= GUEST_HI) return;

    // This is a C-side utility, not a guest function call: its only output is the cache mutation.
    // Preserve the interrupted allocation's result and all registers across nested guest calls.
    Cpu saved_cpu = *c;

    memset(g_ptr(ss_addr), 0, 128u);
    g_st64(ss_addr + 0x00ull, ss_vtable);
    g_st64(ss_addr + 0x08ull, ss_addr + 0x18ull);
    g_st32(ss_addr + 0x10ull, 96u); // mBufferSize for BufferedSafeString/FixedSafeString vtables
    char *dst = (char *)g_ptr(ss_addr + 0x18ull);
    size_t n = 0;
    while (n < 95u && target_name[n]) {
        dst[n] = target_name[n];
        n++;
    }
    dst[n] = '\0';

    c->sp   = ss_addr;
    c->x[0] = res_mgr;
    c->x[1] = 2ull; // ResMgr_CompWeak hash table
    c->x[2] = ss_addr;
    c->x[3] = 0ull;
    guest_call(c, 0x02c8b740ull);
    *c = saved_cpu;
}

// Scan ResMgr's 100-bucket CompWeak hash table (res_mgr + 0x1608, 0x18B/bucket) under its native
// CriticalSection (res_mgr + 0x23e0) to pick a stale cached archive name to evict.
static bool res_mgr_find_comp_weak_victim(Cpu *c, uint64_t res_mgr, const char *skip_nm,
                                          const char *prev_cand, char out_name[96]) {
    out_name[0] = '\0';
    if (!res_mgr || res_mgr < GUEST_LO || res_mgr + 0x2420ull > GUEST_HI) return false;
    Cpu saved_cpu = *c;
    c->x[0] = res_mgr + 0x23e0ull;
    guest_call(c, 0x029a25a0ull); // sead::CriticalSection::lock

    int best_prio = -1;
    for (uint32_t b = 0u; b < 100u; b++) {
        uint64_t bucket = res_mgr + 0x1608ull + (uint64_t)b * 0x18ull;
        uint64_t node   = g_ld64(bucket + 0x08ull);
        uint32_t guard  = 0u;
        while (node != bucket && node >= GUEST_LO && node + 0x18ull <= GUEST_HI && guard++ < 64u) {
            uint64_t entry = g_ld64(node + 0x10ull);
            node = g_ld64(node + 0x08ull);
            if (entry < GUEST_LO || entry + 0x1b8ull > GUEST_HI) continue;
            uint64_t sp = g_ld64(entry + 0x68ull);
            if (sp < GUEST_LO || sp + 96ull > GUEST_HI) continue;
            const char *src = (const char *)g_cptr(sp);
            if (!src[0]) continue;
            char tmp[96];
            size_t n = 0;
            while (n < sizeof(tmp) - 1u && src[n]) { tmp[n] = src[n]; n++; }
            tmp[n] = '\0';
            if (!res_mgr_weak_name_evictable(tmp)) continue;
            if ((skip_nm && strcmp(tmp, skip_nm) == 0) ||
                (prev_cand && prev_cand[0] && strcmp(tmp, prev_cand) == 0)) {
                continue;
            }
            int prio = 0;
            if (strncmp(tmp, "Shader/", 7) == 0)      prio = 4; // Park_UBER_All.Nin_NX_NVN.szs (23.15 MiB!)
            else if (strncmp(tmp, "Effect/", 7) == 0) prio = 3;
            else if (strncmp(tmp, "Sound/", 6) == 0)  prio = 2; // Large weak .bars caches before tiny Param/*.byml
            else                                      prio = 1;
            if (prio > best_prio) {
                best_prio = prio;
                memcpy(out_name, tmp, n + 1u);
                if (best_prio == 4) break;
            }
        }
        if (best_prio == 4) break;
    }

    c->x[0] = res_mgr + 0x23e0ull;
    guest_call(c, 0x029a25c0ull); // sead::CriticalSection::unlock
    bool found = (out_name[0] != '\0');
    // In particular, unlock leaves x0 = res_mgr + 0x2400 (nn::os::Mutex flags at that address
    // begin with 0x101). Returning that as a failed allocation's x0 fabricated a non-null heap,
    // which later ResourceFactory::create tried to allocate through and branched to address 0.
    *c = saved_cpu;
    if (!found) {
        static uint32_t s_no_victim;
        uint32_t n = ++s_no_victim;
        if (n <= 8u || (n % 100u) == 0u) {
            LOG("[heap] CompWeak no-victim #%u: preserved allocation result=%08llx lr=%08llx request='%s'\n",
                (unsigned)n, (unsigned long long)c->x[0], (unsigned long long)c->x[30],
                skip_nm ? skip_nm : "?");
        }
    }
    return found;
}

// Always-on ExpHeap::tryCreate wrapper (0x02983e10):
//  1. Tracks StaticResUnitMgr, ResUnitMgr, and active Scene ExpHeap pointers.
//  2. When ActorHeapMgr::alloc (lr=0x01040860) exhausts our compact Wii U UnitHeaps (e.g. NpcPartsTops / 52+ FieldActors),
//     cleanly falls back to a compact ExpHeap from the active Scene heap (with dynamic overflow into Scene!).
//  3. When ares::ResourceMgr (lr=0x031eb174) overflows StaticResUnitMgr/ResUnitMgr (e.g. seasonal trees + UnitIcon* +
//     CharactorAnimation), cleanly spills into idle post-boot ResMgr_CompWeak (~22 MiB free, zero extra MEM2!).
static void hle_exp_heap_try_create_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02983e10ull);
    uint64_t req    = c->x[0];
    uint64_t nm_ss  = c->x[1];
    uint64_t parent = c->x[2];
    uint64_t arg3   = c->x[3];
    uint64_t arg4   = c->x[4];
    uint64_t arg5   = c->x[5];
    uint64_t lr     = c->x[30];
    char nm[96];
    nm[0] = '\0';
    if (nm_ss >= GUEST_LO && nm_ss + 16ull <= GUEST_HI) {
        uint64_t sp = g_ld64(nm_ss + 8ull);
        if (sp >= GUEST_LO && sp + 96ull <= GUEST_HI) {
            const char *src = (const char *)g_cptr(sp);
            size_t n = 0;
            while (n < sizeof(nm) - 1 && src[n]) { nm[n] = src[n]; n++; }
            nm[n] = '\0';
        }
    }
    if ((lr == 0x02c8abdcull || lr == 0x02c8ad08ull) &&
        g_res_mgr == 0 && g_res_mgr_comp_weak != 0 && parent == g_res_mgr_comp_weak &&
        c->x[19] >= GUEST_LO && c->x[19] + 0x2420ull <= GUEST_HI &&
        g_ld64(c->x[19] + 0x338ull) == parent) {
        g_res_mgr = c->x[19];
    }
    // Prevent low-priority bulk preloads (13 MiB of Fence*) from filling
    // StaticResUnitMgr, and keep distant outer-horizon FldOutSea* tiles out of ResUnitMgr so
    // Player/NPC/Building/Furniture models always fit cleanly inside Wii U RAM.
    if (lr == 0x031eb174ull) {
        uint64_t ares_hm_cap = c->x[20];
        if (ares_hm_cap >= GUEST_LO && ares_hm_cap + 0xc0ull <= GUEST_HI &&
            g_ld64(ares_hm_cap + 0x20ull) == parent) {
            if (g_static_res_unit_mgr != 0 && parent == g_static_res_unit_mgr) {
                g_static_ares_hm = ares_hm_cap;
            } else if (g_res_unit_mgr != 0 && parent == g_res_unit_mgr) {
                g_res_unit_ares_hm = ares_hm_cap;
            } else if (g_for_xlink_asset != 0 && parent == g_for_xlink_asset) {
                g_for_xlink_ares_hm = ares_hm_cap;
            } else if (g_ui_icon_res_mgr != 0 && parent == g_ui_icon_res_mgr) {
                g_ui_icon_ares_hm = ares_hm_cap;
            } else if (g_ares_swkb_heap != 0 && parent == g_ares_swkb_heap) {
                g_ui_swkb_ares_hm = ares_hm_cap;
            } else if (g_ares_layout_heap != 0 && parent == g_ares_layout_heap) {
                g_ui_layout_ares_hm = ares_hm_cap;
            } else if (g_for_eventflow_res != 0 && parent == g_for_eventflow_res) {
                g_for_eventflow_ares_hm = ares_hm_cap;
            }
        }
        if (g_static_res_unit_mgr != 0 && parent == g_static_res_unit_mgr) {
            // On retail Wii U (31.75 MiB StaticResUnitMgr), skip bulk boot-preload of Model/Fence* and
            // the 8 FldUnitRoad* terraforming path overlays (-11.61 MiB) so core island terrain + trees/flowers fit cleanly.
            // Wave T Fix 2: Model/UnitIcon* is UNBLOCKED so ground-dropped & hand-held small items render normally
            // (and fall back cleanly to ResUnitMgr / ResMgr_CompWeak if StaticResUnitMgr is full).
            if (strncmp(nm, "Model/Fence", 11) == 0 ||
                (is_retail_mem_mode() && strncmp(nm, "Model/FldUnitRoad", 17) == 0)) {
                c->x[0] = 0;
                return;
            }
        } else if (g_res_unit_mgr != 0 && parent == g_res_unit_mgr) {
            // W26: Block distant outer-horizon sea-floor tiles (Model/FldOutSea*, 52 files) AND
            // boot-preloaded Park Bg Collision variants (Model/FldOut*_pbc, 84 files = 4.48 MiB across all map templates),
            // while keeping ALL 20 visual beach/rock/airport/river strips (Model/FldOutS*/E*/W*/N*.Nin_NX_NVN)!
            if (strncmp(nm, "Model/FldOutSea", 15) == 0 ||
                (strncmp(nm, "Model/FldOut", 12) == 0 && strstr(nm, "_pbc") != NULL)) {
                c->x[0] = 0;
                return;
            }
        }
    }
    // Prevent concurrent FieldOutsideObject/AmbientOutdoorObject/etc. bursts on System_Title and
    // Outdoor Island from fragmenting XLink::Objects (2.00 MiB): each requests 88 KiB temporarily
    // before adjust() shrinks it to 1..11 KiB. Capping these small XLink objects to 24 KiB cuts
    // concurrent burst footprint 3.7x while preserving >2x-4x headroom (NpcObject/PlayerObject keep full 88 KiB).
    if (g_xlink_objects_heap != 0 && parent == g_xlink_objects_heap && req > (24ull << 10)) {
        if (strcmp(nm, "FieldOutsideObject") == 0 ||
            strcmp(nm, "AmbientOutdoorObject") == 0 ||
            strcmp(nm, "BbsBirdObject") == 0 ||
            strcmp(nm, "SimpleObject") == 0 ||
            strcmp(nm, "FenceObject") == 0 ||
            strcmp(nm, "InsectObject") == 0 ||
            strcmp(nm, "TreeWindObject") == 0 ||
            strcmp(nm, "ShootingStarObject") == 0 ||
            strcmp(nm, "ChimeObject") == 0) {
            req = 24ull << 10;
            c->x[0] = req;
        }
    }
    // R2 Fix 1.2: Before a req==0 UI app (e.g. lr=0x0267fa1c) claims all of UIStageHeap:
    //  1. Run bounded non-blocking (tryLock) LRU eviction over UIIconResMgr / ResUnitMgr / Layout
    //     (up to 64 unused entries each) to reclaim tail-spilled models/icons parked in UIStageHeap.
    //  2. Reserve 32 KiB headroom (req = M - 32 KiB when M > 64 KiB) so post-adjust()
    //     operator new(136, UIStageHeap) (lr=0x0254d62c) ALWAYS succeeds instead of NULL -> DSI!
    bool ui_req0_clamped = false;
    uint64_t cur_ui_pre = (uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE);
    if (cur_ui_pre != 0 && parent == cur_ui_pre && req == 0 && strcmp(nm, "StageUI") != 0) {
        uint32_t dr_ic = ares_hm_drain_unused_bounded(c, g_ui_icon_ares_hm, 64u);
        uint32_t dr_ru = ares_hm_drain_unused_bounded(c, g_res_unit_ares_hm, 64u);
        uint32_t dr_ly = ares_hm_drain_unused_bounded(c, g_ui_layout_ares_hm, 64u);
        uint64_t max_alloc = exp_heap_query_max_allocatable_size(c, parent, (uint32_t)arg3);
        if (max_alloc > (64ull << 10)) {
            req = max_alloc - (32ull << 10);
            c->x[0] = req;
            ui_req0_clamped = true;
        }
        if (dr_ic > 0u || dr_ru > 0u || dr_ly > 0u) {
            LOG("[heap] UIStageHeap pre-app drain '%s': Icon=-%u ResUnit=-%u Layout=-%u (max=%lluK req=%lluK)\n",
                nm, (unsigned)dr_ic, (unsigned)dr_ru, (unsigned)dr_ly,
                (unsigned long long)(max_alloc >> 10), (unsigned long long)(req >> 10));
        }
    }
    // Force enableLock=1 on spill-target heaps that may be created lockless by vanilla Switch
    // (ResMgr_CompWeak, StageUI, UIStageHeap, SoundResource): concurrent cross-core spills/evictions
    // from ResUnitMgr/StaticResUnitMgr/ForXLinkAsset/UIIconResMgr/ResMgr otherwise corrupt mFreeList!
    if (strcmp(nm, "ResMgr_CompWeak") == 0 || strcmp(nm, "StageUI") == 0 ||
        strcmp(nm, "UIStageHeap") == 0 || strcmp(nm, "SoundResource") == 0) {
        arg5 = 1ull;
        c->x[5] = 1ull;
    }
    // Head/tail size segregation for sub-heaps created in ResUnitMgr or ResMgr_CompWeak:
    // medium/large (>= 192 KiB: FldOut*, Ftr*, NpcNml*, PltTree*) -> Forward/head (+1);
    // tiny (< 192 KiB: EventFlow, FishShadow, FtrWoodBench) -> Reverse/tail (-1 = 0xFFFFFFFF).
    if (req > 0ull &&
        ((g_res_unit_mgr != 0 && parent == g_res_unit_mgr) ||
         (g_res_mgr_comp_weak != 0 && parent == g_res_mgr_comp_weak))) {
        arg4 = (req >= (192ull << 10)) ? 1ull : 0xFFFFFFFFull;
        c->x[4] = arg4;
    }
    s_orig(c);
    // Guard against concurrent alloc shrinking UIStageHeap between query and tryCreate:
    if (c->x[0] == 0 && ui_req0_clamped) {
        uint64_t max_alloc2 = exp_heap_query_max_allocatable_size(c, parent, (uint32_t)arg3);
        req = (max_alloc2 > (64ull << 10)) ? (max_alloc2 - (32ull << 10)) : 0ull;
        c->x[0] = req;
        c->x[1] = nm_ss;
        c->x[2] = parent;
        c->x[3] = arg3;
        c->x[4] = arg4;
        c->x[5] = arg5;
        s_orig(c);
        if (c->x[0] == 0 && req != 0ull) {
            req = 0ull;
            c->x[0] = 0ull;
            c->x[1] = nm_ss;
            c->x[2] = parent;
            c->x[3] = arg3;
            c->x[4] = arg4;
            c->x[5] = arg5;
            s_orig(c);
        }
    }

    // Fallback if XLink::Objects still fragments under an extreme parallel burst:
    // retry with compact sizes (32K -> 16K) in XLink::Objects, then spill to g_current_scene_heap
    // so EventFlow xlink_poll NEVER stalls on a black loading screen!
    uint64_t cur_scene_tc = (uint64_t)__atomic_load_n(&g_current_scene_heap, __ATOMIC_ACQUIRE);
    uint64_t cur_ui_tc    = (uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE);
    if (c->x[0] == 0 && g_xlink_objects_heap != 0 && parent == g_xlink_objects_heap) {
        static const uint64_t k_xlo_fb[2] = { 32ull << 10, 16ull << 10 };
        for (int k = 0; k < 2 && c->x[0] == 0; k++) {
            if (k_xlo_fb[k] < req) {
                c->x[0] = k_xlo_fb[k];
                c->x[1] = nm_ss;
                c->x[2] = parent;
                c->x[3] = arg3;
                c->x[4] = arg4;
                c->x[5] = arg5;
                s_orig(c);
            }
        }
        if (c->x[0] == 0 && cur_scene_tc != 0) {
            c->x[0] = (req > (24ull << 10)) ? (24ull << 10) : req;
            c->x[1] = nm_ss;
            c->x[2] = cur_scene_tc;
            c->x[3] = arg3;
            c->x[4] = arg4;
            c->x[5] = arg5;
            s_orig(c);
        }
    }

    // Fallback when ActorHeapMgr::alloc (lr=0x01040860) hits UnitHeap exhaustion:
    // allocate a compact ExpHeap from g_current_scene_heap (any oversized actor alloc transparently spills into Scene!).
    // Never spill ActorHeaps into ResUnitMgr so 3D island models (Airport, Resident Services Tent, NPCs) stay uncontended!
    if (c->x[0] == 0 && lr == 0x01040860ull && cur_scene_tc != 0) {
        static uint32_t s_fb_cnt = 0;
        uint64_t fb_sz = 0x4000ull; // 16 KiB default (transparently spills overflow into Scene!)
        if (strcmp(nm, "FieldActor") == 0 ||
            strcmp(nm, "FtrActor") == 0 ||
            strcmp(nm, "AdditionalHeap") == 0 ||
            strcmp(nm, "InsectFieldActor") == 0 ||
            strcmp(nm, "ShellfishFieldActor") == 0 ||
            strcmp(nm, "FishFieldActor") == 0 ||
            strcmp(nm, "StructureDoorActor") == 0 ||
            strcmp(nm, "StructureActor") == 0 ||
            strcmp(nm, "StructureSignboardActor") == 0 ||
            strcmp(nm, "StructureHouseWallActor") == 0 ||
            strcmp(nm, "StructureHouseRoofActor") == 0)     fb_sz = 0x1000ull;  // 4 KiB (550+ actors + AdditionalHeap spill overflow to Scene -> saves ~12 MiB!)
        else if (strncmp(nm, "NpcParts", 8) == 0)          fb_sz = 0x2000ull;  // 8 KiB
        else if (strncmp(nm, "HumanParts", 10) == 0)       fb_sz = 0x2000ull;  // 8 KiB
        else if (strncmp(nm, "PlayerParts", 11) == 0)      fb_sz = 0x4000ull;  // 16 KiB
        else if (strcmp(nm, "NpcActorMgr") == 0)           fb_sz = 0x8000ull;  // 32 KiB
        else if (strcmp(nm, "FtrActorMgr") == 0)           fb_sz = 0x20000ull; // 128 KiB
        else if (strcmp(nm, "EventFlowSystemActor") == 0)  fb_sz = 0x4000ull;  // 16 KiB
        else if (strncmp(nm, "Camera", 6) == 0)            fb_sz = 0x4000ull;  // 16 KiB
        else if (strncmp(nm, "Object", 6) == 0)            fb_sz = 0x4000ull;  // 16 KiB
        else if (strcmp(nm, "FgActorMulti") == 0)          fb_sz = 0x108000ull; // 1056 KiB (1000 KiB UniformBlock)
        else if (parent == g_large_unit_heap)              fb_sz = 0x10000ull; // 64 KiB for Large actors (spills to Scene + ChildHeap fallback!)
        uint64_t dst_parent = cur_scene_tc;
        c->x[0] = fb_sz;
        c->x[1] = nm_ss;
        c->x[2] = dst_parent;
        c->x[3] = arg3;
        c->x[4] = arg4;
        c->x[5] = arg5;
        s_orig(c);
        if (c->x[0] == 0 && cur_ui_tc != 0 && cur_ui_tc != dst_parent) {
            dst_parent = cur_ui_tc;
            c->x[0] = fb_sz;
            c->x[1] = nm_ss;
            c->x[2] = dst_parent;
            c->x[3] = arg3;
            c->x[4] = arg4;
            c->x[5] = arg5;
            s_orig(c);
        }
        if (c->x[0] != 0) {
            s_fb_cnt++;
            if (s_fb_cnt <= 12u || (s_fb_cnt % 50u) == 0u) {
                LOG("[heap] ActorHeap fallback #%u '%s' (%llu KiB from 0x%08llx) -> 0x%08llx\n",
                    (unsigned)s_fb_cnt, nm, (unsigned long long)(fb_sz >> 10),
                    (unsigned long long)dst_parent, (unsigned long long)c->x[0]);
            }
        }
    }

    // Fallback when a sub-heap (e.g. ActorHelperBone lr=0x01040df0, ActorCloth(ReplaceCollidable) lr=0x01031464)
    // tries to create a size=0 child inside a full ActorHeap: create a compact 4 KiB ExpHeap in Scene (or UIStageHeap)!
    if (c->x[0] == 0 && req == 0 && cur_scene_tc != 0 &&
        (parent == 0 || (parent != cur_scene_tc &&
         (heap_contains_ptr(cur_scene_tc, parent) ||
          (cur_ui_tc != 0 && heap_contains_ptr(cur_ui_tc, parent) &&
           !heap_is_model_res_unit(parent)))))) {
        uint64_t child_parent = cur_scene_tc;
        uint64_t child_sz = 0x1000ull; // 4 KiB (spills overflow cleanly into Scene/UIStageHeap!)
        c->x[0] = child_sz;
        c->x[1] = nm_ss;
        c->x[2] = child_parent;
        c->x[3] = arg3;
        c->x[4] = arg4;
        c->x[5] = arg5;
        s_orig(c);
        if (c->x[0] == 0 && cur_ui_tc != 0 && cur_ui_tc != child_parent) {
            child_parent = cur_ui_tc;
            c->x[0] = child_sz;
            c->x[1] = nm_ss;
            c->x[2] = child_parent;
            c->x[3] = arg3;
            c->x[4] = arg4;
            c->x[5] = arg5;
            s_orig(c);
        }
        if (c->x[0] != 0) {
            actor_heap_register(c->x[0]);
            LOG("[heap] ChildHeap fallback '%s' (4 KiB from %s) -> 0x%08llx\n",
                nm, (child_parent == cur_ui_tc) ? "UIStageHeap" : "Scene",
                (unsigned long long)c->x[0]);
        }
    }

    // When ares::HeapMgr::tryCreateHeap (lr=0x031eb174) fails on StaticResUnitMgr/ResUnitMgr:
    //   1. FIRST run ares's own native LRU eviction (f_31eb230) so unused cached heaps in BOTH
    //      mHeap and any previously spilled ResMgr_CompWeak heaps are properly destroyed!
    //      (Decoupled from allow_spill so flowers/roads/fences/insects also trigger LRU eviction!)
    //   2. Retry parent mHeap so evicted space in StaticResUnitMgr/ResUnitMgr is reused first.
    //   3. ONLY if parent STILL cannot fit req after full LRU eviction, spill into idle post-boot
    //      ResMgr_CompWeak (~16.6+ MiB free inside cRes=70M budget!).
    bool res_intentional_skip = false;
    if (c->x[0] == 0 && lr == 0x031eb174ull && g_res_mgr_comp_weak != 0 &&
        parent >= GUEST_LO && parent + 0x30ull <= GUEST_HI) {
        uint64_t pnp = g_ld64(parent + 0x28ull);
        const char *pnm = (pnp >= GUEST_LO && pnp < GUEST_HI) ? (const char *)g_cptr(pnp) : "";
        if (strcmp(pnm, "StaticResUnitMgr") == 0 || strcmp(pnm, "ResUnitMgr") == 0 ||
            strcmp(pnm, "ForXLinkAsset") == 0 ||
            (g_for_eventflow_res != 0 && parent == g_for_eventflow_res) ||
            strcmp(pnm, "ForEventFlowResource") == 0 ||
            strncmp(nm, "EventFlow/", 10) == 0 ||
            (g_ui_icon_res_mgr != 0 && parent == g_ui_icon_res_mgr) ||
            strcmp(pnm, "UIIconResMgr") == 0 ||
            strcmp(pnm, "AresMemoryMgrSwkb") == 0 || strcmp(pnm, "AresMemoryMgrSwkbForm") == 0 ||
            strcmp(pnm, "AresMemoryMgrLayout") == 0 ||
            strcmp(pnm, "MsgVoice") == 0) {
            static uint32_t s_res_evict_ok = 0;
            static uint32_t s_res_spill = 0;
            static uint64_t s_res_spill_bytes = 0;
            bool is_xlink_asset   = (strcmp(pnm, "ForXLinkAsset") == 0);
            bool is_eventflow_res = ((g_for_eventflow_res != 0 && parent == g_for_eventflow_res) ||
                                     strcmp(pnm, "ForEventFlowResource") == 0 ||
                                     strncmp(nm, "EventFlow/", 10) == 0);
            bool is_msg_voice     = (strcmp(pnm, "MsgVoice") == 0);
            bool is_ui_icon_mgr = ((g_ui_icon_res_mgr != 0 && parent == g_ui_icon_res_mgr) ||
                                   strcmp(pnm, "UIIconResMgr") == 0);
            bool is_layout_ares = ((g_ares_layout_heap != 0 && parent == g_ares_layout_heap) ||
                                   strcmp(pnm, "AresMemoryMgrLayout") == 0);
            bool is_ui_ares     = (strcmp(pnm, "AresMemoryMgrSwkb") == 0 ||
                                   strcmp(pnm, "AresMemoryMgrSwkbForm") == 0 ||
                                   is_layout_ares);
            bool is_fence         = (strncmp(nm, "Model/Fence", 11) == 0 &&
                                     strcmp(nm, "Model/FenceShareTexture.Nin_NX_NVN") != 0);
            bool is_road          = (strncmp(nm, "Model/FldUnitRoad", 17) == 0);
            // W26 / Wave T: Allow ALL visual beaches (FldOutS*/E*/W*/N*), flowers (PltFlw*), FenceShareTexture,
            // and UnitIcon* to spill cleanly into ResMgr_CompWeak if ever needed; only block FldOutSea*.
            bool is_fldout        = (strncmp(nm, "Model/FldOutSea", 15) == 0);
            // W71: Exempt shared core textures (InsectShareTexture, FishShadowS, tiny <= 128 KiB FishShadow*)
            // from ambient refusal so they spill like core island assets!
            bool is_insect_shared = (strcmp(nm, "Model/InsectShareTexture.Nin_NX_NVN") == 0);
            bool is_fish_shared   = (strcmp(nm, "Model/FishShadowS.Nin_NX_NVN") == 0 ||
                                     (strncmp(nm, "Model/FishShadow", 16) == 0 && req <= (128ull << 10)));
            bool is_insect        = (strncmp(nm, "Model/Insect", 12) == 0 && !is_insect_shared);
            bool is_fish_shadow   = (strncmp(nm, "Model/FishShadow", 16) == 0 && !is_fish_shared);
            bool is_char_anim     = (strcmp(nm, "Model/CharactorAnimation.Nin_NX_NVN") == 0);
            bool is_res_unit_mgr  = (g_res_unit_mgr != 0 && parent == g_res_unit_mgr);
            bool is_world_static  = (is_fence || is_road || is_fldout);
            bool is_ambient       = (is_insect || is_fish_shadow);
            // Wave W5.1 reserve polarity:
            //   - ForXLinkAsset (.bars): cw_need = 0 so critical sound banks ALWAYS spill into
            //     ResMgr_CompWeak instead of OOM-NULLing and wedging ares::ResourceUnit / SystemSLink!
            //   - UIIconResMgr: protect >= 1.5 MiB of ResMgr_CompWeak from DIY recipe / menu icon floods
            //     (UIIconResMgr tries UIStageHeap tail first, then CompWeak >= 1.5M, then Static/Layout/Swkb/UIStage).
            //   - Ambient Insect/FishShadow: keep >= 2.0 MiB reserve in ResMgr_CompWeak.
            const uint64_t k_cw_ambient_reserve = (2048ull << 10);
            const uint64_t k_cw_ui_icon_reserve = (1536ull << 10);
            uint64_t cw_need = is_xlink_asset ? 0ull
                             : is_ui_icon_mgr ? (k_cw_ui_icon_reserve + req)
                             : is_ambient     ? (k_cw_ambient_reserve + req)
                             : 0ull;
            bool cw_ambient_skipped = false;
            // For MsgVoice: run ares::HeapMgr::tryEvictUnused (0x031eb230) and retry parent only (no CompWeak spill).
            // For ForXLinkAsset: always run LRU eviction, and allow spilling runtime .bars <= 3.25 MiB
            // (Pl_Footstep 3.10M, Env 1.87M, Ftr_Slide 1.79M, Fireworks 1.87M, UI_Melody 1.68M, etc., while keeping
            // Character_HumanActor.bars 4.85M blocked from spilling and preserving >=1 MiB CompWeak for models).
            // For UIIconResMgr & UI/Swkbd AresMemoryMgr*: always evict + spill to prevent icon/Layout OOM in any language!
            bool allow_spill  = is_msg_voice
                              ? false
                              : (is_ui_ares || is_ui_icon_mgr)
                              ? true
                              : is_xlink_asset
                              ? (req <= (3328ull << 10))
                              : (!is_world_static &&
                                 (!is_insect || req <= (320ull << 10)));
            // Segregate ephemeral spills & tiny allocations (< 192 KiB) to tail (cHeapDirection_Reverse = -1)
            // and medium/large persistent island/furniture/NPC models (>= 192 KiB) to head (+1) inside ResMgr_CompWeak
            // so transient evictions coalesce cleanly without Swiss-cheesing persistent models!
            bool is_ephemeral_spill = is_xlink_asset || is_insect || is_fish_shadow ||
                                      is_ui_icon_mgr || is_ui_ares || is_eventflow_res;
            uint64_t cw_dir = (is_ephemeral_spill || req < (192ull << 10)) ? 0xFFFFFFFFull : 1ull;

            // Step 1 & 2: Invoke ares::HeapMgr::tryEvictUnused (0x031eb230) and retry parent first!
            // Always run LRU eviction (independent of allow_spill) so stale models are reclaimed cleanly.
            uint64_t ares_hm = c->x[20];
            if (ares_hm >= GUEST_LO && ares_hm + 0xc0ull <= GUEST_HI &&
                g_ld64(ares_hm + 0x20ull) == parent) {
                for (int tries = 0; tries < 64 && c->x[0] == 0; tries++) {
                    uint32_t before_unused = g_ld32(ares_hm + 0x68ull);
                    if (before_unused == 0u) break; // unused list empty
                    uint64_t evict_req = ((req + 7ull) & ~7ull) + ((uint64_t)tries << 12);
                    c->x[0] = ares_hm;
                    c->x[1] = evict_req;
                    hle_ares_hm_try_evict_unused_safe(c);
                    c->x[0] = req;
                    c->x[1] = nm_ss;
                    c->x[2] = parent;
                    c->x[3] = arg3;
                    c->x[4] = arg4;
                    c->x[5] = arg5;
                    s_orig(c);
                    if (c->x[0] != 0) {
                        s_res_evict_ok++;
                        if (s_res_evict_ok <= 12u || is_char_anim || (s_res_evict_ok % 25u) == 0u) {
                            LOG("[heap] ResUnit LRU-evict fit #%u '%s' (%lluK in %s)\n",
                                (unsigned)s_res_evict_ok, nm, (unsigned long long)(req >> 10), pnm);
                        }
                        break;
                    }
                    // Also retry ResMgr_CompWeak periodically during eviction in case evicted heaps lived there!
                    // Skip UIIconResMgr here so Step 2.5 routes UI icons to UIStageHeap tail BEFORE CompWeak.
                    if (allow_spill && !is_char_anim && !is_ui_icon_mgr && (tries & 3) == 3 &&
                        (cw_need == 0ull || exp_heap_free_size(c, g_res_mgr_comp_weak) >= cw_need)) {
                        c->x[0] = req;
                        c->x[1] = nm_ss;
                        c->x[2] = g_res_mgr_comp_weak;
                        c->x[3] = arg3;
                        c->x[4] = cw_dir;
                        c->x[5] = arg5;
                        s_orig(c);
                        if (c->x[0] != 0) break;
                    }
                    if (g_ld32(ares_hm + 0x68ull) >= before_unused) break; // remaining unused entries pinned
                }
            }

            // Step 2.5 (Wave W5.1 + R2 Fix 1.4): Route UIIconResMgr overflow to UIStageHeap tail
            // (Reverse, keeping >= 11.50 MiB UIStageHeap headroom) BEFORE burning ResMgr_CompWeak;
            // when UIStageHeap has < 11.50 MiB free, fall through to CompWeak / StaticResUnitMgr /
            // Swkb / Layout and use UIStageHeap only as a last resort in Step 4e (>= 8.0 MiB floor)!
            if (c->x[0] == 0 && is_ui_icon_mgr && req <= (1024ull << 10)) {
                uint64_t ui_h = (uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE);
                if (ui_h != 0) {
                    loader_atomic_inc_u32(&g_ui_res_fallback_inflight);
                    if ((uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE) == ui_h) {
                        uint64_t uif = exp_heap_free_size(c, ui_h);
                        if (uif >= (11776ull << 10) + req) {
                            c->x[0] = req;
                            c->x[1] = nm_ss;
                            c->x[2] = ui_h;
                            c->x[3] = arg3;
                            c->x[4] = 0xFFFFFFFFull; // cHeapDirection_Reverse (-1, tail)
                            c->x[5] = arg5;
                            s_orig(c);
                        }
                    }
                    loader_atomic_dec_u32(&g_ui_res_fallback_inflight);
                    if (c->x[0] != 0) {
                        static uint32_t s_ui_icon_stage_spill = 0u;
                        s_ui_icon_stage_spill++;
                        if (s_ui_icon_stage_spill <= 8u || (s_ui_icon_stage_spill % 50u) == 0u) {
                            LOG("[heap] UIIconResMgr tail spill #%u '%s' (%lluK -> UIStageHeap 0x%08llx)\n",
                                (unsigned)s_ui_icon_stage_spill, nm, (unsigned long long)(req >> 10),
                                (unsigned long long)ui_h);
                        }
                    }
                }
            }

            // Step 3: Post-eviction spill into ResMgr_CompWeak if parent is genuinely full of live models.
            // Reserve a dedicated 12.00 MiB arena at the TAIL of ResMgr_CompWeak on first CharactorAnimation
            // spill so small dynamic spills can never fragment its 11.89 MiB contiguous slot across scenes!
            if (c->x[0] == 0 && allow_spill) {
                if (is_char_anim) {
                    uint64_t arena = 0;
                    bool do_reserve = false;
                    if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
                    arena = g_char_anim_arena;
                    if (arena == 0 && !g_char_anim_reserving) {
                        g_char_anim_reserving = true;
                        do_reserve = true;
                    }
                    if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);

                    if (do_reserve) {
                        c->x[0] = 0xc00000ull; // 12.00 MiB reserved slot for 11.89 MiB CharactorAnimation (116 KiB headroom)
                        c->x[1] = nm_ss;
                        c->x[2] = g_res_mgr_comp_weak;
                        c->x[3] = 8ull;
                        c->x[4] = 0xFFFFFFFFull; // cHeapDirection_Reverse (-1, tail)
                        c->x[5] = 1ull; // enableLock=1 (thread-safe across concurrent resource loads)
                        s_orig(c);
                        uint64_t created = c->x[0];
                        if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
                        if (created != 0 && g_char_anim_arena == 0) {
                            g_char_anim_arena = created;
                            arena = created;
                        } else {
                            arena = g_char_anim_arena;
                        }
                        g_char_anim_reserving = false;
                        if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
                        if (created != 0 && arena == created) {
                            LOG("[heap] reserved 12.00 MiB CharactorAnimation arena @0x%08llx in ResMgr_CompWeak\n",
                                (unsigned long long)arena);
                        }
                    } else if (arena == 0 && g_actor_heap_lock) {
                        // Another thread is currently reserving the arena; wait briefly so we reuse it
                        // instead of double-reserving or fragmenting ResMgr_CompWeak.
                        uint64_t t0 = wiiu_time_ns();
                        kernel_block_begin();
                        for (;;) {
                            wiiu_mutex_lock(g_actor_heap_lock);
                            arena = g_char_anim_arena;
                            bool busy = g_char_anim_reserving;
                            wiiu_mutex_unlock(g_actor_heap_lock);
                            if (arena != 0 || !busy) break;
                            if (wiiu_time_ns() - t0 >= 50000000ull) break;
                            wiiu_sleep_ns(100000ull);
                        }
                        kernel_sched_point();
                    }
                    c->x[0] = req;
                    c->x[1] = nm_ss;
                    c->x[2] = arena ? arena : g_res_mgr_comp_weak;
                    c->x[3] = arg3;
                    c->x[4] = arg4;
                    c->x[5] = arg5;
                    s_orig(c);
                } else {
                    uint64_t cw_free = (cw_need > 0ull) ? exp_heap_free_size(c, g_res_mgr_comp_weak) : 0ull;
                    if (cw_need == 0ull || cw_free >= cw_need) {
                        c->x[0] = req;
                        c->x[1] = nm_ss;
                        c->x[2] = g_res_mgr_comp_weak;
                        c->x[3] = arg3;
                        c->x[4] = cw_dir;
                        c->x[5] = arg5;
                        s_orig(c);
                    }

                    // Stage #3 / W71: if ResMgr_CompWeak is still holding stale boot/weak caches
                    // (Shader/Park_UBER_All.Nin_NX_NVN.szs = 23.15 MiB, Effect/*, Sound/*), evict them
                    // cleanly through ResMgr::clearCache (0x02c8b740) and retry ResMgr_CompWeak once
                    // cw_free meets cw_need (zero extra MEM2!).
                    if (c->x[0] == 0 && g_res_mgr != 0 &&
                        g_res_mgr >= GUEST_LO && g_res_mgr + 0x2420ull <= GUEST_HI &&
                        g_ld64(g_res_mgr + 0x338ull) == g_res_mgr_comp_weak) {
                        // W22: ONLY the compressed .szs weak cache entry may be evicted. The decompressed
                        // "Shader/Park_UBER_All.Nin_NX_NVN" archive backs live shader reflection / UBO member
                        // tables used every frame by Park_UBER materials (trees/weeds) -> never evict it.
                        static const char *const k_boot_weak_names[1] = {
                            "Shader/Park_UBER_All.Nin_NX_NVN.szs",
                        };
                        for (uint32_t k = 0u; k < 1u && c->x[0] == 0; k++) {
                            res_mgr_evict_comp_weak_name(c, g_res_mgr, nm_ss, k_boot_weak_names[k]);
                            if (cw_need > 0ull) cw_free = exp_heap_free_size(c, g_res_mgr_comp_weak);
                            if (cw_need == 0ull || cw_free >= cw_need) {
                                c->x[0] = req;
                                c->x[1] = nm_ss;
                                c->x[2] = g_res_mgr_comp_weak;
                                c->x[3] = arg3;
                                c->x[4] = cw_dir;
                                c->x[5] = arg5;
                                s_orig(c);
                                if (c->x[0] != 0) {
                                    LOG("[heap] CompWeak boot-evict '%s' freed room for '%s' (%lluK)\n",
                                        k_boot_weak_names[k], nm, (unsigned long long)(req >> 10));
                                }
                            }
                        }
                        char prev_cand[96];
                        char prev_cand2[96];
                        prev_cand[0] = '\0';
                        prev_cand2[0] = '\0';
                        for (uint32_t ev = 0u; ev < 512u && c->x[0] == 0; ev++) {
                            char cand[96];
                            if (!res_mgr_find_comp_weak_victim(c, g_res_mgr, nm, prev_cand, cand)) break;
                            // Match Scene boundary CompWeak sweep: ONLY evict Shader/*.szs, Effect/*,
                            // and Sound/* weak caches! Evicting live Rumble/Stage/Param/Bcsv/System
                            // entries via ResMgr::clearCache corrupts ResMgr_CompWeak's mFreeList.
                            if (strncmp(cand, "Shader/", 7) != 0 &&
                                strncmp(cand, "Effect/", 7) != 0 &&
                                strncmp(cand, "Sound/", 6) != 0) {
                                break;
                            }
                            if (prev_cand2[0] && strcmp(cand, prev_cand2) == 0) break; // guard pinned 2-cycle
                            res_mgr_evict_comp_weak_name(c, g_res_mgr, nm_ss, cand);
                            memcpy(prev_cand2, prev_cand, sizeof(prev_cand2));
                            memcpy(prev_cand, cand, sizeof(prev_cand));
                            cw_free = exp_heap_free_size(c, g_res_mgr_comp_weak);
                            if (cw_free >= (cw_need ? cw_need : req)) {
                                c->x[0] = req;
                                c->x[1] = nm_ss;
                                c->x[2] = g_res_mgr_comp_weak;
                                c->x[3] = arg3;
                                c->x[4] = cw_dir;
                                c->x[5] = arg5;
                                s_orig(c);
                                if (c->x[0] != 0) {
                                    LOG("[heap] CompWeak victim-evict '%s' freed room for '%s' (%lluK, n=%u)\n",
                                        cand, nm, (unsigned long long)(req >> 10), (unsigned)(ev + 1u));
                                }
                            }
                        }
                    }

                    // Cross-pool sibling eviction in ResMgr_CompWeak: iterate all 7 tracked ares::HeapMgrs
                    // (ResUnitMgr, StaticResUnitMgr, ForXLinkAsset, UIIconResMgr, AresMemoryMgrSwkb,
                    // AresMemoryMgrLayout, ForEventFlowResource) so any pool can evict stale unused spilled
                    // entries from its siblings via non-blocking tryLock and retry ResMgr_CompWeak!
                    if (c->x[0] == 0) {
                        uint64_t sib_hms[6] = {
                            g_res_unit_ares_hm,
                            g_static_ares_hm,
                            g_for_xlink_ares_hm,
                            g_ui_icon_ares_hm,
                            g_ui_swkb_ares_hm,
                            g_ui_layout_ares_hm
                        };
                        const char *sib_names[6] = {
                            "ResUnitMgr",
                            "StaticResUnitMgr",
                            "ForXLinkAsset",
                            "UIIconResMgr",
                            "AresMemoryMgrSwkb",
                            "AresMemoryMgrLayout"
                        };
                        for (int si = 0; si < 6 && c->x[0] == 0; si++) {
                            uint64_t sib_hm = sib_hms[si];
                            if (sib_hm == 0 || sib_hm == ares_hm) continue;
                            if (sib_hm < GUEST_LO || sib_hm + 0xc0ull > GUEST_HI) continue;
                            uint32_t sib_evicted = 0u;
                            for (uint32_t tries = 0u; tries < 32u && c->x[0] == 0; tries++) {
                                uint32_t before_cnt = g_ld32(sib_hm + 0x68ull);
                                if (before_cnt == 0u) break;
                                if (!ares_hm_evict_unused_once(c, sib_hm, req, true)) break;
                                uint32_t after_cnt = g_ld32(sib_hm + 0x68ull);
                                if (after_cnt < before_cnt) sib_evicted += (before_cnt - after_cnt);
                                if (cw_need > 0ull) cw_free = exp_heap_free_size(c, g_res_mgr_comp_weak);
                                if (cw_need == 0ull || cw_free >= cw_need) {
                                    c->x[0] = req;
                                    c->x[1] = nm_ss;
                                    c->x[2] = g_res_mgr_comp_weak;
                                    c->x[3] = arg3;
                                    c->x[4] = cw_dir;
                                    c->x[5] = arg5;
                                    s_orig(c);
                                    if (c->x[0] != 0) {
                                        LOG("[heap] CompWeak sibling-evict (%s, -%u unused) freed room for '%s' (%lluK)\n",
                                            sib_names[si], (unsigned)sib_evicted, nm, (unsigned long long)(req >> 10));
                                        break;
                                    }
                                }
                                if (c->x[0] == 0 &&
                                    ((is_xlink_asset && sib_hm == g_res_unit_ares_hm) ||
                                     (is_ui_ares && (sib_hm == g_res_unit_ares_hm || sib_hm == g_ui_icon_ares_hm)))) {
                                    c->x[0] = req;
                                    c->x[1] = nm_ss;
                                    c->x[2] = parent;
                                    c->x[3] = arg3;
                                    c->x[4] = arg4;
                                    c->x[5] = arg5;
                                    s_orig(c);
                                    if (c->x[0] != 0) {
                                        LOG("[heap] %s sibling-evict (%s, -%u unused) reclaimed tail for '%s' (%lluK)\n",
                                            pnm, sib_names[si], (unsigned)sib_evicted, nm, (unsigned long long)(req >> 10));
                                        break;
                                    }
                                }
                                if (after_cnt >= before_cnt) break;
                            }
                        }
                    }

                    // W71 / Q5: Post-eviction CompWeak ambient reserve check — enforce full
                    // (k_cw_ambient_reserve + req) headroom so ambient spawns never eat into critical reserve!
                    if (c->x[0] == 0 && is_ambient) {
                        cw_free = exp_heap_free_size(c, g_res_mgr_comp_weak);
                        if (cw_free >= k_cw_ambient_reserve + req) {
                            c->x[0] = req;
                            c->x[1] = nm_ss;
                            c->x[2] = g_res_mgr_comp_weak;
                            c->x[3] = arg3;
                            c->x[4] = cw_dir;
                            c->x[5] = arg5;
                            s_orig(c);
                        } else {
                            cw_ambient_skipped = true;
                        }
                    }
                }
                if (c->x[0] == 0 && is_char_anim && g_res_unit_mgr != 0) {
                    c->x[0] = req;
                    c->x[1] = nm_ss;
                    c->x[2] = g_res_unit_mgr;
                    c->x[3] = arg3;
                    c->x[4] = arg4;
                    c->x[5] = arg5;
                    s_orig(c);
                }
                if (c->x[0] != 0) {
                    s_res_spill++;
                    s_res_spill_bytes += req;
                    if (s_res_spill <= 12u || is_char_anim || (s_res_spill % 25u) == 0u) {
                        LOG("[heap] ResUnit spill #%u '%s' (%lluK, total=%llu.%02lluM -> ResMgr_CompWeak 0x%08llx)\n",
                            (unsigned)s_res_spill, nm, (unsigned long long)(req >> 10),
                            (unsigned long long)(s_res_spill_bytes >> 20),
                            (unsigned long long)((s_res_spill_bytes & 0xFFFFFull) * 100ull >> 20),
                            (unsigned long long)g_res_mgr_comp_weak);
                    }
                }
            }

            // Step 4: Persistent non-CompWeak fallbacks — DECOUPLED from CompWeak's allow_spill /
            // ambient headroom gate so ResUnitMgr models (including shared textures & ambient insects/fish
            // <= 320 KiB) land cleanly in ForXLinkAsset / StaticResUnitMgr tail even when CompWeak is full!
            // 4a. Core island trees/weeds/small-item icons (PltTree*/PltWeed*/UnitIcon*) -> persistent ResUnitMgr.
            if (c->x[0] == 0 && parent == g_static_res_unit_mgr && g_res_unit_mgr != 0 &&
                (strncmp(nm, "Model/PltTree", 13) == 0 || strncmp(nm, "Model/PltWeed", 13) == 0 ||
                 strncmp(nm, "Model/UnitIcon", 14) == 0)) {
                c->x[0] = req;
                c->x[1] = nm_ss;
                c->x[2] = g_res_unit_mgr;
                c->x[3] = arg3;
                c->x[4] = arg4;
                c->x[5] = arg5;
                s_orig(c);
                if (c->x[0] != 0) {
                    LOG("[heap] StaticResUnitMgr tree/weed/icon fallback '%s' (%lluK -> ResUnitMgr 0x%08llx)\n",
                        nm, (unsigned long long)(req >> 10), (unsigned long long)g_res_unit_mgr);
                }
            }

            // 4b. Persistent tail fallback for ResUnitMgr models -> ForXLinkAsset tail (Reverse):
            // non-ambient <= 1 MiB (e.g. FtrPostSimple/FtrCampfire/InsectShareTexture/FishShadowS),
            // ambient insects/fish <= 320 KiB, evicting unused .bars first and keeping >= 3.5 MiB headroom
            // so 3D models never fragment ForXLinkAsset before using StaticResUnitMgr/Layout/UIStageHeap.
            // Cleanly reclaimed via hle_exp_heap_is_include_wrap (0 extra MEM2!).
            uint64_t xlink_tail_max = is_ambient ? (320ull << 10) : (1024ull << 10);
            const uint64_t xlink_min_free = (3584ull << 10);
            if (c->x[0] == 0 && is_res_unit_mgr && !is_world_static &&
                g_for_xlink_asset != 0 && req <= xlink_tail_max) {
                // Evict unused .bars entries first when ForXLinkAsset has < 4 MiB headroom.
                if (g_for_xlink_ares_hm >= GUEST_LO && g_for_xlink_ares_hm + 0xc0ull <= GUEST_HI) {
                    for (int ev = 0; ev < 8; ev++) {
                        if (exp_heap_free_size(c, g_for_xlink_asset) >= (4ull << 20) + req) break;
                        uint32_t before_cnt = g_ld32(g_for_xlink_ares_hm + 0x68ull);
                        if (before_cnt == 0u) break;
                        if (!ares_hm_evict_unused_once(c, g_for_xlink_ares_hm, req, true)) break;
                        if (g_ld32(g_for_xlink_ares_hm + 0x68ull) >= before_cnt) break;
                    }
                }
                for (int ft = 0; ft < 9 && c->x[0] == 0; ft++) {
                    if (ft > 0) {
                        if (!g_for_xlink_ares_hm ||
                            g_for_xlink_ares_hm < GUEST_LO ||
                            g_for_xlink_ares_hm + 0xc0ull > GUEST_HI)
                            break;
                        uint32_t before_cnt = g_ld32(g_for_xlink_ares_hm + 0x68ull);
                        if (before_cnt == 0u) break;
                        if (!ares_hm_evict_unused_once(c, g_for_xlink_ares_hm, req, true))
                            break;
                        if (g_ld32(g_for_xlink_ares_hm + 0x68ull) >= before_cnt)
                            break;
                    }
                    uint64_t xf = exp_heap_free_size(c, g_for_xlink_asset);
                    if (xf < xlink_min_free + req) continue;
                    c->x[0] = req;
                    c->x[1] = nm_ss;
                    c->x[2] = g_for_xlink_asset;
                    c->x[3] = arg3;
                    c->x[4] = 0xFFFFFFFFull; // cHeapDirection_Reverse (-1, tail)
                    c->x[5] = arg5;
                    s_orig(c);
                }
                if (c->x[0] != 0) {
                    LOG("[heap] ResUnitMgr tail fallback '%s' (%lluK -> ForXLinkAsset 0x%08llx)\n",
                        nm, (unsigned long long)(req >> 10), (unsigned long long)g_for_xlink_asset);
                }
            }

            // 4c. Final model/UI-icon tail fallback (<= 1024 KiB, e.g. FtrPostSimple 399K / FishShadow* /
            // Insect* / UIIconResMgr 53K icons) into StaticResUnitMgr tail after evicting unused entries
            // (keeping >= 256 KiB reserve; StaticResUnitMgr is static after MainField load; reclaimed via
            // hle_exp_heap_is_include_wrap).
            const uint64_t static_min_free = (256ull << 10);
            if (c->x[0] == 0 && (is_res_unit_mgr || is_ui_icon_mgr) && !is_world_static &&
                g_static_res_unit_mgr != 0 && req <= (1024ull << 10)) {
                for (int st = 0; st < 9 && c->x[0] == 0; st++) {
                    if (st > 0) {
                        if (!g_static_ares_hm ||
                            g_static_ares_hm < GUEST_LO ||
                            g_static_ares_hm + 0xc0ull > GUEST_HI)
                            break;
                        uint32_t before_cnt = g_ld32(g_static_ares_hm + 0x68ull);
                        if (before_cnt == 0u) break;
                        if (!ares_hm_evict_unused_once(c, g_static_ares_hm, req, true))
                            break;
                        if (g_ld32(g_static_ares_hm + 0x68ull) >= before_cnt)
                            break;
                    }
                    uint64_t sf = exp_heap_free_size(c, g_static_res_unit_mgr);
                    if (sf < static_min_free + req) continue;
                    c->x[0] = req;
                    c->x[1] = nm_ss;
                    c->x[2] = g_static_res_unit_mgr;
                    c->x[3] = arg3;
                    c->x[4] = 0xFFFFFFFFull; // cHeapDirection_Reverse (-1, tail)
                    c->x[5] = arg5;
                    s_orig(c);
                }
                if (c->x[0] != 0) {
                    LOG("[heap] %s tail fallback '%s' (%lluK -> StaticResUnitMgr 0x%08llx)\n",
                        is_ui_icon_mgr ? "UIIconResMgr" : "ResUnitMgr",
                        nm, (unsigned long long)(req >> 10), (unsigned long long)g_static_res_unit_mgr);
                }
            }

            // 4d. Emergency critical non-ambient Model/ & UIIconResMgr tail fallback (<= 640 KiB,
            // covers FldOut* 428-608 KiB + Ftr* + UIIconResMgr icons) into persistent AresMemoryMgrSwkb
            // tail (Reverse) while preserving >= 256 KiB Swkb headroom; reclaimed via hle_exp_heap_is_include_wrap().
            const uint64_t swkb_min_free = (256ull << 10);
            if (c->x[0] == 0 &&
                (is_ui_icon_mgr || (is_res_unit_mgr && strncmp(nm, "Model/", 6) == 0)) &&
                !is_world_static && !is_ambient &&
                g_ares_swkb_heap != 0 && req <= (640ull << 10)) {
                for (int kt = 0; kt < 5 && c->x[0] == 0; kt++) {
                    if (kt > 0) {
                        if (!g_ui_swkb_ares_hm ||
                            g_ui_swkb_ares_hm < GUEST_LO ||
                            g_ui_swkb_ares_hm + 0xc0ull > GUEST_HI)
                            break;
                        uint32_t before_cnt = g_ld32(g_ui_swkb_ares_hm + 0x68ull);
                        if (before_cnt == 0u) break;
                        if (!ares_hm_evict_unused_once(c, g_ui_swkb_ares_hm, req, true))
                            break;
                        if (g_ld32(g_ui_swkb_ares_hm + 0x68ull) >= before_cnt)
                            break;
                    }
                    uint64_t sf = exp_heap_free_size(c, g_ares_swkb_heap);
                    if (sf < swkb_min_free + req) continue;
                    c->x[0] = req;
                    c->x[1] = nm_ss;
                    c->x[2] = g_ares_swkb_heap;
                    c->x[3] = arg3;
                    c->x[4] = 0xFFFFFFFFull; // cHeapDirection_Reverse (-1, tail)
                    c->x[5] = arg5;
                    s_orig(c);
                }
                if (c->x[0] != 0) {
                    LOG("[heap] %s critical tail fallback '%s' (%lluK -> AresMemoryMgrSwkb 0x%08llx)\n",
                        is_ui_icon_mgr ? "UIIconResMgr" : "ResUnitMgr",
                        nm, (unsigned long long)(req >> 10), (unsigned long long)g_ares_swkb_heap);
                }
            }

            // 4e-bis (R2 Fix 1.4: moved AHEAD of UIStageHeap for small <450K non-ambient models & UI icons):
            // Critical non-ambient model / UI-icon tail fallback (<= 1024 KiB) into AresMemoryMgrLayout tail
            // (Reverse) BEFORE touching UIStageHeap, strictly preserving >= 1,792 KiB layout headroom
            // (fits Mailbox Layout/Post 316K + LIconWrappingL 1089K = 1,405K);
            // reclaimed via hle_exp_heap_is_include_wrap() (+0 B MEM2!).
            const uint64_t layout_min_free = (1792ull << 10);
            if (c->x[0] == 0 && (is_res_unit_mgr || is_ui_icon_mgr) && !is_world_static && !is_ambient &&
                g_ares_layout_heap != 0 && req <= (1024ull << 10)) {
                for (int lt = 0; lt < 5 && c->x[0] == 0; lt++) {
                    if (lt > 0) {
                        if (!g_ui_layout_ares_hm ||
                            g_ui_layout_ares_hm < GUEST_LO ||
                            g_ui_layout_ares_hm + 0xc0ull > GUEST_HI)
                            break;
                        uint32_t before_cnt = g_ld32(g_ui_layout_ares_hm + 0x68ull);
                        if (before_cnt == 0u) break;
                        if (!ares_hm_evict_unused_once(c, g_ui_layout_ares_hm, req, true))
                            break;
                        if (g_ld32(g_ui_layout_ares_hm + 0x68ull) >= before_cnt)
                            break;
                    }
                    uint64_t lf = exp_heap_free_size(c, g_ares_layout_heap);
                    if (lf < layout_min_free + req) continue;
                    c->x[0] = req;
                    c->x[1] = nm_ss;
                    c->x[2] = g_ares_layout_heap;
                    c->x[3] = arg3;
                    c->x[4] = 0xFFFFFFFFull; // cHeapDirection_Reverse (-1, tail)
                    c->x[5] = arg5;
                    s_orig(c);
                }
                if (c->x[0] != 0) {
                    LOG("[heap] %s critical tail fallback '%s' (%lluK -> AresMemoryMgrLayout 0x%08llx)\n",
                        is_ui_icon_mgr ? "UIIconResMgr" : "ResUnitMgr",
                        nm, (unsigned long long)(req >> 10), (unsigned long long)g_ares_layout_heap);
                }
            }

            // 4e (R2 Fix 1.4): Emergency Model/, UIIconResMgr & AresMemoryMgrLayout tail fallback into
            // UIStageHeap tail (Reverse) with raised headroom floors to prevent UIStageHeap tail starvation:
            //   - Ambient Insect/FishShadow (<= 320 KiB): preserve >= 13.25 MiB UIStageHeap headroom
            //     (W.10 P1 Fix B: prevents ambient insects from squeezing cSonkatsuResultMain to 12.43 MiB).
            //   - Large critical Model/ (>= 450 KiB): preserve >= 9.0 MiB UIStageHeap headroom.
            //   - Small critical Model/ (< 450 KiB), UIIconResMgr (<= 1 MiB) & AresMemoryMgrLayout (<= 2 MiB):
            //     preserve >= 8.0 MiB headroom.
            // Cleanly reclaimed via hle_exp_heap_is_include_wrap() on unload and pre-drained before
            // UIStageHeap::destroy() (+0 B MEM2!).
            const uint64_t ui_stage_min_free = is_ambient ? (13568ull << 10)
                                             : (!is_ui_icon_mgr && !is_layout_ares && req >= (450ull << 10)) ? (9216ull << 10)
                                             : (8192ull << 10);
            const uint64_t ui_stage_max_req  = is_ambient     ? (320ull << 10)
                                             : is_layout_ares ? (2048ull << 10)
                                             : (1024ull << 10);
            if (c->x[0] == 0 &&
                (is_ui_icon_mgr || is_layout_ares || (is_res_unit_mgr && strncmp(nm, "Model/", 6) == 0)) &&
                !is_world_static && req <= ui_stage_max_req) {
                uint64_t ui_h = (uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE);
                if (ui_h != 0) {
                    loader_atomic_inc_u32(&g_ui_res_fallback_inflight);
                    if ((uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE) == ui_h) {
                        uint64_t uif = exp_heap_free_size(c, ui_h);
                        if (uif >= ui_stage_min_free + req) {
                            c->x[0] = req;
                            c->x[1] = nm_ss;
                            c->x[2] = ui_h;
                            c->x[3] = arg3;
                            c->x[4] = 0xFFFFFFFFull; // cHeapDirection_Reverse (-1, tail)
                            c->x[5] = arg5;
                            s_orig(c);
                        }
                    }
                    loader_atomic_dec_u32(&g_ui_res_fallback_inflight);
                    if (c->x[0] != 0) {
                        LOG("[heap] %s %s tail fallback '%s' (%lluK -> UIStageHeap 0x%08llx)\n",
                            is_ui_icon_mgr ? "UIIconResMgr" : is_layout_ares ? "AresMemoryMgrLayout" : "ResUnitMgr",
                            is_ambient ? "ambient" : "critical",
                            nm, (unsigned long long)(req >> 10), (unsigned long long)ui_h);
                    }
                }
            }

            // 4f. Dedicated SoundResource tail fallback for ForXLinkAsset (.bars) sound banks:
            // SoundResource sits permanently at ~4.37 MiB free inside cSnd. Spilling to its tail
            // (Reverse, preserving >= 512 KiB headroom) guarantees 0 .bars OOM-NULLs so ACNH's
            // ares::ResourceUnit / xlink2::SystemSLink::calc never wedges and silences audio.
            // Last resort for small .bars <= 640 KiB: StaticResUnitMgr tail (>= 512 KiB reserve).
            // Cleanly reclaimed via hle_exp_heap_is_include_wrap() (+0 B MEM2!).
            if (c->x[0] == 0 && is_xlink_asset) {
                uint64_t snd_h = g_sound_resource_heap;
                if (snd_h != 0) {
                    uint64_t snd_free = exp_heap_free_size(c, snd_h);
                    if (snd_free >= (512ull << 10) + req) {
                        c->x[0] = req;
                        c->x[1] = nm_ss;
                        c->x[2] = snd_h;
                        c->x[3] = arg3;
                        c->x[4] = 0xFFFFFFFFull; // cHeapDirection_Reverse (-1, tail)
                        c->x[5] = arg5;
                        s_orig(c);
                        if (c->x[0] != 0) {
                            LOG("[heap] ForXLinkAsset tail fallback '%s' (%lluK -> SoundResource 0x%08llx)\n",
                                nm, (unsigned long long)(req >> 10), (unsigned long long)snd_h);
                        }
                    }
                }
                if (c->x[0] == 0 && g_static_res_unit_mgr != 0 && req <= (640ull << 10)) {
                    const uint64_t bars_static_min_free = (512ull << 10);
                    for (int st = 0; st < 5 && c->x[0] == 0; st++) {
                        if (st > 0) {
                            if (!g_static_ares_hm ||
                                g_static_ares_hm < GUEST_LO ||
                                g_static_ares_hm + 0xc0ull > GUEST_HI)
                                break;
                            uint32_t before_cnt = g_ld32(g_static_ares_hm + 0x68ull);
                            if (before_cnt == 0u) break;
                            if (!ares_hm_evict_unused_once(c, g_static_ares_hm, req, true))
                                break;
                            if (g_ld32(g_static_ares_hm + 0x68ull) >= before_cnt)
                                break;
                        }
                        uint64_t sf = exp_heap_free_size(c, g_static_res_unit_mgr);
                        if (sf < bars_static_min_free + req) continue;
                        c->x[0] = req;
                        c->x[1] = nm_ss;
                        c->x[2] = g_static_res_unit_mgr;
                        c->x[3] = arg3;
                        c->x[4] = 0xFFFFFFFFull; // cHeapDirection_Reverse (-1, tail)
                        c->x[5] = arg5;
                        s_orig(c);
                    }
                    if (c->x[0] != 0) {
                        LOG("[heap] ForXLinkAsset last-resort tail fallback '%s' (%lluK -> StaticResUnitMgr 0x%08llx)\n",
                            nm, (unsigned long long)(req >> 10), (unsigned long long)g_static_res_unit_mgr);
                    }
                }
            }

            // 4g (R4 Fix 2): Dedicated tail fallback for ForEventFlowResource (.bfevfl dialogue/event scripts):
            //   - Primary: SoundResource tail (Reverse, preserving >= 512 KiB headroom -> ~2.2 MiB idle cSnd space).
            //   - Secondary: StaticResUnitMgr tail (>= 256 KiB reserve) -> AresMemoryMgrSwkb tail (>= 256 KiB reserve).
            // Cleanly reclaimed via hle_exp_heap_is_include_wrap() when talk ends (+0 B MEM2!).
            // W.10 H2 #6: Gate strictly on parent == g_for_eventflow_res so EventFlow/* under any
            // other parent heap never spills to a target unrecognized by hle_exp_heap_is_include_wrap().
            if (c->x[0] == 0 && is_eventflow_res &&
                g_for_eventflow_res != 0 && parent == g_for_eventflow_res) {
                uint64_t snd_h = g_sound_resource_heap;
                if (snd_h != 0) {
                    uint64_t snd_free = exp_heap_free_size(c, snd_h);
                    if (snd_free >= (512ull << 10) + req) {
                        c->x[0] = req;
                        c->x[1] = nm_ss;
                        c->x[2] = snd_h;
                        c->x[3] = arg3;
                        c->x[4] = 0xFFFFFFFFull; // cHeapDirection_Reverse (-1, tail)
                        c->x[5] = arg5;
                        s_orig(c);
                        if (c->x[0] != 0) {
                            LOG("[heap] ForEventFlowResource tail fallback '%s' (%lluK -> SoundResource 0x%08llx)\n",
                                nm, (unsigned long long)(req >> 10), (unsigned long long)snd_h);
                        }
                    }
                }
                if (c->x[0] == 0 && g_static_res_unit_mgr != 0) {
                    const uint64_t ev_static_min_free = (256ull << 10);
                    for (int st = 0; st < 5 && c->x[0] == 0; st++) {
                        if (st > 0) {
                            if (!g_static_ares_hm ||
                                g_static_ares_hm < GUEST_LO ||
                                g_static_ares_hm + 0xc0ull > GUEST_HI)
                                break;
                            uint32_t before_cnt = g_ld32(g_static_ares_hm + 0x68ull);
                            if (before_cnt == 0u) break;
                            if (!ares_hm_evict_unused_once(c, g_static_ares_hm, req, true))
                                break;
                            if (g_ld32(g_static_ares_hm + 0x68ull) >= before_cnt)
                                break;
                        }
                        uint64_t sf = exp_heap_free_size(c, g_static_res_unit_mgr);
                        if (sf < ev_static_min_free + req) continue;
                        c->x[0] = req;
                        c->x[1] = nm_ss;
                        c->x[2] = g_static_res_unit_mgr;
                        c->x[3] = arg3;
                        c->x[4] = 0xFFFFFFFFull; // cHeapDirection_Reverse (-1, tail)
                        c->x[5] = arg5;
                        s_orig(c);
                    }
                    if (c->x[0] != 0) {
                        LOG("[heap] ForEventFlowResource tail fallback '%s' (%lluK -> StaticResUnitMgr 0x%08llx)\n",
                            nm, (unsigned long long)(req >> 10), (unsigned long long)g_static_res_unit_mgr);
                    }
                }
                if (c->x[0] == 0 && g_ares_swkb_heap != 0) {
                    const uint64_t ev_swkb_min_free = (256ull << 10);
                    for (int kt = 0; kt < 5 && c->x[0] == 0; kt++) {
                        if (kt > 0) {
                            if (!g_ui_swkb_ares_hm ||
                                g_ui_swkb_ares_hm < GUEST_LO ||
                                g_ui_swkb_ares_hm + 0xc0ull > GUEST_HI)
                                break;
                            uint32_t before_cnt = g_ld32(g_ui_swkb_ares_hm + 0x68ull);
                            if (before_cnt == 0u) break;
                            if (!ares_hm_evict_unused_once(c, g_ui_swkb_ares_hm, req, true))
                                break;
                            if (g_ld32(g_ui_swkb_ares_hm + 0x68ull) >= before_cnt)
                                break;
                        }
                        uint64_t sf = exp_heap_free_size(c, g_ares_swkb_heap);
                        if (sf < ev_swkb_min_free + req) continue;
                        c->x[0] = req;
                        c->x[1] = nm_ss;
                        c->x[2] = g_ares_swkb_heap;
                        c->x[3] = arg3;
                        c->x[4] = 0xFFFFFFFFull; // cHeapDirection_Reverse (-1, tail)
                        c->x[5] = arg5;
                        s_orig(c);
                    }
                    if (c->x[0] != 0) {
                        LOG("[heap] ForEventFlowResource tail fallback '%s' (%lluK -> AresMemoryMgrSwkb 0x%08llx)\n",
                            nm, (unsigned long long)(req >> 10), (unsigned long long)g_ares_swkb_heap);
                    }
                }
            }

            bool intentional_skip = (is_world_static || (is_ambient && (!allow_spill || cw_ambient_skipped)));
            res_intentional_skip  = intentional_skip;
            if (c->x[0] == 0 && !intentional_skip &&
                (strncmp(nm, "Model/", 6) == 0 || is_char_anim || is_ui_ares || is_eventflow_res || req > (1ull << 20))) {
                LOG("[heap] CRITICAL OOM: '%s' (%llu KiB, parent='%s' @0x%08llx, CompWeak=0x%08llx, CharAnimArena=0x%08llx, allow_spill=%d)\n",
                    nm, (unsigned long long)(req >> 10), pnm, (unsigned long long)parent,
                    (unsigned long long)g_res_mgr_comp_weak, (unsigned long long)g_char_anim_arena,
                    allow_spill ? 1 : 0);
                bool is_offline_net = (strncmp(nm, "enl::", 5) == 0 || strncmp(nm, "Net", 3) == 0 ||
                                       strncmp(pnm, "enl::", 5) == 0 || strncmp(pnm, "Net", 3) == 0);
                if (!is_offline_net) {
                    acnh_anomaly_report(FDR_MEM_OOM_CRITICAL, FDR_SEV_ERROR, ANOM_MEM_OOM_CRITICAL,
                                        (uint32_t)lr, (uint32_t)(req >> 10), parent, false);
                }
            }
        }
    }

    if (c->x[0] == 0 && !res_intentional_skip && lr != 0x02c8abdcull && lr != 0x02c8ad08ull) {
        static uint32_t s_oom_null_log = 0u;
        bool is_model_oom = (strncmp(nm, "Model/", 6) == 0);
        if (s_oom_null_log < 40u || is_model_oom) {
            s_oom_null_log++;
            const char *pnm_d = "?";
            if (parent >= GUEST_LO && parent + 0x30ull <= GUEST_HI) {
                uint64_t pnp_d = g_ld64(parent + 0x28ull);
                if (pnp_d >= GUEST_LO && pnp_d < GUEST_HI) pnm_d = (const char *)g_cptr(pnp_d);
            }
            LOG("[heap] OOM-NULL #%u '%s' (%llu KiB, parent='%s' @0x%08llx, lr=0x%08llx)\n",
                (unsigned)s_oom_null_log, nm, (unsigned long long)(req >> 10),
                pnm_d, (unsigned long long)parent, (unsigned long long)lr);
        }
    } else if (c->x[0] == 0 && res_intentional_skip) {
        static uint32_t s_policy_skip_log = 0u;
        if (s_policy_skip_log < 12u) {
            s_policy_skip_log++;
            LOG("[heap] policy-skip #%u '%s' (%llu KiB, ResUnitMgr ambient/static cap)\n",
                (unsigned)s_policy_skip_log, nm, (unsigned long long)(req >> 10));
        }
    }

    if (c->x[0] != 0) {
        if (strcmp(nm, "Scene") == 0) {
            uint64_t new_scene = c->x[0];
            // BUG #5: Notify stage-loading on new Scene creation so building-door
            // transitions that bypass 0x01304f80 switch 3D -> LOAD in 2 frames.
            if (kernel_notify_stage_loading) {
                kernel_notify_stage_loading();
            }
            uint64_t cur_ui_sc = (uint64_t)__atomic_load_n(&g_ui_stage_parent_heap, __ATOMIC_ACQUIRE);
            if (cur_ui_sc != 0 && __atomic_load_n(&g_scene_spill_cnt, __ATOMIC_ACQUIRE) > 0u) {
                static GuestFn s_orig_free_sc = NULL;
                if (!s_orig_free_sc) s_orig_free_sc = dispatch_lookup(0x02985370ull);
                scene_spill_drain_target_heap(c, s_orig_free_sc, cur_ui_sc);
                c->x[0] = new_scene;
            }
            // Sweep retired previous-scene GPU render targets and drain ALL refcnt==0 unused
            // entries across all 4 ares::HeapMgr pools so entering Island / Museum starts clean!
#ifdef __WIIU__
            gx2_tex_sweep_scene_rts();
#endif
            uint32_t dr_res    = ares_hm_drain_unused(c, g_res_unit_ares_hm,      512u);
            uint32_t dr_static = ares_hm_drain_unused(c, g_static_ares_hm,        512u);
            uint32_t dr_xlink  = ares_hm_drain_unused(c, g_for_xlink_ares_hm,     512u);
            uint32_t dr_icon   = ares_hm_drain_unused(c, g_ui_icon_ares_hm,       512u);
            uint32_t dr_swkb   = ares_hm_drain_unused(c, g_ui_swkb_ares_hm,       512u);
            uint32_t dr_layout = ares_hm_drain_unused(c, g_ui_layout_ares_hm,     512u);
            if (dr_res > 0u || dr_static > 0u || dr_xlink > 0u || dr_icon > 0u ||
                dr_swkb > 0u || dr_layout > 0u) {
                LOG("[heap] Scene boundary LRU drain: ResUnitMgr=-%u StaticResUnitMgr=-%u ForXLinkAsset=-%u UIIconResMgr=-%u Swkb=-%u Layout=-%u\n",
                    (unsigned)dr_res, (unsigned)dr_static, (unsigned)dr_xlink, (unsigned)dr_icon,
                    (unsigned)dr_swkb, (unsigned)dr_layout);
            }
            // Also evict stale previous-scene weak caches (Shader/*.szs, Effect/*, Sound/*) from
            // ResMgr_CompWeak at Scene creation so the next scene starts cleanly defragmented.
            if (g_res_mgr != 0 && g_res_mgr_comp_weak != 0 &&
                g_res_mgr >= GUEST_LO && g_res_mgr + 0x2420ull <= GUEST_HI &&
                g_ld64(g_res_mgr + 0x338ull) == g_res_mgr_comp_weak) {
                char prev_c[96];
                char prev_c2[96];
                prev_c[0] = '\0';
                prev_c2[0] = '\0';
                uint32_t cw_ev = 0u;
                for (uint32_t ev = 0u; ev < 128u; ev++) {
                    char cand[96];
                    if (!res_mgr_find_comp_weak_victim(c, g_res_mgr, NULL, prev_c, cand)) break;
                    if (strncmp(cand, "Shader/", 7) != 0 &&
                        strncmp(cand, "Effect/", 7) != 0 &&
                        strncmp(cand, "Sound/", 6) != 0) {
                        break;
                    }
                    if (prev_c2[0] && strcmp(cand, prev_c2) == 0) break;
                    res_mgr_evict_comp_weak_name(c, g_res_mgr, nm_ss, cand);
                    memcpy(prev_c2, prev_c, sizeof(prev_c2));
                    memcpy(prev_c, cand, sizeof(prev_c));
                    cw_ev++;
                }
                if (cw_ev > 0u) {
                    LOG("[heap] Scene boundary CompWeak sweep: evicted %u stale weak entries\n", (unsigned)cw_ev);
                }
            }
            c->x[0] = new_scene;
            // Reset actor-heap & spill tables BEFORE release-publishing the new Scene heap so no
            // concurrent core can observe new_scene and record spills that get wiped by reset!
            actor_heap_reset();
            __atomic_store_n(&g_current_scene_heap, (uint32_t)new_scene, __ATOMIC_RELEASE);
            acnh_clock_tick(ACNH_CLK_PROGRESS);
            (void)loader_check_mem_pressure_ex("scene_create", c);
            c->x[0] = new_scene;
        } else if (strcmp(nm, "StageUI") == 0) {
            __atomic_store_n(&g_ui_stage_heap, (uint32_t)c->x[0], __ATOMIC_RELEASE);
        } else if (strcmp(nm, "UIStageHeap") == 0) {
            __atomic_store_n(&g_ui_stage_parent_heap, (uint32_t)c->x[0], __ATOMIC_RELEASE);
        } else if (lr == 0x01040860ull) {
            actor_heap_register(c->x[0]);
            if (acnh_bot_enabled()) {
                if (strcmp(nm, "Player") == 0) {
                    acnh_bot_on_player_heap(c->x[0]);
                } else if (strcmp(nm, "Npc") == 0) {
                    acnh_bot_on_npc_heap(c->x[0]);
                } else if (acnh_bot_on_actor_heap &&
                           (strcmp(nm, "ObjectWorkbench") == 0 ||
                            strcmp(nm, "ObjectATM") == 0 ||
                            strcmp(nm, "ObjectLostItemBox") == 0)) {
                    acnh_bot_on_actor_heap(nm, c->x[0]);
                }
            }
        } else if (strcmp(nm, "StaticResUnitMgr") == 0) {
            g_static_res_unit_mgr = c->x[0];
        } else if (strcmp(nm, "ResUnitMgr") == 0) {
            g_res_unit_mgr = c->x[0];
        } else if (strcmp(nm, "ForXLinkAsset") == 0) {
            g_for_xlink_asset = c->x[0];
        } else if (strcmp(nm, "SoundResource") == 0) {
            g_sound_resource_heap = c->x[0];
        } else if (strcmp(nm, "XLink::Objects") == 0) {
            g_xlink_objects_heap = c->x[0];
        } else if (strcmp(nm, "UIIconResMgr") == 0) {
            g_ui_icon_res_mgr = c->x[0];
            if (lr == 0x031eabccull && c->x[19] >= GUEST_LO && c->x[19] + 0xc0ull <= GUEST_HI) {
                g_ui_icon_ares_hm = c->x[19];
            }
        } else if (strcmp(nm, "ForEventFlowResource") == 0) {
            g_for_eventflow_res = c->x[0];
            if (lr == 0x031eabccull && c->x[19] >= GUEST_LO && c->x[19] + 0xc0ull <= GUEST_HI) {
                g_for_eventflow_ares_hm = c->x[19];
            }
        } else if (strcmp(nm, "AresMemoryMgrSwkb") == 0) {
            g_ares_swkb_heap = c->x[0];
            if (lr == 0x031eabccull && c->x[19] >= GUEST_LO && c->x[19] + 0xc0ull <= GUEST_HI) {
                g_ui_swkb_ares_hm = c->x[19];
            }
        } else if (strcmp(nm, "AresMemoryMgrSwkbForm") == 0) {
            g_ares_swkb_form_heap = c->x[0];
        } else if (strcmp(nm, "AresMemoryMgrLayout") == 0) {
            g_ares_layout_heap = c->x[0];
            if (lr == 0x031eabccull && c->x[19] >= GUEST_LO && c->x[19] + 0xc0ull <= GUEST_HI) {
                g_ui_layout_ares_hm = c->x[19];
            }
        } else if (strcmp(nm, "ResMgr_CompWeak") == 0) {
            uint64_t comp_weak = c->x[0];
            g_res_mgr_comp_weak = comp_weak;
            bool do_eager_reserve = false;
            if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
            if (g_char_anim_arena == 0 && !g_char_anim_reserving) {
                g_char_anim_reserving = true;
                do_eager_reserve = true;
            }
            if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
            if (do_eager_reserve) {
                // Eagerly reserve a dedicated 12.00 MiB tail arena while ResMgr_CompWeak is 100% empty
                // so Park_UBER_All + weak cache can never fragment CharactorAnimation (11.89 MiB)!
                c->x[0] = 0xc00000ull;
                c->x[1] = nm_ss;
                c->x[2] = comp_weak;
                c->x[3] = 8ull;
                c->x[4] = 0xFFFFFFFFull; // cHeapDirection_Reverse (-1, tail)
                c->x[5] = 1ull; // enableLock=1 (thread-safe across concurrent resource loads)
                s_orig(c);
                uint64_t created = c->x[0];
                if (g_actor_heap_lock) wiiu_mutex_lock(g_actor_heap_lock);
                if (created != 0 && g_char_anim_arena == 0) {
                    g_char_anim_arena = created;
                }
                g_char_anim_reserving = false;
                if (g_actor_heap_lock) wiiu_mutex_unlock(g_actor_heap_lock);
                if (created != 0) {
                    heap_diag_created(created, comp_weak, lr, "CharactorAnimation arena");
                    LOG("[heap] eagerly reserved 12.00 MiB CharactorAnimation arena @0x%08llx in ResMgr_CompWeak\n",
                        (unsigned long long)created);
                }
                c->x[0] = comp_weak;
            }
        }
        if (kernel_notify_ui_loading && nm[0] == 'c' &&
            (strcmp(nm, "cPost") == 0 ||
             strcmp(nm, "cSonkatsuResultMain") == 0 ||
             strcmp(nm, "cMenuRecipe") == 0 ||
             strcmp(nm, "cMenuProfile") == 0 ||
             strcmp(nm, "cPhotoCameraGuide") == 0 ||
             strcmp(nm, "cMap") == 0 ||
             strcmp(nm, "cCatalog") == 0 ||
             strcmp(nm, "cLostList") == 0 ||
             strcmp(nm, "cMenuItem") == 0 ||
             strcmp(nm, "cBestFriend") == 0 ||
             strcmp(nm, "cWorkCraft") == 0 ||
             strcmp(nm, "cMyDesignList") == 0 ||
             strcmp(nm, "cMyDesignEdit") == 0 ||
             strcmp(nm, "cMenuBook") == 0 ||
             strcmp(nm, "cBoard") == 0 ||
             strcmp(nm, "cShopBuy") == 0)) {
            kernel_notify_ui_loading();
        }
        if (strncmp(nm, "PageHolder_", 11) == 0) {
            if (kernel_note_ui_io_activity) kernel_note_ui_io_activity();
            if (lr == 0x02da819cull && kernel_notify_ui_loading) {
                kernel_notify_ui_loading();
            }
        } else if (strncmp(nm, "Layout/", 7) == 0 ||
                   (cur_ui_tc != 0 &&
                    (parent == cur_ui_tc || heap_contains_ptr(cur_ui_tc, parent)) &&
                    strchr(nm, '/') == NULL)) {
            if (kernel_note_ui_io_activity) kernel_note_ui_io_activity();
        }
        if (lr == 0x031eb174ull) {
            acnh_clock_tick(ACNH_CLK_PROGRESS);
        }
        if (req >= (1ull << 20)) {
            track_heap_ptr(c->x[0]);
        }
        heap_diag_created(c->x[0], parent, lr, nm);
#ifdef __WIIU__
        uint64_t new_heap = c->x[0];
        if (new_heap >= GUEST_LO && new_heap + 0x40ull <= GUEST_HI) {
            uint64_t h_start = g_ld64(new_heap + 0x30ull);
            uint64_t h_size  = g_ld64(new_heap + 0x38ull);
            if (h_start >= GUEST_LO && h_size > 0ull && h_size <= (GUEST_HI - h_start)) {
                gx2_guest_mark_dirty(h_start, h_size);
            }
        }
#endif
    }
}

static WiiuMutex *g_ares_lifecycle_lock = NULL;
typedef struct {
    uint64_t hm;
    uint32_t inflight;
    bool     finalizing;
} AresLifecycleEntry;
#define ARES_LC_MAX 64u
static AresLifecycleEntry s_ares_lc[ARES_LC_MAX];

static void hle_ares_heap_mgr_finalize_safe(Cpu *c) {
    // Replaces ares::HeapMgr::finalize (0x031ea980):
    // Skips the lockless debug-only leak-dump loop (0x031ea9b8..0x031eaa00) that walked
    // mHeap->mChildren without holding mHeap->mCS to snprintf a discarded Japanese string
    // ("UseListサイズ = %d個"), which spun forever on RD8 0x00000008 when another core
    // concurrently unlinked a child heap (e.g. MsgAResExtra Message/String_USen.sarc!).
    uint64_t self = c->x[0];
    if (self < GUEST_LO || self + 0x110ull > GUEST_HI) return;
    if (g_ld64(self + 0x20ull) == 0ull) return;

    g_st8(self + 0x109ull, (uint8_t)(g_ld8(self + 0x109ull) & ~1u));
    uint64_t gptr = g_ld64(0x04331f48ull);
    if (gptr >= GUEST_LO && gptr + 8ull <= GUEST_HI && g_ld64(gptr) != 0ull) {
        uint8_t f108 = g_ld8(self + 0x108ull);
        if (f108 & 1u) g_st8(self + 0x108ull, (uint8_t)(f108 & ~1u));
    }

    uint64_t rsys_ptr = g_ld64(0x042d3d50ull);
    uint64_t rsys = (rsys_ptr >= GUEST_LO && rsys_ptr + 8ull <= GUEST_HI) ? g_ld64(rsys_ptr) : 0ull;
    if (rsys >= GUEST_LO && rsys < GUEST_HI) {
        c->x[0] = rsys;
        c->x[1] = self;
        guest_call(c, 0x031f4e00ull);
    }

    if (g_ld64(self + 0x20ull) == 0ull) return;

    uint64_t saved_sp = c->sp;
    uint64_t slot_ga  = (saved_sp - 0x20ull) & ~0xFull;
    c->sp = slot_ga;

    c->x[0] = self + 0x70ull;
    guest_call(c, 0x029a25a0ull); // sead::CriticalSection::lock

    uint64_t sent = self + 0x40ull;
    uint64_t node = g_ld64(self + 0x48ull);
    int64_t  noff = (int64_t)(int32_t)g_ld32(self + 0x54ull);
    uint32_t guard = 0u;
    while (node != sent && node >= GUEST_LO && node + 0x10ull <= GUEST_HI && guard++ < 4096u) {
        uint64_t next_node = g_ld64(node + 8ull);
        uint64_t elem = (uint64_t)((int64_t)node - noff);
        rsys = (rsys_ptr >= GUEST_LO && rsys_ptr + 8ull <= GUEST_HI) ? g_ld64(rsys_ptr) : 0ull;
        if (rsys >= GUEST_LO && rsys < GUEST_HI && elem >= GUEST_LO && elem < GUEST_HI) {
            g_st64(slot_ga, elem);
            c->x[0] = rsys;
            c->x[1] = elem;
            guest_call(c, 0x031f3100ull);
            rsys = g_ld64(rsys_ptr);
            c->x[0] = rsys;
            c->x[1] = slot_ga;
            c->x[2] = 1ull;
            c->x[3] = 0ull;
            guest_call(c, 0x031f3310ull);
        }
        node = next_node;
    }

    c->x[0] = self + 0x70ull;
    guest_call(c, 0x029a25c0ull); // sead::CriticalSection::unlock
    c->sp = saved_sp;

    // Close TOCTOU UAF vs ares::ResourceSystem::releaseUnitHeap (0x031f3cd0):
    // 1. Mark `self` as finalizing under g_ares_lifecycle_lock so no new worker enters releaseUnitHeap.
    // 2. Wait (bounded up to 250 ms) until all in-flight releaseUnitHeap calls drain AND mUseList.mCount == 0.
    // 3. Clear [self+0x20] = 0 BEFORE invoking mHeap's destructor vt[+0x20](h).
    int lc_idx = -1;
    bool already_finalizing = false;
    uint32_t cur_inflight = 0u;
    if (g_ares_lifecycle_lock) wiiu_mutex_lock(g_ares_lifecycle_lock);
    for (uint32_t i = 0u; i < ARES_LC_MAX; i++) {
        if (s_ares_lc[i].hm == self) {
            lc_idx = (int)i;
            break;
        }
    }
    if (lc_idx < 0) {
        for (uint32_t i = 0u; i < ARES_LC_MAX; i++) {
            if (s_ares_lc[i].hm == 0ull) {
                lc_idx = (int)i;
                s_ares_lc[i].hm = self;
                s_ares_lc[i].inflight = 0u;
                s_ares_lc[i].finalizing = false;
                break;
            }
        }
    }
    if (lc_idx >= 0) {
        if (s_ares_lc[lc_idx].finalizing) {
            already_finalizing = true;
        } else {
            s_ares_lc[lc_idx].finalizing = true;
            cur_inflight = s_ares_lc[lc_idx].inflight;
        }
    }
    if (g_ares_lifecycle_lock) wiiu_mutex_unlock(g_ares_lifecycle_lock);
    if (already_finalizing) return;

    {
        uint64_t hchk = g_ld64(self + 0x20ull);
        bool has_use = (hchk >= GUEST_LO && hchk + 0x104ull <= GUEST_HI && g_ld32(hchk + 0x100ull) != 0u);
        if (cur_inflight != 0u || has_use) {
            uint64_t t0 = wiiu_time_ns();
            kernel_block_begin();
            for (;;) {
                if (lc_idx >= 0) {
                    if (g_ares_lifecycle_lock) wiiu_mutex_lock(g_ares_lifecycle_lock);
                    cur_inflight = (s_ares_lc[lc_idx].hm == self) ? s_ares_lc[lc_idx].inflight : 0u;
                    if (g_ares_lifecycle_lock) wiiu_mutex_unlock(g_ares_lifecycle_lock);
                } else {
                    cur_inflight = 0u;
                }
                uint64_t hnow = g_ld64(self + 0x20ull);
                bool use_busy = (hnow >= GUEST_LO && hnow + 0x104ull <= GUEST_HI && g_ld32(hnow + 0x100ull) != 0u);
                if (cur_inflight == 0u && !use_busy) break;
                if (wiiu_time_ns() - t0 >= 250000000ull) break;
                wiiu_sleep_ns(100000ull);
            }
            kernel_sched_point();
        }
    }

    uint64_t h = g_ld64(self + 0x20ull);
    if (h >= GUEST_LO && h + 8ull <= GUEST_HI) {
        uint64_t vt = g_ld64(h);
        uint64_t fn = (vt >= GUEST_LO && vt + 0x28ull <= GUEST_HI) ? g_ld64(vt + 0x20ull) : 0ull;
        g_st64(self + 0x20ull, 0ull);
        if (self == g_res_unit_ares_hm)  g_res_unit_ares_hm  = 0;
        if (self == g_static_ares_hm)    g_static_ares_hm    = 0;
        if (self == g_for_xlink_ares_hm) g_for_xlink_ares_hm = 0;
        if (self == g_ui_icon_ares_hm)   g_ui_icon_ares_hm   = 0;
        if (self == g_ui_swkb_ares_hm)   g_ui_swkb_ares_hm   = 0;
        if (self == g_ui_layout_ares_hm) g_ui_layout_ares_hm = 0;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        // Destructor fn lives in main .text (0x01000000..0x03212000 < GUEST_LO=0x03200000):
        // validate via dispatch_lookup() instead of [GUEST_LO, GUEST_HI) so mHeap is actually destroyed!
        if (fn != 0ull && dispatch_lookup(fn) != NULL) {
            c->x[0] = h;
            guest_call(c, fn);
        }
        rt_bump_heap_destroy_epoch();
        rt_bump_scene_destroy_epoch();
    }

    if (lc_idx >= 0) {
        if (g_ares_lifecycle_lock) wiiu_mutex_lock(g_ares_lifecycle_lock);
        if (s_ares_lc[lc_idx].hm == self) {
            s_ares_lc[lc_idx].finalizing = false;
            if (s_ares_lc[lc_idx].inflight == 0u) {
                s_ares_lc[lc_idx].hm = 0ull;
            }
        }
        if (g_ares_lifecycle_lock) wiiu_mutex_unlock(g_ares_lifecycle_lock);
    }
}

static void hle_ares_release_unit_heap_guard(Cpu *c) {
    // Lifecycle-synchronized guard on ares::ResourceSystem::releaseUnitHeap (0x031f3cd0):
    // if heapMgr (x3) is finalizing or already cleared its mHeap ([x3+0x20] == NULL), return 0 cleanly
    // instead of racing with mHeap destruction or dereferencing NULL->vtable[+0x88] (isInclude).
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x031f3cd0ull);
    uint64_t hm = c->x[3];
    if (hm >= GUEST_LO && hm + 0x28ull <= GUEST_HI) {
        int lc_idx = -1;
        bool abort_release = false;
        if (g_ares_lifecycle_lock) wiiu_mutex_lock(g_ares_lifecycle_lock);
        for (uint32_t i = 0u; i < ARES_LC_MAX; i++) {
            if (s_ares_lc[i].hm == hm) {
                lc_idx = (int)i;
                break;
            }
        }
        if ((lc_idx >= 0 && s_ares_lc[lc_idx].finalizing) || g_ld64(hm + 0x20ull) == 0ull) {
            abort_release = true;
        } else {
            if (lc_idx < 0) {
                for (uint32_t i = 0u; i < ARES_LC_MAX; i++) {
                    if (s_ares_lc[i].hm == 0ull) {
                        lc_idx = (int)i;
                        s_ares_lc[i].hm = hm;
                        s_ares_lc[i].inflight = 0u;
                        s_ares_lc[i].finalizing = false;
                        break;
                    }
                }
            }
            if (lc_idx >= 0) s_ares_lc[lc_idx].inflight++;
        }
        if (g_ares_lifecycle_lock) wiiu_mutex_unlock(g_ares_lifecycle_lock);

        if (abort_release) {
            uint64_t ph = c->x[1];
            if (ph >= GUEST_LO && ph + 8ull <= GUEST_HI) g_st64(ph, 0ull);
            c->x[0] = 0ull;
            return;
        }
        if (s_orig) s_orig(c);
        if (lc_idx >= 0) {
            if (g_ares_lifecycle_lock) wiiu_mutex_lock(g_ares_lifecycle_lock);
            if (s_ares_lc[lc_idx].hm == hm && s_ares_lc[lc_idx].inflight > 0u) {
                s_ares_lc[lc_idx].inflight--;
                if (s_ares_lc[lc_idx].inflight == 0u && !s_ares_lc[lc_idx].finalizing) {
                    s_ares_lc[lc_idx].hm = 0ull;
                }
            }
            if (g_ares_lifecycle_lock) wiiu_mutex_unlock(g_ares_lifecycle_lock);
        }
        return;
    }
    if (s_orig) s_orig(c);
}

static void hle_ares_defrag_skip(Cpu *c) {
    // Skip ares in-place ExpHeap defragmentation (f_31eb900) which crashes when sorting
    // NULL-mHeap OOM'd units or spilled ResMgr_CompWeak blocks; still invoke start/end callbacks.
    uint64_t self = c->x[0];
    guest_call(c, 0x0320e420ull);
    uint64_t cb = (self >= GUEST_LO && self + 0x130ull <= GUEST_HI) ? g_ld64(self + 0x128ull) : 0ull;
    if (cb >= GUEST_LO && cb < GUEST_HI) {
        c->x[0] = cb;
        guest_call(c, 0x031ea360ull);
        if (c->x[0] != 0) {
            if (self + 0x484ull <= GUEST_HI) g_st32(self + 0x480ull, 0u);
            c->x[0] = cb;
            guest_call(c, 0x031ea370ull);
        }
    }
    c->x[0] = 1ull;
}

static void hle_ares_mem_watchdog_ok(Cpu *c) {
    // ares::HeapMgr::isShortage (0x031ead60) & isFragmented (0x031ead70) — ONLY called by
    // f_10b3c90 to trigger ReserveMemErrorReenter (TownNewsReserve -> Demo_PublicAnnouncement
    // reboot loop) when ResUnitMgr free space is below Switch-sized 4 GiB RAM thresholds.
    // Normal LRU eviction (f_31eb230) is completely independent and remains fully active.
    c->x[0] = 0ull;
}

static void hle_actor_as_anim_guard(Cpu *c) {
    // Guard f_1046b40 (Actor AS animation lookup -> f_26623f0) against NULL animation slot array
    // when a low-priority ambient actor (e.g. InsectFieldActor) skipped model load under tight Wii U RAM.
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x01046b40ull);
    uint64_t self = c->x[0];
    if (self >= GUEST_LO && self + 0x898ull <= GUEST_HI) {
        uint64_t as_obj = g_ld64(self + 0x890ull);
        if (as_obj >= GUEST_LO && as_obj + 0x88ull <= GUEST_HI) {
            if (g_ld64(as_obj + 0x80ull) < GUEST_LO) {
                c->x[0] = 0ull;
                return;
            }
        }
    }
    s_orig(c);
}

static void hle_actor_load_guard(Cpu *c) {
    // Defense-in-depth guard on ActorMgr::loadJob (0x01049570 -> Actor::load 0x010287a0 ->
    // ActorComponent::load 0x01032130 / 0x01032180 / 0x010321c0):
    // Validate arg (x1), actor = *(uint64_t*)arg, mHeap (+0x240), component list offset
    // (actor+0xbc), and every component node/vtable/slots (+0x40,+0x48,+0x50) in
    // [actor+0xb0 .. actor+0xa8] so a corrupt/freed component can never indirect-branch to 0x0.
    // Note: 0x01049570 always returns w0=1 (job handled) even when actor==NULL.
    static GuestFn s_orig = NULL;
    static volatile uint32_t s_bad_cnt = 0u;
    if (!s_orig) s_orig = dispatch_lookup(0x01049570ull);
    if (!s_orig) {
        c->x[0] = 1ull;
        return;
    }
    uint64_t guest_hi = (g_guest_arena_size > 0u && GUEST_LO + (uint64_t)g_guest_arena_size < GUEST_HI)
                      ? (GUEST_LO + (uint64_t)g_guest_arena_size)
                      : GUEST_HI;
    uint64_t arg = c->x[1];
    if (arg < GUEST_LO || arg + 8ull > guest_hi || (arg & 7ull) != 0ull) {
        uint32_t n = loader_atomic_inc_u32(&s_bad_cnt);
        if (n <= 32u) {
            LOG("[actor-guard] bad arg=0x%08llx lr=0x%08llx (#%u)\n",
                (unsigned long long)arg, (unsigned long long)c->x[30], (unsigned)n);
        }
        c->x[0] = 1ull;
        return;
    }
    uint64_t actor = g_ld64(arg);
    if (actor == 0ull) {
        c->x[0] = 1ull;
        return;
    }
    if (actor < GUEST_LO || actor + 0x250ull > guest_hi || (actor & 7ull) != 0ull) {
        uint32_t n = loader_atomic_inc_u32(&s_bad_cnt);
        if (n <= 32u) {
            LOG("[actor-guard] bad actor=0x%08llx arg=0x%08llx lr=0x%08llx (#%u)\n",
                (unsigned long long)actor, (unsigned long long)arg,
                (unsigned long long)c->x[30], (unsigned)n);
        }
        c->x[0] = 1ull;
        return;
    }
    uint64_t mheap = g_ld64(actor + 0x240ull);
    if (mheap != 0ull && (mheap < GUEST_LO || mheap + 0x40ull > guest_hi || (mheap & 7ull) != 0ull)) {
        uint32_t n = loader_atomic_inc_u32(&s_bad_cnt);
        if (n <= 32u) {
            LOG("[actor-guard] bad mHeap=0x%08llx actor=0x%08llx lr=0x%08llx (#%u)\n",
                (unsigned long long)mheap, (unsigned long long)actor,
                (unsigned long long)c->x[30], (unsigned)n);
        }
        c->x[0] = 1ull;
        return;
    }
    if (g_ld32(actor + 0x150ull) != 1u) {
        uint64_t sentinel = actor + 0xa8ull;
        uint64_t node     = g_ld64(actor + 0xb0ull);
        if (node != sentinel) {
            uint32_t off = g_ld32(actor + 0xbcull);
            if (off < 8u || off > 0x1000u || (off & 7u) != 0u) {
                uint32_t n = loader_atomic_inc_u32(&s_bad_cnt);
                if (n <= 32u) {
                    LOG("[actor-guard] bad comp_off=0x%x actor=0x%08llx lr=0x%08llx (#%u)\n",
                        (unsigned)off, (unsigned long long)actor,
                        (unsigned long long)c->x[30], (unsigned)n);
                }
                c->x[0] = 1ull;
                return;
            }
            uint64_t off_u = (uint64_t)off;
            uint32_t steps = 0u;
            while (node != sentinel) {
                if (steps >= 256u ||
                    node < GUEST_LO + off_u || node + 0x10ull > guest_hi || (node & 7ull) != 0ull) {
                    uint32_t n = loader_atomic_inc_u32(&s_bad_cnt);
                    if (n <= 32u) {
                        LOG("[actor-guard] bad list node=0x%08llx step=%u actor=0x%08llx off=0x%x (#%u)\n",
                            (unsigned long long)node, (unsigned)steps, (unsigned long long)actor,
                            (unsigned)off, (unsigned)n);
                    }
                    c->x[0] = 1ull;
                    return;
                }
                uint64_t comp = node - off_u;
                if (comp < GUEST_LO || comp + 0x58ull > guest_hi || (comp & 7ull) != 0ull) {
                    uint32_t n = loader_atomic_inc_u32(&s_bad_cnt);
                    if (n <= 32u) {
                        LOG("[actor-guard] bad comp=0x%08llx node=0x%08llx step=%u actor=0x%08llx off=0x%x (#%u)\n",
                            (unsigned long long)comp, (unsigned long long)node, (unsigned)steps,
                            (unsigned long long)actor, (unsigned)off, (unsigned)n);
                    }
                    c->x[0] = 1ull;
                    return;
                }
                uint64_t vt = g_ld64(comp);
                if (vt < 0x0401c000ull || vt + 0x58ull > 0x0433e000ull || (vt & 7ull) != 0ull) {
                    uint32_t n = loader_atomic_inc_u32(&s_bad_cnt);
                    if (n <= 32u) {
                        LOG("[actor-guard] bad comp vt=0x%08llx comp=0x%08llx step=%u actor=0x%08llx (#%u)\n",
                            (unsigned long long)vt, (unsigned long long)comp, (unsigned)steps,
                            (unsigned long long)actor, (unsigned)n);
                    }
                    c->x[0] = 1ull;
                    return;
                }
                uint64_t fn40 = g_ld64(vt + 0x40ull);
                uint64_t fn48 = g_ld64(vt + 0x48ull);
                uint64_t fn50 = g_ld64(vt + 0x50ull);
                if (fn40 == 0ull || dispatch_lookup(fn40) == NULL ||
                    fn48 == 0ull || dispatch_lookup(fn48) == NULL ||
                    fn50 == 0ull || dispatch_lookup(fn50) == NULL) {
                    uint32_t n = loader_atomic_inc_u32(&s_bad_cnt);
                    if (n <= 32u) {
                        LOG("[actor-guard] bad comp fn=(0x%08llx,0x%08llx,0x%08llx) vt=0x%08llx comp=0x%08llx step=%u actor=0x%08llx (#%u)\n",
                            (unsigned long long)fn40, (unsigned long long)fn48, (unsigned long long)fn50,
                            (unsigned long long)vt, (unsigned long long)comp,
                            (unsigned)steps, (unsigned long long)actor, (unsigned)n);
                    }
                    c->x[0] = 1ull;
                    return;
                }
                node = g_ld64(node + 8ull);
                steps++;
            }
        }
    }
    s_orig(c);
    if (__builtin_expect(g_ld32(actor + 0x150ull) == 3u, 0)) {
        static uint32_t s_stall_actor = 0u;
        static uint32_t s_stall_cnt   = 0u;
        uint32_t actor32 = (uint32_t)actor;
        uint32_t prev = __atomic_load_n(&s_stall_actor, __ATOMIC_RELAXED);
        if (prev == actor32) {
            uint32_t sc = __atomic_load_n(&s_stall_cnt, __ATOMIC_RELAXED) + 1u;
            __atomic_store_n(&s_stall_cnt, sc, __ATOMIC_RELAXED);
            if (__builtin_expect(sc == 25000u || sc == 100000u, 0)) {
                char hname[48];
                hname[0] = '\0';
                if (mheap >= GUEST_LO && mheap + 0x38ull <= guest_hi) {
                    uint64_t np = g_ld64(mheap + 0x28ull);
                    if (np >= GUEST_LO && np + 48ull <= guest_hi) {
                        for (int k = 0; k < 47; k++) {
                            char ch = (char)g_ld8(np + (uint64_t)k);
                            hname[k] = ch;
                            if (!ch) break;
                        }
                        hname[47] = '\0';
                    }
                }
                uint64_t avt = g_ld64(actor);
                LOG("[actor-stall] actor=0x%08llx heap='%s' vt=0x%08llx flags=0x%x retries=%u\n",
                    (unsigned long long)actor, hname, (unsigned long long)avt,
                    (unsigned)g_ld32(actor + 0x248ull), (unsigned)sc);
                uint64_t sent = actor + 0xa8ull;
                uint64_t nd   = g_ld64(actor + 0xb0ull);
                uint32_t off2 = g_ld32(actor + 0xbcull);
                for (uint32_t k = 0u; nd != sent && k < 64u && off2 >= 8u && off2 <= 0x1000u; k++) {
                    if (nd < GUEST_LO + off2 || nd + 0x10ull > guest_hi) break;
                    uint64_t cp = nd - (uint64_t)off2;
                    uint32_t cst = g_ld32(cp + 0x50ull);
                    if (cst != 4u) {
                        uint64_t cvt = g_ld64(cp);
                        uint64_t f40 = (cvt >= 0x0401c000ull && cvt + 0x48ull <= 0x0433e000ull) ? g_ld64(cvt + 0x40ull) : 0ull;
                        LOG("[actor-stall]   comp[%u]=0x%08llx st=%u vt=0x%08llx fn40=0x%08llx\n",
                            (unsigned)k, (unsigned long long)cp, (unsigned)cst,
                            (unsigned long long)cvt, (unsigned long long)f40);
                    }
                    nd = g_ld64(nd + 8ull);
                }
            }
        } else {
            __atomic_store_n(&s_stall_actor, actor32, __ATOMIC_RELAXED);
            __atomic_store_n(&s_stall_cnt, 1u, __ATOMIC_RELAXED);
        }
    }
}

static void hle_exp_heap_try_create_wrap_00(Cpu *c) {
    c->x[5] = (uint32_t)((uint32_t)c->x[5] & 0x1ull);
    hle_exp_heap_try_create_wrap(c);
}

static void hle_std_alloc_heap_try_create_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02983340ull);
    uint64_t req   = c->x[0];
    uint64_t nm_ss = c->x[1];
    if (req > (32ull << 20) && nm_ss >= GUEST_LO && nm_ss + 16ull <= GUEST_HI) {
        uint64_t sp = g_ld64(nm_ss + 8ull);
        if (sp >= GUEST_LO && sp + 27ull <= GUEST_HI) {
            const char *nm = (const char *)g_cptr(sp);
            if (strncmp(nm, "AllocFromNotSeadThreadHeap", 27) == 0) {
                // Return NULL directly without calling Scene::tryAlloc(240 MiB):
                // 1) Avoids noisy 240 MiB OOM-NULL on Scene heap.
                // 2) Keeps mNotSeadThreadHeap == NULL so MoviePlayer::initializeAllocator
                //    (0x017317f0) falls back to current root/Scene heap instead of failing
                //    with error 0x1002 on an undersized 256 KiB StandardAllocatorHeap!
                static uint32_t s_logged = 0u;
                if (__atomic_exchange_n(&s_logged, 1u, __ATOMIC_RELAXED) == 0u) {
                    LOG("[heap] skipping 240 MiB '%s' (returning NULL -> MoviePlayer falls back to main heap; h264.rpl handles decode)\n",
                        nm);
                }
                c->x[0] = 0ull;
                return;
            }
        }
    }
    if (s_orig) s_orig(c);
}

static void hle_eventflow_request_diag(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x01465450ull);
    uint64_t lr = c->x[30];
    uint64_t req_p = c->x[1];
    const char *ev_nm = "?";
    const char *ent_nm = "";
    if (req_p >= GUEST_LO && req_p + 0x20ull <= GUEST_HI) {
        uint64_t sp = g_ld64(req_p + 8ull);
        if (sp >= GUEST_LO && sp < GUEST_HI) ev_nm = (const char *)g_cptr(sp);
        uint64_t ep = g_ld64(req_p + 0x18ull);
        if (ep >= GUEST_LO && ep < GUEST_HI) ent_nm = (const char *)g_cptr(ep);
    }
    if (acnh_bot_enabled()) {
        LOG("[bot-ev-detail] ev='%s' entry='%s' lr=0x%08llx\n",
            ev_nm, ent_nm, (unsigned long long)lr);
        acnh_bot_on_eventflow(ev_nm);
    }
    s_orig(c);
    if (!acnh_bot_enabled()) {
        static uint32_t s_ev_log = 0u;
        if (s_ev_log < 30u) {
            s_ev_log++;
            LOG("[evflow] 0x1465450('%s' entry='%s', lr=0x%08llx) -> ret=%llu\n",
                ev_nm, ent_nm, (unsigned long long)lr, (unsigned long long)(c->x[0] & 0xFFull));
        }
    }
}

static void hle_bot_change_stage_diag(Cpu *c) {
    static GuestFn s_orig = NULL;
    static char s_last_tgt[64] = "";
    static uint32_t s_stage_log = 0u;
    if (!s_orig) s_orig = dispatch_lookup(0x01304f80ull);
    uint64_t self = c->x[0];
    const char *tgt = "?";
    if (self >= GUEST_LO && self + 0xf0ull <= GUEST_HI) {
        uint64_t sp = g_ld64(self + 0xe0ull);
        if (sp >= GUEST_LO && sp < GUEST_HI) tgt = (const char *)g_cptr(sp);
    }
    // BUG #5: Fire stage-loading hint on every 0x01304f80 call (including same-stage
    // re-entry where s_last_tgt == tgt), while keeping the [stage] log line deduped.
    if (kernel_notify_stage_loading) kernel_notify_stage_loading();
    if (strcmp(s_last_tgt, tgt) != 0) {
        snprintf(s_last_tgt, sizeof(s_last_tgt), "%s", tgt);
        if (strcmp(tgt, "cTitle") == 0 ||
            strcmp(tgt, "cMainField") == 0 ||
            strcmp(tgt, "cMainFieldPlayerHouse") == 0) {
            wiiu_mem2_movie_set_h264_reserved(false);
        } else if (strcmp(tgt, "cDeparture") == 0 ||
                   strcmp(tgt, "cDateCheck") == 0 ||
                   strcmp(tgt, "cOpeningMovie") == 0) {
            wiiu_mem2_movie_set_h264_reserved(true);
        }
        acnh_bot_on_stage_change(tgt);
        if (acnh_bot_enabled() || s_stage_log < 15u) {
            s_stage_log++;
            LOG("[stage] RequestChangeStage TargetStage='%s' (phase=%s)\n",
                tgt, acnh_bot_phase_name());
        }
    }
    s_orig(c);
}

static void hle_bot_res_load_ev_diag(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x031ed6d0ull);
    uint64_t ss = c->x[1];
    const char *ev_path = NULL;
    if (ss >= GUEST_LO && ss + 16ull <= GUEST_HI) {
        uint64_t sp = g_ld64(ss + 8ull);
        if (sp >= GUEST_LO && sp + 12ull <= GUEST_HI) {
            const char *p = (const char *)g_cptr(sp);
            if (strncmp(p, "EventFlow/", 10) == 0) {
                ev_path = p;
                if (acnh_bot_enabled()) acnh_bot_on_eventflow(p + 10);
            }
        }
    }
    s_orig(c);
    if (ev_path) {
        static uint32_t s_ev_res_log = 0u;
        if (s_ev_res_log < 25u) {
            s_ev_res_log++;
            LOG("[evflow-res] load '%s' -> ret=0x%08llx\n",
                ev_path, (unsigned long long)c->x[0]);
        }
    }
}

static void hle_xlink_ev_poll_diag(Cpu *c) {
    static GuestFn s_orig = NULL;
    static uint32_t s_cnt = 0;
    static uint32_t s_last_ret = 0xFFFFFFFFu;
    if (!s_orig) s_orig = dispatch_lookup(0x0265ff60ull);
    s_orig(c);
    uint32_t ret = (uint32_t)(c->x[0] & 0xFFu);
    uint32_t n = ++s_cnt;
    if (ret != s_last_ret || n <= 6u || (n <= 600u && (n % 120u) == 0u)) {
        s_last_ret = ret;
        uint64_t snd_slot = g_ld64(0x042d3cb8ull);
        uint64_t snd_mgr  = (snd_slot >= GUEST_LO && snd_slot + 8ull <= GUEST_HI) ? g_ld64(snd_slot) : 0ull;
        uint64_t res_ptr = 0, ldr_obj = 0, obj_res = 0;
        uint32_t ldr_f = 0, ldr_w = 0, obj_f = 0, pend = 0;
        if (snd_mgr >= GUEST_LO && snd_mgr + 0x2860ull <= GUEST_HI) {
            uint64_t sev = snd_mgr + 0x2770ull;
            res_ptr = g_ld64(sev + 0x40ull);
            ldr_f   = g_ld8(sev + 0x10ull);
            ldr_w   = g_ld32(sev + 0x28ull);
            ldr_obj = g_ld64(sev + 0x18ull);
            pend    = g_ld32(sev + 0xe0ull);
            if (ldr_obj >= GUEST_LO && ldr_obj + 0x30ull <= GUEST_HI) {
                obj_f   = g_ld8(ldr_obj + 0x18ull);
                obj_res = g_ld64(ldr_obj + 0x28ull);
            }
        }
        LOG("[evflow] xlink_poll #%u -> ret=%u (sev: res=0x%08llx lf=0x%x lw=%u obj=0x%08llx of=0x%x ores=0x%08llx pend=%u)\n",
            n, (unsigned)ret, (unsigned long long)res_ptr, (unsigned)ldr_f, (unsigned)ldr_w,
            (unsigned long long)ldr_obj, (unsigned)obj_f, (unsigned long long)obj_res, (unsigned)pend);
    }
}

static void hle_evflow_res_poll_diag(Cpu *c) {
    static GuestFn s_orig = NULL;
    static uint32_t s_cnt = 0;
    static uint32_t s_last_ret = 0xFFFFFFFFu;
    if (!s_orig) s_orig = dispatch_lookup(0x014661e0ull);
    uint64_t self = c->x[0];
    s_orig(c);
    uint32_t ret = (uint32_t)(c->x[0] & 0xFFu);
    uint32_t n = ++s_cnt;
    if (ret != s_last_ret || n <= 6u || (n <= 600u && (n % 120u) == 0u)) {
        s_last_ret = ret;
        uint32_t nres = (self >= GUEST_LO && self + 0x1c50ull <= GUEST_HI) ? g_ld32(self + 0x1c48ull) : 0xFFFFu;
        LOG("[evflow] res_poll #%u -> ret=%u (nres=%u)\n", n, (unsigned)ret, (unsigned)nres);
    }
}

static void hle_evflow_mgr_calc_diag(Cpu *c) {
    static GuestFn s_orig = NULL;
    static uint64_t s_last_sig = ~0ull;
    static uint32_t s_ticks = 0u;
    static uint32_t s_logs = 0u;
    if (!s_orig) s_orig = dispatch_lookup(0x014616d0ull);
    uint64_t mgr = c->x[0];
    s_orig(c);
    s_ticks++;
    if (mgr < GUEST_LO || mgr + 0xdf48ull > GUEST_HI) return;
    uint32_t paused = g_ld8(mgr + 0xdf40ull);
    uint32_t q_cnt  = g_ld32(mgr + 0x170ull);
    uint64_t active = g_ld64(mgr + 0x1d90ull);
    uint32_t ev_st = 0xFFu, ev_step = 0u, hdl_st = 0xFFu;
    const char *ev_nm = "";
    if (active >= GUEST_LO && active + 0x2ec0ull <= GUEST_HI) {
        ev_st   = g_ld32(active + 8ull);
        ev_step = g_ld32(active + 0xcull);
        uint64_t np = g_ld64(active + 0x2df8ull);
        if (np >= GUEST_LO && np < GUEST_HI) ev_nm = (const char *)g_cptr(np);
        uint64_t hdl = g_ld64(active + 0x2eb0ull);
        if (hdl >= GUEST_LO && hdl + 0x10ull <= GUEST_HI) hdl_st = g_ld32(hdl + 8ull);
    }
    uint64_t sig = ((uint64_t)paused << 48) | ((uint64_t)(q_cnt & 0xFFu) << 40) |
                   ((uint64_t)(active != 0) << 32) | ((uint64_t)(ev_st & 0xFFu) << 16) |
                   ((uint64_t)(hdl_st & 0xFFu) << 8) | (uint64_t)(ev_nm[0] ? (uint8_t)ev_nm[0] : 0u);
    if ((sig != s_last_sig || ((active || q_cnt) && (s_ticks % 180u) == 0u)) && s_logs < 60u) {
        s_last_sig = sig;
        s_logs++;
        uint64_t sm_slot = g_ld64(0x042d0de0ull);
        uint64_t sm = (sm_slot >= GUEST_LO && sm_slot + 8ull <= GUEST_HI) ? g_ld64(sm_slot) : 0ull;
        uint32_t s5d0 = (sm >= GUEST_LO && sm + 0x5d4ull <= GUEST_HI) ? g_ld32(sm + 0x5d0ull) : 0xFFFFu;
        LOG("[evflow-mgr] t=%u q=%u paused=0x%x s5d0=%u active=0x%08llx '%s' st=%u step=%u hdl_st=%u\n",
            (unsigned)s_ticks, (unsigned)q_cnt, (unsigned)paused, (unsigned)s5d0,
            (unsigned long long)active, ev_nm, (unsigned)ev_st, (unsigned)ev_step, (unsigned)hdl_st);
    }
}

static void hle_stage_wait_evflow_diag(Cpu *c) {
    static GuestFn s_orig = NULL;
    static uint32_t s_last_pair = 0xFFFFFFFFu;
    static uint32_t s_logs = 0u;
    if (!s_orig) s_orig = dispatch_lookup(0x01c24c10ull);
    uint64_t stg = c->x[0];
    if (stg >= GUEST_LO && stg + 0xad10ull <= GUEST_HI) {
        uint32_t w = g_ld8(stg + 0xad08ull);
        uint32_t s = g_ld32(stg + 0x8078ull);
        uint32_t pair = (w << 16) | (s & 0xFFFFu);
        if (pair != s_last_pair && s_logs < 30u) {
            s_last_pair = pair;
            s_logs++;
            LOG("[stage-fade] Stage::waitStartEvFlow waiting=%u hdl_status=%u\n",
                (unsigned)w, (unsigned)s);
        }
    }
    s_orig(c);
}

static void hle_boot_q_ctrl_diag(Cpu *c) {
    static GuestFn s_orig = NULL;
    static int s_n = 0;
    if (!s_orig) s_orig = dispatch_lookup(0x013f4cd0ull);
    s_orig(c);
    if (s_n < 5) {
        uint64_t cm = g_ld64(0x042d2910ull);
        uint32_t f = (cm >= GUEST_LO && cm + 0x4f0d0 <= GUEST_HI) ? g_ld16(cm + 0x4f0c8ull) : 0xFFFFu;
        LOG("[evflow-cemu] Ev1 ControllerIsConnected -> ret=%u (cm=0x%08llx +4f0c8=0x%x)\n",
            (unsigned)c->x[0], (unsigned long long)cm, (unsigned)f);
        s_n++;
    }
}

static void hle_boot_q_time_diag(Cpu *c) {

    static GuestFn s_orig = NULL;
    static int s_n = 0;
    if (!s_orig) s_orig = dispatch_lookup(0x01411a20ull);
    s_orig(c);
    uint64_t tm_slot = g_ld64(0x042d1cd0ull);
    uint64_t tm_ptr  = (tm_slot >= GUEST_LO && tm_slot + 8ull <= GUEST_HI) ? g_ld64(tm_slot) : 0ull;
    uint64_t packed  = (tm_ptr >= GUEST_LO && tm_ptr + 0x4068ull <= GUEST_HI) ? g_ld64(tm_ptr + 0x4060ull) : 0ull;
    uint32_t yr = (uint32_t)(packed & 0xFFFFu);
    uint32_t mo = (uint32_t)((packed >> 16) & 0xFFu);
    uint32_t dy = (uint32_t)((packed >> 24) & 0xFFu);
    if (s_n < 5) {
        LOG("[evflow-cemu] Ev17 IsGamePlayTime -> orig_ret=%u (cal=%u-%02u-%02u)\n",
            (unsigned)c->x[0], (unsigned)yr, (unsigned)mo, (unsigned)dy);
        s_n++;
    }
    // Guard against async TimeMgr init race (year==0) or out-of-range host clock
    // so boot never stalls on "The system is set to a date outside the supported range."
    if (c->x[0] != 0ull) {
        c->x[0] = 0ull;
    }
}

static void hle_boot_a_saveload_enter_diag(Cpu *c) {
    static GuestFn s_orig = NULL;
    static int s_n = 0;
    if (!s_orig) s_orig = dispatch_lookup(0x013370e0ull);
    if (s_n < 5) {
        LOG("[evflow-cemu] Ev0 SaveSimpleLoad::enter (this=0x%08llx)\n", (unsigned long long)c->x[0]);
        s_n++;
    }
    s_orig(c);
}

static void hle_boot_a_saveload_work_diag(Cpu *c) {
    static GuestFn s_orig = NULL;
    static int s_n = 0;
    if (!s_orig) s_orig = dispatch_lookup(0x01336ff0ull);
    if (s_n < 5) {
        LOG("[evflow-cemu] Ev0 SaveSimpleLoad WORKER running! (arg=0x%08llx)\n", (unsigned long long)c->x[0]);
        s_n++;
    }
    s_orig(c);
}

// ============================================================================
// Native C O(N) FIFO-BFS override for FieldReachableArea::calc (f_151cc30) and
// its sole intra-RPL caller f_156d640 (all 7 external callers enter via rt_call).
// Replaces O(N * passes * 8) fixed-point full-grid rescanning (~1,200x redundant
// f_118c7e0 border tests) with single-pass FIFO-BFS + tested bitset (zero
// persistent RAM; bit-for-bit identical 0x2400 bitset + min/max GridPos outputs).
// ============================================================================
static void hle_island_bfs_fast(Cpu *c) {
    static GuestFn s_orig = NULL;
    uint64_t self_ga = c->x[0];
    if (self_ga < GUEST_LO || self_ga + 0x2448ull > GUEST_HI) {
        if (!s_orig) s_orig = dispatch_lookup(0x0151cc30ull);
        if (s_orig) s_orig(c);
        return;
    }

    uint64_t saved_sp = c->sp;
    c->sp = (saved_sp - 0x40ull) & ~0xFull;
    uint64_t flag_str_ga = c->sp + 0x00ull; // 16B SafeString for f_1f44d90
    uint64_t seed_pos_ga = c->sp + 0x10ull; // 16B GridPos from f_152b280
    uint64_t nbr_pos_ga  = c->sp + 0x20ull; // 16B GridPos for f_118c7e0
    uint64_t mask_ga     = c->sp + 0x30ull; // 8B uint64_t = 0x1022

    // 1. Feature/flag guard (f_151cc30 lines 3841-3848)
    g_st64(flag_str_ga + 0ull, g_ld64(0x042d0668ull) + 0x10ull);
    g_st64(flag_str_ga + 8ull, 0x0397574eull);
    c->x[0] = flag_str_ga;
    guest_call(c, 0x01f44d90ull);
    if ((c->x[0] & 1ull) != 0) {
        c->sp = saved_sp;
        return;
    }

    // 2. Fetch active island area rect via f_1565080(*(u64*)0x42d1ba8, 1) (lines 3849-3854)
    c->x[0] = g_ld64(g_ld64(0x042d1ba8ull));
    c->x[1] = 1u;
    guest_call(c, 0x01565080ull);
    uint64_t area_ga = c->x[0];
    if (area_ga == 0) {
        c->sp = saved_sp;
        return;
    }

    int32_t rect_min_x = (int32_t)g_ld32(area_ga + 0x20ull);
    int32_t rect_min_y = (int32_t)g_ld32(area_ga + 0x24ull);
    int32_t rect_max_x = (int32_t)g_ld32(area_ga + 0x30ull);
    int32_t rect_max_y = (int32_t)g_ld32(area_ga + 0x34ull);

    if (rect_min_x > rect_max_x || rect_min_y > rect_max_y ||
        rect_min_x < 0 || rect_max_x >= 288 ||
        rect_min_y < 0 || rect_max_y >= 256) {
        c->sp = saved_sp;
        c->x[0] = self_ga;
        if (!s_orig) s_orig = dispatch_lookup(0x0151cc30ull);
        if (s_orig) s_orig(c);
        return;
    }

    // 3. Compute exact seed GridPos via f_1469680 + f_152b280 (lines 3855-3858)
    guest_call(c, 0x01469680ull);
    c->x[1] = c->x[0];
    c->x[0] = seed_pos_ga;
    guest_call(c, 0x0152b280ull);
    int32_t seed_x = (int32_t)g_ld32(seed_pos_ga + 0x08ull);
    int32_t seed_y = (int32_t)g_ld32(seed_pos_ga + 0x0cull);

    uint32_t rect_w = (uint32_t)(rect_max_x - rect_min_x + 1);
    uint32_t rect_h = (uint32_t)(rect_max_y - rect_min_y + 1);
    uint32_t qcap   = rect_w * rect_h;
    size_t alloc_sz = 0x2400u + 0x2400u + (size_t)qcap * sizeof(uint32_t);
    uint8_t *scratch = (uint8_t *)wiiu_mem2_alloc(alloc_sz, 64);
    if (!scratch) {
        scratch = loader_decomp_scratch_acquire(alloc_sz, 0x42465331u);
    }
    if (!scratch) {
        c->sp = saved_sp;
        c->x[0] = self_ga;
        if (!s_orig) s_orig = dispatch_lookup(0x0151cc30ull);
        if (s_orig) s_orig(c);
        return;
    }

    uint32_t *reached = (uint32_t *)scratch;
    uint32_t *tested  = (uint32_t *)(scratch + 0x2400u);
    uint32_t *queue   = (uint32_t *)(scratch + 0x4800u);
    memset(reached, 0, 0x2400u);
    memset(tested,  0, 0x2400u);

    int32_t max_x_px = seed_x, max_x_py = seed_y; // this + 0x2408
    int32_t min_x_px = seed_x, min_x_py = seed_y; // this + 0x2418
    int32_t max_y_px = seed_x, max_y_py = seed_y; // this + 0x2428
    int32_t min_y_px = seed_x, min_y_py = seed_y; // this + 0x2438

    uint32_t qhead = 0, qtail = 0, tests = 0;
    if (seed_x >= rect_min_x && seed_x <= rect_max_x &&
        seed_y >= rect_min_y && seed_y <= rect_max_y) {
        uint64_t pos_vt = g_ld64(0x042e4368ull) + 0x10ull;
        g_st64(nbr_pos_ga + 0x00ull, pos_vt);
        g_st64(mask_ga, 0x1022ull);

        uint32_t sidx = (uint32_t)seed_x + (uint32_t)seed_y * 288u;
        reached[sidx >> 5] |= (1u << (sidx & 31u));
        tested[sidx >> 5]  |= (1u << (sidx & 31u));
        queue[qtail++] = ((uint32_t)seed_x << 16) | (uint32_t)seed_y;

        // Exact 8-connected neighbor order from f_151cc30 static table (0x4457458)
        static const int8_t kDx[8] = {  0,  0, -1,  1, -1,  1,  1, -1 };
        static const int8_t kDy[8] = { -1,  1,  0,  0, -1, -1,  1,  1 };

        while (qhead < qtail) {
            uint32_t cur = queue[qhead++];
            int32_t cx = (int32_t)(cur >> 16);
            int32_t cy = (int32_t)(cur & 0xFFFFu);
            for (int d = 0; d < 8; d++) {
                int32_t nx = cx + kDx[d];
                int32_t ny = cy + kDy[d];
                if (nx < rect_min_x || nx > rect_max_x ||
                    ny < rect_min_y || ny > rect_max_y) {
                    continue;
                }
                uint32_t nidx = (uint32_t)nx + (uint32_t)ny * 288u;
                uint32_t nw = nidx >> 5;
                uint32_t nb = 1u << (nidx & 31u);
                if (tested[nw] & nb) continue;
                tested[nw] |= nb;
                tests++;

                g_st32(nbr_pos_ga + 0x08ull, (uint32_t)nx);
                g_st32(nbr_pos_ga + 0x0cull, (uint32_t)ny);
                c->x[0] = nbr_pos_ga;
                c->x[1] = mask_ga;
                guest_call(c, 0x0118c7e0ull);
                if ((c->x[0] & 1ull) != 0) continue;

                reached[nw] |= nb;
                if (nx > max_x_px) { max_x_px = nx; max_x_py = ny; }
                if (nx < min_x_px) { min_x_px = nx; min_x_py = ny; }
                if (ny > max_y_py) { max_y_px = nx; max_y_py = ny; }
                if (ny < min_y_py) { min_y_px = nx; min_y_py = ny; }
                queue[qtail++] = ((uint32_t)nx << 16) | (uint32_t)ny;
            }
        }
    }

    // 4. Write 4 extreme GridPos outputs (+8=x, +12=y, preserving vtables at +0) & endian-safe bitset
    g_st32(self_ga + 0x2410ull, (uint32_t)max_x_px);
    g_st32(self_ga + 0x2414ull, (uint32_t)max_x_py);
    g_st32(self_ga + 0x2420ull, (uint32_t)min_x_px);
    g_st32(self_ga + 0x2424ull, (uint32_t)min_x_py);
    g_st32(self_ga + 0x2430ull, (uint32_t)max_y_px);
    g_st32(self_ga + 0x2434ull, (uint32_t)max_y_py);
    g_st32(self_ga + 0x2440ull, (uint32_t)min_y_px);
    g_st32(self_ga + 0x2444ull, (uint32_t)min_y_py);

    for (uint32_t w = 0; w < 2304u; w++) {
        g_st32(self_ga + 8ull + (uint64_t)w * 4ull, reached[w]);
    }

    if (scratch == s_decomp_scratch) {
        loader_decomp_scratch_release(scratch);
    } else {
        wiiu_mem2_free(scratch);
    }
    c->sp = saved_sp;
    LOG("[bfs] FieldReachableArea fast FIFO-BFS: seed=(%d,%d) rect=(%d..%d,%d..%d) reached=%u tested=%u bbox=[%d..%d,%d..%d]\n",
        seed_x, seed_y, rect_min_x, rect_max_x, rect_min_y, rect_max_y,
        (unsigned)qtail, (unsigned)tests, min_x_px, max_x_px, min_y_py, max_y_py);
}

// Exact native mirror of f_156d640 (all 7 callers enter cross-RPL via rt_call/rt_tail;
// f_156d640 is the sole direct intra-RPL caller of f_151cc30 inside main_p1).
static void hle_field_area_update_fast(Cpu *c) {
    uint32_t flag = (uint32_t)c->x[0] & 1u;
    uint64_t mgr_slot = g_ld64(0x042d1ba8ull);

    c->x[0] = g_ld64(mgr_slot);
    guest_call(c, 0x015653f0ull);

    c->x[0] = g_ld64(mgr_slot);
    guest_call(c, 0x015653c0ull);

    c->x[0] = g_ld64(g_ld64(0x042d0de8ull)) + 0x28ull;
    c->x[1] = 1u;
    guest_call(c, 0x01160940ull);

    c->x[0] = g_ld64(g_ld64(0x042d6f98ull)) + 0x928ull;
    guest_call(c, 0x01487e20ull);
    guest_call(c, 0x0148cb50ull);

    c->x[0] = g_ld64(g_ld64(0x042d5028ull)) + 0x1bb0ull;
    guest_call(c, 0x020f0ca0ull);

    c->x[0] = g_ld64(mgr_slot) + 0x1608ull;
    hle_island_bfs_fast(c);

    c->x[0] = g_ld64(mgr_slot) + 0x45b8ull;
    guest_call(c, 0x01550610ull);

    for (uint32_t i = 0; i < 0x32u; i++) {
        c->x[0] = g_ld64(mgr_slot);
        c->x[1] = i;
        guest_call(c, 0x01565080ull);
        if (c->x[0] != 0) {
            uint64_t sub = g_ld64(c->x[0] + 0xb0ull);
            if (sub != 0) {
                c->x[0] = sub;
                c->x[1] = flag;
                guest_call(c, 0x0156b560ull);
            }
        }
    }
}

// On-demand 24 kHz IMA-ADPCM -> 48 kHz PCM16 single-syllable decoder for Doubutsugo_*.bars.
// Disassembly verified (f_201ef00 @ main_p4_009.c:27535, f_2bf9d30 @ main_p7_015.c:12563, f_2bf8620):
//   bool aal::BarsProvider::getWave(this=x0, aal::WaveInfo *out_wave_info=x1, const SafeStringBase &name=x2)
//   Returns bool in x0 (1=found, 0=not found) and writes the BWAV guest VA into *(uint64_t *)(out_wave_info + 0).
//   Called exclusively on the single "Doubutsugo Blend" worker thread for Doubutsugo syllables; [synth+0x2040]
//   is never retained across calls, so a single 48 KiB guest scratch BWAV buffer is 100% thread-safe.
// Binary contract with fs_wiiu.c:
//   - BWAV magic "BWAV" (LE u32 0x56415742), channel 0 codec (+0x10, LE u16) == 0x494E ('NI'),
//     sample_rate (+0x14) = 48000, num_samples (+0x18) = orig_48k_nsamp, nonpref_off (+0x40) >= 0x5C.
//   - Payload at bwav + nonpref_off:
//       [0..1] int16_t  init_sample   (LE) — sample 0 of IMA stream
//       [2]    uint8_t  init_step_idx (0..88)
//       [3]    uint8_t  flags         (0 = legacy 24 kHz 2x decimated, 1 = native 48 kHz 1:1 IMA-ADPCM)
//       [4..7] uint32_t n_ima         (LE) — total IMA samples (init_sample + (n_ima - 1) nibbles at [8..], lo nibble first)
static WiiuMutex *g_doubutsugo_lock = NULL;

static void hle_bars_get_wave_doubutsugo(Cpu *c) {
    static const int8_t k_ima_index_table[16] = {
        -1, -1, -1, -1, 2, 4, 6, 8,
        -1, -1, -1, -1, 2, 4, 6, 8
    };
    static const int16_t k_ima_step_table[89] = {
            7,     8,     9,    10,    11,    12,    13,    14,    16,    17,
           19,    21,    23,    25,    28,    31,    34,    37,    41,    45,
           50,    55,    60,    66,    73,    80,    88,    97,   107,   118,
          130,   143,   157,   173,   190,   209,   230,   253,   279,   307,
          337,   371,   408,   449,   494,   544,   598,   658,   724,   796,
          876,   963,  1060,  1166,  1282,  1411,  1552,  1707,  1878,  2066,
         2272,  2499,  2749,  3024,  3327,  3660,  4026,  4428,  4871,  5358,
         5894,  6484,  7132,  7845,  8630,  9493, 10442, 11487, 12635, 13899,
        15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767
    };
    enum {
        DOUBUTSUGO_SCRATCH_SZ    = 0xD000u, // 52 KiB (header + up to 25,376 PCM16 samples + 1,200 guard samples)
        DOUBUTSUGO_HDR_SZ        = 0x60u,
        DOUBUTSUGO_GUARD_SAMPLES = 1200u,
    };

    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x02bf9d30ull);
    if (!s_orig) return;

    uint64_t out_wave_info = c->x[1];
    s_orig(c);

    // Fast path: not found, invalid WaveInfo, or standard vanilla BWAV (codec != 0x494E).
    if ((c->x[0] & 1ull) == 0ull || out_wave_info < GUEST_LO || out_wave_info + 8ull > GUEST_HI) return;
    uint64_t bwav_va = g_ld64(out_wave_info);
    if (bwav_va < GUEST_LO || bwav_va + DOUBUTSUGO_HDR_SZ > GUEST_HI) return;
    const uint8_t *src = (const uint8_t *)g_cptr(bwav_va);
    if (le_ld32(src + 0x00u) != 0x56415742u) return; // "BWAV"
    if (le_ld16(src + 0x10u) != 0x494Eu)     return; // private sentinel 'NI'

    uint32_t nonpref_off   = le_ld32(src + 0x40u);
    uint32_t orig_pref_off = le_ld32(src + 0x44u);
    if (nonpref_off < 0x5Cu || bwav_va + (uint64_t)nonpref_off + 8ull > GUEST_HI) return;

    const uint8_t *payload = src + nonpref_off;
    int32_t  predictor = (int16_t)le_ld16(payload + 0u);
    int32_t  step_idx  = (int32_t)payload[2u];
    uint8_t  flags     = payload[3u];
    if (step_idx > 88) step_idx = 88;
    uint32_t n_ima     = le_ld32(payload + 4u);
    uint32_t nib_bytes = n_ima >> 1; // ceil((n_ima - 1) / 2) for n_ima >= 1, 0 for n_ima == 0
    if (bwav_va + (uint64_t)nonpref_off + 8ull + (uint64_t)nib_bytes > GUEST_HI) return;

    if (g_doubutsugo_lock) wiiu_mutex_lock(g_doubutsugo_lock);

    static uint64_t s_scratch_va = 0ull;
    if (!s_scratch_va) {
        s_scratch_va = hle_try_alloc_guest(DOUBUTSUGO_SCRATCH_SZ, 0ull);
        if (!s_scratch_va) {
            if (g_doubutsugo_lock) wiiu_mutex_unlock(g_doubutsugo_lock);
            return;
        }
    }

    const uint32_t max_samples = (DOUBUTSUGO_SCRATCH_SZ - DOUBUTSUGO_HDR_SZ) / 2u - DOUBUTSUGO_GUARD_SAMPLES;
    uint32_t nsamp = le_ld32(src + 0x18u);
    uint32_t out_n = (nsamp <= max_samples) ? nsamp : max_samples;

    uint8_t *dst = (uint8_t *)g_ptr(s_scratch_va);
    memcpy(dst, src, 0x5Cu);
    memset(dst + 0x5Cu, 0, DOUBUTSUGO_HDR_SZ - 0x5Cu);
    le_st16(dst + 0x10u, 0u);                                     // codec = 0 (standard PCM16)
    le_st32(dst + 0x18u, out_n);                                  // num_samples (48 kHz)
    if (le_ld32(dst + 0x1Cu) > out_n) le_st32(dst + 0x1Cu, out_n);
    le_st32(dst + 0x40u, DOUBUTSUGO_HDR_SZ);                      // nonpref_off = 0x60
    le_st32(dst + 0x44u, orig_pref_off ? DOUBUTSUGO_HDR_SZ : 0u); // pref_off = 0x60 (or 0)

    uint8_t *out = dst + DOUBUTSUGO_HDR_SZ;
    if (out_n > 0u) {
        if (n_ima == 0u) {
            memset(out, 0, (size_t)out_n * 2u);
        } else if (flags == 1u) {
            // Native 48 kHz 4-bit IMA-ADPCM (1:1 sample rate, NO decimation/upsampling)
            const uint8_t *nibbles = payload + 8u;
            le_st16(out + 0u, (uint16_t)(int16_t)predictor);
            uint32_t oi = 1u;
            for (uint32_t i = 1u; i < n_ima && oi < out_n; i++) {
                uint32_t ni = i - 1u;
                uint8_t b   = nibbles[ni >> 1];
                uint8_t nib = (ni & 1u) ? (uint8_t)(b >> 4) : (uint8_t)(b & 0x0Fu);

                int32_t step = k_ima_step_table[step_idx];
                int32_t diff = step >> 3;
                if (nib & 1u) diff += step >> 2;
                if (nib & 2u) diff += step >> 1;
                if (nib & 4u) diff += step;
                if (nib & 8u) predictor -= diff;
                else          predictor += diff;
                if (predictor > 32767)       predictor = 32767;
                else if (predictor < -32768) predictor = -32768;
                step_idx += k_ima_index_table[nib];
                if (step_idx < 0)       step_idx = 0;
                else if (step_idx > 88) step_idx = 88;

                le_st16(out + oi * 2u, (uint16_t)(int16_t)predictor);
                oi++;
            }
            while (oi < out_n) {
                le_st16(out + oi * 2u, (uint16_t)(int16_t)predictor);
                oi++;
            }
        } else {
            // Legacy flags == 0: 24 kHz 2x decimated IMA-ADPCM with linear midpoint upsampling to 48 kHz
            const uint8_t *nibbles = payload + 8u;
            int32_t prev = predictor;
            uint32_t oi = 0u;
            for (uint32_t i = 1u; i < n_ima && oi < out_n; i++) {
                uint32_t ni = i - 1u;
                uint8_t b   = nibbles[ni >> 1];
                uint8_t nib = (ni & 1u) ? (uint8_t)(b >> 4) : (uint8_t)(b & 0x0Fu);

                int32_t step = k_ima_step_table[step_idx];
                int32_t diff = step >> 3;
                if (nib & 1u) diff += step >> 2;
                if (nib & 2u) diff += step >> 1;
                if (nib & 4u) diff += step;
                if (nib & 8u) predictor -= diff;
                else          predictor += diff;
                if (predictor > 32767)       predictor = 32767;
                else if (predictor < -32768) predictor = -32768;
                step_idx += k_ima_index_table[nib];
                if (step_idx < 0)       step_idx = 0;
                else if (step_idx > 88) step_idx = 88;

                le_st16(out + oi * 2u, (uint16_t)(int16_t)prev);
                oi++;
                if (oi < out_n) {
                    int32_t mid = (prev + predictor) >> 1;
                    le_st16(out + oi * 2u, (uint16_t)(int16_t)mid);
                    oi++;
                }
                prev = predictor;
            }
            while (oi < out_n) {
                le_st16(out + oi * 2u, (uint16_t)(int16_t)prev);
                oi++;
            }
        }
    }
    // Zero 1,200 guard samples after out_n so pitch-shift/interpolator over-reads always hit silence.
    memset(out + (size_t)out_n * 2u, 0, (size_t)DOUBUTSUGO_GUARD_SAMPLES * 2u);

    g_st64(out_wave_info, s_scratch_va);

    static bool s_logged = false;
    if (!s_logged) {
        s_logged = true;
        LOG("[snd] Doubutsugo IMA-ADPCM %s on-demand decoder active (first: %u samples -> scratch=0x%08x)\n",
            (flags == 1u) ? "48kHz 1:1" : "24->48kHz",
            (unsigned)out_n, (unsigned)s_scratch_va);
    }

    if (g_doubutsugo_lock) wiiu_mutex_unlock(g_doubutsugo_lock);
}

// On-demand FldOut*_pbc LRU cache (16 x 54 KiB = 864 KiB inside malloc_arena tail; 0 B ResUnitMgr)
// backed by a reclaimable 48-slot / <=384 KiB WLZ4 compressed RAM pool and lock-free disk I/O.
// Restores full FldUnit grass-to-beach transition strips (0x014e0db0/0x014e0fe0 -> 0x0118aa90 -> 0x0116dc70 -> 0x011694b0)
// and outer-acre PBC queries (0x0116d060) without pinning 84 x 56 KiB = 4.59 MiB of Model/FldOut*_pbc in ResUnitMgr!
#define PBC_ARCHIVE_SENTINEL 0x00000000F1D00BC0ull
#define PBC_WLZ4_SLOTS       48u
#define PBC_WLZ4_MAX_BYTES   (384u * 1024u)
#define PBC_WLZ4_READ_CAP    (16u * 1024u)
#define PBC_WLZ4_MIN_FREE_M2 (14u * 1024u * 1024u)

typedef struct {
    char     stem[48];
    uint32_t name_hash;
    uint64_t ga;
    uint32_t last_used;
    bool     valid;
    bool     in_flight;
} PbcCacheSlot;

typedef struct {
    char     stem[48];
    uint32_t name_hash;
    uint8_t *blob;          // raw LZ4 compressed block bytes (after 8-byte WLZ4 header)
    uint32_t csz;           // compressed block size in bytes
    uint32_t usz;           // uncompressed SARC size in bytes (<= PBC_CACHE_SLOT_BYTES)
    uint32_t last_used;
    uint32_t refcount;      // >0 while decompressing outside g_pbc_cache_lock
    bool     valid;
    bool     pending_free;  // deferred free when reclaimed while refcount > 0
} PbcWlz4Slot;

static WiiuMutex    *g_pbc_cache_lock = NULL;
static WiiuCond     *g_pbc_cache_cv   = NULL;
static PbcCacheSlot  s_pbc_slots[PBC_CACHE_SLOTS];
static PbcWlz4Slot   s_pbc_wlz4_pool[PBC_WLZ4_SLOTS];
static size_t        s_pbc_wlz4_bytes = 0u;
static uint32_t      s_pbc_tick       = 0u;
static uint32_t      s_pbc_wlz4_tick  = 0u;
static uint32_t      s_pbc_loads      = 0u;
static uint32_t      s_pbc_hits       = 0u;
static uint32_t      s_pbc_wlz4_hits  = 0u;

static inline uint32_t pbc_hash_stem(const char *s) {
    uint32_t h = 2166136261u;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint32_t)*p;
        h *= 16777619u;
    }
    return h;
}

static inline void *pbc_wlz4_alloc(size_t sz, size_t align) {
#ifdef __WIIU__
    return wiiu_mem2_movie_alloc(sz, align);
#else
    (void)align;
    return malloc(sz);
#endif
}

static inline void pbc_wlz4_free(void *ptr) {
    if (!ptr) return;
#ifdef __WIIU__
    wiiu_mem2_free(ptr);
#else
    free(ptr);
#endif
}

static uint32_t pbc_wlz4_pool_reclaim(void) {
    if (!g_pbc_cache_lock) return 0u;
    void *to_free[PBC_WLZ4_SLOTS];
    uint32_t total_freed = 0u;
    uint64_t wait_t0 = 0ull;

    for (;;) {
        uint32_t nfree = 0u;
        bool movie_pinned = false;
        bool draining = wiiu_mem2_movie_is_draining();

        wiiu_mutex_lock(g_pbc_cache_lock);
        for (uint32_t i = 0u; i < PBC_WLZ4_SLOTS; i++) {
            PbcWlz4Slot *ws = &s_pbc_wlz4_pool[i];
            if (!ws->blob) continue;
            ws->valid = false;
            ws->stem[0] = '\0';
            ws->name_hash = 0u;
            if (ws->refcount == 0u) {
                to_free[nfree++] = ws->blob;
                if (s_pbc_wlz4_bytes >= (size_t)ws->csz) s_pbc_wlz4_bytes -= (size_t)ws->csz;
                else s_pbc_wlz4_bytes = 0u;
                ws->blob = NULL;
                ws->csz = 0u;
                ws->usz = 0u;
                ws->pending_free = false;
            } else {
                ws->pending_free = true;
                if (draining && wiiu_mem2_movie_owns(ws->blob)) {
                    movie_pinned = true;
                }
            }
        }
        wiiu_mutex_unlock(g_pbc_cache_lock);

        for (uint32_t i = 0u; i < nfree; i++) {
            pbc_wlz4_free(to_free[i]);
        }
        total_freed += nfree;

        if (!movie_pinned) {
            if (wait_t0 != 0ull) {
                // Allow a worker that just released g_pbc_cache_lock to complete pbc_wlz4_free().
                wiiu_sleep_ns(200000ull);
            }
            break;
        }
        if (wait_t0 == 0ull) {
            wait_t0 = wiiu_time_ns();
        } else {
            uint64_t now = wiiu_time_ns();
            if (now > wait_t0 && (now - wait_t0) >= 200000000ull) {
                break;
            }
        }
        wiiu_sleep_ns(1000000ull);
    }
    return total_freed;
}

static void pbc_wlz4_pool_reclaim_cb(void) {
    (void)pbc_wlz4_pool_reclaim();
}

static bool pbc_unpack_sarc_inplace(uint8_t *dst, uint32_t uncomp_sz, uint32_t *out_pbc_sz) {
    if (uncomp_sz < 0x30u || uncomp_sz > PBC_CACHE_SLOT_BYTES || memcmp(dst, "SARC", 4) != 0) {
        return false;
    }
    uint16_t hdr_sz   = le_ld16(dst + 4);
    uint32_t data_off = le_ld32(dst + 12);
    if ((uint32_t)hdr_sz + 0x1Cu > uncomp_sz || memcmp(dst + hdr_sz, "SFAT", 4) != 0) {
        return false;
    }
    uint16_t sfat_hdr = le_ld16(dst + hdr_sz + 4);
    uint16_t node_cnt = le_ld16(dst + hdr_sz + 6);
    uint32_t ent_off  = (uint32_t)hdr_sz + (uint32_t)sfat_hdr;
    if (node_cnt < 1u || ent_off + 16u > uncomp_sz) {
        return false;
    }
    uint32_t s = le_ld32(dst + ent_off + 8);
    uint32_t e = le_ld32(dst + ent_off + 12);
    uint32_t pbc_off = data_off + s;
    uint32_t pbc_sz  = (e >= s) ? (e - s) : 0u;
    if (pbc_sz < 0x14u || pbc_off > uncomp_sz || pbc_sz > uncomp_sz - pbc_off ||
        memcmp(dst + pbc_off, "pbc\0", 4) != 0) {
        return false;
    }
    if (pbc_off != 0u) {
        memmove(dst, dst + pbc_off, pbc_sz);
    }
    if (out_pbc_sz) *out_pbc_sz = pbc_sz;
    return true;
}

static bool pbc_extract_fldout_stem(uint64_t ss_ga, char *out_stem, size_t out_cap) {
    if (ss_ga < GUEST_LO || ss_ga + 16ull > GUEST_HI) return false;
    uint64_t str_ga = g_ld64(ss_ga + 8ull);
    if (str_ga < GUEST_LO || str_ga + 8ull > GUEST_HI) return false;
    const char *src = (const char *)g_cptr(str_ga);
    uint64_t max_len = GUEST_HI - str_ga;
    if (max_len > 63ull) max_len = 63ull;
    char nm[64];
    size_t n = 0;
    while (n < (size_t)max_len && src[n]) {
        nm[n] = src[n];
        n++;
    }
    nm[n] = '\0';
    if (strncmp(nm, "FldOut", 6) != 0) return false;
    if (n > 4 && strcmp(nm + n - 4, ".pbc") == 0) {
        n -= 4;
        nm[n] = '\0';
    }
    if (n == 0 || n >= out_cap) return false;
    memcpy(out_stem, nm, n + 1);
    return true;
}

static uint64_t pbc_cache_lookup_or_load_ss(uint64_t ss_ga) {
    char stem[48];
    if (!pbc_extract_fldout_stem(ss_ga, stem, sizeof(stem))) return 0;
    if (g_pbc_cache_base == 0 || !g_pbc_cache_lock) return 0;

    uint32_t stem_hash = pbc_hash_stem(stem);
    size_t   stem_len  = strlen(stem);

    uint32_t       victim        = PBC_CACHE_SLOTS;
    uint64_t       slot_ga       = 0ull;
    int            wlz4_hit_idx  = -1;
    const uint8_t *wlz4_blob     = NULL;
    uint32_t       wlz4_csz      = 0u;
    uint32_t       wlz4_usz      = 0u;

    wiiu_mutex_lock(g_pbc_cache_lock);
    for (;;) {
        bool     same_in_flight = false;
        uint32_t cand_victim    = PBC_CACHE_SLOTS;
        uint32_t best_age       = 0xFFFFFFFFu;
        bool     found_empty    = false;

        for (uint32_t i = 0u; i < PBC_CACHE_SLOTS; i++) {
            if (s_pbc_slots[i].valid &&
                s_pbc_slots[i].name_hash == stem_hash &&
                strcmp(s_pbc_slots[i].stem, stem) == 0) {
                s_pbc_slots[i].last_used = ++s_pbc_tick;
                s_pbc_hits++;
                uint64_t ga = s_pbc_slots[i].ga;
                wiiu_mutex_unlock(g_pbc_cache_lock);
                return ga;
            }
            if (s_pbc_slots[i].in_flight) {
                if (s_pbc_slots[i].name_hash == stem_hash &&
                    strcmp(s_pbc_slots[i].stem, stem) == 0) {
                    same_in_flight = true;
                }
                continue;
            }
            if (!s_pbc_slots[i].valid) {
                if (!found_empty) {
                    cand_victim = i;
                    found_empty = true;
                }
            } else if (!found_empty && s_pbc_slots[i].last_used <= best_age) {
                best_age = s_pbc_slots[i].last_used;
                cand_victim = i;
            }
        }

        if (same_in_flight || cand_victim >= PBC_CACHE_SLOTS) {
            if (g_pbc_cache_cv) {
                wiiu_cond_wait(g_pbc_cache_cv, g_pbc_cache_lock);
            } else {
                wiiu_mutex_unlock(g_pbc_cache_lock);
                wiiu_sleep_ns(1000000ull);
                wiiu_mutex_lock(g_pbc_cache_lock);
            }
            continue;
        }

        // Reserve guest slot exclusively for this thread before unlocking for decompress/I/O.
        victim  = cand_victim;
        slot_ga = g_pbc_cache_base + (uint64_t)victim * (uint64_t)PBC_CACHE_SLOT_BYTES;
        s_pbc_slots[victim].valid     = false;
        s_pbc_slots[victim].in_flight = true;
        s_pbc_slots[victim].name_hash = stem_hash;
        memcpy(s_pbc_slots[victim].stem, stem, stem_len + 1u);
        s_pbc_slots[victim].ga        = slot_ga;

        // Check 48-slot WLZ4 compressed RAM pool before touching disk (refcounted -> zero stack copy!).
        for (uint32_t i = 0u; i < PBC_WLZ4_SLOTS; i++) {
            PbcWlz4Slot *ws = &s_pbc_wlz4_pool[i];
            if (ws->valid && ws->blob &&
                ws->name_hash == stem_hash &&
                strcmp(ws->stem, stem) == 0) {
                ws->refcount++;
                ws->last_used = ++s_pbc_wlz4_tick;
                s_pbc_wlz4_hits++;
                wlz4_hit_idx = (int)i;
                wlz4_blob    = ws->blob;
                wlz4_csz     = ws->csz;
                wlz4_usz     = ws->usz;
                break;
            }
        }
        break;
    }
    wiiu_mutex_unlock(g_pbc_cache_lock);

    // Decompress / read RomFS completely OUTSIDE g_pbc_cache_lock!
    uint8_t *dst            = (uint8_t *)g_ptr(slot_ga);
    uint32_t uncomp_sz      = 0u;
    bool     loaded_ok      = false;
    bool     from_wlz4_pool = (wlz4_hit_idx >= 0);
    uint8_t *stash_blob     = NULL;
    uint32_t stash_csz      = 0u;
    uint32_t stash_usz      = 0u;

    if (from_wlz4_pool) {
        if (wlz4_csz > 0u && wlz4_usz >= 0x30u && wlz4_usz <= PBC_CACHE_SLOT_BYTES) {
            int dec = LZ4_decompress_safe((const char *)wlz4_blob, (char *)dst,
                                          (int)wlz4_csz, (int)wlz4_usz);
            if (dec == (int)wlz4_usz) {
                uncomp_sz = wlz4_usz;
                loaded_ok = true;
            }
        }
    } else {
        char rom_path[128];
        snprintf(rom_path, sizeof(rom_path), "Model/%s_pbc.Nin_NX_NVN.zs", stem);

        bool can_pool = (fs_rom_read_wlz4_blob_into != NULL) &&
                        !wiiu_mem2_movie_is_draining() &&
                        (wiiu_mem2_free_bytes() >= PBC_WLZ4_MIN_FREE_M2);
        if (can_pool) {
            uint8_t *tmp = (uint8_t *)pbc_wlz4_alloc(PBC_WLZ4_READ_CAP, 64u);
            if (tmp) {
                size_t   got_csz = 0u;
                uint32_t got_usz = 0u;
                if (fs_rom_read_wlz4_blob_into(rom_path, tmp, PBC_WLZ4_READ_CAP, &got_csz, &got_usz) &&
                    got_csz > 0u && got_csz <= PBC_WLZ4_READ_CAP &&
                    got_usz >= 0x30u && got_usz <= PBC_CACHE_SLOT_BYTES) {
                    int dec = LZ4_decompress_safe((const char *)tmp, (char *)dst,
                                                  (int)got_csz, (int)got_usz);
                    if (dec == (int)got_usz) {
                        uncomp_sz = got_usz;
                        loaded_ok = true;
                        if (got_csz <= PBC_WLZ4_MAX_BYTES &&
                            !wiiu_mem2_movie_is_draining() &&
                            wiiu_mem2_free_bytes() >= PBC_WLZ4_MIN_FREE_M2) {
                            stash_blob = (uint8_t *)pbc_wlz4_alloc(got_csz, 32u);
                            if (stash_blob) {
                                memcpy(stash_blob, tmp, got_csz);
                                stash_csz = (uint32_t)got_csz;
                                stash_usz = got_usz;
                            }
                        }
                    }
                }
                pbc_wlz4_free(tmp);
            }
        }

        if (!loaded_ok) {
            int rc = fs_rom_try_direct_wlz4(rom_path, dst, PBC_CACHE_SLOT_BYTES, &uncomp_sz);
            loaded_ok = (rc > 0 && uncomp_sz >= 0x30u && uncomp_sz <= PBC_CACHE_SLOT_BYTES);
        }
    }

    uint32_t pbc_sz = 0u;
    bool pbc_ok = loaded_ok && pbc_unpack_sarc_inplace(dst, uncomp_sz, &pbc_sz);
    if (!pbc_ok && stash_blob) {
        pbc_wlz4_free(stash_blob);
        stash_blob = NULL;
    }

    // Re-lock briefly to release WLZ4 refcount, publish guest slot, and stash compressed blob.
    void    *free_list[PBC_WLZ4_SLOTS + 2u];
    uint32_t nfree          = 0u;
    bool     should_log     = false;
    uint32_t log_loads      = 0u;
    uint32_t log_hits       = 0u;
    uint32_t log_wlz4_hits  = 0u;
    size_t   log_wlz4_bytes = 0u;

    wiiu_mutex_lock(g_pbc_cache_lock);
    if (wlz4_hit_idx >= 0) {
        PbcWlz4Slot *ws = &s_pbc_wlz4_pool[wlz4_hit_idx];
        if (ws->refcount > 0u) ws->refcount--;
        if (ws->refcount == 0u && ws->pending_free && ws->blob) {
            free_list[nfree++] = ws->blob;
            if (s_pbc_wlz4_bytes >= (size_t)ws->csz) s_pbc_wlz4_bytes -= (size_t)ws->csz;
            else s_pbc_wlz4_bytes = 0u;
            ws->blob         = NULL;
            ws->csz          = 0u;
            ws->usz          = 0u;
            ws->pending_free = false;
        }
    }

    if (pbc_ok) {
        s_pbc_slots[victim].last_used = ++s_pbc_tick;
        s_pbc_slots[victim].valid     = true;
        s_pbc_slots[victim].in_flight = false;
        s_pbc_loads++;

        // Stash compressed blob into 48-slot / 384 KiB WLZ4 RAM pool if eligible.
        if (stash_blob && !wiiu_mem2_movie_is_draining()) {
            bool already = false;
            for (uint32_t i = 0u; i < PBC_WLZ4_SLOTS; i++) {
                PbcWlz4Slot *ws = &s_pbc_wlz4_pool[i];
                if (ws->valid && ws->blob &&
                    ws->name_hash == stem_hash &&
                    strcmp(ws->stem, stem) == 0) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                // Evict oldest unreferenced blobs until within the 384 KiB byte cap.
                while (s_pbc_wlz4_bytes + (size_t)stash_csz > PBC_WLZ4_MAX_BYTES) {
                    uint32_t old_i    = PBC_WLZ4_SLOTS;
                    uint32_t old_tick = 0xFFFFFFFFu;
                    for (uint32_t i = 0u; i < PBC_WLZ4_SLOTS; i++) {
                        PbcWlz4Slot *ws = &s_pbc_wlz4_pool[i];
                        if (ws->blob && ws->refcount == 0u && ws->last_used <= old_tick) {
                            old_tick = ws->last_used;
                            old_i    = i;
                        }
                    }
                    if (old_i >= PBC_WLZ4_SLOTS) break;
                    PbcWlz4Slot *ev = &s_pbc_wlz4_pool[old_i];
                    free_list[nfree++] = ev->blob;
                    if (s_pbc_wlz4_bytes >= (size_t)ev->csz) s_pbc_wlz4_bytes -= (size_t)ev->csz;
                    else s_pbc_wlz4_bytes = 0u;
                    ev->blob         = NULL;
                    ev->csz          = 0u;
                    ev->usz          = 0u;
                    ev->valid        = false;
                    ev->pending_free = false;
                    ev->stem[0]      = '\0';
                    ev->name_hash    = 0u;
                }

                // Pick an empty slot or evict the LRU unreferenced slot if all 48 are occupied.
                uint32_t dst_w    = PBC_WLZ4_SLOTS;
                uint32_t old_tick = 0xFFFFFFFFu;
                for (uint32_t i = 0u; i < PBC_WLZ4_SLOTS; i++) {
                    PbcWlz4Slot *ws = &s_pbc_wlz4_pool[i];
                    if (!ws->blob && ws->refcount == 0u) {
                        dst_w = i;
                        break;
                    }
                    if (ws->blob && ws->refcount == 0u && ws->last_used <= old_tick) {
                        old_tick = ws->last_used;
                        dst_w    = i;
                    }
                }

                if (dst_w < PBC_WLZ4_SLOTS) {
                    PbcWlz4Slot *ws = &s_pbc_wlz4_pool[dst_w];
                    size_t avail_after = s_pbc_wlz4_bytes - (ws->blob ? (size_t)ws->csz : 0u);
                    if (avail_after + (size_t)stash_csz <= PBC_WLZ4_MAX_BYTES) {
                        if (ws->blob) {
                            free_list[nfree++] = ws->blob;
                            s_pbc_wlz4_bytes   = avail_after;
                        }
                        memcpy(ws->stem, stem, stem_len + 1u);
                        ws->name_hash    = stem_hash;
                        ws->blob         = stash_blob;
                        ws->csz          = stash_csz;
                        ws->usz          = stash_usz;
                        ws->last_used    = ++s_pbc_wlz4_tick;
                        ws->refcount     = 0u;
                        ws->valid        = true;
                        ws->pending_free = false;
                        s_pbc_wlz4_bytes += (size_t)stash_csz;
                        stash_blob        = NULL;
                    }
                }
            }
        }

        if (s_pbc_loads <= 4u || (s_pbc_loads & 15u) == 0u) {
            should_log     = true;
            log_loads      = s_pbc_loads;
            log_hits       = s_pbc_hits;
            log_wlz4_hits  = s_pbc_wlz4_hits;
            log_wlz4_bytes = s_pbc_wlz4_bytes;
        }
    } else {
        s_pbc_slots[victim].valid     = false;
        s_pbc_slots[victim].in_flight = false;
        s_pbc_slots[victim].stem[0]   = '\0';
        s_pbc_slots[victim].name_hash = 0u;
    }

    if (stash_blob) {
        free_list[nfree++] = stash_blob;
    }
    if (g_pbc_cache_cv) {
        wiiu_cond_broadcast(g_pbc_cache_cv);
    }
    wiiu_mutex_unlock(g_pbc_cache_lock);

    for (uint32_t i = 0u; i < nfree; i++) {
        pbc_wlz4_free(free_list[i]);
    }

    if (!pbc_ok) {
        static volatile uint32_t s_pbc_fail_logs = 0u;
        if (__atomic_fetch_add(&s_pbc_fail_logs, 1u, __ATOMIC_RELAXED) < 16u) {
            LOG("[pbc-cache/err] failed to load '%s.pbc' (wlz4_hit=%d loaded_ok=%d uncomp_sz=%u mem2_free=%zu KiB)\n",
                stem, from_wlz4_pool ? 1 : 0, loaded_ok ? 1 : 0, (unsigned)uncomp_sz,
                wiiu_mem2_free_bytes() >> 10);
        }
        return 0;
    }

    if (should_log) {
        LOG("[pbc-cache] loaded '%s.pbc' (%u B -> slot %u @ 0x%08llx, %s, loads=%u hits=%u wlz4_hits=%u pool=%zu KiB)\n",
            stem, (unsigned)pbc_sz, (unsigned)victim, (unsigned long long)slot_ga,
            from_wlz4_pool ? "wlz4-ram" : "romfs",
            (unsigned)log_loads, (unsigned)log_hits, (unsigned)log_wlz4_hits,
            log_wlz4_bytes >> 10);
    }
    acnh_clock_tick(ACNH_CLK_PROGRESS);
    (void)loader_check_mem_pressure("pbc_load");
    return slot_ga;
}

// ============================================================================
// Proactive 4-Tier Memory Pressure Controller (GREEN / YELLOW / ORANGE / RED)
// ============================================================================
static uint32_t loader_site_tag(const char *site) {
    uint32_t h = 2166136261u;
    if (!site) return h;
    for (const unsigned char *p = (const unsigned char *)site; *p; p++) {
        h ^= (uint32_t)*p;
        h *= 16777619u;
    }
    return h;
}

static uint32_t pbc_cache_active_count(void) {
    if (!g_pbc_cache_lock) return 0u;
    uint32_t cnt = 0u;
    if (!wiiu_mutex_trylock(g_pbc_cache_lock)) return 0u;
    for (uint32_t i = 0u; i < PBC_CACHE_SLOTS; i++) {
        if (s_pbc_slots[i].valid) cnt++;
    }
    wiiu_mutex_unlock(g_pbc_cache_lock);
    return cnt;
}

static AcnhMemPressure loader_check_mem_pressure_ex(const char *site, Cpu *c) {
    static uint32_t s_last_check_ms       = 0u;
    static uint32_t s_last_fdr_ms         = 0u;
    static uint32_t s_last_orange_empty_ms = 0u;
    static uint32_t s_last_tier           = (uint32_t)MEM_PRESSURE_GREEN;

    // Never run proactive cache reclaim or Ares HM draining during early boot
    // (before the first rendered frame): boot-time resource heaps (EffectStaticResHeap,
    // ResUnitMgr, StaticResUnitMgr) are actively populated across cores.
    if (__builtin_expect(wiiu_log_get_frame_count() == 0ull, 0)) {
        return MEM_PRESSURE_GREEN;
    }

    uint32_t now_ms    = (uint32_t)(wiiu_time_ns() / 1000000ull);
    if (now_ms == 0u) now_ms = 1u;
    uint32_t prev_tier = __atomic_load_n(&s_last_tier, __ATOMIC_RELAXED);
    uint32_t last_ms   = __atomic_load_n(&s_last_check_ms, __ATOMIC_RELAXED);
    if (prev_tier < (uint32_t)MEM_PRESSURE_RED &&
        last_ms != 0u && (uint32_t)(now_ms - last_ms) < 250u) {
        return (AcnhMemPressure)prev_tier;
    }
    __atomic_store_n(&s_last_check_ms, now_ms, __ATOMIC_RELAXED);

    size_t mem2_free = wiiu_mem2_free_bytes();
    bool is_retail_policy = (&g_gx2_retail_mem_policy != NULL && g_gx2_retail_mem_policy) ||
                            is_retail_mem_mode();
    size_t orange_thresh = is_retail_policy ? (9u * 1024u * 1024u) : (12u * 1024u * 1024u);
    AcnhMemPressure tier = MEM_PRESSURE_GREEN;
    if (mem2_free < (6u * 1024u * 1024u)) {
        tier = MEM_PRESSURE_RED;
    } else if (mem2_free < orange_thresh) {
        tier = MEM_PRESSURE_ORANGE;
    } else if (mem2_free < (24u * 1024u * 1024u)) {
        tier = MEM_PRESSURE_YELLOW;
    }

    __atomic_store_n(&s_last_tier, (uint32_t)tier, __ATOMIC_RELAXED);
    acnh_telemetry_set_mem_pressure((uint32_t)tier);

    bool movie_draining = wiiu_mem2_movie_is_draining();
    if (movie_draining) {
        (void)pbc_wlz4_pool_reclaim();
    }

    if (tier == MEM_PRESSURE_GREEN) {
        return tier;
    }

    uint32_t last_fdr  = __atomic_load_n(&s_last_fdr_ms, __ATOMIC_RELAXED);
    uint32_t fdr_gap   = (tier == MEM_PRESSURE_RED)    ? 500u :
                         (tier == MEM_PRESSURE_ORANGE) ? 1000u : 2000u;
    bool emit_fdr      = ((uint32_t)tier > prev_tier) || (last_fdr == 0u) ||
                         ((uint32_t)(now_ms - last_fdr) >= fdr_gap);

    if (tier == MEM_PRESSURE_YELLOW) {
        // Never evict statically-reserved guest-arena g_pbc_cache slots (frees 0 B of MEM2!).
        if (emit_fdr) {
            uint32_t tag       = loader_site_tag(site);
            uint32_t spill_cnt = __atomic_load_n(&g_scene_spill_cnt, __ATOMIC_RELAXED);
            uint32_t pbc_used  = pbc_cache_active_count();
            uint32_t arg0      = ((spill_cnt & 0xFFFFu) << 16) | (pbc_used & 0xFFFFu);
            __atomic_store_n(&s_last_fdr_ms, now_ms, __ATOMIC_RELAXED);
            acnh_fdr_record(FDR_MEM_PRESSURE_YELLOW, FDR_SEV_WARN, tag, arg0, (uint64_t)mem2_free);
        }
        return tier;
    }

    // ORANGE (< 12 MiB) or RED (< 6 MiB): proactive reclaim.
    // Reclaim the tiny (~50 KiB) host-MEM2 WLZ4 compressed PBC RAM pool ONLY on RED (< 6 MiB)
    // or movie draining — NEVER at ORANGE (8-10 MiB), because evicting 50 KiB saves negligible
    // MEM2 while discarding all 38 island FldOut*_pbc blobs and forcing RomFS index lookups
    // after g_rom.tables eviction; never evict the statically-reserved 16-slot guest-RAM g_pbc_cache!
    uint32_t ev = 0u;
    bool did_reclaim = false;
    if (tier == MEM_PRESSURE_RED || movie_draining) {
        ev = pbc_wlz4_pool_reclaim();
        if (ev > 0u) {
            did_reclaim = true;
            acnh_fdr_record(FDR_MEM_PBC_EVICT, FDR_SEV_INFO, loader_site_tag(site), ev, (uint64_t)mem2_free);
        }
    }
    bool freed_ds = false;
    uint32_t last_empty_ms = __atomic_load_n(&s_last_orange_empty_ms, __ATOMIC_RELAXED);
    bool orange_backoff = (tier == MEM_PRESSURE_ORANGE && !movie_draining &&
                           last_empty_ms != 0u && (uint32_t)(now_ms - last_empty_ms) < 2000u);
    bool skip_decomp_reclaim = orange_backoff ||
                               (tier == MEM_PRESSURE_ORANGE &&
                                site != NULL &&
                                (strcmp(site, "zstd_decomp") == 0 ||
                                 strcmp(site, "szs_decomp") == 0) &&
                                wiiu_mem2_movie_free_bytes() >= (4u << 20) &&
                                wiiu_mem2_movie_max_alloc_bytes(256u) >= (2u << 20));
    if (!skip_decomp_reclaim) {
        freed_ds = loader_zstd_free_idle_dstream();
        if (freed_ds) {
            acnh_anom_add(ANOM_MEM_RECLAIM_BYTES_KB, 128u);
        }
        fs_wiiu_reclaim_cache();
        did_reclaim = true;
    }
    if (c != NULL) {
        uint32_t max_d = (tier == MEM_PRESSURE_RED) ? 32u : 12u;
        (void)ares_hm_drain_unused(c, g_res_unit_ares_hm, max_d);
        (void)ares_hm_drain_unused(c, g_static_ares_hm,   max_d);
        (void)ares_hm_drain_unused(c, g_ui_icon_ares_hm,  max_d);
        did_reclaim = true;
    }
    if (tier == MEM_PRESSURE_ORANGE && !did_reclaim && !emit_fdr) {
        return tier;
    }
    size_t mem2_after = did_reclaim ? wiiu_mem2_free_bytes() : mem2_free;
    if (tier == MEM_PRESSURE_ORANGE && did_reclaim && !movie_draining) {
        size_t gained = (mem2_after > mem2_free) ? (mem2_after - mem2_free) : 0u;
        if (gained < (64u << 10) && !freed_ds) {
            __atomic_store_n(&s_last_orange_empty_ms, now_ms, __ATOMIC_RELAXED);
        } else {
            __atomic_store_n(&s_last_orange_empty_ms, 0u, __ATOMIC_RELAXED);
        }
    } else if (tier == MEM_PRESSURE_RED) {
        __atomic_store_n(&s_last_orange_empty_ms, 0u, __ATOMIC_RELAXED);
    }
    if (mem2_after > mem2_free) {
        uint32_t reclaimed_kb = (uint32_t)((mem2_after - mem2_free) >> 10);
        if (reclaimed_kb > 0u) {
            acnh_anom_add(ANOM_MEM_RECLAIM_BYTES_KB, reclaimed_kb);
            acnh_fdr_record(FDR_MEM_RECLAIM_OK, FDR_SEV_INFO, loader_site_tag(site), reclaimed_kb, (uint64_t)mem2_after);
        }
    }

    if (tier == MEM_PRESSURE_ORANGE) {
        if (emit_fdr) {
            uint32_t tag       = loader_site_tag(site);
            uint32_t spill_cnt = __atomic_load_n(&g_scene_spill_cnt, __ATOMIC_RELAXED);
            uint32_t pbc_used  = pbc_cache_active_count();
            uint32_t arg0      = ((spill_cnt & 0xFFFFu) << 16) | (pbc_used & 0xFFFFu);
            __atomic_store_n(&s_last_fdr_ms, now_ms, __ATOMIC_RELAXED);
            acnh_fdr_record(FDR_MEM_PRESSURE_ORANGE, FDR_SEV_WARN, tag, arg0, (uint64_t)mem2_after);
            LOG("[mem-pressure] ORANGE site=%s mem2_free=%zu KiB (after=%zu KiB) spills=%u pbc=%u ev=%u ds=%d\n",
                site ? site : "?", mem2_free >> 10, mem2_after >> 10,
                (unsigned)spill_cnt, (unsigned)pbc_used, (unsigned)ev, freed_ds ? 1 : 0);
        }
    } else {
        acnh_anom_add(ANOM_MEM_PRESSURE_EVENTS, 1u);
        if (emit_fdr) {
            uint32_t tag       = loader_site_tag(site);
            uint32_t spill_cnt = __atomic_load_n(&g_scene_spill_cnt, __ATOMIC_RELAXED);
            uint32_t pbc_used  = pbc_cache_active_count();
            uint32_t arg0      = ((spill_cnt & 0xFFFFu) << 16) | (pbc_used & 0xFFFFu);
            __atomic_store_n(&s_last_fdr_ms, now_ms, __ATOMIC_RELAXED);
            acnh_fdr_record(FDR_MEM_PRESSURE_RED, FDR_SEV_ERROR, tag, arg0, (uint64_t)mem2_after);
            LOG("[mem-pressure] RED site=%s mem2_free=%zu KiB (after=%zu KiB) spills=%u pbc=%u ev=%u ds=%d\n",
                site ? site : "?", mem2_free >> 10, mem2_after >> 10,
                (unsigned)spill_cnt, (unsigned)pbc_used, (unsigned)ev, freed_ds ? 1 : 0);
        }
    }
    return tier;
}

static AcnhMemPressure loader_check_mem_pressure(const char *site) {
    return loader_check_mem_pressure_ex(site, NULL);
}

static void hle_pbc_find_fldout_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x01169660ull);
    uint64_t hit = pbc_cache_lookup_or_load_ss(c->x[1]);
    if (hit != 0) {
        c->x[0] = hit;
        return;
    }
    if (s_orig) s_orig(c);
}

static void hle_res_handle_is_ready_pbc_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x010c6930ull);
    uint64_t lr = c->x[30];
    if (lr == 0x116d1bcull && c->x[22] == 0) {
        char stem[48];
        if (pbc_extract_fldout_stem(c->x[20], stem, sizeof(stem))) {
            c->x[0] = 1ull;
            return;
        }
    }
    if (s_orig) s_orig(c);
}

static uint64_t g_empty_road_archive_ga = 0ull;

static void hle_res_handle_get_archive_pbc_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (!s_orig) s_orig = dispatch_lookup(0x010c69e0ull);
    uint64_t lr = c->x[30];
    if (lr == 0x116d1d8ull && c->x[22] == 0) {
        char stem[48];
        if (pbc_extract_fldout_stem(c->x[20], stem, sizeof(stem))) {
            c->x[0] = PBC_ARCHIVE_SENTINEL;
            return;
        }
    }
    if (c->x[0] < GUEST_LO || c->x[0] + 0x100ull > GUEST_HI) {
        c->x[0] = 0ull;
    } else if (s_orig) {
        s_orig(c);
    }
    // f_1667aa0 (lr=0x01669338) iterates skipped retail Model/FldUnitRoad* slots and reads
    // [x0+0x08] -> [x21+0x20] -> *(u16*)[x8+0xdc] without a NULL check, then skips when == 0.
    if (lr == 0x01669338ull && c->x[0] == 0ull && g_empty_road_archive_ga != 0ull) {
        c->x[0] = g_empty_road_archive_ga;
    }
}

static void hle_archive_res_get_file_pbc_wrap(Cpu *c) {
    static GuestFn s_orig = NULL;
    if (__builtin_expect(c->x[0] == PBC_ARCHIVE_SENTINEL, 0)) {
        c->x[0] = pbc_cache_lookup_or_load_ss(c->x[1]);
        return;
    }
    if (!s_orig) s_orig = dispatch_lookup(0x02c84e50ull);
    if (s_orig) s_orig(c);
}

void loader_load(const char *exefs_dir) {
    if (!exefs_dir) FATAL("loader_load: exefs_dir is NULL");
    // Boot-initialize loader mutexes ONCE before any guest threads exist (zero lazy-init race!).
    loader_decomp_fastlocks_ensure();
    if (!g_actor_heap_lock)     g_actor_heap_lock     = wiiu_mutex_create();
    if (!s_decomp_work_lock)    s_decomp_work_lock    = wiiu_mutex_create();
    if (!g_pbc_cache_lock)      g_pbc_cache_lock      = wiiu_mutex_create();
    if (!g_pbc_cache_cv)        g_pbc_cache_cv        = wiiu_cond_create();
    wiiu_register_mem2_reclaim_cb(35, pbc_wlz4_pool_reclaim_cb);
    if (!g_doubutsugo_lock)     g_doubutsugo_lock     = wiiu_mutex_create();
    if (!g_ares_lifecycle_lock) g_ares_lifecycle_lock = wiiu_mutex_create();
    if (!s_font_update_mtx)     s_font_update_mtx     = wiiu_mutex_create();
    if (!s_font_update_cv)      s_font_update_cv      = wiiu_cond_create();
    if (g_empty_road_archive_ga == 0ull) {
        uint64_t ga = hle_alloc_guest(256ull);
        if (ga >= GUEST_LO && ga + 256ull <= GUEST_HI) {
            g_zero(ga, 256u);
            g_st64(ga + 0x08ull, ga);
            g_st64(ga + 0x20ull, ga);
            g_empty_road_archive_ga = ga;
        }
    }
    g_nmodules = 0;
    memset(g_mod_hash, 0, sizeof(g_mod_hash));

    // Load `main` at MAIN_BASE (.text skipped, .rodata..bss ends before HLE_BASE) and `sdk` at SDK_BASE (before STACK_BASE).
    // `subsdk0` (nn::movie) is intentionally skipped and replaced by movie_wiiu.c HLE.
    struct {
        const char *name;
        uint64_t    base;
        uint64_t    limit;
    } specs[2] = {
        { "main", MAIN_BASE, HLE_BASE - MAIN_BASE  },
        { "sdk",  SDK_BASE,  STACK_BASE - SDK_BASE },
    };

    char path[512];
    for (int i = 0; i < 2; i++) {
        snprintf(path, sizeof(path), "%s/%s", exefs_dir, specs[i].name);
        Module *m = &g_modules[g_nmodules++];
        memset(m, 0, sizeof(*m));
        m->name = specs[i].name;
        load_nso(m, path, specs[i].base, specs[i].limit);
    }

    for (int i = 0; i < g_nmodules; i++) {
        relocate_module(&g_modules[i]);
    }

    patch_acnh_v100_heap_budgets(loader_module("main"));
    // Scale OekakiDrawerMap (1230x780 -> 512x320, -9.12 MiB in cScene); verified only 11 Oekaki functions read these globals.
    if (g_ld32(0x04122a60ull) == 1230u && g_ld32(0x04122a64ull) == 780u) {
        g_st32(0x04122a60ull, 512u);
        g_st32(0x04122a64ull, 320u);
        LOG("[loader] scaled OekakiDrawerMap 1230x780 -> 512x320 (-9.12 MiB cScene)\n");
    }
    uint64_t startup_sym = loader_find_symbol("nninitStartup");
    if (startup_sym == 0x01002510ull) {
        hle_override(startup_sym, hle_nninitStartup_compact, "nninitStartup");
    }
    uint64_t alias_create = loader_find_symbol("_ZN2nn2os6detail13ThreadManager22CreateAliasStackUnsafeEPNS0_10ThreadTypeE");
    uint64_t alias_destroy = loader_find_symbol("_ZN2nn2os6detail13ThreadManager23DestroyAliasStackUnsafeEPNS0_10ThreadTypeE");
    if (alias_create)  hle_override(alias_create,  hle_create_alias_stack_direct,  "CreateAliasStackUnsafe");
    if (alias_destroy) hle_override(alias_destroy, hle_destroy_alias_stack_direct, "DestroyAliasStackUnsafe");
    hle_override(0x05048460ull, hle_rlt_relocate,                "RelocationTable::Relocate");
    hle_override(0x050485c0ull, hle_rlt_unrelocate,              "RelocationTable::Unrelocate");
    hle_override(0x02b29570ull, hle_bfsha_init_fast,             "ShaderArchive::init");
    hle_override(0x02998110ull, hle_szs_try_decomp_from_device,  "SZSDecompressor::tryDecompFromDevice");
    hle_override(0x02998600ull, hle_szs_decomp_func,             "SZSDecompressor::decompFunc_");
    hle_override(0x0299b890ull, hle_szs_decomp_oneshot,          "SZSDecompressor::decomp");
    hle_override(0x029c2d50ull, hle_zstd_try_decomp_from_device, "ZstdDecompressor::tryDecompFromDevice");
    hle_override(0x029bb570ull, hle_zstd_decomp_oneshot,         "ZstdDecompressor::decomp");
    hle_override(0x029d7540ull, hle_texdata_init_wrap,           "agl::TextureData::initialize");
    hle_override(0x029c3d10ull, hle_gpumemblock_alloc_wrap,      "agl::GPUMemBlockBase::alloc");
    hle_override(0x011af3a0ull, hle_item_filter_apply_fast,      "ItemFilterSet::applyPredicate");
    hle_override(0x01169660ull, hle_pbc_find_fldout_wrap,        "ParkBgCollisionMgr::findPbcInFieldOut");
    hle_override(0x010c6930ull, hle_res_handle_is_ready_pbc_wrap, "ResHandle::isReady (FldOut pbc)");
    hle_override(0x010c69e0ull, hle_res_handle_get_archive_pbc_wrap, "ResHandle::getArchiveRes (FldOut pbc)");
    hle_override(0x02c84e50ull, hle_archive_res_get_file_pbc_wrap, "sead::ArchiveRes::getFile (FldOut pbc)");
    hle_override(0x0151cc30ull, hle_island_bfs_fast,             "FieldReachableArea::calc");
    hle_override(0x0156d640ull, hle_field_area_update_fast,      "FieldAreaMgr::updateReachableArea");
    hle_override(0x01009540ull, hle_configure_gsys_create_arg,      "App::System::configureGsysCreateArg");
    hle_override(0x02a2a130ull, hle_agl_renderer_init_wrap,         "agl::lyr::Renderer::initialize");
    hle_override(0x0109ad60ull, hle_ares_workbuf_init_wrap,         "App::ResMgr::initWorkBuf");
    hle_override(0x02a08280ull, hle_dyn_tex_alloc_wrap,             "agl::DynamicTextureAllocator::alloc");
    hle_override(0x02a08370ull, hle_dyn_tex_alloc_impl_wrap,        "agl::DynamicTextureAllocator::allocImpl");
    hle_override(0x02a23130ull, hle_agl_mempool_free_wrap,          "agl::detail::MemoryPool::free");
    hle_override(0x02a6dbc0ull, hle_shadow_dyntex_wrap,               "agl::DepthShadow::allocTex");
    hle_override(0x02b23d80ull, hle_model_scene_shadow_set_size_wrap, "gsys::ModelSceneShadow::setShadowSize");
    // Native HLE overrides for hot Horizon SDK TLS, Core, Mutex, CriticalSection & C++ guard functions
    extern void hle_nn_os_get_tls_value(Cpu *c);
    extern void hle_nn_os_set_tls_value(Cpu *c);
    extern void hle_nn_os_cs_enter(Cpu *c);
    extern void hle_nn_os_cs_try_enter(Cpu *c);
    extern void hle_nn_os_cs_leave(Cpu *c);
    extern void hle_nn_os_get_current_core_number(Cpu *c);
    extern void hle_nn_os_lock_mutex(Cpu *c);
    extern void hle_nn_os_try_lock_mutex(Cpu *c);
    extern void hle_nn_os_unlock_mutex(Cpu *c);
    extern void hle_sead_cs_lock(Cpu *c);
    extern void hle_sead_cs_try_lock(Cpu *c);
    extern void hle_sead_cs_unlock(Cpu *c);
    extern void hle_cxa_guard_acquire(Cpu *c);
    extern void hle_cxa_guard_release(Cpu *c);
    extern void hle_cxa_guard_abort(Cpu *c);
    hle_override(0x050cd5f0ull, hle_nn_os_get_tls_value,            "nn::os::GetTlsValue");
    hle_override(0x050cd610ull, hle_nn_os_set_tls_value,            "nn::os::SetTlsValue");
    hle_override(0x050d58c0ull, hle_nn_os_cs_enter,                 "InternalCriticalSection::Enter");
    hle_override(0x050d5980ull, hle_nn_os_cs_try_enter,             "InternalCriticalSection::TryEnter");
    hle_override(0x050d59b0ull, hle_nn_os_cs_leave,                 "InternalCriticalSection::Leave");
    hle_override(0x050cd3f0ull, hle_nn_os_get_current_core_number,  "nn::os::GetCurrentCoreNumber");
    hle_override(0x050ced60ull, hle_nn_os_get_current_core_number,  "nnosGetCurrentCoreNumber");
    hle_override(0x050d4780ull, hle_nn_os_get_current_core_number,  "ThreadManagerImplByHorizon::GetCurrentCoreNumber");
    hle_override(0x050cc4c0ull, hle_nn_os_lock_mutex,               "nn::os::LockMutex");
    hle_override(0x050cef00ull, hle_nn_os_lock_mutex,               "nnosLockMutex");
    hle_override(0x050cc510ull, hle_nn_os_try_lock_mutex,           "nn::os::TryLockMutex");
    hle_override(0x050cef10ull, hle_nn_os_try_lock_mutex,           "nnosTryLockMutex");
    hle_override(0x050cc5a0ull, hle_nn_os_unlock_mutex,             "nn::os::UnlockMutex");
    hle_override(0x050cef20ull, hle_nn_os_unlock_mutex,             "nnosUnlockMutex");
    hle_override(0x029a25a0ull, hle_sead_cs_lock,                   "sead::CriticalSection::lock");
    hle_override(0x029a25b0ull, hle_sead_cs_try_lock,               "sead::CriticalSection::tryLock");
    hle_override(0x029a25c0ull, hle_sead_cs_unlock,                 "sead::CriticalSection::unlock");
    hle_override(0x054c5f30ull, hle_cxa_guard_acquire,              "__cxa_guard_acquire");
    hle_override(0x054c5fe8ull, hle_cxa_guard_release,              "__cxa_guard_release");
    hle_override(0x054c6068ull, hle_cxa_guard_abort,                "__cxa_guard_abort");
    // Also override sdk <math.h> entrypoints directly in case any call resolves by guest VA
    static const char *const k_math_syms[] = {
        "sinf", "cosf", "sincosf", "tanf", "asinf", "acosf", "atanf", "atan2f",
        "sqrtf", "powf", "expf", "logf", "fmodf", "floorf", "ceilf",
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sqrt", "pow", "exp", "log", "fmod", "floor", "ceil",
    };
    for (size_t mi = 0; mi < sizeof(k_math_syms) / sizeof(k_math_syms[0]); mi++) {
        uint64_t ma = loader_find_symbol(k_math_syms[mi]);
        HostFn   mf = hle_lookup_impl(k_math_syms[mi]);
        if (ma && mf) hle_override(ma, mf, k_math_syms[mi]);
    }
    hle_override(0x0100bf50ull, hle_configure_framework_create_arg, "AppStarter::configureFrameworkCreateArg");
    hle_override(0x0298a750ull, hle_unit_heap_try_create_wrap,      "sead::UnitHeap::tryCreateWithBlockNum");
    hle_override(0x029a2aa0ull, hle_sead_thread_ctor_wrap,          "sead::Thread::Thread");
    extern void hle_cbcmac_aes128_update(Cpu *c);
    extern void hle_cbcmac_aes128_process_blocks(Cpu *c);
    extern void hle_aes128_ctr_update(Cpu *c);
    extern void hle_aes128_ctr_process_blocks(Cpu *c);
    extern void hle_aes128_ctr_oneshot(Cpu *c);
    extern void hle_aes128_ctr_partial(Cpu *c);
    extern void hle_murmur3_32_seed0(Cpu *c);
    extern void hle_murmur3_32(Cpu *c);
    hle_override(0x0500d810ull, hle_cbcmac_aes128_update,           "nn::crypto::CbcMacImpl::Update<Aes16>");
    hle_override(0x0500d990ull, hle_cbcmac_aes128_process_blocks,   "nn::crypto::CbcMacImpl::ProcessBlocks<Aes16>");
    hle_override(0x05000d00ull, hle_aes128_ctr_update,              "nn::crypto::CtrModeImpl<Aes16>::Update");
    hle_override(0x0500dd10ull, hle_aes128_ctr_process_blocks,      "nn::crypto::CtrModeImpl<Aes16>::ProcessBlocks");
    hle_override(0x05001220ull, hle_aes128_ctr_oneshot,             "nn::crypto::DecryptAes128Ctr");
    hle_override(0x05001630ull, hle_aes128_ctr_oneshot,             "nn::crypto::EncryptAes128Ctr");
    hle_override(0x05003400ull, hle_aes128_ctr_oneshot,             "nncryptoEncryptAes128Ctr");
    hle_override(0x05003410ull, hle_aes128_ctr_oneshot,             "nncryptoDecryptAes128Ctr");
    hle_override(0x050012f0ull, hle_aes128_ctr_partial,             "nn::crypto::DecryptAes128CtrPartial");
    hle_override(0x05001700ull, hle_aes128_ctr_partial,             "nn::crypto::EncryptAes128CtrPartial");
    hle_override(0x05003460ull, hle_aes128_ctr_partial,             "nncryptoEncryptAes128CtrPartial");
    hle_override(0x05003470ull, hle_aes128_ctr_partial,             "nncryptoDecryptAes128CtrPartial");
    hle_override(0x01025220ull, hle_murmur3_32_seed0,               "MurmurHash3_32_seed0");
    hle_override(0x01025230ull, hle_murmur3_32,                     "MurmurHash3_32");
    hle_override(0x0535cec0ull, hle_hid_vibration_node_update,      "nn::hid::VibrationNode::Update");
    hle_override(0x05350c10ull, hle_hid_detail_send_vibration_values, "nn::hid::detail::SendVibrationValues");
    hle_override(0x02669960ull, hle_rwlwrap_ctor_expand,            "RWLWrap::ctor (16 slots)");
    hle_override(0x02967710ull, hle_op_new_save_alias,              "sead::operator_new");
    hle_override(0x029678d0ull, hle_explicit_new_heap_diag,          "sead::operator_new (heap lifetime diag)");
    hle_override(0x02998820ull, hle_resource_factory_heap_diag,      "sead::ResourceFactory::create (heap lifetime diag)");
    hle_override(0x02967940ull, hle_op_new_arr_save_alias,          "sead::operator_new_array");
    hle_override(0x02983d80ull, hle_exp_heap_dtor_d2_wrap,          "sead::ExpHeap::~ExpHeap(D2)");
    hle_override(0x02983dc0ull, hle_exp_heap_dtor_d0_wrap,          "sead::ExpHeap::~ExpHeap(D0)");
    hle_override(0x02983e00ull, hle_exp_heap_try_create_wrap_00,    "sead::ExpHeap::tryCreate_00");
    hle_override(0x02983e10ull, hle_exp_heap_try_create_wrap,       "sead::ExpHeap::tryCreate");
    hle_override(0x02983340ull, hle_std_alloc_heap_try_create_wrap, "sead::StandardAllocatorHeap::tryCreate");
    hle_override(0x02984570ull, hle_exp_heap_free_all_wrap,         "sead::ExpHeap::freeAll");
    hle_override(0x029847e0ull, hle_exp_heap_try_alloc_wrap,        "sead::ExpHeap::tryAlloc");
    hle_override(0x02986fb0ull, hle_frame_heap_try_alloc_wrap,      "sead::FrameHeap::tryAlloc");
    hle_override(0x02985370ull, hle_exp_heap_free_wrap,             "sead::ExpHeap::free");
    hle_override(0x02985720ull, hle_exp_heap_resize_front_wrap,     "sead::ExpHeap::resizeFront");
    hle_override(0x02988e90ull, hle_heap_mgr_find_contain_heap_wrap, "sead::HeapMgr::findContainHeap");
    hle_override(0x029d81c0ull, hle_mydesign_tex_get_name_dirty_wrap, "agl::TextureData::getName (MyDesign dirty)");
    hle_override(0x029076f0ull, hle_font_update_tex_cache_wrap,     "TextureCache::UpdateTextureCache");
    gx2_tex_set_font_atlas_hook_active();
    hle_override(0x02908200ull, hle_font_complete_tex_cache_wrap,   "TextureCache::CompleteTextureCache");
    hle_override(0x02904a70ull, hle_font_get_glyph_w22,             "ScalableFont::GetGlyph (W22 plotting retry)");
    hle_override(0x02984220ull, hle_exp_heap_destroy_wrap,          "sead::ExpHeap::destroyAndGetAllocatableSize");
    hle_override(0x02984310ull, hle_exp_heap_free_and_get_allocatable_size_wrap, "sead::ExpHeap::freeAndGetAllocatableSize");
    hle_override(0x02984520ull, hle_exp_heap_is_include_wrap,       "sead::ExpHeap::isInclude");
    hle_override(0x031ea980ull, hle_ares_heap_mgr_finalize_safe,    "ares::HeapMgr::finalize (safe)");
    hle_override(0x031ead90ull, hle_ares_hm_clear_unused_safe,      "ares::HeapMgr::clearUnused (safe)");
    hle_override(0x031eb230ull, hle_ares_hm_try_evict_unused_safe,  "ares::HeapMgr::tryEvictUnused (safe)");
    hle_override(0x031fc9e0ull, hle_ares_try_unlink_unit_safe,      "ares::ResourceUnit::tryUnlinkFromMgr (safe)");
    hle_override(0x031f3cd0ull, hle_ares_release_unit_heap_guard,   "ares::ResourceSystem::releaseUnitHeap (guard)");
    hle_override(0x031f03a0ull, hle_ares_defrag_skip,               "ares::ResourceMgr::defragmentJob");
    hle_override(0x031ead60ull, hle_ares_mem_watchdog_ok,           "ares::HeapMgr::isShortage");
    hle_override(0x031ead70ull, hle_ares_mem_watchdog_ok,           "ares::HeapMgr::isFragmented");
    hle_override(0x01046b40ull, hle_actor_as_anim_guard,            "Actor::asAnimGuard");
    hle_override(0x01049570ull, hle_actor_load_guard,               "ActorMgr::loadJobGuard");
    hle_override(0x01411a20ull, hle_boot_q_time_diag,               "EventFlowQueryIsGamePlayTime");
    hle_override(0x013f4cd0ull, hle_boot_q_ctrl_diag,               "EventFlowQueryControllerIsConnected");
    hle_override(0x01465450ull, hle_eventflow_request_diag,         "EventFlowObserver");
    hle_override(0x01304f80ull, hle_bot_change_stage_diag,          "ChangeStageObserver");
    hle_override(0x031ed6d0ull, hle_bot_res_load_ev_diag,           "BotResLoadEvDiag");
    hle_override(0x014616d0ull, hle_evflow_mgr_calc_diag,           "EventFlowMgrCalcDiag");
    hle_override(0x014661e0ull, hle_evflow_res_poll_diag,           "EventFlowResPollDiag");
    hle_override(0x0265ff60ull, hle_xlink_ev_poll_diag,             "XLinkEvPollDiag");
    hle_override(0x01c24c10ull, hle_stage_wait_evflow_diag,         "StageWaitEvFlowDiag");
    rt_register_hook(0x01001620ull, hook_app_static_heap_size);
    rt_register_hook(0x01001630ull, hook_ui_heap_size);
    rt_register_hook(0x01001640ull, hook_save_heap_size);
    rt_register_hook(0x01005740ull, hook_res_mgr_static_size);
    rt_register_hook(0x01047660ull, hook_frustum_is_in_sphere);
    rt_register_hook(0x01058f00ull, hook_matrix34_set_inverse);
    rt_register_hook(0x029a8a10ull, hook_matrix44_set_inverse);
    rt_register_hook(0x01690fc0ull, hook_mydesign_copy_1x);
    rt_register_hook(0x02983e10ull, hook_exp_heap_try_create);
    hle_override(0x01047660ull, hle_frustum_is_in_sphere, "Frustum::isInSphere");
    hle_override(0x01058f00ull, hle_matrix34_set_inverse, "sead::Matrix34f::setInverse");
    hle_override(0x029a8a10ull, hle_matrix44_set_inverse, "sead::Matrix44f::setInverse");
    hle_override(0x029daa30ull, hle_agl_set_uniform,           "agl::UniformBlock::setUniform");
    hle_override(0x02bf9d30ull, hle_bars_get_wave_doubutsugo,  "aal::BarsProvider::getWave");
    game_hot_hle_register();
    game_hot_hle_t2_register();
    game_hot_hle_t3_register();
    game_hot_hle_t4_register();
    game_hot_hle_t5_register();
    game_hot_hle_t6_register();
    game_hot_hle_t7_register();
    game_hot_hle_t8_register();
    game_hot_hle_t9_register();
    game_hot_hle_t10_register();
    game_hot_hle_t11_register();
    game_hot_hle_t11_wk_register();
    game_hot_hle_t12_mdl_register();
    game_hot_hle_t12_nvn_register();
    game_hot_hle_t12_sys_register();
    game_hot_hle_t13_hk_register();
    game_hot_hle_t13_fld_register();
    game_hot_hle_t14_wait_register();
    game_hot_hle_t14_gfx_register();
    game_hot_hle_t15_draw_register();
    game_hot_hle_t15_ui_hk_register();
    game_hot_hle_t16_cull_register();
    game_hot_hle_t16_misc_register();
    game_hot_hle_t17_cloth_register();
    game_hot_hle_t18_phive_register();
    game_hot_hle_t19_p1_register();
    game_hot_hle_t18_p1_register();
    game_hot_hle_t20_cloth_sub_register();
    game_hot_hle_t20_cloth2_register();
    game_hot_hle_t20_hot_register();
    game_hot_hle_t21_island_register();
    game_hot_hle_t22_render_smp_register();
    game_hot_hle_t23_gsys_register();
    game_hot_hle_t23_world_register();
    game_hot_hle_t23_p1_register();
    game_hot_hle_t23_phive_register();
    game_hot_hle_t24_p1_hot_register();
    game_hot_hle_t25_phive_grp_register();
    game_hot_hle_t26_island_hot_register();
    game_hot_hle_t27_cold_leaves_register();
    game_hot_hle_t28_world_hot_register();
    game_hot_hle_t29_final_hot_register();
    game_hot_hle_t30_ui_draw_register();
    game_hot_hle_t31_audio_dsp_register();
    game_hot_hle_t32_player_p23_register();
    game_hot_hle_t33_island_cold_register();
    game_hot_hle_t34_p1_serial_register();
    game_hot_hle_t35_human_p23_register();
    game_hot_hle_t36_jq_nngfx_register();
    game_hot_hle_t37_xlink_p3_register();
    game_hot_hle_t38_phive_as_register();
    game_hot_hle_t39_field_jq_hot_register();
    game_hot_hle_t40_render_jq_register();
    game_hot_hle_t41_amc_p23_hot_register();
    game_hot_hle_t42_main_outside_register();
    game_hot_hle_t43_as_npc_hot_register();
    game_hot_hle_t44_amc_hot_register();
    game_hot_hle_t45_render_eui_k_register();
    game_hot_hle_t46_p1_walk_k_register();
    game_hot_hle_t47_p23_as_k_register();
    game_hot_hle_t48_register();
    game_hot_hle_t49_register();
    game_hot_hle_t50_register();
    game_hot_hle_t51_register();
    game_hot_hle_t52_register();
    game_hot_hle_t54_wave_q11_register();
    game_hot_hle_t55_wave_q13_register();
    game_hot_hle_t56_wave_w_register();
    register_game_hot_hle_t57_wave_w4();
    // Re-apply W23 sync save-write wrapper on 0x010d45c0 AFTER t34_p1_serial_register()
    // (hle_save_thread_push_job tail-calls native C hle_game_010d45c0 directly on non-save callers!)
    hle_override(0x010d45c0ull, hle_save_thread_push_job,           "SaveProcThread::pushJob");
    nn_os_hot_hle_register();
    fontll_hle_register();
    acnh_perf_register();
    // Wave T A2: 0x02aa1200 (agl::DepthShadow::draw) stays registered to acnh_perf_gate_depth_shadow
    // above (overriding t53_wave_q4's constructor binding); acnh_perf_gate_depth_shadow invokes
    // non-static native C hle_game_02aa1200(c) directly instead of dispatch_lookup(0x02aa1200) -> f_2aa1200.
    // W25: acnh_perf_register() overrides 0x0311ed90 & 0x0311eda0 with a pass-through wrapper that
    // calls dispatch_lookup(0x0311eda0) (the slow recompiled f_311eda0, bypassing t17's native C HLE!).
    // Disassembly proof (main_p8_071.c:1961): f_311ed90 is a 1-insn tail-branch thunk `b 0x0311eda0`.
    // Re-bind both 0x0311ed90 & 0x0311eda0 to t17's 0-ULP bit-exact native C hle_game_0311eda0!
    hle_override(0x0311ed90ull, hle_game_0311eda0, "hclSimulateOperator_thunk");
    hle_override(0x0311eda0ull, hle_game_0311eda0, "game_0311eda0_hcl_simulate_op");
    // W26: 0x02ab7c50 is a 1-insn tail-branch thunk `b 0x02ab7c60` in hot_0; bind it directly to t23_gsys's hle_game_02ab7c60!
    hle_override(0x02ab7c50ull, hle_game_02ab7c60, "gsys_Model_calcMtx_thunk");
    // Wave Q5: Re-bind 0x017371c0 (CloudDrawer::calc) to t53_wave_q4's native C HLE after acnh_perf_register()
    // so acnh_perf_gate_skydome never shadows it; hle_game_017371c0 queries acnh_perf_should_skip_cloud_math()
    // internally while ALWAYS executing 0x02ab8440 + 0x02ab8640 (ParkVR_m enqueue) every frame (zero strobe!).
    hle_override(0x017371c0ull, hle_game_017371c0, "game_017371c0_CloudDrawer_calc");
    // Wave Q13: Re-bind 0x0174d230 (EnvPalette::calc) & 0x01768dc0 (ParameterObj::lerp) to t55_wave_q13's
    // native C HLEs after acnh_perf_register() so slow dispatch_lookup wrappers never shadow them; both HLEs
    // preserve the exact 3 Hz / 90-frame dense-Island caches internally while inlining 0x01050110!
    hle_override(0x0174d230ull, hle_game_0174d230, "game_0174d230_EnvPalette_calc");
    hle_override(0x01768dc0ull, hle_game_01768dc0, "game_01768dc0_ParameterObj_lerp");
    wiiu_dcache_flush(g_ptr(GUEST_LO), (size_t)(HEAP_BASE - GUEST_LO));
}

Module *loader_module(const char *name) {
    if (!name) return NULL;
    for (int i = 0; i < g_nmodules; i++) {
        if (g_modules[i].name && strcmp(g_modules[i].name, name) == 0) {
            return &g_modules[i];
        }
    }
    return NULL;
}
