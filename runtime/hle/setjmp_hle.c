// Portable setjmp / longjmp across statically recompiled code on PowerPC32 / Cafe OS.
// Uses V128 (zero __uint128_t) and lazy heap-allocated per-thread slot tables (saves ~2.00 MiB .bss!).
#include <setjmp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __WIIU__
#include <coreinit/thread.h>
#endif

#include "cpu.h"
#include "hle_registry.h"
#include "kernel.h"
#include "rt.h"
#include "wiiu_platform.h"

#define SETJMP_MAX_THREADS 128
#define SETJMP_NSLOTS      32

typedef struct {
    uint64_t guest;   // guest jmp_buf VA (0 = free)
    uint64_t x[12];   // x19..x30
    uint64_t sp;
    V128     v[8];    // v8..v15 (callee-saved SIMD registers)
    uint64_t fpcr;
    jmp_buf  jb;
} JmpSlot;

typedef struct {
    unsigned next;
    JmpSlot  slots[SETJMP_NSLOTS];
} ThreadJmpTable;

typedef struct {
    uint64_t        thread_key;
    ThreadJmpTable *table;
} ThreadJmpEntry;

// Only 2 KiB in .bss (vs 2.00 MiB statically allocated); ThreadJmpTable allocated lazily on first setjmp per thread.
static ThreadJmpEntry g_entries[SETJMP_MAX_THREADS];
static int            g_high_water;
static WiiuMutex     *g_table_lock;

static uint64_t current_thread_key(const Cpu *c) {
    if (c && c->thread) return ((const KThread *)c->thread)->id;
    uint64_t tid = kernel_current_thread_id();
    if (tid) return tid;
#ifdef __WIIU__
    return (uint64_t)(uintptr_t)OSGetCurrentThread();
#else
    return (uint64_t)(uintptr_t)c;
#endif
}

static ThreadJmpTable *table_for(const Cpu *c, bool create) {
    uint64_t key = current_thread_key(c);
    if (!key) key = 1;
    if (!g_table_lock) {
        if (!create) return NULL;
        g_table_lock = wiiu_mutex_create();
    }
    wiiu_mutex_lock(g_table_lock);
    int free_idx = -1;
    for (int i = 0; i < g_high_water; i++) {
        if (g_entries[i].thread_key == key) {
            ThreadJmpTable *tbl = g_entries[i].table;
            wiiu_mutex_unlock(g_table_lock);
            return tbl;
        }
        if (free_idx < 0 && g_entries[i].thread_key == 0) {
            free_idx = i;
        }
    }
    if (!create) {
        wiiu_mutex_unlock(g_table_lock);
        return NULL;
    }
    if (free_idx < 0) {
        if (g_high_water >= SETJMP_MAX_THREADS) {
            wiiu_mutex_unlock(g_table_lock);
            FATAL("setjmp: exceeded %d concurrent threads", SETJMP_MAX_THREADS);
        }
        free_idx = g_high_water++;
    }
    // Allocate lazily outside or inside lock; setjmp table creation is rare (once per thread that calls setjmp).
    ThreadJmpTable *tbl = (ThreadJmpTable *)calloc(1, sizeof *tbl);
    if (!tbl) {
        wiiu_mutex_unlock(g_table_lock);
        FATAL("setjmp: OOM allocating per-thread table (%zu bytes)", sizeof *tbl);
    }
    g_entries[free_idx].table      = tbl;
    g_entries[free_idx].thread_key = key;
    wiiu_mutex_unlock(g_table_lock);
    return tbl;
}

void setjmp_thread_exit(uint64_t tid) {
    if (!tid || !g_table_lock) return;
    ThreadJmpTable *old = NULL;
    wiiu_mutex_lock(g_table_lock);
    for (int i = 0; i < g_high_water; i++) {
        if (g_entries[i].thread_key == tid) {
            old = g_entries[i].table;
            g_entries[i].table      = NULL;
            g_entries[i].thread_key = 0;
            break;
        }
    }
    while (g_high_water > 0 && g_entries[g_high_water - 1].thread_key == 0) {
        g_high_water--;
    }
    wiiu_mutex_unlock(g_table_lock);
    free(old);
}

static JmpSlot *find_slot(ThreadJmpTable *tbl, uint64_t guest) {
    if (!tbl || !guest) return NULL;
    for (int i = 0; i < SETJMP_NSLOTS; i++) {
        if (tbl->slots[i].guest == guest) return &tbl->slots[i];
    }
    return NULL;
}

void *rt_setjmp_slot(Cpu *c, uint64_t guest_jmp_buf) {
    ThreadJmpTable *tbl = table_for(c, true);
    JmpSlot *s = find_slot(tbl, guest_jmp_buf);
    if (!s) {
        s = &tbl->slots[tbl->next++ % SETJMP_NSLOTS];
        s->guest = guest_jmp_buf;
    }
    return &s->jb;
}

void rt_setjmp_save(Cpu *c, uint64_t guest_jmp_buf) {
    ThreadJmpTable *tbl = table_for(c, false);
    JmpSlot *s = find_slot(tbl, guest_jmp_buf);
    if (!s) FATAL("setjmp: no slot for 0x%llx", (unsigned long long)guest_jmp_buf);
    memcpy(s->x, &c->x[19], sizeof s->x);
    s->sp = c->sp;
    memcpy(s->v, &c->v[8], sizeof s->v);
    s->fpcr = c->fpcr;
}

static void do_longjmp(Cpu *c) {
    ThreadJmpTable *tbl = table_for(c, false);
    JmpSlot *s = find_slot(tbl, c->x[0]);
    if (!s) FATAL("longjmp to 0x%llx: no setjmp recorded on this thread", (unsigned long long)c->x[0]);
    int val = (int)(int32_t)c->x[1];
    memcpy(&c->x[19], s->x, sizeof s->x);
    c->sp = s->sp;
    memcpy(&c->v[8], s->v, sizeof s->v);
    c->fpcr = s->fpcr;
    c->x[0] = (uint64_t)(uint32_t)(val ? val : 1);
    longjmp(s->jb, 1);
}

void hle_longjmp(Cpu *c)  { do_longjmp(c); }
void hle__longjmp(Cpu *c) { do_longjmp(c); }

void hle_setjmp_register(void) {
    if (!g_table_lock) g_table_lock = wiiu_mutex_create();
    hle_register("longjmp",  hle_longjmp);
    hle_register("_longjmp", hle__longjmp);
}
