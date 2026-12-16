// Lightweight POSIX/pthread-backed WUT mock primitives for host TSan/ASan/UBSan verification.
#pragma once

#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef TRUE
#define TRUE 1
#endif
#ifndef FALSE
#define FALSE 0
#endif

typedef int32_t BOOL;
typedef int64_t OSTime;

#define WIIU_MOCK_TIMER_FREQ 62156250u
static const uint32_t OSTimerClockSpeed = WIIU_MOCK_TIMER_FREQ;

static inline uint64_t wut_mock_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline OSTime OSMillisecondsToTicks(uint64_t ms) {
    return (OSTime)((ms * (uint64_t)WIIU_MOCK_TIMER_FREQ) / 1000ull);
}

static inline void OSSleepTicks(OSTime ticks) {
    if (ticks <= 0) return;
    uint64_t ns = ((uint64_t)ticks * 1000000000ull) / (uint64_t)WIIU_MOCK_TIMER_FREQ;
    struct timespec req;
    req.tv_sec  = (time_t)(ns / 1000000000ull);
    req.tv_nsec = (long)(ns % 1000000000ull);
    nanosleep(&req, NULL);
}

// ---- OSFastMutex (64 bytes on macOS ARM64; matches _Static_assert <= 64)
typedef struct OSFastMutex {
    pthread_mutex_t m;
} OSFastMutex;

static inline void OSFastMutex_Init(OSFastMutex *m, const char *name) {
    (void)name;
    pthread_mutex_init(&m->m, NULL);
}

static inline void OSFastMutex_Lock(OSFastMutex *m) {
    pthread_mutex_lock(&m->m);
}

static inline BOOL OSFastMutex_TryLock(OSFastMutex *m) {
    return pthread_mutex_trylock(&m->m) == 0 ? TRUE : FALSE;
}

static inline void OSFastMutex_Unlock(OSFastMutex *m) {
    pthread_mutex_unlock(&m->m);
}

// ---- OSMutex
typedef struct OSMutex {
    pthread_mutex_t m;
} OSMutex;

static inline void OSInitMutex(OSMutex *m) {
    pthread_mutex_init(&m->m, NULL);
}

static inline void OSLockMutex(OSMutex *m) {
    pthread_mutex_lock(&m->m);
}

static inline BOOL OSTryLockMutex(OSMutex *m) {
    return pthread_mutex_trylock(&m->m) == 0 ? TRUE : FALSE;
}

static inline void OSUnlockMutex(OSMutex *m) {
    pthread_mutex_unlock(&m->m);
}

// ---- OSCondition (Cafe OS OSSignalCond wakes ALL waiters, equivalent to pthread_cond_broadcast)
typedef struct OSCondition {
    pthread_cond_t cv;
} OSCondition;

static inline void OSInitCond(OSCondition *cv) {
    pthread_cond_init(&cv->cv, NULL);
}

static inline void OSWaitCond(OSCondition *cv, OSMutex *m) {
    pthread_cond_wait(&cv->cv, &m->m);
}

static inline void OSSignalCond(OSCondition *cv) {
    pthread_cond_broadcast(&cv->cv);
}

// ---- OSEvent
#define OS_EVENT_MODE_MANUAL 0
#define OS_EVENT_MODE_AUTO   1

typedef struct OSEvent {
    pthread_mutex_t m;
    pthread_cond_t  cv;
    bool            signaled;
    int             mode;
} OSEvent;

static inline void OSInitEvent(OSEvent *ev, BOOL value, int mode) {
    pthread_mutex_init(&ev->m, NULL);
    pthread_cond_init(&ev->cv, NULL);
    ev->signaled = (value != FALSE);
    ev->mode     = mode;
}

static inline void OSSignalEvent(OSEvent *ev) {
    pthread_mutex_lock(&ev->m);
    ev->signaled = true;
    pthread_cond_broadcast(&ev->cv);
    pthread_mutex_unlock(&ev->m);
}

static inline void OSWaitEvent(OSEvent *ev) {
    pthread_mutex_lock(&ev->m);
    while (!ev->signaled) {
        pthread_cond_wait(&ev->cv, &ev->m);
    }
    if (ev->mode == OS_EVENT_MODE_AUTO) {
        ev->signaled = false;
    }
    pthread_mutex_unlock(&ev->m);
}

static inline BOOL OSWaitEventWithTimeout(OSEvent *ev, OSTime timeout_ticks) {
    uint64_t timeout_ns = (timeout_ticks > 0)
        ? (((uint64_t)timeout_ticks * 1000000000ull) / (uint64_t)WIIU_MOCK_TIMER_FREQ)
        : 0ull;
    struct timespec abs_ts;
    clock_gettime(CLOCK_REALTIME, &abs_ts);
    uint64_t total_ns = (uint64_t)abs_ts.tv_nsec + timeout_ns;
    abs_ts.tv_sec  += (time_t)(total_ns / 1000000000ull);
    abs_ts.tv_nsec  = (long)(total_ns % 1000000000ull);

    pthread_mutex_lock(&ev->m);
    while (!ev->signaled) {
        int rc = pthread_cond_timedwait(&ev->cv, &ev->m, &abs_ts);
        if (rc == ETIMEDOUT) break;
    }
    BOOL got = ev->signaled ? TRUE : FALSE;
    if (got && ev->mode == OS_EVENT_MODE_AUTO) {
        ev->signaled = false;
    }
    pthread_mutex_unlock(&ev->m);
    return got;
}

// ---- OSThread
#define OS_THREAD_ATTRIB_AFFINITY_CPU0 0x1u
#define OS_THREAD_ATTRIB_AFFINITY_CPU1 0x2u
#define OS_THREAD_ATTRIB_AFFINITY_CPU2 0x4u

typedef int (*OSThreadEntryPointFn)(int argc, const char **argv);

typedef struct OSThread {
    pthread_t            pt;
    OSThreadEntryPointFn entry;
    int                  argc;
    const char         **argv;
    int                  exit_code;
    bool                 created;
    bool                 started;
} OSThread;

static inline void *wut_mock_osthread_trampoline(void *arg) {
    OSThread *t = (OSThread *)arg;
    t->exit_code = t->entry ? t->entry(t->argc, t->argv) : 0;
    return NULL;
}

static inline OSThread *OSGetCurrentThread(void) {
    return (OSThread *)(uintptr_t)pthread_self();
}

static inline uint32_t OSGetCoreId(void) {
    return 0u;
}

static inline BOOL OSCreateThread(OSThread *thread, OSThreadEntryPointFn entry,
                                  int argc, char *argv, void *stack, uint32_t stackSize,
                                  int32_t priority, uint16_t attributes) {
    (void)stack;
    (void)stackSize;
    (void)priority;
    (void)attributes;
    memset(thread, 0, sizeof(*thread));
    thread->entry   = entry;
    thread->argc    = argc;
    thread->argv    = (const char **)argv;
    thread->created = true;
    return TRUE;
}

static inline void OSSetThreadName(OSThread *thread, const char *name) {
    (void)thread;
    (void)name;
}

static inline int32_t OSResumeThread(OSThread *thread) {
    if (!thread || !thread->created || thread->started) return 0;
    thread->started = true;
    if (pthread_create(&thread->pt, NULL, wut_mock_osthread_trampoline, thread) != 0) {
        thread->started = false;
        return -1;
    }
    return 1;
}

static inline BOOL OSJoinThread(OSThread *thread, int *threadResult) {
    if (!thread || !thread->started) return FALSE;
    pthread_join(thread->pt, NULL);
    thread->started = false;
    if (threadResult) *threadResult = thread->exit_code;
    return TRUE;
}
