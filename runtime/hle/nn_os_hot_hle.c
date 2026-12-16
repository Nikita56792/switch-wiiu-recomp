// Native C HLE implementations of hot Horizon OS (nn::os) SDK v1.0.0 primitives.
//
// Verified directly from ACNH v1.0.0 `sdk` NSO0 ARM64 disassembly (SDK_BASE = 0x05000000):
//   - LightEventType (12B):
//       +0x00 u32 state (0=NotSignaled, 1=NotSignaledWithWaiter, 2=Signaled)
//       +0x04 u8  isAutoClear (0=ManualClear, 1=AutoClear)
//       +0x05 u8  isInitialized
//   - MessageQueueType (0x44B):
//       +0x00 u64 waitlistNotFull.prev   +0x08 u64 waitlistNotFull.next  (empty iff next == mq)
//       +0x10 u64 waitlistNotEmpty.prev  +0x18 u64 waitlistNotEmpty.next (empty iff next == mq + 0x10)
//       +0x20 u64 buffer (uint64_t*)
//       +0x28 s32 maxCount               +0x2C s32 count
//       +0x30 s32 offsetRead             +0x34 u8  state
//       +0x38 u32 csQueue (InternalCriticalSection)
//       +0x3C u32 cvNotFull (InternalConditionVariable)
//       +0x40 u32 cvNotEmpty (InternalConditionVariable)
//   - EventType (0x24B):
//       +0x00 u64 waitlist.prev          +0x08 u64 waitlist.next (empty iff next == ev)
//       +0x10 u8  signaled               +0x12 u8  clearMode (0=Manual, 1=Auto)
//       +0x14 u64 broadcastCounter (lo@+0x14, hi@+0x18)
//       +0x1C u32 csEvent                +0x20 u32 cvSignaled
//   - ConditionVariableType:
//       +0x04 u32 cv (InternalConditionVariableImplByHorizon)
//   - MutexType:
//       +0x01 u8  isRecursive            +0x08 u32 lockLevel
//       +0x10 u64 owner (ThreadType*)    +0x18 u32 cs (InternalCriticalSection)
//   - ThreadType (pointed to by *(u64*)(tpidrro + 0x1F8)):
//       +0x80 u64 tls[32]                +0x1B0 u32 handle (mutex owner tag)
//
// Concurrency safety:
//   - Every atomic 32-bit guest word operation uses wiiu_atomic_lock(((uint32_t)ga >> 3) & 63u),
//     the exact same 64-bucket striped OSFastMutex table used by kernel.c and cpu_atomics.c.
//   - InternalConditionVariable::Signal / Broadcast checks the kernel-maintained waiter indicator
//     word (*cv) after a full memory barrier (sync / SEQ_CST): kernel.c sets *cv = 1 under g_klock
//     before releasing the mutex in svcWaitProcessWideKeyAtomic and only clears *cv = 0 under g_klock
//     when zero waiters remain, so *cv == 0 guarantees zero waiters and bypasses g_klock completely.
//   - TimedWaitLightEvent is fully native C (no lifted fallback), using wiiu_time_ns() + rt_svc(0x34).
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "cpu.h"
#include "guest_mem.h"
#include "kernel.h"
#include "nn_os_hot_hle.h"
#include "rt.h"
#include "wiiu_platform.h"

extern void hle_nn_os_lock_mutex(Cpu *c);
extern void hle_nn_os_unlock_mutex(Cpu *c);
extern void hle_nn_util_snprintf(Cpu *c);
extern void hle_nn_util_vsnprintf(Cpu *c);
extern void hle_nn_util_tsnprintf(Cpu *c);
extern void hle_nn_util_tvsnprintf(Cpu *c);

// ============================================================================
// Horizon constants & exact ACNH v1.0.0 `sdk` NSO guest VAs (SDK_BASE = 0x05000000)
// ============================================================================
#define NN_OS_WAITERS_BIT           0x40000000u
#define NN_OS_RESULT_MASK           0x003FFFFFu
#define NN_OS_R_INVALID_HANDLE      0x0000E401u
#define NN_OS_R_TIMEOUT             0x0000EA01u
#define NN_OS_R_CANCELLED           0x0000EC01u
#define NN_OS_R_INVALID_STATE       0x0000FA01u

#define NN_OS_ARB_WAIT_EQ           2u
#define NN_OS_ARB_SIGNAL_INC_EQ     1u
#define NN_OS_ARB_SIGNAL_MOD_EQ     2u

// LightEvent
#define ADDR_NN_OS_SIGNAL_LIGHT_EVENT           (SDK_BASE + 0x000CA4F0ull) // 0x050ca4f0
#define ADDR_NN_OS_SIGNAL_LIGHT_EVENT_IMPL      (SDK_BASE + 0x000CA500ull) // 0x050ca500
#define ADDR_NN_OS_CLEAR_LIGHT_EVENT            (SDK_BASE + 0x000CA650ull) // 0x050ca650
#define ADDR_NN_OS_WAIT_LIGHT_EVENT             (SDK_BASE + 0x000CA680ull) // 0x050ca680
#define ADDR_NN_OS_WAIT_LIGHT_EVENT_IMPL        (SDK_BASE + 0x000CA690ull) // 0x050ca690
#define ADDR_NN_OS_TRY_WAIT_LIGHT_EVENT         (SDK_BASE + 0x000CA800ull) // 0x050ca800
#define ADDR_NN_OS_TIMED_WAIT_LIGHT_EVENT       (SDK_BASE + 0x000CA850ull) // 0x050ca850
#define ADDR_NN_OS_TIMED_WAIT_LIGHT_EVENT_IMPL  (SDK_BASE + 0x000CA860ull) // 0x050ca860

// InternalConditionVariable & ConditionVariable
#define ADDR_NN_OS_SIGNAL_CV                    (SDK_BASE + 0x000C9E90ull) // 0x050c9e90
#define ADDR_NN_OS_BROADCAST_CV                 (SDK_BASE + 0x000C9EA0ull) // 0x050c9ea0
#define ADDR_NN_OS_WAIT_CV                      (SDK_BASE + 0x000C9EB0ull) // 0x050c9eb0
#define ADDR_NN_OS_NNOS_SIGNAL_CV               (SDK_BASE + 0x000CEF50ull) // 0x050cef50
#define ADDR_NN_OS_NNOS_BROADCAST_CV            (SDK_BASE + 0x000CEF60ull) // 0x050cef60
#define ADDR_NN_OS_NNOS_WAIT_CV                 (SDK_BASE + 0x000CEF70ull) // 0x050cef70
#define ADDR_NN_OS_ICV_SIGNAL                   (SDK_BASE + 0x000D52C0ull) // 0x050d52c0
#define ADDR_NN_OS_ICV_BROADCAST                (SDK_BASE + 0x000D52D0ull) // 0x050d52d0
#define ADDR_NN_OS_ICV_WAIT                     (SDK_BASE + 0x000D52E0ull) // 0x050d52e0

// MessageQueue
#define ADDR_NN_OS_SEND_MQ                      (SDK_BASE + 0x000CB7E0ull) // 0x050cb7e0
#define ADDR_NN_OS_TRY_SEND_MQ                  (SDK_BASE + 0x000CB8A0ull) // 0x050cb8a0
#define ADDR_NN_OS_JAM_MQ                       (SDK_BASE + 0x000CBAA0ull) // 0x050cbaa0
#define ADDR_NN_OS_TRY_JAM_MQ                   (SDK_BASE + 0x000CBB60ull) // 0x050cbb60
#define ADDR_NN_OS_RECEIVE_MQ                   (SDK_BASE + 0x000CBD60ull) // 0x050cbd60
#define ADDR_NN_OS_TRY_RECEIVE_MQ               (SDK_BASE + 0x000CBE10ull) // 0x050cbe10
#define ADDR_NN_OS_PEEK_MQ                      (SDK_BASE + 0x000CC000ull) // 0x050cc000
#define ADDR_NN_OS_TRY_PEEK_MQ                  (SDK_BASE + 0x000CC070ull) // 0x050cc070
#define ADDR_NN_OS_NNOS_SEND_MQ                 (SDK_BASE + 0x000CF1A0ull) // 0x050cf1a0
#define ADDR_NN_OS_NNOS_TRY_SEND_MQ             (SDK_BASE + 0x000CF1B0ull) // 0x050cf1b0
#define ADDR_NN_OS_NNOS_JAM_MQ                  (SDK_BASE + 0x000CF1D0ull) // 0x050cf1d0
#define ADDR_NN_OS_NNOS_TRY_JAM_MQ              (SDK_BASE + 0x000CF1E0ull) // 0x050cf1e0
#define ADDR_NN_OS_NNOS_RECEIVE_MQ              (SDK_BASE + 0x000CF200ull) // 0x050cf200
#define ADDR_NN_OS_NNOS_TRY_RECEIVE_MQ          (SDK_BASE + 0x000CF210ull) // 0x050cf210
#define ADDR_NN_OS_NNOS_PEEK_MQ                 (SDK_BASE + 0x000CF230ull) // 0x050cf230
#define ADDR_NN_OS_NNOS_TRY_PEEK_MQ             (SDK_BASE + 0x000CF240ull) // 0x050cf240

// Event
#define ADDR_NN_OS_SIGNAL_EVENT                 (SDK_BASE + 0x000CA200ull) // 0x050ca200
#define ADDR_NN_OS_CLEAR_EVENT                  (SDK_BASE + 0x000CA2B0ull) // 0x050ca2b0
#define ADDR_NN_OS_WAIT_EVENT                   (SDK_BASE + 0x000CA2E0ull) // 0x050ca2e0
#define ADDR_NN_OS_TRY_WAIT_EVENT               (SDK_BASE + 0x000CA360ull) // 0x050ca360
#define ADDR_NN_OS_NNOS_WAIT_EVENT              (SDK_BASE + 0x000CF0B0ull) // 0x050cf0b0
#define ADDR_NN_OS_NNOS_TRY_WAIT_EVENT          (SDK_BASE + 0x000CF0D0ull) // 0x050cf0d0
#define ADDR_NN_OS_NNOS_SIGNAL_EVENT            (SDK_BASE + 0x000CF0E0ull) // 0x050cf0e0
#define ADDR_NN_OS_NNOS_CLEAR_EVENT             (SDK_BASE + 0x000CF0F0ull) // 0x050cf0f0
#define ADDR_NN_OS_IPE_WAIT                     (SDK_BASE + 0x000D4D90ull) // 0x050d4d90

// TLS C wrappers, GetCurrentThread, SdkMutexType, InternalCriticalSection::IsLockedByCurrentThread
#define ADDR_NN_OS_NNOS_GET_TLS_VALUE           (SDK_BASE + 0x000CF370ull) // 0x050cf370
#define ADDR_NN_OS_NNOS_SET_TLS_VALUE           (SDK_BASE + 0x000CF380ull) // 0x050cf380
#define ADDR_NN_OS_GET_CURRENT_THREAD           (SDK_BASE + 0x000CD2F0ull) // 0x050cd2f0
#define ADDR_NN_OS_CS_IS_LOCKED_BY_CUR_THREAD   (SDK_BASE + 0x000D5A40ull) // 0x050d5a40
#define ADDR_NN_OS_SDK_MUTEX_IS_LOCKED          (SDK_BASE + 0x000CCA00ull) // 0x050cca00
#define ADDR_NN_OS_SDK_MUTEX_LOCK               (SDK_BASE + 0x000CCA20ull) // 0x050cca20
#define ADDR_NN_OS_SDK_MUTEX_TRY_LOCK           (SDK_BASE + 0x000CCA60ull) // 0x050cca60
#define ADDR_NN_OS_SDK_MUTEX_UNLOCK             (SDK_BASE + 0x000CCAA0ull) // 0x050ccaa0

// TickManager / nn::os::ConvertToTimeSpan & ConvertToTick
#define ADDR_NN_OS_TICK_MGR_CONVERT_TO_TIMESPAN (SDK_BASE + 0x000D0620ull) // 0x050d0620
#define ADDR_NN_OS_CONVERT_TO_TIMESPAN          (SDK_BASE + 0x000CDCD0ull) // 0x050cdcd0
#define ADDR_NN_OS_TICK_MGR_CONVERT_TO_TICK     (SDK_BASE + 0x000D06B0ull) // 0x050d06b0
#define ADDR_NN_OS_CONVERT_TO_TICK              (SDK_BASE + 0x000CDCF0ull) // 0x050cdcf0

// sead::Event (LightEventType at this+0x20) & sead::MessageQueue (MessageQueueType at this+0x00)
// Verified directly from ACNH v1.0.0 `main` NSO0 ARM64 disassembly (MAIN_BASE = 0x01000000).
#define ADDR_SEAD_EVENT_WAIT                    (MAIN_BASE + 0x019A27D0ull) // 0x029a27d0
#define ADDR_SEAD_EVENT_WAIT_TIMED              (MAIN_BASE + 0x019A27E0ull) // 0x029a27e0
#define ADDR_SEAD_EVENT_SET_SIGNAL              (MAIN_BASE + 0x019A2810ull) // 0x029a2810
#define ADDR_SEAD_EVENT_RESET_SIGNAL            (MAIN_BASE + 0x019A2820ull) // 0x029a2820
#define ADDR_SEAD_MQ_PUSH                       (MAIN_BASE + 0x019A28E0ull) // 0x029a28e0
#define ADDR_SEAD_MQ_POP                        (MAIN_BASE + 0x019A2900ull) // 0x029a2900
#define ADDR_SEAD_MQ_PEEK                       (MAIN_BASE + 0x019A2950ull) // 0x029a2950
#define ADDR_SEAD_MQ_JAM                        (MAIN_BASE + 0x019A29A0ull) // 0x029a29a0

// Helper guest callee for rare MultiWait holder wakeup lists
#define ADDR_NN_OS_MULTIWAIT_NOTIFY_WAKEUP      (SDK_BASE + 0x000D15B0ull) // 0x050d15b0

// nn::util::{SNPrintf, VSNPrintf, TSNPrintf, TVSNPrintf} (verified in exefs/sdk)
#define ADDR_NN_UTIL_VSNPRINTF                  (SDK_BASE + 0x0004E8C0ull) // 0x0504e8c0
#define ADDR_NN_UTIL_SNPRINTF                   (SDK_BASE + 0x0004E9A0ull) // 0x0504e9a0
#define ADDR_NN_UTIL_TVSNPRINTF                 (SDK_BASE + 0x0004EB70ull) // 0x0504eb70
#define ADDR_NN_UTIL_TSNPRINTF                  (SDK_BASE + 0x0004EBE0ull) // 0x0504ebe0

// nn::audio::VoiceInfoManager (200 Hz audren sync on Core 2, verified in exefs/sdk)
#define ADDR_NN_AUDIO_VIM_FLUSH_CACHE           (SDK_BASE + 0x0014E3E0ull) // 0x0514e3e0
#define ADDR_NN_AUDIO_VIM_UPDATE_RELATED        (SDK_BASE + 0x0014E530ull) // 0x0514e530
#define ADDR_NN_AUDIO_VIM_UPDATE_CR_IN_PARAM    (SDK_BASE + 0x0014E6E0ull) // 0x0514e6e0
#define ADDR_NN_AUDIO_VIM_UPDATE_VOICE_IN_PARAM (SDK_BASE + 0x0014E7A0ull) // 0x0514e7a0
#define ADDR_NN_AUDIO_VIM_UPDATE_OUT_STATUS     (SDK_BASE + 0x0014E860ull) // 0x0514e860

// ============================================================================
// Endian-safe barriers, inline rA=0 lwarx/stwcx. atomics, CS & CV helpers
// HARD INVARIANT: rA == 0 on EVERY lwarx/stwcx. (Cemu 2.6 JIT miscompiles rA != 0).
// ============================================================================
static inline void nn_os_full_barrier(void) {
#ifdef __WIIU__
    __asm__ volatile("sync" ::: "memory");
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

static inline void nn_os_release_barrier(void) {
#ifdef __WIIU__
    __asm__ volatile("lwsync" ::: "memory");
#else
    __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

static inline uint32_t nn_os_atomic_bucket(uint64_t ga) {
    return ((uint32_t)ga >> 3) & 63u;
}

#ifdef __WIIU__
static inline bool nn_ppc_cas32_le_acq(volatile uint32_t *wptr, uint32_t *expected_le, uint32_t desired_le) {
    uint32_t exp_be = __builtin_bswap32(*expected_le);
    uint32_t des_be = __builtin_bswap32(desired_le);
    uint32_t got_be;
    __asm__ __volatile__(
        "1: lwarx  %0, 0, %2\n\t"
        "   cmpw   %0, %3\n\t"
        "   bne-   2f\n\t"
        "   stwcx. %4, 0, %2\n\t"
        "   bne-   1b\n\t"
        "   lwsync\n\t"
        "2:"
        : "=&r"(got_be), "+m"(*wptr)
        : "r"(wptr), "r"(exp_be), "r"(des_be)
        : "cc", "memory"
    );
    if (__builtin_expect(got_be == exp_be, 1)) return true;
    *expected_le = __builtin_bswap32(got_be);
    return false;
}

static inline bool nn_ppc_cas32_le_rel(volatile uint32_t *wptr, uint32_t *expected_le, uint32_t desired_le) {
    uint32_t exp_be = __builtin_bswap32(*expected_le);
    uint32_t des_be = __builtin_bswap32(desired_le);
    uint32_t got_be;
    __asm__ __volatile__(
        "lwsync\n\t"
        "1: lwarx  %0, 0, %2\n\t"
        "   cmpw   %0, %3\n\t"
        "   bne-   2f\n\t"
        "   stwcx. %4, 0, %2\n\t"
        "   bne-   1b\n\t"
        "2:"
        : "=&r"(got_be), "+m"(*wptr)
        : "r"(wptr), "r"(exp_be), "r"(des_be)
        : "cc", "memory"
    );
    if (__builtin_expect(got_be == exp_be, 1)) return true;
    *expected_le = __builtin_bswap32(got_be);
    return false;
}

static inline bool nn_ppc_cas32_le_acqrel(volatile uint32_t *wptr, uint32_t *expected_le, uint32_t desired_le) {
    uint32_t exp_be = __builtin_bswap32(*expected_le);
    uint32_t des_be = __builtin_bswap32(desired_le);
    uint32_t got_be;
    __asm__ __volatile__(
        "lwsync\n\t"
        "1: lwarx  %0, 0, %2\n\t"
        "   cmpw   %0, %3\n\t"
        "   bne-   2f\n\t"
        "   stwcx. %4, 0, %2\n\t"
        "   bne-   1b\n\t"
        "   lwsync\n\t"
        "2:"
        : "=&r"(got_be), "+m"(*wptr)
        : "r"(wptr), "r"(exp_be), "r"(des_be)
        : "cc", "memory"
    );
    if (__builtin_expect(got_be == exp_be, 1)) return true;
    *expected_le = __builtin_bswap32(got_be);
    return false;
}
#endif

__attribute__((noinline))
static uint32_t nn_os_atomic_ld32_unaligned(const uint8_t *rawp, uint32_t ga32) {
    uint32_t b = (ga32 >> 3) & 63u;
    wiiu_atomic_lock(b);
    uint32_t v = le_ld32(rawp);
    wiiu_atomic_unlock(b);
    return v;
}

__attribute__((noinline))
static bool nn_os_atomic_cas32_unaligned(uint8_t *rawp, uint32_t ga32, uint32_t *expected_le, uint32_t desired_le) {
    uint32_t b = (ga32 >> 3) & 63u;
    wiiu_atomic_lock(b);
    uint32_t cur = le_ld32(rawp);
    bool ok = (cur == *expected_le);
    if (ok) le_st32(rawp, desired_le);
    else    *expected_le = cur;
    wiiu_atomic_unlock(b);
    return ok;
}

static inline uint32_t nn_os_atomic_ld32(const uint8_t *rawp, uint64_t ga) {
#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)rawp & 3u) == 0u, 1)) {
        uint32_t v;
        __asm__ __volatile__(
            "lwbrx %0, 0, %1\n\t"
            "lwsync"
            : "=r"(v)
            : "r"(rawp), "m"(*(const volatile uint32_t *)rawp)
            : "memory"
        );
        return v;
    }
#endif
    return nn_os_atomic_ld32_unaligned(rawp, (uint32_t)ga);
}

static inline bool nn_os_atomic_cas32_acq(uint8_t *rawp, uint64_t ga, uint32_t *expected_le, uint32_t desired_le) {
#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)rawp & 3u) == 0u, 1)) {
        return nn_ppc_cas32_le_acq((volatile uint32_t *)rawp, expected_le, desired_le);
    }
#endif
    return nn_os_atomic_cas32_unaligned(rawp, (uint32_t)ga, expected_le, desired_le);
}

static inline bool nn_os_atomic_cas32_rel(uint8_t *rawp, uint64_t ga, uint32_t *expected_le, uint32_t desired_le) {
#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)rawp & 3u) == 0u, 1)) {
        return nn_ppc_cas32_le_rel((volatile uint32_t *)rawp, expected_le, desired_le);
    }
#endif
    return nn_os_atomic_cas32_unaligned(rawp, (uint32_t)ga, expected_le, desired_le);
}

static inline bool nn_os_atomic_cas32(uint8_t *rawp, uint64_t ga, uint32_t *expected_le, uint32_t desired_le) {
#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)rawp & 3u) == 0u, 1)) {
        return nn_ppc_cas32_le_acqrel((volatile uint32_t *)rawp, expected_le, desired_le);
    }
#endif
    return nn_os_atomic_cas32_unaligned(rawp, (uint32_t)ga, expected_le, desired_le);
}

static inline uint64_t nn_os_cur_thread_type(const Cpu *c) {
    return le_ld64(c->mem + (uint32_t)c->tpidrro + 0x1F8u);
}

static inline uint32_t nn_os_cur_thread_tag(const Cpu *c) {
    uint64_t ttype = nn_os_cur_thread_type(c);
    return le_ld32(c->mem + (uint32_t)ttype + 0x1B0u);
}

__attribute__((noinline))
static void nn_os_cs_enter_slow(Cpu *c, uint64_t cs_ga, uint32_t tag, uint32_t v) {
    uint8_t *rawp = c->mem + (uint32_t)cs_ga;
#ifdef __WIIU__
    // Wave I: Core 1 bounded ~12 us (750 TB ticks @ 62.15625 MHz) read-only spin-before-sleep.
    // ZERO lwarx/stwcx. inside spin (plain lwbrx + isync only) so we never disturb the owner's
    // release CAS on Core 0/2; retries CAS once when unlocked (0) and breaks immediately if a
    // waiter queues (NN_OS_WAITERS_BIT) or 750 TB ticks elapse.
    if (v != 0u && !(v & NN_OS_WAITERS_BIT) &&
        ((uintptr_t)rawp & 3u) == 0u &&
        wiiu_current_core() == WIIU_CORE_MAIN) {
        uint32_t t0;
        __asm__ __volatile__("mftb %0" : "=r"(t0));
        for (;;) {
            uint32_t cur;
            __asm__ __volatile__(
                "lwbrx %0, 0, %1\n\t"
                "isync"
                : "=r"(cur)
                : "r"(rawp), "m"(*(const volatile uint32_t *)rawp)
                : "memory"
            );
            if ((cur & ~NN_OS_WAITERS_BIT) == 0u) {
                v = 0u;
                if (nn_os_atomic_cas32_acq(rawp, cs_ga, &v, tag)) return;
                break;
            }
            v = cur;
            if (cur & NN_OS_WAITERS_BIT) break;
            uint32_t now;
            __asm__ __volatile__("mftb %0" : "=r"(now));
            if ((uint32_t)(now - t0) >= 750u) break;
        }
    }
#endif
    for (;;) {
        while (v != 0u && !(v & NN_OS_WAITERS_BIT)) {
            if (nn_os_atomic_cas32(rawp, cs_ga, &v, v | NN_OS_WAITERS_BIT)) {
                v |= NN_OS_WAITERS_BIT;
                break;
            }
        }
        if (v == 0u) {
            if (nn_os_atomic_cas32(rawp, cs_ga, &v, tag)) return;
            continue;
        }
        c->x[0] = (uint64_t)(v & ~NN_OS_WAITERS_BIT);
        c->x[1] = cs_ga;
        c->x[2] = (uint64_t)tag;
        rt_svc(c, 0x1Au, SDK_BASE + 0x000D591Cull);
        v = nn_os_atomic_ld32(rawp, cs_ga);
        if ((v & ~NN_OS_WAITERS_BIT) == tag) {
            return;
        }
    }
}

static inline void nn_os_cs_enter(Cpu *c, uint64_t cs_ga, uint32_t tag) {
    uint8_t *rawp = c->mem + (uint32_t)cs_ga;
    uint32_t v = 0u;
    if (__builtin_expect(nn_os_atomic_cas32_acq(rawp, cs_ga, &v, tag), 1)) {
        return;
    }
    nn_os_cs_enter_slow(c, cs_ga, tag, v);
}

static inline uint64_t nn_os_cs_try_enter(Cpu *c, uint64_t cs_ga, uint32_t tag) {
    uint8_t *rawp = c->mem + (uint32_t)cs_ga;
    uint32_t v = 0u;
    return nn_os_atomic_cas32_acq(rawp, cs_ga, &v, tag) ? 1ull : 0ull;
}

__attribute__((noinline))
static void nn_os_cs_leave_slow(Cpu *c, uint64_t cs_ga) {
    c->x[0] = cs_ga;
    rt_svc(c, 0x1Bu, SDK_BASE + 0x000D5A00ull);
}

static inline void nn_os_cs_leave(Cpu *c, uint64_t cs_ga, uint32_t tag) {
    uint8_t *rawp = c->mem + (uint32_t)cs_ga;
    uint32_t v = tag;
    if (__builtin_expect(nn_os_atomic_cas32_rel(rawp, cs_ga, &v, 0u), 1)) {
        return;
    }
    if (v & NN_OS_WAITERS_BIT) {
        nn_os_cs_leave_slow(c, cs_ga);
    }
}

__attribute__((noinline))
static void nn_os_cv_signal_slow(Cpu *c, uint64_t cv_ga, int32_t count, uint64_t svc_pc) {
    c->x[0] = cv_ga;
    c->x[1] = (uint64_t)(int64_t)count;
    rt_svc(c, 0x1Du, svc_pc);
}

static inline void nn_os_cv_signal_fast(Cpu *c, uint64_t cv_ga, int32_t count, uint64_t svc_pc) {
    nn_os_full_barrier();
    if (__builtin_expect(le_ld32(c->mem + (uint32_t)cv_ga) == 0u, 1)) {
        return;
    }
    nn_os_cv_signal_slow(c, cv_ga, count, svc_pc);
}

// Fast CV waiter check when caller ALREADY holds the paired InternalCriticalSection mutex
// (MessageQueue::csQueue / Event::csEvent): svcWaitProcessWideKeyAtomic sets *cv = 1 before
// releasing the paired mutex, so the caller's CS acquire already orders *cv visibility without
// a heavy hardware `sync`!
static inline void nn_os_cv_signal_locked_fast(Cpu *c, uint64_t cv_ga, int32_t count, uint64_t svc_pc) {
    if (__builtin_expect(le_ld32(c->mem + (uint32_t)cv_ga) == 0u, 1)) {
        return;
    }
    nn_os_cv_signal_slow(c, cv_ga, count, svc_pc);
}

__attribute__((noinline))
static bool nn_os_cv_wait_locked(Cpu *c, uint64_t cv_ga, uint64_t cs_ga, uint32_t tag, uint64_t svc_pc) {
    c->x[0] = cs_ga;
    c->x[1] = cv_ga;
    c->x[2] = (uint64_t)tag;
    c->x[3] = 0xFFFFFFFFFFFFFFFFull;
    rt_svc(c, 0x1Cu, svc_pc);
    uint32_t r = (uint32_t)c->x[0];
    if (__builtin_expect(r == 0u, 1)) {
        return true;
    }
    if ((r & NN_OS_RESULT_MASK) == NN_OS_R_CANCELLED) {
        rt_unwind_point();
        return false;
    }
    FATAL("nn::os InternalConditionVariable::Wait svcWaitProcessWideKeyAtomic failed: 0x%x (cv=0x%llx cs=0x%llx)",
          r, (unsigned long long)cv_ga, (unsigned long long)cs_ga);
    return false;
}

__attribute__((noinline))
static void nn_os_notify_multiwait_list_slow(Cpu *c, uint64_t sentinel_ga, uint64_t node) {
    uint8_t *mem = c->mem;
    while (node != sentinel_ga) {
        uint64_t multiwait_impl = le_ld64(mem + (uint32_t)node + 0x10u);
        uint64_t holder_base    = node - 0x18ull;
        uint64_t next_node      = le_ld64(mem + (uint32_t)node + 0x08u);
        c->x[0] = multiwait_impl;
        c->x[1] = holder_base;
        guest_call(c, ADDR_NN_OS_MULTIWAIT_NOTIFY_WAKEUP);
        node = next_node;
    }
}

static inline void nn_os_notify_multiwait_list(Cpu *c, uint64_t sentinel_ga) {
    uint64_t node = le_ld64(c->mem + (uint32_t)sentinel_ga + 0x08u);
    if (__builtin_expect(node == sentinel_ga, 1)) {
        return;
    }
    nn_os_notify_multiwait_list_slow(c, sentinel_ga, node);
}

// ============================================================================
// 1. LightEvent native C HLEs (zero-frame leaf fast paths + inline rA=0 lwarx/stwcx.)
// ============================================================================
__attribute__((noinline))
static void hle_nn_os_signal_light_event_slow(Cpu *c, uint32_t cur) {
    uint64_t ev_ga   = c->x[0];
    uint8_t *ep      = c->mem + (uint32_t)ev_ga;
    uint8_t  is_auto = ep[0x04u];

    for (;;) {
        if (cur == 2u) {
            return;
        }
        if (cur == 0u) {
            if (nn_os_atomic_cas32_rel(ep, ev_ga, &cur, 2u)) {
                return;
            }
            continue;
        }
        if (__builtin_expect(cur != 1u, 0)) {
            FATAL("nn::os::SignalLightEventImpl corrupt state %u at 0x%llx",
                  cur, (unsigned long long)ev_ga);
        }

        c->x[0] = ev_ga;
        if (is_auto != 0u) {
            c->x[1] = (uint64_t)NN_OS_ARB_SIGNAL_MOD_EQ;
            c->x[2] = 1ull;
            c->x[3] = 1ull;
            rt_svc(c, 0x35u, SDK_BASE + 0x000CA580ull);
        } else {
            c->x[1] = (uint64_t)NN_OS_ARB_SIGNAL_INC_EQ;
            c->x[2] = 1ull;
            c->x[3] = 0xFFFFFFFFull; // -1 (int32_t): wake all waiters
            rt_svc(c, 0x35u, SDK_BASE + 0x000CA5ECull);
        }

        uint32_t r  = (uint32_t)c->x[0];
        uint32_t rm = r & NN_OS_RESULT_MASK;
        if (r == 0u) {
            return;
        }
        if (rm == NN_OS_R_INVALID_STATE) {
            cur = 0u;
            continue;
        }
        if (rm == NN_OS_R_CANCELLED) {
            rt_unwind_point();
            return;
        }
        FATAL("nn::os::SignalLightEventImpl svcSignalToAddress failed: 0x%x (ev=0x%llx)",
              r, (unsigned long long)ev_ga);
    }
}

void hle_nn_os_signal_light_event(Cpu *c) {
    uint64_t ev_ga = c->x[0];
    uint8_t *ep    = c->mem + (uint32_t)ev_ga;
    uint32_t cur   = 0u;
#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)ep & 3u) == 0u, 1)) {
        if (__builtin_expect(nn_ppc_cas32_le_rel((volatile uint32_t *)ep, &cur, 2u), 1)) {
            return;
        }
        if (__builtin_expect(cur == 2u, 1)) {
            return;
        }
        hle_nn_os_signal_light_event_slow(c, cur);
        return;
    }
#endif
    hle_nn_os_signal_light_event_slow(c, 0u);
}

void hle_nn_os_clear_light_event(Cpu *c) {
    uint64_t ev_ga = c->x[0];
    uint8_t *ep    = c->mem + (uint32_t)ev_ga;
    uint32_t exp   = 2u;
    (void)nn_os_atomic_cas32(ep, ev_ga, &exp, 0u);
}

__attribute__((noinline))
static void hle_nn_os_wait_light_event_manual_slow(Cpu *c, uint32_t cur) {
    uint64_t ev_ga = c->x[0];
    uint8_t *ep    = c->mem + (uint32_t)ev_ga;

    for (;;) {
        if (cur == 2u) {
            return;
        }
        if (cur == 0u) {
            if (nn_os_atomic_cas32(ep, ev_ga, &cur, 1u)) {
                cur = 1u;
                break;
            }
            continue;
        }
        break;
    }

    if (__builtin_expect(cur != 1u, 0)) {
        FATAL("nn::os::WaitLightEventImpl(Manual) corrupt state %u at 0x%llx",
              cur, (unsigned long long)ev_ga);
    }

    c->x[0] = ev_ga;
    c->x[1] = (uint64_t)NN_OS_ARB_WAIT_EQ;
    c->x[2] = 1ull;
    c->x[3] = 0xFFFFFFFFFFFFFFFFull;
    rt_svc(c, 0x34u, SDK_BASE + 0x000CA78Cull);

    uint32_t r  = (uint32_t)c->x[0];
    uint32_t rm = r & NN_OS_RESULT_MASK;
    if (r == 0u || rm == NN_OS_R_INVALID_STATE) {
        nn_os_full_barrier();
        return;
    }
    if (rm == NN_OS_R_CANCELLED) {
        rt_unwind_point();
        nn_os_full_barrier();
        return;
    }
    FATAL("nn::os::WaitLightEventImpl(Manual) svcWaitForAddress failed: 0x%x (ev=0x%llx)",
          r, (unsigned long long)ev_ga);
}

__attribute__((noinline))
static void hle_nn_os_wait_light_event_auto_slow(Cpu *c, uint32_t cur) {
    uint64_t ev_ga = c->x[0];
    uint8_t *ep    = c->mem + (uint32_t)ev_ga;

    for (;;) {
        for (;;) {
            if (cur == 2u) {
                if (nn_os_atomic_cas32_acq(ep, ev_ga, &cur, 0u)) {
                    return;
                }
                continue;
            }
            if (cur == 0u) {
                if (nn_os_atomic_cas32(ep, ev_ga, &cur, 1u)) {
                    cur = 1u;
                    break;
                }
                continue;
            }
            break;
        }

        if (__builtin_expect(cur != 1u, 0)) {
            FATAL("nn::os::WaitLightEventImpl(Auto) corrupt state %u at 0x%llx",
                  cur, (unsigned long long)ev_ga);
        }

        c->x[0] = ev_ga;
        c->x[1] = (uint64_t)NN_OS_ARB_WAIT_EQ;
        c->x[2] = 1ull;
        c->x[3] = 0xFFFFFFFFFFFFFFFFull;
        rt_svc(c, 0x34u, SDK_BASE + 0x000CA714ull);

        uint32_t r  = (uint32_t)c->x[0];
        uint32_t rm = r & NN_OS_RESULT_MASK;
        if (r == 0u) {
            nn_os_full_barrier();
            return;
        }
        if (rm == NN_OS_R_INVALID_STATE) {
            cur = nn_os_atomic_ld32(ep, ev_ga);
            continue;
        }
        if (rm == NN_OS_R_CANCELLED) {
            rt_unwind_point();
            nn_os_full_barrier();
            return;
        }
        FATAL("nn::os::WaitLightEventImpl(Auto) svcWaitForAddress failed: 0x%x (ev=0x%llx)",
              r, (unsigned long long)ev_ga);
    }
}

void hle_nn_os_wait_light_event(Cpu *c) {
    uint8_t *ep      = c->mem + (uint32_t)c->x[0];
    uint8_t  is_auto = ep[0x04u];

#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)ep & 3u) == 0u, 1)) {
        if (__builtin_expect(is_auto == 0u, 1)) {
            // ManualClear fast path: single aligned lwbrx + lwsync, zero stack frame!
            uint32_t cur;
            __asm__ __volatile__(
                "lwbrx %0, 0, %1\n\t"
                "lwsync"
                : "=r"(cur)
                : "r"(ep), "m"(*(const volatile uint32_t *)ep)
                : "memory"
            );
            if (__builtin_expect(cur == 2u, 1)) {
                return;
            }
            hle_nn_os_wait_light_event_manual_slow(c, cur);
            return;
        } else {
            // AutoClear fast path: direct 2 -> 0 acquire CAS, zero stack frame!
            uint32_t exp = 2u;
            if (__builtin_expect(nn_ppc_cas32_le_acq((volatile uint32_t *)ep, &exp, 0u), 1)) {
                return;
            }
            hle_nn_os_wait_light_event_auto_slow(c, exp);
            return;
        }
    }
#endif
    uint32_t cur = nn_os_atomic_ld32(ep, c->x[0]);
    if (is_auto == 0u) {
        if (__builtin_expect(cur == 2u, 1)) return;
        hle_nn_os_wait_light_event_manual_slow(c, cur);
    } else {
        hle_nn_os_wait_light_event_auto_slow(c, cur);
    }
}

void hle_nn_os_try_wait_light_event(Cpu *c) {
    uint64_t ev_ga   = c->x[0];
    uint8_t *ep      = c->mem + (uint32_t)ev_ga;
    uint8_t  is_auto = ep[0x04u];

    if (is_auto == 0u) {
        uint32_t cur = nn_os_atomic_ld32(ep, ev_ga);
        c->x[0] = (cur == 2u) ? 1ull : 0ull;
        return;
    }

    uint32_t exp = 2u;
    c->x[0] = nn_os_atomic_cas32_acq(ep, ev_ga, &exp, 0u) ? 1ull : 0ull;
}

__attribute__((noinline))
static void nn_os_timed_wait_light_event_manual_slow(Cpu *c, uint64_t ev_ga, uint32_t cur, int64_t timeout_ns) {
    uint8_t *ep = c->mem + (uint32_t)ev_ga;

    for (;;) {
        if (cur == 2u) {
            nn_os_full_barrier();
            c->x[0] = 1ull;
            return;
        }
        if (timeout_ns <= 0) {
            nn_os_full_barrier();
            c->x[0] = 0ull;
            return;
        }
        if (cur == 0u) {
            if (nn_os_atomic_cas32(ep, ev_ga, &cur, 1u)) {
                cur = 1u;
                break;
            }
            continue;
        }
        break;
    }

    if (__builtin_expect(cur != 1u, 0)) {
        FATAL("nn::os::TimedWaitLightEventImpl(Manual) corrupt state %u at 0x%llx",
              cur, (unsigned long long)ev_ga);
    }

    c->x[0] = ev_ga;
    c->x[1] = (uint64_t)NN_OS_ARB_WAIT_EQ;
    c->x[2] = 1ull;
    c->x[3] = (uint64_t)timeout_ns;
    rt_svc(c, 0x34u, SDK_BASE + 0x000CA9ECull);

    uint32_t r  = (uint32_t)c->x[0];
    uint32_t rm = r & NN_OS_RESULT_MASK;
    if (r == 0u || rm == NN_OS_R_INVALID_STATE) {
        nn_os_full_barrier();
        c->x[0] = 1ull;
        return;
    }
    if (rm == NN_OS_R_TIMEOUT || rm == NN_OS_R_CANCELLED) {
        if (rm == NN_OS_R_CANCELLED) {
            rt_unwind_point();
        }
        nn_os_full_barrier();
        c->x[0] = 0ull;
        return;
    }
    FATAL("nn::os::TimedWaitLightEventImpl(Manual) svcWaitForAddress failed: 0x%x (ev=0x%llx)",
          r, (unsigned long long)ev_ga);
}

__attribute__((noinline))
static void nn_os_timed_wait_light_event_auto_slow(Cpu *c, uint64_t ev_ga, uint32_t cur, int64_t timeout_ns) {
    uint8_t *ep = c->mem + (uint32_t)ev_ga;

    if (timeout_ns <= 0) {
        while (cur == 2u) {
            if (nn_os_atomic_cas32_acq(ep, ev_ga, &cur, 0u)) {
                c->x[0] = 1ull;
                return;
            }
        }
        nn_os_full_barrier();
        c->x[0] = 0ull;
        return;
    }

    uint64_t now_ns      = wiiu_time_ns();
    uint64_t deadline_ns = ((uint64_t)timeout_ns > UINT64_MAX - now_ns)
                         ? UINT64_MAX
                         : (now_ns + (uint64_t)timeout_ns);
    int64_t  left_ns     = timeout_ns;
    bool     first       = true;

    for (;;) {
        for (;;) {
            if (cur == 2u) {
                if (nn_os_atomic_cas32_acq(ep, ev_ga, &cur, 0u)) {
                    c->x[0] = 1ull;
                    return;
                }
                continue;
            }
            if (cur == 0u) {
                if (!first) {
                    uint64_t tnow = wiiu_time_ns();
                    if (tnow >= deadline_ns) {
                        nn_os_full_barrier();
                        c->x[0] = 0ull;
                        return;
                    }
                    left_ns = (int64_t)(deadline_ns - tnow);
                }
                if (nn_os_atomic_cas32(ep, ev_ga, &cur, 1u)) {
                    cur = 1u;
                    break;
                }
                continue;
            }
            break;
        }

        if (__builtin_expect(cur != 1u, 0)) {
            FATAL("nn::os::TimedWaitLightEventImpl(Auto) corrupt state %u at 0x%llx",
                  cur, (unsigned long long)ev_ga);
        }

        if (!first) {
            uint64_t tnow = wiiu_time_ns();
            if (tnow >= deadline_ns) {
                nn_os_full_barrier();
                c->x[0] = 0ull;
                return;
            }
            left_ns = (int64_t)(deadline_ns - tnow);
        }
        first = false;

        c->x[0] = ev_ga;
        c->x[1] = (uint64_t)NN_OS_ARB_WAIT_EQ;
        c->x[2] = 1ull;
        c->x[3] = (uint64_t)left_ns;
        rt_svc(c, 0x34u, SDK_BASE + 0x000CA958ull);

        uint32_t r  = (uint32_t)c->x[0];
        uint32_t rm = r & NN_OS_RESULT_MASK;
        if (r == 0u) {
            nn_os_full_barrier();
            c->x[0] = 1ull;
            return;
        }
        if (rm == NN_OS_R_INVALID_STATE) {
            cur = nn_os_atomic_ld32(ep, ev_ga);
            continue;
        }
        if (rm == NN_OS_R_TIMEOUT || rm == NN_OS_R_CANCELLED) {
            if (rm == NN_OS_R_CANCELLED) {
                rt_unwind_point();
            }
            nn_os_full_barrier();
            c->x[0] = 0ull;
            return;
        }
        FATAL("nn::os::TimedWaitLightEventImpl(Auto) svcWaitForAddress failed: 0x%x (ev=0x%llx)",
              r, (unsigned long long)ev_ga);
    }
}

void hle_nn_os_timed_wait_light_event(Cpu *c) {
    uint64_t ev_ga      = c->x[0];
    int64_t  timeout_ns = (int64_t)c->x[1];
    uint8_t *ep         = c->mem + (uint32_t)ev_ga;
    uint8_t  is_auto    = ep[0x04u];

#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)ep & 3u) == 0u, 1)) {
        if (is_auto == 0u) {
            uint32_t cur;
            __asm__ __volatile__(
                "lwbrx %0, 0, %1\n\t"
                "lwsync"
                : "=r"(cur)
                : "r"(ep), "m"(*(const volatile uint32_t *)ep)
                : "memory"
            );
            if (__builtin_expect(cur == 2u, 1)) {
                c->x[0] = 1ull;
                return;
            }
            nn_os_timed_wait_light_event_manual_slow(c, ev_ga, cur, timeout_ns);
            return;
        } else {
            uint32_t exp = 2u;
            if (nn_ppc_cas32_le_acq((volatile uint32_t *)ep, &exp, 0u)) {
                c->x[0] = 1ull;
                return;
            }
            nn_os_timed_wait_light_event_auto_slow(c, ev_ga, exp, timeout_ns);
            return;
        }
    }
#endif
    uint32_t cur = nn_os_atomic_ld32(ep, ev_ga);
    if (is_auto == 0u) {
        if (__builtin_expect(cur == 2u, 1)) {
            c->x[0] = 1ull;
            return;
        }
        nn_os_timed_wait_light_event_manual_slow(c, ev_ga, cur, timeout_ns);
    } else {
        nn_os_timed_wait_light_event_auto_slow(c, ev_ga, cur, timeout_ns);
    }
}

// ============================================================================
// 2. InternalConditionVariableImplByHorizon & ConditionVariable native C HLEs
// ============================================================================
void hle_nn_os_icv_signal(Cpu *c) {
    nn_os_cv_signal_fast(c, c->x[0], 1, SDK_BASE + 0x000D52C4ull);
}

void hle_nn_os_icv_broadcast(Cpu *c) {
    nn_os_cv_signal_fast(c, c->x[0], -1, SDK_BASE + 0x000D52D4ull);
}

void hle_nn_os_icv_wait(Cpu *c) {
    uint64_t cv_ga = c->x[0];
    uint64_t cs_ga = c->x[1];
    uint32_t tag   = nn_os_cur_thread_tag(c);
    uint32_t owner = le_ld32(c->mem + (uint32_t)cs_ga) & ~NN_OS_WAITERS_BIT;
    if (__builtin_expect(owner != tag, 0)) {
        FATAL("nn::os InternalConditionVariable::Wait mutex not owned by current thread (owner=0x%x tag=0x%x)",
              owner, tag);
    }
    (void)nn_os_cv_wait_locked(c, cv_ga, cs_ga, tag, SDK_BASE + 0x000D5324ull);
}

void hle_nn_os_signal_cv(Cpu *c) {
    nn_os_cv_signal_fast(c, c->x[0] + 4ull, 1, SDK_BASE + 0x000D52C4ull);
}

void hle_nn_os_broadcast_cv(Cpu *c) {
    nn_os_cv_signal_fast(c, c->x[0] + 4ull, -1, SDK_BASE + 0x000D52D4ull);
}

void hle_nn_os_wait_cv(Cpu *c) {
    uint64_t cv_type_ga = c->x[0];
    uint64_t mtx_ga     = c->x[1];
    uint8_t *mem        = c->mem;
    uint8_t *mp         = mem + (uint32_t)mtx_ga;
    uint64_t ttype      = nn_os_cur_thread_type(c);
    if (__builtin_expect(le_ld64(mp + 0x10u) != ttype, 0)) {
        FATAL("nn::os::WaitConditionVariable mutex not owned by current thread (mtx=0x%llx)",
              (unsigned long long)mtx_ga);
    }

    uint32_t lvl = le_ld32(mp + 0x08u) - 1u;
    le_st32(mp + 0x08u, lvl);
    if (lvl == 0u) {
        le_st64(mp + 0x10u, 0ull);
    }

    uint32_t tag = le_ld32(mem + (uint32_t)ttype + 0x1B0u);
    if (!nn_os_cv_wait_locked(c, cv_type_ga + 4ull, mtx_ga + 0x18ull, tag, SDK_BASE + 0x000D5324ull)) {
        return;
    }

    le_st32(mp + 0x08u, le_ld32(mp + 0x08u) + 1u);
    le_st64(mp + 0x10u, nn_os_cur_thread_type(c));
}

// ============================================================================
// 3. MessageQueue native C HLEs (zero-frame leaf uncontended fast paths + zero-sync CV check)
// ============================================================================
static inline void mq_enqueue_back_locked(Cpu *c, uint64_t mq_ga, uint8_t *mp, int32_t max_cnt, int32_t cnt, uint64_t data) {
    int32_t  off_read = (int32_t)le_ld32(mp + 0x30u);
    uint64_t buf_ga   = le_ld64(mp + 0x20u);
    int32_t  idx      = off_read + cnt;
    if (idx >= max_cnt) idx -= max_cnt;
    le_st64(c->mem + (uint32_t)(buf_ga + (uint64_t)(int64_t)idx * 8ull), data);
    nn_os_release_barrier();
    le_st32(mp + 0x2Cu, (uint32_t)(cnt + 1));
    nn_os_cv_signal_locked_fast(c, mq_ga + 0x40ull, -1, SDK_BASE + 0x000D52D4ull);
    nn_os_notify_multiwait_list(c, mq_ga + 0x10ull);
}

static inline void mq_enqueue_front_locked(Cpu *c, uint64_t mq_ga, uint8_t *mp, int32_t max_cnt, int32_t cnt, uint64_t data) {
    int32_t  off_read = (int32_t)le_ld32(mp + 0x30u);
    uint64_t buf_ga   = le_ld64(mp + 0x20u);
    int32_t  idx      = (off_read < 1) ? (off_read + max_cnt - 1) : (off_read - 1);
    le_st64(c->mem + (uint32_t)(buf_ga + (uint64_t)(int64_t)idx * 8ull), data);
    le_st32(mp + 0x30u, (uint32_t)idx);
    nn_os_release_barrier();
    le_st32(mp + 0x2Cu, (uint32_t)(cnt + 1));
    nn_os_cv_signal_locked_fast(c, mq_ga + 0x40ull, -1, SDK_BASE + 0x000D52D4ull);
    nn_os_notify_multiwait_list(c, mq_ga + 0x10ull);
}

static inline void mq_dequeue_front_locked(Cpu *c, uint64_t out_ga, uint64_t mq_ga, uint8_t *mp, int32_t cnt) {
    int32_t  off_read = (int32_t)le_ld32(mp + 0x30u);
    uint64_t buf_ga   = le_ld64(mp + 0x20u);
    int32_t  max_cnt  = (int32_t)le_ld32(mp + 0x28u);
    uint64_t val      = le_ld64(c->mem + (uint32_t)(buf_ga + (uint64_t)(int64_t)off_read * 8ull));
    int32_t  next_off = off_read + 1;
    if (next_off >= max_cnt) next_off -= max_cnt;
    le_st32(mp + 0x2Cu, (uint32_t)(cnt - 1));
    le_st32(mp + 0x30u, (uint32_t)next_off);
    le_st64(c->mem + (uint32_t)out_ga, val);
    nn_os_cv_signal_locked_fast(c, mq_ga + 0x3Cull, -1, SDK_BASE + 0x000D52D4ull);
    nn_os_notify_multiwait_list(c, mq_ga);
}

__attribute__((noinline))
static void nn_os_cs_leave_ret_slow(Cpu *c, uint32_t cs_ga32, uint32_t v, uint32_t ret_val) {
    if (v & NN_OS_WAITERS_BIT) {
        c->x[0] = (uint64_t)cs_ga32;
        rt_svc(c, 0x1Bu, SDK_BASE + 0x000D5A00ull);
    }
    c->x[0] = (uint64_t)ret_val;
}

__attribute__((noinline))
static void nn_os_cs_leave_void_slow(Cpu *c, uint32_t cs_ga32, uint32_t v) {
    if (v & NN_OS_WAITERS_BIT) {
        c->x[0] = (uint64_t)cs_ga32;
        rt_svc(c, 0x1Bu, SDK_BASE + 0x000D5A00ull);
    }
}

__attribute__((noinline))
static void mq_post_enqueue_unlock_slow(Cpu *c, uint32_t tag, uint32_t set_ret1) {
    uint64_t mq_ga = c->x[0];
    uint8_t *mp    = c->mem + (uint32_t)mq_ga;
    if (le_ld32(mp + 0x40u) != 0u) {
        nn_os_cv_signal_slow(c, mq_ga + 0x40ull, -1, SDK_BASE + 0x000D52D4ull);
    }
    nn_os_notify_multiwait_list(c, mq_ga + 0x10ull);
    nn_os_cs_leave(c, mq_ga + 0x38ull, tag);
    if (set_ret1) c->x[0] = 1ull;
}

__attribute__((noinline))
static void mq_post_dequeue_unlock_slow(Cpu *c, uint32_t tag, uint32_t set_ret1) {
    uint64_t mq_ga = c->x[1];
    uint8_t *mp    = c->mem + (uint32_t)mq_ga;
    if (le_ld32(mp + 0x3Cu) != 0u) {
        nn_os_cv_signal_slow(c, mq_ga + 0x3Cull, -1, SDK_BASE + 0x000D52D4ull);
    }
    nn_os_notify_multiwait_list(c, mq_ga);
    nn_os_cs_leave(c, mq_ga + 0x38ull, tag);
    if (set_ret1) c->x[0] = 1ull;
}

__attribute__((noinline))
static void hle_nn_os_send_mq_slow(Cpu *c, uint32_t tag, uint32_t v, uint32_t locked) {
    uint64_t mq_ga = c->x[0];
    uint64_t data  = c->x[1];
    uint8_t *mp    = c->mem + (uint32_t)mq_ga;
    uint64_t cs_ga = mq_ga + 0x38ull;

    if (!locked) {
        nn_os_cs_enter_slow(c, cs_ga, tag, v);
    }
    int32_t max_cnt = (int32_t)le_ld32(mp + 0x28u);
    int32_t cnt     = (int32_t)le_ld32(mp + 0x2Cu);
    while (cnt >= max_cnt) {
        if (!nn_os_cv_wait_locked(c, mq_ga + 0x3Cull, cs_ga, tag, SDK_BASE + 0x000D5324ull)) {
            return;
        }
        max_cnt = (int32_t)le_ld32(mp + 0x28u);
        cnt     = (int32_t)le_ld32(mp + 0x2Cu);
    }
    mq_enqueue_back_locked(c, mq_ga, mp, max_cnt, cnt, data);
    nn_os_cs_leave(c, cs_ga, tag);
}

void hle_nn_os_send_mq(Cpu *c) {
    uint8_t *mem    = c->mem;
    uint32_t mq_ga32 = (uint32_t)c->x[0];
    uint8_t *mp     = mem + mq_ga32;
    uint64_t ttype  = le_ld64(mem + (uint32_t)c->tpidrro + 0x1F8u);
    uint32_t tag    = le_ld32(mem + (uint32_t)ttype + 0x1B0u);

#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)mp & 3u) == 0u, 1)) {
        uint32_t v = 0u;
        if (__builtin_expect(!nn_ppc_cas32_le_acq((volatile uint32_t *)(mp + 0x38u), &v, tag), 0)) {
            hle_nn_os_send_mq_slow(c, tag, v, 0u);
            return;
        }
        int32_t max_cnt = (int32_t)le_ld32(mp + 0x28u);
        int32_t cnt     = (int32_t)le_ld32(mp + 0x2Cu);
        if (__builtin_expect(cnt >= max_cnt, 0)) {
            hle_nn_os_send_mq_slow(c, tag, 0u, 1u);
            return;
        }
        int32_t  off_read = (int32_t)le_ld32(mp + 0x30u);
        uint32_t buf_ga32 = le_ld32(mp + 0x20u);
        int32_t  idx      = off_read + cnt;
        if (idx >= max_cnt) idx -= max_cnt;
        le_st64(mem + buf_ga32 + ((uint32_t)idx << 3), c->x[1]);
        nn_os_release_barrier();
        le_st32(mp + 0x2Cu, (uint32_t)(cnt + 1));
        if (__builtin_expect(le_ld32(mp + 0x40u) != 0u || le_ld32(mp + 0x18u) != (mq_ga32 + 0x10u), 0)) {
            mq_post_enqueue_unlock_slow(c, tag, 0u);
            return;
        }
        uint32_t u = tag;
        if (__builtin_expect(nn_ppc_cas32_le_rel((volatile uint32_t *)(mp + 0x38u), &u, 0u), 1)) {
            return;
        }
        nn_os_cs_leave_void_slow(c, mq_ga32 + 0x38u, u);
        return;
    }
#endif
    hle_nn_os_send_mq_slow(c, tag, 0u, 0u);
}

__attribute__((noinline))
static void hle_nn_os_try_send_mq_slow(Cpu *c, uint32_t tag, uint32_t v) {
    uint64_t mq_ga = c->x[0];
    uint64_t data  = c->x[1];
    uint8_t *mp    = c->mem + (uint32_t)mq_ga;
    uint64_t cs_ga = mq_ga + 0x38ull;

    nn_os_cs_enter_slow(c, cs_ga, tag, v);
    int32_t max_cnt = (int32_t)le_ld32(mp + 0x28u);
    int32_t cnt     = (int32_t)le_ld32(mp + 0x2Cu);
    if (__builtin_expect(cnt >= max_cnt, 0)) {
        nn_os_cs_leave(c, cs_ga, tag);
        c->x[0] = 0ull;
        return;
    }
    mq_enqueue_back_locked(c, mq_ga, mp, max_cnt, cnt, data);
    nn_os_cs_leave(c, cs_ga, tag);
    c->x[0] = 1ull;
}

void hle_nn_os_try_send_mq(Cpu *c) {
    uint8_t *mem     = c->mem;
    uint32_t mq_ga32 = (uint32_t)c->x[0];
    uint8_t *mp      = mem + mq_ga32;
    uint64_t ttype   = le_ld64(mem + (uint32_t)c->tpidrro + 0x1F8u);
    uint32_t tag     = le_ld32(mem + (uint32_t)ttype + 0x1B0u);

#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)mp & 3u) == 0u, 1)) {
        uint32_t v = 0u;
        if (__builtin_expect(!nn_ppc_cas32_le_acq((volatile uint32_t *)(mp + 0x38u), &v, tag), 0)) {
            hle_nn_os_try_send_mq_slow(c, tag, v);
            return;
        }
        int32_t max_cnt = (int32_t)le_ld32(mp + 0x28u);
        int32_t cnt     = (int32_t)le_ld32(mp + 0x2Cu);
        if (__builtin_expect(cnt >= max_cnt, 0)) {
            uint32_t u = tag;
            if (__builtin_expect(nn_ppc_cas32_le_rel((volatile uint32_t *)(mp + 0x38u), &u, 0u), 1)) {
                c->x[0] = 0ull;
                return;
            }
            nn_os_cs_leave_ret_slow(c, mq_ga32 + 0x38u, u, 0u);
            return;
        }
        int32_t  off_read = (int32_t)le_ld32(mp + 0x30u);
        uint32_t buf_ga32 = le_ld32(mp + 0x20u);
        int32_t  idx      = off_read + cnt;
        if (idx >= max_cnt) idx -= max_cnt;
        le_st64(mem + buf_ga32 + ((uint32_t)idx << 3), c->x[1]);
        nn_os_release_barrier();
        le_st32(mp + 0x2Cu, (uint32_t)(cnt + 1));
        if (__builtin_expect(le_ld32(mp + 0x40u) != 0u || le_ld32(mp + 0x18u) != (mq_ga32 + 0x10u), 0)) {
            mq_post_enqueue_unlock_slow(c, tag, 1u);
            return;
        }
        uint32_t u = tag;
        if (__builtin_expect(nn_ppc_cas32_le_rel((volatile uint32_t *)(mp + 0x38u), &u, 0u), 1)) {
            c->x[0] = 1ull;
            return;
        }
        nn_os_cs_leave_ret_slow(c, mq_ga32 + 0x38u, u, 1u);
        return;
    }
#endif
    hle_nn_os_try_send_mq_slow(c, tag, 0u);
}

void hle_nn_os_jam_mq(Cpu *c) {
    uint64_t mq_ga = c->x[0];
    uint64_t data  = c->x[1];
    uint8_t *mp    = c->mem + (uint32_t)mq_ga;
    uint64_t cs_ga = mq_ga + 0x38ull;
    uint32_t tag   = nn_os_cur_thread_tag(c);

    nn_os_cs_enter(c, cs_ga, tag);
    int32_t max_cnt = (int32_t)le_ld32(mp + 0x28u);
    int32_t cnt     = (int32_t)le_ld32(mp + 0x2Cu);
    while (__builtin_expect(cnt >= max_cnt, 0)) {
        if (!nn_os_cv_wait_locked(c, mq_ga + 0x3Cull, cs_ga, tag, SDK_BASE + 0x000D5324ull)) {
            return;
        }
        max_cnt = (int32_t)le_ld32(mp + 0x28u);
        cnt     = (int32_t)le_ld32(mp + 0x2Cu);
    }
    mq_enqueue_front_locked(c, mq_ga, mp, max_cnt, cnt, data);
    nn_os_cs_leave(c, cs_ga, tag);
}

void hle_nn_os_try_jam_mq(Cpu *c) {
    uint64_t mq_ga = c->x[0];
    uint64_t data  = c->x[1];
    uint8_t *mp    = c->mem + (uint32_t)mq_ga;
    uint64_t cs_ga = mq_ga + 0x38ull;
    uint32_t tag   = nn_os_cur_thread_tag(c);

    nn_os_cs_enter(c, cs_ga, tag);
    int32_t max_cnt = (int32_t)le_ld32(mp + 0x28u);
    int32_t cnt     = (int32_t)le_ld32(mp + 0x2Cu);
    if (__builtin_expect(cnt >= max_cnt, 0)) {
        nn_os_cs_leave(c, cs_ga, tag);
        c->x[0] = 0ull;
        return;
    }
    mq_enqueue_front_locked(c, mq_ga, mp, max_cnt, cnt, data);
    nn_os_cs_leave(c, cs_ga, tag);
    c->x[0] = 1ull;
}

__attribute__((noinline))
static void hle_nn_os_receive_mq_slow(Cpu *c, uint32_t tag, uint32_t v, uint32_t locked) {
    uint64_t out_ga = c->x[0];
    uint64_t mq_ga  = c->x[1];
    uint8_t *mp     = c->mem + (uint32_t)mq_ga;
    uint64_t cs_ga  = mq_ga + 0x38ull;

    if (!locked) {
        nn_os_cs_enter_slow(c, cs_ga, tag, v);
    }
    int32_t cnt = (int32_t)le_ld32(mp + 0x2Cu);
    while (cnt == 0) {
        if (!nn_os_cv_wait_locked(c, mq_ga + 0x40ull, cs_ga, tag, SDK_BASE + 0x000D5324ull)) {
            return;
        }
        cnt = (int32_t)le_ld32(mp + 0x2Cu);
    }
    mq_dequeue_front_locked(c, out_ga, mq_ga, mp, cnt);
    nn_os_cs_leave(c, cs_ga, tag);
}

void hle_nn_os_receive_mq(Cpu *c) {
    uint8_t *mem     = c->mem;
    uint32_t out_ga32 = (uint32_t)c->x[0];
    uint32_t mq_ga32 = (uint32_t)c->x[1];
    uint8_t *mp      = mem + mq_ga32;
    uint64_t ttype   = le_ld64(mem + (uint32_t)c->tpidrro + 0x1F8u);
    uint32_t tag     = le_ld32(mem + (uint32_t)ttype + 0x1B0u);

#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)mp & 3u) == 0u, 1)) {
        uint32_t v = 0u;
        if (__builtin_expect(!nn_ppc_cas32_le_acq((volatile uint32_t *)(mp + 0x38u), &v, tag), 0)) {
            hle_nn_os_receive_mq_slow(c, tag, v, 0u);
            return;
        }
        int32_t cnt = (int32_t)le_ld32(mp + 0x2Cu);
        if (__builtin_expect(cnt == 0, 0)) {
            hle_nn_os_receive_mq_slow(c, tag, 0u, 1u);
            return;
        }
        int32_t  off_read = (int32_t)le_ld32(mp + 0x30u);
        uint32_t buf_ga32 = le_ld32(mp + 0x20u);
        int32_t  max_cnt  = (int32_t)le_ld32(mp + 0x28u);
        uint64_t val      = le_ld64(mem + buf_ga32 + ((uint32_t)off_read << 3));
        int32_t  next_off = off_read + 1;
        if (next_off >= max_cnt) next_off -= max_cnt;
        le_st32(mp + 0x2Cu, (uint32_t)(cnt - 1));
        le_st32(mp + 0x30u, (uint32_t)next_off);
        le_st64(mem + out_ga32, val);
        if (__builtin_expect(le_ld32(mp + 0x3Cu) != 0u || le_ld32(mp + 0x08u) != mq_ga32, 0)) {
            mq_post_dequeue_unlock_slow(c, tag, 0u);
            return;
        }
        uint32_t u = tag;
        if (__builtin_expect(nn_ppc_cas32_le_rel((volatile uint32_t *)(mp + 0x38u), &u, 0u), 1)) {
            return;
        }
        nn_os_cs_leave_void_slow(c, mq_ga32 + 0x38u, u);
        return;
    }
#endif
    hle_nn_os_receive_mq_slow(c, tag, 0u, 0u);
}

__attribute__((noinline))
static void hle_nn_os_try_receive_mq_slow(Cpu *c, uint32_t tag, uint32_t v) {
    uint64_t out_ga = c->x[0];
    uint64_t mq_ga  = c->x[1];
    uint8_t *mp     = c->mem + (uint32_t)mq_ga;
    uint64_t cs_ga  = mq_ga + 0x38ull;

    nn_os_cs_enter_slow(c, cs_ga, tag, v);
    int32_t cnt = (int32_t)le_ld32(mp + 0x2Cu);
    if (cnt == 0) {
        nn_os_cs_leave(c, cs_ga, tag);
        c->x[0] = 0ull;
        return;
    }
    mq_dequeue_front_locked(c, out_ga, mq_ga, mp, cnt);
    nn_os_cs_leave(c, cs_ga, tag);
    c->x[0] = 1ull;
}

void hle_nn_os_try_receive_mq(Cpu *c) {
    uint8_t *mem     = c->mem;
    uint32_t out_ga32 = (uint32_t)c->x[0];
    uint32_t mq_ga32 = (uint32_t)c->x[1];
    uint8_t *mp      = mem + mq_ga32;
    uint64_t ttype   = le_ld64(mem + (uint32_t)c->tpidrro + 0x1F8u);
    uint32_t tag     = le_ld32(mem + (uint32_t)ttype + 0x1B0u);

#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)mp & 3u) == 0u, 1)) {
        uint32_t v = 0u;
        if (__builtin_expect(!nn_ppc_cas32_le_acq((volatile uint32_t *)(mp + 0x38u), &v, tag), 0)) {
            hle_nn_os_try_receive_mq_slow(c, tag, v);
            return;
        }
        int32_t cnt = (int32_t)le_ld32(mp + 0x2Cu);
        if (cnt == 0) {
            uint32_t u = tag;
            if (__builtin_expect(nn_ppc_cas32_le_rel((volatile uint32_t *)(mp + 0x38u), &u, 0u), 1)) {
                c->x[0] = 0ull;
                return;
            }
            nn_os_cs_leave_ret_slow(c, mq_ga32 + 0x38u, u, 0u);
            return;
        }
        int32_t  off_read = (int32_t)le_ld32(mp + 0x30u);
        uint32_t buf_ga32 = le_ld32(mp + 0x20u);
        int32_t  max_cnt  = (int32_t)le_ld32(mp + 0x28u);
        uint64_t val      = le_ld64(mem + buf_ga32 + ((uint32_t)off_read << 3));
        int32_t  next_off = off_read + 1;
        if (next_off >= max_cnt) next_off -= max_cnt;
        le_st32(mp + 0x2Cu, (uint32_t)(cnt - 1));
        le_st32(mp + 0x30u, (uint32_t)next_off);
        le_st64(mem + out_ga32, val);
        if (__builtin_expect(le_ld32(mp + 0x3Cu) != 0u || le_ld32(mp + 0x08u) != mq_ga32, 0)) {
            mq_post_dequeue_unlock_slow(c, tag, 1u);
            return;
        }
        uint32_t u = tag;
        if (__builtin_expect(nn_ppc_cas32_le_rel((volatile uint32_t *)(mp + 0x38u), &u, 0u), 1)) {
            c->x[0] = 1ull;
            return;
        }
        nn_os_cs_leave_ret_slow(c, mq_ga32 + 0x38u, u, 1u);
        return;
    }
#endif
    hle_nn_os_try_receive_mq_slow(c, tag, 0u);
}

void hle_nn_os_peek_mq(Cpu *c) {
    uint64_t out_ga = c->x[0];
    uint64_t mq_ga  = c->x[1];
    uint8_t *mp     = c->mem + (uint32_t)mq_ga;
    uint64_t cs_ga  = mq_ga + 0x38ull;
    uint32_t tag    = nn_os_cur_thread_tag(c);

    nn_os_cs_enter(c, cs_ga, tag);
    while (le_ld32(mp + 0x2Cu) == 0u) {
        if (!nn_os_cv_wait_locked(c, mq_ga + 0x40ull, cs_ga, tag, SDK_BASE + 0x000D5324ull)) {
            return;
        }
    }
    uint64_t buf_ga   = le_ld64(mp + 0x20u);
    int32_t  off_read = (int32_t)le_ld32(mp + 0x30u);
    uint64_t val      = le_ld64(c->mem + (uint32_t)(buf_ga + (uint64_t)(int64_t)off_read * 8ull));
    le_st64(c->mem + (uint32_t)out_ga, val);
    nn_os_cs_leave(c, cs_ga, tag);
}

void hle_nn_os_try_peek_mq(Cpu *c) {
    uint64_t out_ga = c->x[0];
    uint64_t mq_ga  = c->x[1];
    uint8_t *mp     = c->mem + (uint32_t)mq_ga;
    uint64_t cs_ga  = mq_ga + 0x38ull;
    uint32_t tag    = nn_os_cur_thread_tag(c);

    nn_os_cs_enter(c, cs_ga, tag);
    if (le_ld32(mp + 0x2Cu) == 0u) {
        nn_os_cs_leave(c, cs_ga, tag);
        c->x[0] = 0ull;
        return;
    }
    uint64_t buf_ga   = le_ld64(mp + 0x20u);
    int32_t  off_read = (int32_t)le_ld32(mp + 0x30u);
    uint64_t val      = le_ld64(c->mem + (uint32_t)(buf_ga + (uint64_t)(int64_t)off_read * 8ull));
    le_st64(c->mem + (uint32_t)out_ga, val);
    nn_os_cs_leave(c, cs_ga, tag);
    c->x[0] = 1ull;
}

// ============================================================================
// 4. Event native C HLEs (inline CS + zero-waiter CV signal/broadcast fast-path)
// ============================================================================
void hle_nn_os_signal_event(Cpu *c) {
    uint64_t ev_ga = c->x[0];
    uint8_t *ep    = c->mem + (uint32_t)ev_ga;
    uint64_t cs_ga = ev_ga + 0x1Cull;
    uint32_t tag   = nn_os_cur_thread_tag(c);

    nn_os_cs_enter(c, cs_ga, tag);
    if (ep[0x10u] == 0u) {
        ep[0x10u] = 1u;
        if (ep[0x12u] != 0u) {
            nn_os_cv_signal_locked_fast(c, ev_ga + 0x20ull, 1, SDK_BASE + 0x000D52C4ull);
        } else {
            uint32_t lo = le_ld32(ep + 0x14u) + 1u;
            le_st32(ep + 0x14u, lo);
            if (lo == 0u) {
                le_st32(ep + 0x18u, le_ld32(ep + 0x18u) + 1u);
            }
            nn_os_cv_signal_locked_fast(c, ev_ga + 0x20ull, -1, SDK_BASE + 0x000D52D4ull);
        }
        nn_os_notify_multiwait_list(c, ev_ga);
    }
    nn_os_cs_leave(c, cs_ga, tag);
}

void hle_nn_os_clear_event(Cpu *c) {
    uint64_t ev_ga = c->x[0];
    uint8_t *ep    = c->mem + (uint32_t)ev_ga;
    uint64_t cs_ga = ev_ga + 0x1Cull;
    uint32_t tag   = nn_os_cur_thread_tag(c);

    nn_os_cs_enter(c, cs_ga, tag);
    ep[0x10u] = 0u;
    nn_os_cs_leave(c, cs_ga, tag);
}

void hle_nn_os_wait_event(Cpu *c) {
    uint64_t ev_ga = c->x[0];
    uint8_t *ep    = c->mem + (uint32_t)ev_ga;
    uint64_t cs_ga = ev_ga + 0x1Cull;
    uint32_t tag   = nn_os_cur_thread_tag(c);

    nn_os_cs_enter(c, cs_ga, tag);
    if (ep[0x10u] == 0u) {
        uint64_t bc = le_ld64(ep + 0x14u);
        do {
            if (!nn_os_cv_wait_locked(c, ev_ga + 0x20ull, cs_ga, tag, SDK_BASE + 0x000D5324ull)) {
                return;
            }
        } while (ep[0x10u] == 0u && le_ld64(ep + 0x14u) == bc);
    }
    if (ep[0x12u] == 1u) {
        ep[0x10u] = 0u;
    }
    nn_os_cs_leave(c, cs_ga, tag);
}

void hle_nn_os_try_wait_event(Cpu *c) {
    uint64_t ev_ga = c->x[0];
    uint8_t *ep    = c->mem + (uint32_t)ev_ga;
    uint64_t cs_ga = ev_ga + 0x1Cull;
    uint32_t tag   = nn_os_cur_thread_tag(c);

    nn_os_cs_enter(c, cs_ga, tag);
    uint8_t was_sig = ep[0x10u];
    if (ep[0x12u] == 1u) {
        ep[0x10u] = 0u;
    }
    nn_os_cs_leave(c, cs_ga, tag);
    c->x[0] = (was_sig != 0u) ? 1ull : 0ull;
}

// ============================================================================
// 5. TLS C wrappers, GetCurrentThread, SdkMutexType & CS::IsLockedByCurrentThread
// ============================================================================
void hle_nn_os_nnos_get_tls_value(Cpu *c) {
    uint64_t ttype = nn_os_cur_thread_type(c);
    c->x[0] = le_ld64(c->mem + (uint32_t)ttype + 0x80u + ((uint32_t)c->x[0] << 3));
}

void hle_nn_os_nnos_set_tls_value(Cpu *c) {
    uint64_t ttype = nn_os_cur_thread_type(c);
    le_st64(c->mem + (uint32_t)ttype + 0x80u + ((uint32_t)c->x[0] << 3), c->x[1]);
}

void hle_nn_os_get_current_thread(Cpu *c) {
    c->x[0] = nn_os_cur_thread_type(c);
}

void hle_nn_os_cs_is_locked_by_current_thread(Cpu *c) {
    uint32_t tag = nn_os_cur_thread_tag(c);
    uint32_t cur = le_ld32(c->mem + (uint32_t)c->x[0]) & ~NN_OS_WAITERS_BIT;
    c->x[0] = (cur == tag) ? 1ull : 0ull;
}

void hle_nn_os_sdk_mutex_lock(Cpu *c) {
    uint64_t m_ga = c->x[0];
    uint32_t tag  = nn_os_cur_thread_tag(c);
    uint32_t cur  = le_ld32(c->mem + (uint32_t)m_ga) & ~NN_OS_WAITERS_BIT;
    if (__builtin_expect(cur == tag, 0)) {
        FATAL("nn::os::SdkMutexType::Lock recursive deadlock on 0x%llx (tag=0x%x)",
              (unsigned long long)m_ga, tag);
    }
    nn_os_cs_enter(c, m_ga, tag);
}

void hle_nn_os_sdk_mutex_try_lock(Cpu *c) {
    uint64_t m_ga = c->x[0];
    uint32_t tag  = nn_os_cur_thread_tag(c);
    uint32_t cur  = le_ld32(c->mem + (uint32_t)m_ga) & ~NN_OS_WAITERS_BIT;
    if (__builtin_expect(cur == tag, 0)) {
        FATAL("nn::os::SdkMutexType::TryLock recursive lock on 0x%llx (tag=0x%x)",
              (unsigned long long)m_ga, tag);
    }
    c->x[0] = nn_os_cs_try_enter(c, m_ga, tag);
}

void hle_nn_os_sdk_mutex_unlock(Cpu *c) {
    uint64_t m_ga = c->x[0];
    uint32_t tag  = nn_os_cur_thread_tag(c);
    uint32_t cur  = le_ld32(c->mem + (uint32_t)m_ga) & ~NN_OS_WAITERS_BIT;
    if (__builtin_expect(cur != tag, 0)) {
        FATAL("nn::os::SdkMutexType::Unlock not owned by current thread on 0x%llx (owner=0x%x tag=0x%x)",
              (unsigned long long)m_ga, cur, tag);
    }
    nn_os_cs_leave(c, m_ga, tag);
}

// ============================================================================
// 6. TickManager::ConvertToTimeSpan & nn::os::ConvertToTimeSpan (exact 19.2 MHz -> ns)
//    Verified bit-exact against sdk 0x050d0620 ARM64 disassembly (including ±INT64 clamping).
// ============================================================================
static inline uint64_t nn_u64_div3_fast(uint64_t q) {
    // Exact for all q < 2^62: floor(q / 3) = mulhu64(q, 0xAAAAAAAAAAAAAAAB) >> 1 (zero __udivdi3!)
    const uint64_t m0 = 0xAAAAAAABull;
    const uint64_t m1 = 0xAAAAAAAAull;
    uint64_t a0 = (uint32_t)q;
    uint64_t a1 = q >> 32;
    uint64_t p00 = a0 * m0;
    uint64_t p01 = a0 * m1;
    uint64_t p10 = a1 * m0;
    uint64_t p11 = a1 * m1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    uint64_t hi  = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return hi >> 1;
}

__attribute__((noinline))
static int64_t nn_os_ticks_to_ns_slow(int64_t tick) {
    const int64_t MAX_TICKS = 0x0275254609ABE000ll; // 177,088,743,107,611,648
    if (tick > MAX_TICKS)  return INT64_MAX;
    if (tick < -MAX_TICKS) return INT64_MIN;

    bool neg = (tick < 0);
    uint64_t ut = neg ? (uint64_t)(-tick) : (uint64_t)tick;
    uint64_t ns;
    if (ut <= 14757395258967641ull) {
        ns = nn_u64_div3_fast((ut * 625ull) >> 2);
    } else {
        uint64_t q = ut / 19200000ull;
        uint64_t r = ut - q * 19200000ull;
        ns = q * 1000000000ull + (r * 625ull) / 12ull;
    }
    return neg ? -(int64_t)ns : (int64_t)ns;
}

static inline int64_t nn_os_ticks_to_ns(int64_t tick) {
    // Fast path 1 (< 6,871,947 ticks = ~357 ms): 32-bit mul + magic div12 (~4 PPC cycles!)
    if (__builtin_expect((uint64_t)tick < 6871947ull, 1)) {
        return (int64_t)(((uint32_t)tick * 625u) / 12u);
    }
    // Fast path 2 (0 <= tick <= 14,757,395,258,967,641 = ~24.3 years): pure mulh64, zero div64!
    if (__builtin_expect((uint64_t)tick <= 14757395258967641ull, 1)) {
        return (int64_t)nn_u64_div3_fast(((uint64_t)tick * 625ull) >> 2);
    }
    return nn_os_ticks_to_ns_slow(tick);
}

void hle_nn_os_tick_manager_convert_to_time_span(Cpu *c) {
    // ABI: x0 = this (TickManager*), x1 = nn::os::Tick (int64_t) -> x0 = nn::TimeSpan (int64_t ns)
    c->x[0] = (uint64_t)nn_os_ticks_to_ns((int64_t)c->x[1]);
}

void hle_nn_os_convert_to_time_span(Cpu *c) {
    // ABI: x0 = nn::os::Tick (int64_t) -> x0 = nn::TimeSpan (int64_t ns)
    c->x[0] = (uint64_t)nn_os_ticks_to_ns((int64_t)c->x[0]);
}

// Exact 64x64->64 high-half unsigned multiply (portable PPC32, zero __uint128_t, zero __udivdi3!)
static inline uint64_t nn_umulh64(uint64_t a, uint64_t b) {
    uint64_t a0 = (uint32_t)a, a1 = a >> 32;
    uint64_t b0 = (uint32_t)b, b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

// Exact for all uint64_t u: floor(u / 625) = umulh64(u, 0xD1B71758E219652C) >> 9
static inline uint64_t nn_u64_div625_fast(uint64_t u) {
    return nn_umulh64(u, 0xD1B71758E219652Cull) >> 9;
}

__attribute__((noinline))
static int64_t nn_os_ns_to_ticks_slow(int64_t ns) {
    if (ns == INT64_MIN) return INT64_MIN;
    bool neg = (ns < 0);
    uint64_t abs_ns = neg ? (uint64_t)(-(ns + 1)) + 1ull : (uint64_t)ns;
    // Exact for all 0 <= abs_ns <= INT64_MAX: floor(abs_ns / 1,000,000,000)
    uint64_t q = nn_umulh64(abs_ns, 0x112E0BE826D694B3ull) >> 26;
    uint64_t r = abs_ns - q * 1000000000ull;
    uint64_t rem_ticks = nn_u64_div625_fast(r * 12ull + 624ull);
    uint64_t ticks = q * 19200000ull + rem_ticks;
    return neg ? -(int64_t)ticks : (int64_t)ticks;
}

// Exact ns -> 19.2 MHz ticks (rounds magnitude away from zero: ceil(|ns| * 12 / 625)).
// Verified 100% bit-exact against sdk 0x050d06b0 ARM64 disassembly across full int64_t range.
static inline int64_t nn_os_ns_to_ticks(int64_t ns) {
    // Fast path 1 (0 <= ns <= 357,913,889 ns = ~357.9 ms): pure 32-bit mul + magic div625 (~5 PPC cycles!)
    if (__builtin_expect((uint64_t)ns <= 357913889ull, 1)) {
        return (int64_t)(((uint32_t)ns * 12u + 624u) / 625u);
    }
    // Fast path 2 (0 <= ns <= 1,537,228,672,809,129,249 ns = ~48.7 years): pure umulh64, zero __udivdi3!
    if (__builtin_expect((uint64_t)ns <= 1537228672809129249ull, 1)) {
        return (int64_t)nn_u64_div625_fast((uint64_t)ns * 12ull + 624ull);
    }
    return nn_os_ns_to_ticks_slow(ns);
}

void hle_nn_os_tick_manager_convert_to_tick(Cpu *c) {
    // ABI: x0 = this (TickManager*), x1 = nn::TimeSpan (int64_t ns) -> x0 = nn::os::Tick (int64_t)
    c->x[0] = (uint64_t)nn_os_ns_to_ticks((int64_t)c->x[1]);
}

void hle_nn_os_convert_to_tick(Cpu *c) {
    // ABI: x0 = nn::TimeSpan (int64_t ns) -> x0 = nn::os::Tick (int64_t)
    c->x[0] = (uint64_t)nn_os_ns_to_ticks((int64_t)c->x[0]);
}

// ============================================================================
// 7. sead::Event direct native C HLEs (LightEventType embedded at this + 0x20)
//    Verified from main NSO0: 0x029a27d0 (wait), 0x029a27e0 (wait(TickSpan)),
//    0x029a2810 (setSignal), 0x029a2820 (resetSignal).
// ============================================================================
void hle_sead_event_wait(Cpu *c) {
    c->x[0] += 0x20ull;
    hle_nn_os_wait_light_event(c);
}

void hle_sead_event_set_signal(Cpu *c) {
    c->x[0] += 0x20ull;
    hle_nn_os_signal_light_event(c);
}

void hle_sead_event_reset_signal(Cpu *c) {
    c->x[0] += 0x20ull;
    hle_nn_os_clear_light_event(c);
}

void hle_sead_event_wait_timed(Cpu *c) {
    // ABI: x0 = sead::Event* (LightEventType at +0x20), x1 = sead::TickSpan (int64_t ticks)
    // Check already-signaled fast path BEFORE even converting TickSpan -> TimeSpan!
    uint64_t ev_ga   = c->x[0] + 0x20ull;
    int64_t  ticks   = (int64_t)c->x[1];
    uint8_t *ep      = c->mem + (uint32_t)ev_ga;
    uint8_t  is_auto = ep[0x04u];

#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)ep & 3u) == 0u, 1)) {
        if (is_auto == 0u) {
            uint32_t cur;
            __asm__ __volatile__(
                "lwbrx %0, 0, %1\n\t"
                "lwsync"
                : "=r"(cur)
                : "r"(ep), "m"(*(const volatile uint32_t *)ep)
                : "memory"
            );
            if (__builtin_expect(cur == 2u, 1)) {
                c->x[0] = 1ull;
                return;
            }
            nn_os_timed_wait_light_event_manual_slow(c, ev_ga, cur, nn_os_ticks_to_ns(ticks));
            return;
        } else {
            uint32_t exp = 2u;
            if (nn_ppc_cas32_le_acq((volatile uint32_t *)ep, &exp, 0u)) {
                c->x[0] = 1ull;
                return;
            }
            nn_os_timed_wait_light_event_auto_slow(c, ev_ga, exp, nn_os_ticks_to_ns(ticks));
            return;
        }
    }
#endif
    uint32_t cur = nn_os_atomic_ld32(ep, ev_ga);
    if (is_auto == 0u) {
        if (__builtin_expect(cur == 2u, 1)) {
            c->x[0] = 1ull;
            return;
        }
        nn_os_timed_wait_light_event_manual_slow(c, ev_ga, cur, nn_os_ticks_to_ns(ticks));
    } else {
        nn_os_timed_wait_light_event_auto_slow(c, ev_ga, cur, nn_os_ticks_to_ns(ticks));
    }
}

// ============================================================================
// 8. sead::MessageQueue direct native C HLEs (MessageQueueType embedded at this + 0x00)
//    Verified from main NSO0: 0x029a28e0 (push), 0x029a2900 (pop),
//    0x029a2950 (peek), 0x029a29a0 (jam). Zero guest stack frame, zero PLT hops!
// ============================================================================
__attribute__((noinline))
static void sead_mq_cs_leave_ret64_slow(Cpu *c, uint32_t cs_ga32, uint32_t v, uint64_t ret_val) {
    if (v & NN_OS_WAITERS_BIT) {
        c->x[0] = (uint64_t)cs_ga32;
        rt_svc(c, 0x1Bu, SDK_BASE + 0x000D5A00ull);
    }
    c->x[0] = ret_val;
}

__attribute__((noinline))
static void sead_mq_post_dequeue_unlock_slow(Cpu *c, uint64_t mq_ga, uint32_t tag, uint64_t ret_val) {
    uint8_t *mp = c->mem + (uint32_t)mq_ga;
    if (le_ld32(mp + 0x3Cu) != 0u) {
        nn_os_cv_signal_slow(c, mq_ga + 0x3Cull, -1, SDK_BASE + 0x000D52D4ull);
    }
    nn_os_notify_multiwait_list(c, mq_ga);
    nn_os_cs_leave(c, mq_ga + 0x38ull, tag);
    c->x[0] = ret_val;
}

__attribute__((noinline))
static void hle_sead_mq_pop_slow(Cpu *c, uint64_t mq_ga, uint32_t nonblock, uint32_t tag, uint32_t v, uint32_t locked) {
    uint8_t *mem   = c->mem;
    uint8_t *mp    = mem + (uint32_t)mq_ga;
    uint64_t cs_ga = mq_ga + 0x38ull;

    if (!locked) {
        nn_os_cs_enter_slow(c, cs_ga, tag, v);
    }
    int32_t cnt = (int32_t)le_ld32(mp + 0x2Cu);
    if (nonblock != 0u) {
        if (cnt == 0) {
            nn_os_cs_leave(c, cs_ga, tag);
            c->x[0] = 0ull;
            return;
        }
    } else {
        while (cnt == 0) {
            if (!nn_os_cv_wait_locked(c, mq_ga + 0x40ull, cs_ga, tag, SDK_BASE + 0x000D5324ull)) {
                c->x[0] = 0ull;
                return;
            }
            cnt = (int32_t)le_ld32(mp + 0x2Cu);
        }
    }

    int32_t  off_read = (int32_t)le_ld32(mp + 0x30u);
    uint64_t buf_ga   = le_ld64(mp + 0x20u);
    int32_t  max_cnt  = (int32_t)le_ld32(mp + 0x28u);
    uint64_t val      = le_ld64(mem + (uint32_t)(buf_ga + (uint64_t)(int64_t)off_read * 8ull));
    int32_t  next_off = off_read + 1;
    if (next_off >= max_cnt) next_off -= max_cnt;
    le_st32(mp + 0x2Cu, (uint32_t)(cnt - 1));
    le_st32(mp + 0x30u, (uint32_t)next_off);
    nn_os_cv_signal_locked_fast(c, mq_ga + 0x3Cull, -1, SDK_BASE + 0x000D52D4ull);
    nn_os_notify_multiwait_list(c, mq_ga);
    nn_os_cs_leave(c, cs_ga, tag);
    c->x[0] = val;
}

void hle_sead_mq_pop(Cpu *c) {
    // ABI: x0 = sead::MessageQueue* (MessageQueueType at +0x00), w1 = BlockType (0=Block, !=0=NoBlock)
    uint8_t *mem      = c->mem;
    uint32_t mq_ga32  = (uint32_t)c->x[0];
    uint32_t nonblock = (uint32_t)c->x[1];
    uint8_t *mp       = mem + mq_ga32;
    uint64_t ttype    = le_ld64(mem + (uint32_t)c->tpidrro + 0x1F8u);
    uint32_t tag      = le_ld32(mem + (uint32_t)ttype + 0x1B0u);

#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)mp & 3u) == 0u, 1)) {
        uint32_t v = 0u;
        if (__builtin_expect(!nn_ppc_cas32_le_acq((volatile uint32_t *)(mp + 0x38u), &v, tag), 0)) {
            hle_sead_mq_pop_slow(c, (uint64_t)mq_ga32, nonblock, tag, v, 0u);
            return;
        }
        int32_t cnt = (int32_t)le_ld32(mp + 0x2Cu);
        if (cnt == 0) {
            if (nonblock != 0u) {
                uint32_t u = tag;
                if (__builtin_expect(nn_ppc_cas32_le_rel((volatile uint32_t *)(mp + 0x38u), &u, 0u), 1)) {
                    c->x[0] = 0ull;
                    return;
                }
                sead_mq_cs_leave_ret64_slow(c, mq_ga32 + 0x38u, u, 0ull);
                return;
            }
            hle_sead_mq_pop_slow(c, (uint64_t)mq_ga32, 0u, tag, 0u, 1u);
            return;
        }
        int32_t  off_read = (int32_t)le_ld32(mp + 0x30u);
        uint32_t buf_ga32 = le_ld32(mp + 0x20u);
        int32_t  max_cnt  = (int32_t)le_ld32(mp + 0x28u);
        uint64_t val      = le_ld64(mem + buf_ga32 + ((uint32_t)off_read << 3));
        int32_t  next_off = off_read + 1;
        if (next_off >= max_cnt) next_off -= max_cnt;
        le_st32(mp + 0x2Cu, (uint32_t)(cnt - 1));
        le_st32(mp + 0x30u, (uint32_t)next_off);
        if (__builtin_expect(le_ld32(mp + 0x3Cu) != 0u || le_ld32(mp + 0x08u) != mq_ga32, 0)) {
            sead_mq_post_dequeue_unlock_slow(c, (uint64_t)mq_ga32, tag, val);
            return;
        }
        uint32_t u = tag;
        if (__builtin_expect(nn_ppc_cas32_le_rel((volatile uint32_t *)(mp + 0x38u), &u, 0u), 1)) {
            c->x[0] = val;
            return;
        }
        sead_mq_cs_leave_ret64_slow(c, mq_ga32 + 0x38u, u, val);
        return;
    }
#endif
    hle_sead_mq_pop_slow(c, (uint64_t)mq_ga32, nonblock, tag, 0u, 0u);
}

__attribute__((noinline))
static void hle_sead_mq_peek_slow(Cpu *c, uint64_t mq_ga, uint32_t nonblock, uint32_t tag, uint32_t v, uint32_t locked) {
    uint8_t *mem   = c->mem;
    uint8_t *mp    = mem + (uint32_t)mq_ga;
    uint64_t cs_ga = mq_ga + 0x38ull;

    if (!locked) {
        nn_os_cs_enter_slow(c, cs_ga, tag, v);
    }
    int32_t cnt = (int32_t)le_ld32(mp + 0x2Cu);
    if (nonblock != 0u) {
        if (cnt == 0) {
            nn_os_cs_leave(c, cs_ga, tag);
            c->x[0] = 0ull;
            return;
        }
    } else {
        while (cnt == 0) {
            if (!nn_os_cv_wait_locked(c, mq_ga + 0x40ull, cs_ga, tag, SDK_BASE + 0x000D5324ull)) {
                c->x[0] = 0ull;
                return;
            }
            cnt = (int32_t)le_ld32(mp + 0x2Cu);
        }
    }

    int32_t  off_read = (int32_t)le_ld32(mp + 0x30u);
    uint64_t buf_ga   = le_ld64(mp + 0x20u);
    uint64_t val      = le_ld64(mem + (uint32_t)(buf_ga + (uint64_t)(int64_t)off_read * 8ull));
    nn_os_cs_leave(c, cs_ga, tag);
    c->x[0] = val;
}

void hle_sead_mq_peek(Cpu *c) {
    // ABI: x0 = sead::MessageQueue* (MessageQueueType at +0x00), w1 = BlockType (0=Block, !=0=NoBlock)
    uint8_t *mem      = c->mem;
    uint32_t mq_ga32  = (uint32_t)c->x[0];
    uint32_t nonblock = (uint32_t)c->x[1];
    uint8_t *mp       = mem + mq_ga32;
    uint64_t ttype    = le_ld64(mem + (uint32_t)c->tpidrro + 0x1F8u);
    uint32_t tag      = le_ld32(mem + (uint32_t)ttype + 0x1B0u);

#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)mp & 3u) == 0u, 1)) {
        uint32_t v = 0u;
        if (__builtin_expect(!nn_ppc_cas32_le_acq((volatile uint32_t *)(mp + 0x38u), &v, tag), 0)) {
            hle_sead_mq_peek_slow(c, (uint64_t)mq_ga32, nonblock, tag, v, 0u);
            return;
        }
        int32_t cnt = (int32_t)le_ld32(mp + 0x2Cu);
        if (cnt == 0) {
            if (nonblock != 0u) {
                uint32_t u = tag;
                if (__builtin_expect(nn_ppc_cas32_le_rel((volatile uint32_t *)(mp + 0x38u), &u, 0u), 1)) {
                    c->x[0] = 0ull;
                    return;
                }
                sead_mq_cs_leave_ret64_slow(c, mq_ga32 + 0x38u, u, 0ull);
                return;
            }
            hle_sead_mq_peek_slow(c, (uint64_t)mq_ga32, 0u, tag, 0u, 1u);
            return;
        }
        int32_t  off_read = (int32_t)le_ld32(mp + 0x30u);
        uint32_t buf_ga32 = le_ld32(mp + 0x20u);
        uint64_t val      = le_ld64(mem + buf_ga32 + ((uint32_t)off_read << 3));
        uint32_t u = tag;
        if (__builtin_expect(nn_ppc_cas32_le_rel((volatile uint32_t *)(mp + 0x38u), &u, 0u), 1)) {
            c->x[0] = val;
            return;
        }
        sead_mq_cs_leave_ret64_slow(c, mq_ga32 + 0x38u, u, val);
        return;
    }
#endif
    hle_sead_mq_peek_slow(c, (uint64_t)mq_ga32, nonblock, tag, 0u, 0u);
}

__attribute__((weak)) void t10_worker_latch_wake_mq(uint32_t mq_va) { (void)mq_va; }

void hle_sead_mq_push(Cpu *c) {
    // ABI: x0 = sead::MessageQueue*, x1 = Element, w2 = BlockType (0=Block, !=0=NoBlock) -> w0 = bool
    uint32_t mq_va = (uint32_t)c->x[0];
    if ((uint32_t)c->x[2] != 0u) {
        hle_nn_os_try_send_mq(c);
        if ((c->x[0] & 1ull) != 0ull) t10_worker_latch_wake_mq(mq_va);
        return;
    }
    hle_nn_os_send_mq(c);
    t10_worker_latch_wake_mq(mq_va);
    c->x[0] = 1ull;
}

void hle_sead_mq_jam(Cpu *c) {
    // ABI: x0 = sead::MessageQueue*, x1 = Element, w2 = BlockType (0=Block, !=0=NoBlock) -> w0 = bool
    uint32_t mq_va = (uint32_t)c->x[0];
    if ((uint32_t)c->x[2] != 0u) {
        hle_nn_os_try_jam_mq(c);
        if ((c->x[0] & 1ull) != 0ull) t10_worker_latch_wake_mq(mq_va);
        return;
    }
    hle_nn_os_jam_mq(c);
    t10_worker_latch_wake_mq(mq_va);
    c->x[0] = 1ull;
}

// ============================================================================
// 9. nn::audio::VoiceInfoManager native C HLEs (200 Hz audren sync on Core 2!)
//    Verified bit-exact against exefs/sdk ARM64 disassembly (SDK_BASE = 0x05000000):
//      VoiceInfoManager layout:
//        +0x00 s32 voiceCount             +0x08 u64 voices (stride 0x210)
//        +0x10 u64 usedList.prev          +0x18 u64 usedList.next (sentinel = this + 0x10)
//        +0x30 s32 channelResourceCount   +0x38 u64 channelResources (stride 0x78)
//        +0x50 nn::os::MutexType mutex
//      VoiceChannelResource (stride 0x78):
//        +0x10..+0x73 (0x64B) payload copied verbatim to InParameter (+0x00..+0x63, stride 0x70)
//        +0x74 u8 isUsed -> InParameter +0x64 = isUsed ? 1 : 0
//      VoiceInfo (stride 0x210):
//        +0x08 u64 usedList.next          +0x40..+0x1AD (0x16EB) InParameter payload (stride 0x170)
//        +0x48 u8  isNew                  +0x49 u8  inUse (if 0: dst[0x09] = 0)
//        +0x54 u32 sortOrder (written sequentially along usedList)
//        +0xBA/+0xF2/+0x12A/+0x162 u8 waveBuffer[0..3].sentToServer (set to 1 in OutStatus)
//        +0x198/+0x199 u8 biquadFilterDirty[0..1] (cleared to 0 in OutStatus)
//        +0x1B0..+0x1BF (0x10B) OutStatus copied verbatim from outStatus[i] (stride 0x10)
// ============================================================================
static inline int64_t vim_update_channel_resources_body(uint8_t *mem, const uint8_t *self, uint64_t dst_ga) {
    int32_t cr_count = (int32_t)le_ld32(self + 0x30u);
    if (cr_count >= 1) {
        const uint8_t *cr  = mem + (uint32_t)le_ld64(self + 0x38u);
        uint8_t       *dst = mem + (uint32_t)dst_ga;
        for (int32_t i = 0; i < cr_count; i++) {
            if (cr[0x74u] != 0u) {
                memcpy(dst, cr + 0x10u, 0x64u);
                dst[0x64u] = 1u;
            } else {
                dst[0x64u] = 0u;
            }
            cr  += 0x78u;
            dst += 0x70u;
        }
    }
    return (int64_t)cr_count * 0x70ll;
}

static inline int64_t vim_update_voices_body(uint8_t *mem, uint64_t self_ga, const uint8_t *self, uint64_t dst_ga) {
    uint64_t sentinel_ga = self_ga + 0x10ull;
    uint64_t node_ga     = le_ld64(self + 0x18u);
    uint32_t order       = 0u;
    while (node_ga != sentinel_ga) {
        uint8_t *np = mem + (uint32_t)node_ga;
        le_st32(np + 0x54u, order);
        node_ga = le_ld64(np + 0x08u);
        order++;
    }

    int32_t v_count = (int32_t)le_ld32(self + 0x00u);
    if (v_count >= 1) {
        const uint8_t *v   = mem + (uint32_t)le_ld64(self + 0x08u);
        uint8_t       *dst = mem + (uint32_t)dst_ga;
        for (int32_t i = 0; i < v_count; i++) {
            if (v[0x49u] != 0u) {
                // FlushVoiceDataCache (0x0514e3e0) only runs ARM64 dc civac + dsb sy for Switch DSP;
                // Espresso Cores 0/1/2 are hardware cache-coherent, so zero guest-memory side effects.
                memcpy(dst, v + 0x40u, 0x16Eu);
            } else {
                dst[0x09u] = 0u;
            }
            v   += 0x210u;
            dst += 0x170u;
        }
    }
    return (int64_t)v_count * 0x170ll;
}

static void hle_nn_audio_vim_update_voice_related_params(Cpu *c) {
    uint64_t self_ga   = c->x[0];
    uint64_t buf_ga    = c->x[1];
    uint64_t out_v_ga  = c->x[2];
    uint64_t out_cr_ga = c->x[3];
    uint64_t mutex_ga  = self_ga + 0x50ull;

    c->x[0] = mutex_ga;
    hle_nn_os_lock_mutex(c);

    uint8_t       *mem  = c->mem;
    const uint8_t *self = mem + (uint32_t)self_ga;

    int64_t cr_bytes = vim_update_channel_resources_body(mem, self, buf_ga);
    le_st64(mem + (uint32_t)out_cr_ga, (uint64_t)cr_bytes);

    int64_t v_bytes = vim_update_voices_body(mem, self_ga, self, buf_ga + (uint64_t)cr_bytes);
    le_st64(mem + (uint32_t)out_v_ga, (uint64_t)v_bytes);

    c->x[0] = mutex_ga;
    hle_nn_os_unlock_mutex(c);
}

static void hle_nn_audio_vim_update_voice_out_status(Cpu *c) {
    uint64_t self_ga  = c->x[0];
    uint64_t out_ga   = c->x[1];
    uint64_t mutex_ga = self_ga + 0x50ull;

    c->x[0] = mutex_ga;
    hle_nn_os_lock_mutex(c);

    uint8_t       *mem     = c->mem;
    const uint8_t *self    = mem + (uint32_t)self_ga;
    int32_t        v_count = (int32_t)le_ld32(self + 0x00u);
    if (v_count > 0) {
        uint8_t       *v   = mem + (uint32_t)le_ld64(self + 0x08u);
        const uint8_t *src = mem + (uint32_t)out_ga;
        for (int32_t i = 0; i < v_count; i++) {
            if (v[0x49u] != 0u) {
                memcpy(v + 0x1B0u, src, 16u);
                v[0x048u] = 0u;
                v[0x198u] = 0u;
                v[0x199u] = 0u;
                v[0x0BAu] = 1u;
                v[0x0F2u] = 1u;
                v[0x12Au] = 1u;
                v[0x162u] = 1u;
            }
            v   += 0x210u;
            src += 0x10u;
        }
    }

    c->x[0] = mutex_ga;
    hle_nn_os_unlock_mutex(c);

    c->x[0] = ((uint64_t)(int64_t)v_count) << 4;
}

static void hle_nn_audio_vim_update_cr_in_param(Cpu *c) {
    uint8_t       *mem  = c->mem;
    const uint8_t *self = mem + (uint32_t)c->x[0];
    c->x[0] = (uint64_t)vim_update_channel_resources_body(mem, self, c->x[1]);
}

static void hle_nn_audio_vim_update_voice_in_param(Cpu *c) {
    uint8_t       *mem     = c->mem;
    uint64_t       self_ga = c->x[0];
    const uint8_t *self    = mem + (uint32_t)self_ga;
    c->x[0] = (uint64_t)vim_update_voices_body(mem, self_ga, self, c->x[1]);
}

static void hle_nn_audio_vim_flush_voice_data_cache(Cpu *c) {
    (void)c;
}

// ============================================================================
// 11. nn::os::detail::InterProcessEventImplByHorizon::Wait(uint32_t handle, bool autoClear)
// Verified from ACNH v1.0.0 `sdk` NSO (`f_50d4d90`, _ZN2nn2os6detail30InterProcessEventImplByHorizon4WaitEjb):
//   x0 = uint32_t handle, x1 = bool autoClear (bit 0), return = void.
//   Eliminates lifted SDK prologue/epilogue, lifted svcWaitSynchronization/svcResetSignal frames,
//   and double g_klock acquisitions when the event is already signaled!
// ============================================================================
__attribute__((noinline))
static void hle_nn_os_ipe_wait_slow(Cpu *c, uint32_t handle, bool auto_clear) {
    uint64_t saved_sp = c->sp;
    uint64_t slot_ga  = saved_sp - 16ull;
    c->sp = slot_ga;
    le_st32(c->mem + (uint32_t)slot_ga, handle);

    for (;;) {
        c->x[0] = 0ull;
        c->x[1] = slot_ga;
        c->x[2] = 1ull;
        c->x[3] = 0xFFFFFFFFFFFFFFFFull;
        rt_svc(c, 0x18u, SDK_BASE + 0x000D4DC4ull); // svcWaitSynchronization
        uint32_t r  = (uint32_t)c->x[0];
        uint32_t rm = r & NN_OS_RESULT_MASK;
        if (r != 0u) {
            if (rm == NN_OS_R_CANCELLED) {
                rt_unwind_point();
                c->x[0] = (uint64_t)NN_OS_R_CANCELLED;
                break;
            }
            if (rm == NN_OS_R_INVALID_HANDLE) {
                c->x[0] = (uint64_t)NN_OS_R_INVALID_HANDLE;
                break;
            }
            if (rm == NN_OS_R_TIMEOUT || rm == NN_OS_R_INVALID_STATE) {
                continue;
            }
            c->x[0] = (uint64_t)r;
            break;
        }
        if (!auto_clear) {
            c->x[0] = 0ull;
            break;
        }
        wiiu_mutex_lock(g_klock);
        KObject *o = handle_get(handle);
        if (__builtin_expect(o != NULL && o->type == KOBJ_EVENT, 1)) {
            if (__builtin_expect(o->signaled, 1)) {
                o->signaled = false;
                wiiu_mutex_unlock(g_klock);
                c->x[0] = 0ull;
                break;
            }
            // Raced with another waiter (matches svcResetSignal -> R_INVALID_STATE 0xFA01): retry wait
            wiiu_mutex_unlock(g_klock);
            continue;
        }
        // Handle was closed concurrently between svcWaitSynchronization and reset:
        // return R_INVALID_HANDLE (0xE401) cleanly instead of crashing with FATAL.
        wiiu_mutex_unlock(g_klock);
        c->x[0] = (uint64_t)NN_OS_R_INVALID_HANDLE;
        break;
    }

    c->sp = saved_sp;
}

void hle_nn_os_ipe_wait(Cpu *c) {
    uint32_t handle     = (uint32_t)c->x[0];
    bool     auto_clear = ((c->x[1] & 1ull) != 0ull);

    if (__builtin_expect(g_klock != NULL, 1)) {
        wiiu_mutex_lock(g_klock);
        KObject *o = handle_get(handle);
        if (__builtin_expect(o == NULL || o->type != KOBJ_EVENT, 0)) {
            wiiu_mutex_unlock(g_klock);
            c->x[0] = (uint64_t)NN_OS_R_INVALID_HANDLE;
            return;
        }
        if (__builtin_expect(o->signaled, 1)) {
            if (auto_clear) {
                o->signaled = false;
            }
            wiiu_mutex_unlock(g_klock);
            c->x[0] = 0ull;
            return;
        }
        wiiu_mutex_unlock(g_klock);
    }

    hle_nn_os_ipe_wait_slow(c, handle, auto_clear);
}

// ============================================================================
// Registration entry point
// ============================================================================
void nn_os_hot_hle_register(void) {
    // 1. LightEvent (8 symbols — 100% native C including TimedWaitLightEvent)
    hle_override(ADDR_NN_OS_SIGNAL_LIGHT_EVENT,          hle_nn_os_signal_light_event,     "nn::os::SignalLightEvent");
    hle_override(ADDR_NN_OS_SIGNAL_LIGHT_EVENT_IMPL,     hle_nn_os_signal_light_event,     "nn::os::detail::SignalLightEventImpl");
    hle_override(ADDR_NN_OS_CLEAR_LIGHT_EVENT,           hle_nn_os_clear_light_event,      "nn::os::ClearLightEvent");
    hle_override(ADDR_NN_OS_WAIT_LIGHT_EVENT,            hle_nn_os_wait_light_event,       "nn::os::WaitLightEvent");
    hle_override(ADDR_NN_OS_WAIT_LIGHT_EVENT_IMPL,       hle_nn_os_wait_light_event,       "nn::os::detail::WaitLightEventImpl");
    hle_override(ADDR_NN_OS_TRY_WAIT_LIGHT_EVENT,        hle_nn_os_try_wait_light_event,   "nn::os::TryWaitLightEvent");
    hle_override(ADDR_NN_OS_TIMED_WAIT_LIGHT_EVENT,      hle_nn_os_timed_wait_light_event, "nn::os::TimedWaitLightEvent");
    hle_override(ADDR_NN_OS_TIMED_WAIT_LIGHT_EVENT_IMPL, hle_nn_os_timed_wait_light_event, "nn::os::detail::TimedWaitLightEventImpl");

    // 2. InternalConditionVariable & ConditionVariable (9 symbols)
    hle_override(ADDR_NN_OS_ICV_SIGNAL,                  hle_nn_os_icv_signal,             "InternalConditionVariable::Signal");
    hle_override(ADDR_NN_OS_ICV_BROADCAST,               hle_nn_os_icv_broadcast,          "InternalConditionVariable::Broadcast");
    hle_override(ADDR_NN_OS_ICV_WAIT,                    hle_nn_os_icv_wait,               "InternalConditionVariable::Wait");
    hle_override(ADDR_NN_OS_SIGNAL_CV,                   hle_nn_os_signal_cv,              "nn::os::SignalConditionVariable");
    hle_override(ADDR_NN_OS_NNOS_SIGNAL_CV,              hle_nn_os_signal_cv,              "nnosSignalConditionVariable");
    hle_override(ADDR_NN_OS_BROADCAST_CV,                hle_nn_os_broadcast_cv,           "nn::os::BroadcastConditionVariable");
    hle_override(ADDR_NN_OS_NNOS_BROADCAST_CV,           hle_nn_os_broadcast_cv,           "nnosBroadcastConditionVariable");
    hle_override(ADDR_NN_OS_WAIT_CV,                     hle_nn_os_wait_cv,                "nn::os::WaitConditionVariable");
    hle_override(ADDR_NN_OS_NNOS_WAIT_CV,                hle_nn_os_wait_cv,                "nnosWaitConditionVariable");

    // 3. MessageQueue (16 symbols)
    hle_override(ADDR_NN_OS_SEND_MQ,                     hle_nn_os_send_mq,                "nn::os::SendMessageQueue");
    hle_override(ADDR_NN_OS_NNOS_SEND_MQ,                hle_nn_os_send_mq,                "nnosSendMessageQueue");
    hle_override(ADDR_NN_OS_TRY_SEND_MQ,                 hle_nn_os_try_send_mq,            "nn::os::TrySendMessageQueue");
    hle_override(ADDR_NN_OS_NNOS_TRY_SEND_MQ,            hle_nn_os_try_send_mq,            "nnosTrySendMessageQueue");
    hle_override(ADDR_NN_OS_JAM_MQ,                      hle_nn_os_jam_mq,                 "nn::os::JamMessageQueue");
    hle_override(ADDR_NN_OS_NNOS_JAM_MQ,                 hle_nn_os_jam_mq,                 "nnosJamMessageQueue");
    hle_override(ADDR_NN_OS_TRY_JAM_MQ,                  hle_nn_os_try_jam_mq,             "nn::os::TryJamMessageQueue");
    hle_override(ADDR_NN_OS_NNOS_TRY_JAM_MQ,             hle_nn_os_try_jam_mq,             "nnosTryJamMessageQueue");
    hle_override(ADDR_NN_OS_RECEIVE_MQ,                  hle_nn_os_receive_mq,             "nn::os::ReceiveMessageQueue");
    hle_override(ADDR_NN_OS_NNOS_RECEIVE_MQ,             hle_nn_os_receive_mq,             "nnosReceiveMessageQueue");
    hle_override(ADDR_NN_OS_TRY_RECEIVE_MQ,              hle_nn_os_try_receive_mq,         "nn::os::TryReceiveMessageQueue");
    hle_override(ADDR_NN_OS_NNOS_TRY_RECEIVE_MQ,         hle_nn_os_try_receive_mq,         "nnosTryReceiveMessageQueue");
    hle_override(ADDR_NN_OS_PEEK_MQ,                     hle_nn_os_peek_mq,                "nn::os::PeekMessageQueue");
    hle_override(ADDR_NN_OS_NNOS_PEEK_MQ,                hle_nn_os_peek_mq,                "nnosPeekMessageQueue");
    hle_override(ADDR_NN_OS_TRY_PEEK_MQ,                 hle_nn_os_try_peek_mq,            "nn::os::TryPeekMessageQueue");
    hle_override(ADDR_NN_OS_NNOS_TRY_PEEK_MQ,            hle_nn_os_try_peek_mq,            "nnosTryPeekMessageQueue");

    // 4. Event (8 symbols)
    hle_override(ADDR_NN_OS_SIGNAL_EVENT,                hle_nn_os_signal_event,           "nn::os::SignalEvent");
    hle_override(ADDR_NN_OS_NNOS_SIGNAL_EVENT,           hle_nn_os_signal_event,           "nnosSignalEvent");
    hle_override(ADDR_NN_OS_CLEAR_EVENT,                 hle_nn_os_clear_event,            "nn::os::ClearEvent");
    hle_override(ADDR_NN_OS_NNOS_CLEAR_EVENT,            hle_nn_os_clear_event,            "nnosClearEvent");
    hle_override(ADDR_NN_OS_WAIT_EVENT,                  hle_nn_os_wait_event,             "nn::os::WaitEvent");
    hle_override(ADDR_NN_OS_NNOS_WAIT_EVENT,             hle_nn_os_wait_event,             "nnosWaitEvent");
    hle_override(ADDR_NN_OS_TRY_WAIT_EVENT,              hle_nn_os_try_wait_event,         "nn::os::TryWaitEvent");
    hle_override(ADDR_NN_OS_NNOS_TRY_WAIT_EVENT,         hle_nn_os_try_wait_event,         "nnosTryWaitEvent");

    // 5. TLS C wrappers, GetCurrentThread, SdkMutexType & CS::IsLockedByCurrentThread (8 symbols)
    // Note: nn::os::GetTlsValue (0x050cd5f0), SetTlsValue (0x050cd610), InternalCriticalSection::{Enter,TryEnter,Leave}
    // (0x050d58c0/0x050d5980/0x050d59b0) are already registered in loader.c -> kernel.c.
    hle_override(ADDR_NN_OS_NNOS_GET_TLS_VALUE,          hle_nn_os_nnos_get_tls_value,     "nnosGetTlsValue");
    hle_override(ADDR_NN_OS_NNOS_SET_TLS_VALUE,          hle_nn_os_nnos_set_tls_value,     "nnosSetTlsValue");
    hle_override(ADDR_NN_OS_GET_CURRENT_THREAD,          hle_nn_os_get_current_thread,     "nn::os::GetCurrentThread");
    hle_override(ADDR_NN_OS_CS_IS_LOCKED_BY_CUR_THREAD,  hle_nn_os_cs_is_locked_by_current_thread, "InternalCriticalSection::IsLockedByCurrentThread");
    hle_override(ADDR_NN_OS_SDK_MUTEX_IS_LOCKED,         hle_nn_os_cs_is_locked_by_current_thread, "SdkMutexType::IsLockedByCurrentThread");
    hle_override(ADDR_NN_OS_SDK_MUTEX_LOCK,              hle_nn_os_sdk_mutex_lock,         "SdkMutexType::Lock");
    hle_override(ADDR_NN_OS_SDK_MUTEX_TRY_LOCK,          hle_nn_os_sdk_mutex_try_lock,     "SdkMutexType::TryLock");
    hle_override(ADDR_NN_OS_SDK_MUTEX_UNLOCK,            hle_nn_os_sdk_mutex_unlock,       "SdkMutexType::Unlock");

    // 6. TickManager::{ConvertToTimeSpan, ConvertToTick} & nn::os::{ConvertToTimeSpan, ConvertToTick} (4 symbols)
    uint64_t addr_tm_cts = loader_find_symbol("_ZNK2nn2os6detail11TickManager17ConvertToTimeSpanENS0_4TickE");
    if (!addr_tm_cts) addr_tm_cts = ADDR_NN_OS_TICK_MGR_CONVERT_TO_TIMESPAN;
    hle_override(addr_tm_cts,                            hle_nn_os_tick_manager_convert_to_time_span, "TickManager::ConvertToTimeSpan");

    uint64_t addr_os_cts = loader_find_symbol("_ZN2nn2os17ConvertToTimeSpanENS0_4TickE");
    if (!addr_os_cts) addr_os_cts = ADDR_NN_OS_CONVERT_TO_TIMESPAN;
    hle_override(addr_os_cts,                            hle_nn_os_convert_to_time_span,   "nn::os::ConvertToTimeSpan");

    uint64_t addr_tm_ctt = loader_find_symbol("_ZNK2nn2os6detail11TickManager13ConvertToTickENS_8TimeSpanE");
    if (!addr_tm_ctt) addr_tm_ctt = ADDR_NN_OS_TICK_MGR_CONVERT_TO_TICK;
    hle_override(addr_tm_ctt,                            hle_nn_os_tick_manager_convert_to_tick, "TickManager::ConvertToTick");

    uint64_t addr_os_ctt = loader_find_symbol("_ZN2nn2os13ConvertToTickENS_8TimeSpanE");
    if (!addr_os_ctt) addr_os_ctt = ADDR_NN_OS_CONVERT_TO_TICK;
    hle_override(addr_os_ctt,                            hle_nn_os_convert_to_tick,        "nn::os::ConvertToTick");

    // 7. sead::Event direct native C fast-paths (4 symbols)
    hle_override(ADDR_SEAD_EVENT_WAIT,                   hle_sead_event_wait,              "sead::Event::wait()");
    hle_override(ADDR_SEAD_EVENT_WAIT_TIMED,             hle_sead_event_wait_timed,        "sead::Event::wait(TickSpan)");
    hle_override(ADDR_SEAD_EVENT_SET_SIGNAL,             hle_sead_event_set_signal,        "sead::Event::setSignal");
    hle_override(ADDR_SEAD_EVENT_RESET_SIGNAL,           hle_sead_event_reset_signal,      "sead::Event::resetSignal");

    // 8. sead::MessageQueue direct native C fast-paths (4 symbols)
    hle_override(ADDR_SEAD_MQ_PUSH,                      hle_sead_mq_push,                 "sead::MessageQueue::push");
    hle_override(ADDR_SEAD_MQ_POP,                       hle_sead_mq_pop,                  "sead::MessageQueue::pop");
    hle_override(ADDR_SEAD_MQ_PEEK,                      hle_sead_mq_peek,                 "sead::MessageQueue::peek");
    hle_override(ADDR_SEAD_MQ_JAM,                       hle_sead_mq_jam,                  "sead::MessageQueue::jam");

    // 9. nn::util::{SNPrintf...} disabled (System_GrowUp USen->EUru mail migration compatibility)
#if 0
    {
        uint64_t a;
        a = loader_find_symbol("_ZN2nn4util9VSNPrintfEPcmPKcSt9__va_list");
        if (!a) a = ADDR_NN_UTIL_VSNPRINTF;
        hle_override(a, hle_nn_util_vsnprintf,  "nn::util::VSNPrintf");

        a = loader_find_symbol("_ZN2nn4util8SNPrintfEPcmPKcz");
        if (!a) a = ADDR_NN_UTIL_SNPRINTF;
        hle_override(a, hle_nn_util_snprintf,   "nn::util::SNPrintf");

        a = loader_find_symbol("_ZN2nn4util10TVSNPrintfEPcmPKcSt9__va_list");
        if (!a) a = ADDR_NN_UTIL_TVSNPRINTF;
        hle_override(a, hle_nn_util_tvsnprintf, "nn::util::TVSNPrintf");

        a = loader_find_symbol("_ZN2nn4util9TSNPrintfEPcmPKcz");
        if (!a) a = ADDR_NN_UTIL_TSNPRINTF;
        hle_override(a, hle_nn_util_tsnprintf,  "nn::util::TSNPrintf");
    }
#endif

    // 10. nn::audio::VoiceInfoManager (5 symbols — 200 Hz audren Core 2 sync)
    {
        uint64_t a;
        a = loader_find_symbol("_ZN2nn5audio16VoiceInfoManager28UpdateVoiceRelatedParametersEPvPmS3_");
        if (!a) a = ADDR_NN_AUDIO_VIM_UPDATE_RELATED;
        hle_override(a, hle_nn_audio_vim_update_voice_related_params, "VoiceInfoManager::UpdateVoiceRelatedParameters");

        a = loader_find_symbol("_ZN2nn5audio16VoiceInfoManager20UpdateVoiceOutStatusEPNS0_9VoiceInfo9OutStatusE");
        if (!a) a = ADDR_NN_AUDIO_VIM_UPDATE_OUT_STATUS;
        hle_override(a, hle_nn_audio_vim_update_voice_out_status,     "VoiceInfoManager::UpdateVoiceOutStatus");

        a = loader_find_symbol("_ZN2nn5audio16VoiceInfoManager37UpdateVoiceChannelResourceInParameterEPNS0_20VoiceChannelResource11InParameterE");
        if (!a) a = ADDR_NN_AUDIO_VIM_UPDATE_CR_IN_PARAM;
        hle_override(a, hle_nn_audio_vim_update_cr_in_param,          "VoiceInfoManager::UpdateVoiceChannelResourceInParameter");

        a = loader_find_symbol("_ZN2nn5audio16VoiceInfoManager22UpdateVoiceInParameterEPNS0_9VoiceInfo11InParameterE");
        if (!a) a = ADDR_NN_AUDIO_VIM_UPDATE_VOICE_IN_PARAM;
        hle_override(a, hle_nn_audio_vim_update_voice_in_param,       "VoiceInfoManager::UpdateVoiceInParameter");

        a = loader_find_symbol("_ZN2nn5audio16VoiceInfoManager19FlushVoiceDataCacheEPKNS0_9VoiceInfoE");
        if (!a) a = ADDR_NN_AUDIO_VIM_FLUSH_CACHE;
        hle_override(a, hle_nn_audio_vim_flush_voice_data_cache,      "VoiceInfoManager::FlushVoiceDataCache");
    }

    // 11. nn::os::detail::InterProcessEventImplByHorizon::Wait (0x050d4d90 — 200 Hz audren/vsync wait)
    {
        uint64_t a = loader_find_symbol("_ZN2nn2os6detail30InterProcessEventImplByHorizon4WaitEjb");
        if (!a) a = ADDR_NN_OS_IPE_WAIT;
        hle_override(a, hle_nn_os_ipe_wait, "InterProcessEventImplByHorizon::Wait");
    }
}
