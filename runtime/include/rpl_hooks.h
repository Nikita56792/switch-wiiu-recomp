// Shared runtime helper RPL (`acnh_rt.rpl`) callback bridge interface.
// Breaks circular imports between `acnh.rpx` and split `acnh_main_*.rpl` / `acnh_sdk_*.rpl`:
//   - Split game RPLs import only from `acnh_rt.rpl` (simd_ops, cpu_atomics, and forwarding stubs).
//   - `acnh.rpx` loads `acnh_rt.rpl` first via OSDynLoad_Acquire("acnh_rt.rpl", &h) and populates
//     the callback table via `acnh_rt_set_hooks(&hooks)` before booting recompiled code.
#pragma once
#include <stdint.h>

#include "cpu.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ACNH_RT_HOOKS_VERSION 6u

typedef struct AcnhRtHooks {
    uint32_t version;

    // Core runtime callbacks (implemented in acnh.rpx: dispatch.c, kernel.c, setjmp_hle.c)
    void     (*rt_dispatch)(Cpu *c);
    void     (*rt_svc)(Cpu *c, uint32_t imm, uint64_t pc);
    void     (*rt_udf)(Cpu *c, uint64_t pc);
    void     (*rt_brk)(Cpu *c, uint32_t imm, uint64_t pc);
    uint64_t (*rt_ticks)(void);
    int      (*rt_hook)(Cpu *c, uint64_t site);
    void    *(*rt_setjmp_slot)(Cpu *c, uint64_t guest_jmp_buf);
    void     (*rt_setjmp_save)(Cpu *c, uint64_t guest_jmp_buf);

    // Direct-call hot HLE callbacks (implemented in acnh.rpx: libc_hle.c, setjmp_hle.c)
    void     (*hle_memcpy)(Cpu *c);
    void     (*hle_memmove)(Cpu *c);
    void     (*hle_memset)(Cpu *c);
    void     (*hle_memcmp)(Cpu *c);
    void     (*hle_bcmp)(Cpu *c);
    void     (*hle_strlen)(Cpu *c);
    void     (*hle_strcmp)(Cpu *c);
    void     (*hle_strncmp)(Cpu *c);
    void     (*hle_memchr)(Cpu *c);
    void     (*hle_longjmp)(Cpu *c);
    void     (*hle__longjmp)(Cpu *c);

    // Striped atomic mutex callbacks (implemented in acnh.rpx: wiiu_platform.c)
    void     (*rt_atomic_lock)(uint32_t bucket);
    void     (*rt_atomic_unlock)(uint32_t bucket);

    // Optional per-helper profiling counter array (32 x uint32_t in acnh.rpx)
    uint32_t *prof_cnts;

    // Exact runtime guest arena size (bytes) and out-of-bounds guard logger
    uint32_t  guest_arena_size;
    void     (*rt_oob_log)(uint32_t kind, uint32_t ea, uint64_t pc, uint64_t lr);

    // Direct dcache-miss dispatcher in acnh.rpx (eliminates redundant 2nd/3rd dcache probe)
    void     (*rt_dispatch_miss)(Cpu *c);

    // Direct hardware mftb -> OSGetSystemTime() delta for zero-hop rt_ticks()
    int64_t   tb_to_systime_delta;
    int       tb_delta_valid;

    // Static call-cache resolver in acnh.rpx (for hot_0 direct function pointer cache)
    GuestFn (*resolve_fn)(uint32_t pc);

    // Direct sead::CriticalSection lock/unlock callbacks (implemented in acnh.rpx: kernel.c)
    void     (*sead_cs_lock)(Cpu *c);
    void     (*sead_cs_unlock)(Cpu *c);
} AcnhRtHooks;

typedef void (*AcnhRtSetHooksFn)(const AcnhRtHooks *h);

// Exported by acnh_rt.rpl
void acnh_rt_set_hooks(const AcnhRtHooks *h);

// Static call-cache resolver defined in acnh.rpx (dispatch.c)
GuestFn dispatch_resolve_static(uint32_t pc);

// Declarations for hot HLE functions defined in acnh.rpx (libc_hle.c / setjmp_hle.c)
void hle_memcpy(Cpu *c);
void hle_memmove(Cpu *c);
void hle_memset(Cpu *c);
void hle_memcmp(Cpu *c);
void hle_bcmp(Cpu *c);
void hle_strlen(Cpu *c);
void hle_strcmp(Cpu *c);
void hle_strncmp(Cpu *c);
void hle_memchr(Cpu *c);
void hle_longjmp(Cpu *c);
void hle__longjmp(Cpu *c);
void hle_sead_cs_lock(Cpu *c);
void hle_sead_cs_unlock(Cpu *c);

#ifdef __cplusplus
}
#endif
