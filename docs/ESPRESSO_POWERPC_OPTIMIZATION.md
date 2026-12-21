# Espresso PowerPC 750CL & Cafe OS Hardware Optimization Guide

> Production engineering rules distilled from static recompilation and native runtime tuning on retail Wii U hardware (**Espresso 3× PowerPC 750CL @ 1.243 GHz**, **Latte GPU**, **Cafe OS**) and **Cemu 2.6** across `acnh-wiiu-recomp` (`Wave W.10.5-safe`) and `totk-wiiu-recomp` (Active WIP — Retail `856 MiB` `10/10` Twin Gates PASS).

Every rule in this document was derived from real failures, profiling traces, and binary verification gates encountered while running a modern 64-bit ARM64/NVN Nintendo Switch title at sustained frame rates within the Wii U's asymmetric cache hierarchy, strict fixed-priority scheduler, and 1 GiB MEM2 + 32 MiB MEM1 memory envelope.

---

## Table of Contents

1. [Espresso CPU Microarchitecture & Cache Engineering](#1-espresso-cpu-microarchitecture--cache-engineering)
2. [Espresso Paired-Singles SIMD & Strict Floating-Point Discipline](#2-espresso-paired-singles-simd--strict-floating-point-discipline)
3. [Forbidden & Hazardous PowerPC Instructions (Espresso + Cemu 2.6)](#3-forbidden--hazardous-powerpc-instructions-espresso--cemu-26)
4. [Cafe OS Strict Fixed-Priority Scheduler Pitfalls](#4-cafe-os-strict-fixed-priority-scheduler-pitfalls)
5. [Memory Architecture, Foreground Borrowing & Anti-Fragmentation](#5-memory-architecture-foreground-borrowing--anti-fragmentation)
6. [Automated Binary Contract Checklist](#6-automated-binary-contract-checklist)

---

## 1. Espresso CPU Microarchitecture & Cache Engineering

### 1.1 Hardware Profile

The Wii U's **Espresso** MCM integrates three out-of-order, 2-wide superscalar, big-endian 32-bit **PowerPC 750CL** cores clocked at **1.243125 GHz** (bus/timebase clock: **62.15625 MHz**, ~16.0885 ns/tick) with an **asymmetric unified L2 cache topology**:

| Core | Cafe OS Affinity Flag | L1I Cache | L1D Cache | Unified L2 Cache | Primary Runtime Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Core 0** | `OS_THREAD_ATTRIB_AFFINITY_CPU0` | 32 KiB | 32 KiB | **512 KiB** | GX2 GPU Owner, Frame/Render Worker 0, Serialized UILoad |
| **Core 1** | `OS_THREAD_ATTRIB_AFFINITY_CPU1` | 32 KiB | 32 KiB | **2,048 KiB (2 MiB)** | **Main Simulation & Primary Render Thread** (4× L2 capacity) |
| **Core 2** | `OS_THREAD_ATTRIB_AFFINITY_CPU2` | 32 KiB | 32 KiB | **512 KiB** | Real-Time Audio DSP, Presentation Thread, Frame/Render Worker 2, Background I/O |

**Key microarchitectural realities:**
- **Cache line size:** 32 bytes in L1/L2, MESI-coherent across cores. Align cross-core lock-free structures (per-thread reader slots, telemetry blocks, ring heads/tails) to **64 bytes** (`__attribute__((aligned(64)))`) so neither Espresso's 32-byte lines nor x86-64/ARM64 host 64-byte cache lines in Cemu suffer false sharing.
- **L1I / L1D sensitivity:** 32 KiB L1I fills rapidly under recompiled code and inlined HLE wrappers. Excessively inlining cold error paths, diagnostic counters, or rare slow paths thrashes L1I and steals unified L2 lines away from active frame data.
- **No cheap hardware acquire fence:** On PowerPC 750CL, GCC compiles C11 `__atomic_load_n(..., __ATOMIC_ACQUIRE)` into `cmpw; bne-; isync` — a **full instruction pipeline flush**. On read-mostly paths where data dependencies or seqlocks already guarantee ordering, use relaxed 32-bit loads (`__ATOMIC_RELAXED`) and reserve `isync` for genuine synchronization boundaries.
- **32-bit tear-free atomicity only:** Aligned 32-bit loads/stores are natively atomic on PPC32; 64-bit loads/stores split into two 32-bit memory operations and **tear** across cores. Never use raw 64-bit atomics for lock-free counters or timestamps—use 32-bit monotonic counters/timebase ticks or seqlock-protected structs.

### 1.2 Core 1 Allocation & `.text.hot` Budget Discipline

Because Core 1's **2 MiB L2 is unified** (shared between instructions and data), Core 1's hot instruction working set must leave generous room (~650–700 KiB) for frame data, dispatch tables, indirect-call caches, and active stacks.

```text
Core 1 Unified L2 Cache (2,048 KiB)
+--------------------------------------------------+--------------------------+
| .text.hot (STRICT CEILING <= 1.35 MiB post-LTO)  | Hot Frame Data & Stacks  |
| - Indirect dispatch & dcache lookups             | - Scene / Actor structs  |
| - 2-insn mftb reader & libc fast paths           | - Dispatch hash tables   |
| - Core 1 innermost render / draw / cmdbuf leaves | - Guest stack & VTable   |
+--------------------------------------------------+--------------------------+
|<--------------- ~1.30–1.33 MiB ----------------->|<----- ~700 KiB --------->|
```

**Production `.text.hot` packing rules:**

1. **Isolate Core 1 exclusively for the primary thread:** Keep all background I/O, filesystem, decompression, audio DSP, vibration, and async loaders off Core 1 (`Core 0 | Core 2` only). Even a brief background worker scheduled on Core 1 evicts hundreds of KiB of main-thread instructions and scene data from the 2 MiB L2.
2. **Enforce a hard `.text.hot` ceiling (≤ 1.35 MiB post-LTO):** Tag only Core 1's innermost per-frame leaves with a section macro:
   ```c
   #if (defined(__GNUC__) || defined(__clang__)) && !defined(__APPLE__) && !defined(ACNH_NO_HOT_SECTION)
   #define RECOMP_HOT __attribute__((section(".text.hot")))
   #else
   #define RECOMP_HOT
   #endif
   ```
3. **Use `-DACNH_NO_HOT_SECTION=1` to prevent `.text.hot` bloat without sacrificing `-O2`/`-O3` codegen:**
   A common mistake when trimming `.text.hot` is downgrading medium-frequency translation units to `-Os`, which introduces out-of-line `_savegpr` / `_restgpr` register-save epilogues and degrades throughput on Core 0/2 workers. Instead, compile worker-heavy or medium-frequency TUs with full `-O2`/`-O3` flags **and** append `-DACNH_NO_HOT_SECTION=1`:
   ```makefile
   # Core 1 innermost hot TUs keep RECOMP_HOT -> .text.hot (strictly <= 1.35 MiB)
   $(HOT_RPX_OBJS): CFLAGS := $(HOT_CFLAGS)

   # Medium-frequency / Core 0 & Core 2 worker TUs retain full -O2/-O3 codegen
   # (zero _savegpr overhead) while staying out of Core 1's .text.hot region:
   $(NO_HOT_SECTION_RPX_OBJS): CFLAGS += -DACNH_NO_HOT_SECTION=1

   # Boot, diagnostic, UI-trace, and cold setup TUs use -Os:
   $(COLD_RPX_OBJS): CFLAGS := $(COLD_CFLAGS)
   ```
4. **Mark slow paths `__attribute__((noinline, cold))`:** Keep mutex contention, cache misses, OOM logging, and quarantine reaping out of hot functions so the compiler places them in `.text.unlikely`, preserving L1I density along the fast path.
5. **Use `16 KiB` Chunked `4 KiB` Pages in Cold Bytecode VMs (`TXBC`):** When a title's `.text` is too large for full AOT residency inside `cos.xml <= 36–40 MiB` (e.g., `~44 MiB` in `totk-wiiu-recomp`, using **5 Hot-AOT RPLs = `6,113` fns in `27.834 / 36.00 MiB` `cos.xml`**), keep cold `main`/`subsdk0`/`sdk` pages in a demand-paged `TXBC` VM with **`4 KiB` pages** allocated in **`16 KiB` chunks (`4 × 4 KiB`)** rather than a single contiguous buffer. Moving `32 KiB → 4 KiB` cut page misses **338× (`527 → 1.56 miss/f`, -99.7%, ~6× Core-1 speedup)**, and 16 KiB chunking fits `1024` slots (`4 MiB` Retail) inside `dlmalloc`'s fragmented `fordblks` holes with **`0` `dl_tail` fragmentation** and zero `mem2-sub.gpu` starvation.

---

## 2. Espresso Paired-Singles SIMD & Strict Floating-Point Discipline

### 2.1 Paired-Singles (PS) Architecture

Espresso inherits the PowerPC 750CL **Paired-Singles** extension: each of the 32 floating-point registers (`f0`–`f31`) holds a 2-lane vector of IEEE-754 single-precision floats `(ps0, ps1)`.

- **Unquantized 2×`float32` load/store:** `psq_l fD, disp(rA), 0, 0` and `psq_st fS, disp(rA), 0, 0` (`W=0` transfers both `ps0` and `ps1`; `I=0` selects GQR0, which Cafe OS initializes to float32 scale 0).
- **8-byte alignment check:** Always guard paired-singles loops with `(((uintptr_t)dst | (uintptr_t)src) & 7u) == 0u` and fall back to scalar tails for unaligned pointers or odd trailing elements.
- **Base register constraint:** Always bind pointer operands in `psq_l` / `psq_st` with `"+b"` or `"b"` (never `"r"`), because `rA == 0` in PowerPC base-displacement addressing evaluates to literal address `0` instead of register `r0`!
- **Core PS arithmetic & lane-shuffle instructions:**
  - `ps_add`, `ps_sub`, `ps_mul`: 2-wide elementwise arithmetic (`ps0` and `ps1`).
  - `ps_muls0 fD, fA, fC` / `ps_madds0 fD, fA, fC, fB`: multiplies both lanes of `fA` by scalar broadcast `fC.ps0` (and optionally adds `fB`) — ideal for constant-gain audio mixing and matrix-column scaling.
  - `ps_madd fD, fA, fC, fB`: 2-wide fused multiply-add `(fA * fC) + fB`.
  - `ps_merge00` / `ps_merge01` / `ps_merge10` / `ps_merge11`: zero-stall lane permutations `(A.ps0, B.ps0)`, `(A.ps0, B.ps1)`, `(A.ps1, B.ps0)`, `(A.ps1, B.ps1)` for quaternion cross-products, 4×4 matrix transposes, and stereo/sample pairing.
- **Espresso `FPSCR[NI]=1` (FTZ + Default-NaN) & Zero-Swap NEON Helpers (`rpl_shared.h` / `simd.h`):** Espresso PPC750CL executes hardware FP with `FPSCR[NI]=1` (Flush-to-Zero + Default-NaN). Switch engines (especially Havok physics and worker threads) frequently set `FPCR.FZ=1` or `FPCR.DN|FZ=1`. On `__WIIU__`, setting `FPCR_SLOW = FPCR_RM` and `FPCR_FZ_FAST_GUARD = 0` lets native hardware float and Paired-Singles fast paths execute directly when only `FZ`/`DN` is enabled instead of falling back to slow software emulation, while [`runtime/include/rpl_shared.h`](../runtime/include/rpl_shared.h) provides zero-swap inline helpers (`turbo_v_ld2_2s`, `turbo_v_st2_2s`, `turbo_v_ld1r_s`, `turbo_v_un_not`, `turbo_v_un_rev64_32`, `ps_stage4_le`/`ps_unstage4_le`) and `le_st64_lo32_off`/`le_st64_zero_off` omit redundant upper-32-bit swaps on proven `<= u32` stores.

### 2.2 Strict `-ffp-contract=off` Discipline

PowerPC natively implements fused multiply-add (`fmadd`, `fmadds`, `fmsubs`, `fnmadds`, `fnmsubs`), and GCC enables `-ffp-contract=fast` by default under `-O2`/`-O3`. **This breaks deterministic guest recompilation:**

- Source ARM64 code distinguishes separate `fmul` + `fadd` (double-rounded) from fused `fmadd` (single-rounded).
- Silent GCC FP contraction causes 1–2 ULP drift in physics constraints, cloth solvers, animation curve evaluation, and matrix decompositions, diverging from reference differential tests.

**Mandatory build rules:**
1. Pass **`-ffp-contract=off`** in **every** compiler flag variable (`CFLAGS`, `RPL_CFLAGS`, `O2_CFLAGS`, `HOT_CFLAGS`, `COLD_CFLAGS`, `RPL_HOT_CFLAGS`).
2. **Do not forget LTO:** When linking with `-flto`, link-time code generation re-runs the backend optimizer and will re-introduce FP contraction unless **`-ffp-contract=off` is also present in `RPX_LDFLAGS`**.
3. **Explicit FMA opt-in only:** Permit FMA emission strictly via explicit `fmaf()` / `__builtin_fmaf()` calls (when translating a genuine guest fused instruction) or inside validated inline Paired-Singles kernels (`ps_madd`/`ps_madds0`) where audio tolerance or 0-ULP differential parity is explicitly tested.
4. Enforce this automatically in CI (see Section 6): fail the build if any object file emits `fmadd*`/`fmsub*`/`fnmadd*`/`fnmsub*` without an explicit `fmaf()` call in its corresponding source file.

### 2.3 Production Kernel Pattern: First-Write & Fused-Stereo Audio Mixing

Real-time audio rendering on Core 2 (priority 8) frequently mixes dozens of voices into stereo float32 buses. Two Paired-Singles patterns deliver ~2.5–3.5× throughput gains and cut L1D/MEM2 bandwidth sharply:

1. **First-Write Store vs. Accumulate Separation:** Track whether a mix bus has been written yet in the current audio frame. On the first voice targeting a bus, skip zeroing `memset()` and execute `mix_store_const()` (`ps_muls0` + `psq_st`), avoiding a redundant read-modify-write pass. Subsequent voices execute `mix_acc_const()` (`ps_madds0`).
2. **Fused Stereo Dual-Destination Mixing (`mix_store_const_pair` / `mix_acc_const_pair`):** Read the mono source buffer **once** per quad (`psq_l`) and scale/accumulate into both `dstL` and `dstR` in the same `mtctr`/`bdnz` loop, halving source memory traffic.

```c
// First-write constant-gain float32 kernel (8 samples/iter via 4x psq_l / ps_muls0 / psq_st)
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
```

For **gain-ramped mixing** (`g0 + i * dg`) and **linear audio resampling** (`s0 + frac * (s1 - s0)`):
- Pre-pack `{g0, g0 + dg}` and `{2*dg, 2*dg}` into 8-byte-aligned 2-float arrays, load once before the loop with `psq_l`, compute `ps_mul`/`ps_madd`, and step the pair gain with `ps_add %[vg], %[vg], %[vstep]`.
- In linear resamplers and 4-wide vector/quaternion math, pair adjacent samples or lane scalars using `ps_merge00`/`ps_merge10`/`ps_merge11` and compute two linear interpolations simultaneously via `ps_sub` + `ps_madd`, avoiding store-to-load forwarding stalls through memory.

---

## 3. Forbidden & Hazardous PowerPC Instructions (Espresso + Cemu 2.6)

Running the same RPX/RPL binaries reliably on **both retail Espresso silicon and Cemu 2.6's dynamic recompiler** exposes subtle PowerPC ISA and JIT edge cases that silently corrupt state if not guarded by an automated binary verifier (`verify_binary_contracts.py`).

### 3.1 `lwarx` / `stwcx.` Must ALWAYS Encode `rA == 0`

PowerPC indexed load-reserve / store-conditional syntax is `lwarx rD, rA, rB` and `stwcx. rS, rA, rB`, where the effective address is `(rA == 0 ? 0 : GPR[rA]) + GPR[rB]`.

- **Hazard:** **Cemu 2.6's PPC JIT miscompiles `lwarx`/`stwcx.` whenever `rA != 0`**, producing silent address corruption or broken reservations.
- **Hard Invariant:** Every `lwarx` and `stwcx.` across the entire binary (RPX and all RPLs) **must** hardcode `rA == 0`, passing the pre-computed 4-byte-aligned effective address exclusively in `rB`:
  ```c
  "1: lwarx  %0, 0, %2\n\t"
  "   stwcx. %3, 0, %2\n\t"
  ```
- **Bonus hazard — GCC `r0` clobber inside `lwarx` + `addi`/`subi` loops:**
  On PowerPC, `addi rD, rA, SIMM` interprets `rA == 0` as the **constant literal `0`** (`li rD, SIMM`), NOT register `r0`. If you write an atomic increment with `"=&r"(tmp)` and GCC assigns `r0` to `tmp`:
  ```asm
  lwarx  r0, 0, r3
  addi   r0, r0, 1    ; ASSEMBLES AS `li r0, 1` — SILENTLY DESTROYS LOADED VALUE!
  stwcx. r0, 0, r3
  ```
  **Rule:** Always use constraint **`"=&b"`** (base register class `r1`–`r31`, excluding `r0`) for any operand fed to `addi`/`subi` or used as a base pointer, and enforce both static inline-asm scanning and post-link disassembly verification for `addi r0, r0, ...` or `lwarx r0` followed within 4 instructions by `li r0, ...`.

### 3.2 Forbidden Instructions: `eieio`, `dcbt`, `dcbtst`, `dcbi`

| Instruction | Failure Mode | Required Replacement |
| :--- | :--- | :--- |
| **`dcbi`** | Privileged supervisor-only instruction; raises a Program Exception in Cafe OS user mode. | Cafe OS `DCInvalidateRange(ptr, len)` |
| **`dcbt` / `dcbtst`** | Rejected or mishandled by Cemu 2.6's PPC JIT; minimal payoff on Espresso's streaming L1/L2 prefetchers. | Plain aligned 32-bit/64-bit unrolled loads or `psq_l` |
| **`eieio`** | Rejected/unhandled in Cemu 2.6 user-mode JIT paths; intended for uncached MMIO device ordering. | `lwsync` / `sync` (or Dekker `lwarx`/`stwcx.` for Cemu-safe StoreLoad) |

Also enforce **zero ELF TLS** (`R_PPC_*TLS*` relocations, `.tdata`, `.tbss` size == 0) because Cafe OS's RPL/RPX loader does not initialize ELF thread-local segments (use Cafe OS `OSSetThreadSpecific` / `OSGetThreadSpecific` or a per-thread `Cpu*` context struct instead), and enforce bounded stack frames (`stwu r1, -N(r1)` ≤ 14 KiB; zero dynamic `stwux r1, r1, ...` VLAs/allocas).

### 3.3 The 2-Instruction Out-of-Line `mftb` Rule

Reading Espresso's 62.15625 MHz timebase directly via inline `mftb` inside large C functions triggers two severe Cemu 2.6 JIT hazards:
1. When GCC emits `mcrf` (or complex CR logic) inside the same function as an inline `mftb`, Cemu 2.6 can fall back to the interpreter for that function, introducing **~20× MFTB timing skew**.
2. Splitting a basic block around an inline `mftb` can produce degenerate 1-instruction `mftb` basic blocks.

**Rule:** Wrap `mftb` in a dedicated, out-of-line, 2-instruction function placed in `.text.hot`:
```asm
; Guaranteed JIT-compiled in Cemu 2.6; 2 instructions total in .text.hot
.section .text.hot,"ax",@progbits
.global recomp_read_tb32
recomp_read_tb32:
    mftb r3
    blr
```
Pair this with:
- **Backwards-jump self-healing:** In Cemu, the timebase register can jump backwards across dynamic RPL loads. When converting `tb + calibrated_delta` to system ticks/nanoseconds, check `if (delta_adjusted < 0)` and permanently fall back to `OSGetSystemTime()`.
- **Division-free scaling:** Convert ticks to nanoseconds or 19.2 MHz Switch timer ticks using fixed-point 64×64→high-64 multiplication (`umulh64`) instead of slow 64-bit software division (`__udivdi3`).

### 3.4 CRITICAL DISCOVERY: Cemu 2.6 Compiles Standalone `sync`/`hwsync`/`lwsync`/`isync` to NOPs

This is the single most dangerous concurrency trap in Wii U development:

> **On Cemu 2.6, standalone PowerPC memory barriers (`sync`, `hwsync`, `lwsync`, and `isync`) are JIT-compiled to host NOPs!**

On real Espresso silicon, `sync` (`hwsync`) drains the store buffer before subsequent loads, guaranteeing **StoreLoad** sequential consistency for Dekker-style protocols (such as lock-free read-write locks, futex wakeup flags, and producer-consumer sleep handshakes). On Cemu 2.6 running on modern x86-64 (TSO, which still reorders Store→Load!) or Apple Silicon/ARM64 (weakly ordered), compiling standalone `sync` to a NOP allows **StoreLoad reordering**, resulting in:
- **Lost wakeups** (producer writes data + checks `waiter_sleeping` before its store becomes visible; consumer sets `waiter_sleeping = 1` + checks data before its store becomes visible → permanent deadlock).
- **Lock-free reader/writer overlap** (reader writes `slot->depth = 1` and reads `writer_active == 0` while writer writes `writer_active = 1` and reads `slot->depth == 0` → race/corruption).

#### The Universal Dekker Fix (`noinline rA=0 lwarx/stwcx. + sync`)

Instead of relying on a plain store followed by standalone `sync`, publish Dekker flags through a **single out-of-line (`noinline`) 32-bit atomic exchange helper**:

```c
// Universal Espresso + Cemu 2.6 sequential-consistency (StoreLoad) exchange:
//   - Cemu 2.6: rA==0 lwarx/stwcx. lowers to host LOCK CMPXCHG (x86-64) or CASAL (ARM64),
//     enforcing a true hardware full memory barrier (StoreLoad) on the host CPU!
//   - Real Espresso: lwsync orders prior stores before the RMW; trailing sync orders the
//     RMW before subsequent Dekker loads.
//   - noinline: centralizes barriers into ONE hot function so call sites emit zero inline
//     lwarx/barrier bloat across the ELF.
static __attribute__((noinline)) uint32_t ppc_dekker_xchg32(volatile uint32_t *ptr, uint32_t val) {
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
```

#### High-Performance Application: Cache-Line-Isolated Dekker Reader-Writer Lock

Combine `ppc_dekker_xchg32()` with **per-thread 64-byte-aligned slots** for read-heavy world/collision structures:
- **Readers:** Write *only* their own `slot[tid].depth` (stays Modified in local L1D — **zero cross-core cache-line bouncing**) via `ppc_dekker_xchg32()`, then read the shared `writer_active` flag (stays Shared in all three cores' L1Ds).
- **Writers:** Acquire a real mutex for writer-writer exclusion, publish `writer_active = 1` via `ppc_dekker_xchg32()`, drain all other threads' `slot[i].depth == 0`, execute `isync`, mutate safely, then clear `writer_active = 0`.
- **Binary hygiene:** Because `ppc_dekker_xchg32()` is `noinline`, hundreds of call sites add **zero** inline `lwarx`/`stwcx.`/`sync` instructions to `acnh.elf`, preserving I-cache compactness and keeping the binary barrier audit budget tiny.

---

## 4. Cafe OS Strict Fixed-Priority Scheduler Pitfalls

### 4.1 How Cafe OS Scheduling Actually Works

Cafe OS threads (`OSCreateThread`) use **strict, hardware-preemptive, fixed-priority scheduling per core** (`0` = highest priority, `31` = lowest):
- **No cross-priority fairness:** A runnable thread at priority `14` on Core 0 will starve every priority `15` thread on Core 0 for **100% of CPU time** until the priority `14` thread blocks on an OS primitive (`OSSleepTicks`, `OSWaitCond`, `OSLockMutex`) or exits.
- **Never emulate cooperative single-core scheduling with a user-space mutex on top of Cafe OS:** Layering a user-space per-core lock over Cafe OS causes fatal priority-inversion starvation whenever a CPU-bound lower-priority worker executes a long loop (e.g., BFS or decompression) without entering an SVC yield point. Let Cafe OS hardware preemption schedule directly via clean core affinities and a disciplined priority ladder.

### 4.2 Production Priority Ladder Design

Lower numerical priority = higher urgency. Every thread class must occupy a strictly ordered tier with explicit core affinity masks:

| Cafe OS Priority | Core Affinity | Thread Role | Why This Exact Tier |
| :---: | :--- | :--- | :--- |
| **8–9** | Core 2 only (`0x4`) | Native Audio DSP Renderer (`8`) & AX Output (`9`) | Zero audio underruns/crackles; short bounded bursts. |
| **10** | Core 0 only (`0x2`) | **GX2 GPU Owner** (`Gx2Owner`) | Preempts Core 0 CPU workers instantaneously when GPU command replay or flip is ready. |
| **12** | Core 2 only (`0x4`) | Guest Audio Engine (`aal`, Switch prio 28–36) | Strictly off Core 0 (never delays GX2) and off Core 1 (never pollutes 2 MiB L2). |
| **13** | Core 1 / Core 2 | **Presentation Thread** (Core 2 only), Primary Render SMP helper (Core 1), Condvar/Timer wake helpers | Strictly below Audio (8–12) & GX2 (10); strictly above prio 14–15 frame workers so frame presentation and timers never stall behind heavy compute. |
| **14** | Core 1 / Core 2 | **Main Thread** (Core 1, 2 MiB L2), Core 2 primary worker (`SeadWorkerC2` / `UIJobC2`), opt-in profiler sampler | Owns Core 1's 2 MiB L2 uncontested during gameplay. |
| **15** | Core 0 / Core 2 | **Frame/Render Workers:** `RndSmp0` (C0), `RndSmp2` (C2), `ActorCalcSub0` (C2), `ActorCalcSub1` (C0), `SeadWorker1` (C0), `UIJob[1]` (C0, GX2-gated), `UILoad` during active UI-load boost (C0, serialized), **Priority-Inheritance (PI) ceiling = 15** | Core 0 and Core 2 frame-barrier workers run at equal tier without starving each other; PI ceiling prevents any mutex boost from preempting prio 14/13/10/8–12. |
| **16** | Core 0 \| Core 2 (`0x6`) | `AsysParSub`, `AppJob` workers, UI-load boosted resource loaders (`sw_prio 47–49`) and FS workers (`sw_prio 50–54`) | Strictly **below** prio-15 frame/render workers; 100% off Core 1. |
| **17–18** | Core 0 \| Core 2 (`0x6`) | Speech/voice synthesis (`17`, backed by 100+ ms PCM ring), general unpinned pools (`18`) | Absorbs spare Core 0/2 cycles with zero frame impact. |
| **20–27** | Core 0 \| Core 2 (`0x6`) | Vibration (`20`, Core 2 only), background loaders (`22`), FS/IO/network (`24–27`) | Strictly background; never touch Core 1 or preempt active frame work. |

### 4.3 The Priority-14 Starvation & Quarantine Cascade

A subtle, catastrophic bug occurs when developers "boost" background loaders, `AppJob` workers, or blocking join-waiters to **priority 14** (matching `Main`) on Core 0 to speed up loading or UI transitions:

```mermaid
flowchart TD
    A["Background Loader / AppJob / Join-Waiter\nElevated to Priority 14 on Core 0"] -->|"Strict Fixed-Priority Preemption"| B["Core 0 Frame/Render Workers (Prio 15)\n(RndSmp0, ActorCalcSub1) Receive 0% CPU"]
    B --> C["Main Thread (Core 1, Prio 14)\nBlocks at Frame Render-SMP Join Barrier"]
    C --> D["Join Timeout Fires\nHelper Marked in_flight & Quarantined\n(quarantined_mask bit set)"]
    D --> E["Subsequent Frames Stall / Fallback to Single-Core\nWaiting to Reap Quarantined Helper"]
    E -->|"Cascade Across Consecutive Frames"| F["Severe Frame Freeze or Deadlock"]
```

**Engineering Rules to Prevent Cascades:**
1. **Never elevate background loaders, `AppJob`, FS workers, or PI ceilings to priority 14.** Cap priority-inheritance (PI) boosts at **priority 15**, and keep boosted resource/FS loaders at **priority 16** (strictly below prio-15 frame/render workers).
2. **Never spin with `lwarx`/`stwcx.` inside wait loops:** While spinning on a guest mutex or barrier, poll with plain `lwbrx` + `isync` (zero `lwarx`/`stwcx.` inside the spin loop) so waiters do not continually invalidate the lock holder's reservation cache line, and yield/sleep cleanly so lower-priority lock holders can run.
3. **Never prematurely quarantine active NVN/GX2 command-recording helpers:** If a render helper records into a shared command-buffer pool, quarantining it while still in flight risks command-buffer trim races unless the pool keeps its arena pinned until `done_gen == in_flight_gen` is observed on the reap path.

#### 4.3.1 Fixed-Priority Spinlock Starvation Avoidance (Never Bare `OSYieldThread()`)

Because Cafe OS strictly honors numerical priority per core, **calling bare `OSYieldThread()` inside a spinlock does NOT prevent deadlock across priorities** — `OSYieldThread()` only rotates among runnable threads at the **same** priority as the caller. If a priority-14 waiter spins calling `OSYieldThread()` while a priority-16 lock owner waits on the same core, the owner receives **0% CPU forever**.

- **User-space spinlocks & contended barriers:** Spin briefly with plain reads (`lwbrx`/`__ATOMIC_RELAXED` + pause), then **escalate to a timed `100–250 µs` sleep** (`wiiu_sleep_ns(100000..250000)` / `OSSleepTicks`) so lower-priority lock owners are guaranteed scheduler runtime (see `ovf_writer_begin_locked()` in [`runtime/nvn/cmdbuf.c`](../runtime/nvn/cmdbuf.c), which backs off to timed sleep rather than `OSYieldThread()`).
- **Guest Horizon OS `SVC 0x0B` (`SleepThread(0)`):** Never map guest yield/0-ns sleeps directly to bare `OSYieldThread()` when the guest uses cooperative yielding to wait on locks or events owned by lower-priority threads; escalate contended `SleepThread(0)` spins to timed sleep (`100–250 µs`) on `__WIIU__` to guarantee forward progress on Espresso.
- **Seqlock reader hygiene:** Even read-side seqlock retry loops (such as `wiiu_fg_owns()` in `runtime/core/wiiu_platform.c`) should be audited in downstream ports for timed-sleep escalation if a writer can execute at lower priority on the same core.

### 4.4 Single-Core Serialization of Non-Thread-Safe UI Allocators

Recompiled titles often have UI loading workers (`UILoad`) and layout/font subsystems whose internal allocators or state transitions were implicitly serialized by Horizon OS scheduling on Switch, or assume non-reentrant access on one core.

- **Solution:** During active UI-load bursts, pin `UILoad` exclusively to **Core 0 (`0x2`) at priority 15** (and keep `UIJob[1]` GX2-gated on Core 0).
- **Why it works:** Pinning to a single core serializes non-thread-safe UI allocator access without adding coarse global locks, keeps UI asset churn completely off Core 1's 2 MiB L2, and keeping its priority at **15** (never 14) ensures it never starves Core 0's prio-15 frame/render workers or prio-10 GX2 owner.

---

## 5. Memory Architecture, Foreground Borrowing & Anti-Fragmentation

Retail Wii U exposes **32 MiB of high-bandwidth MEM1 eDRAM** plus **1,024 MiB of MEM2 DDR3** (~843–846 MiB free before arena allocation under Aroma vs. ~880+ MiB in Cemu). Fitting a 4 GiB Switch title into ~844 MiB requires strict tiering, foreground-bucket borrowing, and anti-fragmentation geometry.

### 5.1 Memory Tiering Overview

| Tier | Physical Pool | Typical Usable Size | Allocation Policy |
| :--- | :--- | :---: | :--- |
| **Tier 0 — Hot GPU RTs** | **MEM1** (on-package eDRAM) | **32 MiB** | Dedicated `MEMExpHeap`. Active color/depth render targets and pinned 30 Hz directional shadow maps (`768×768 D16`). Reap retired RTs *before* Frame N+1 early batches allocate; back-pressure early batches if MEM1 free drops below **6 MiB** to prevent MEM2 fallback stalls. |
| **Tier 1 — Borrowed Foreground** | **`MEM_BASE_HEAP_FG`** | **~30 MiB** (remainder after TV + DRC scanbuffers) | Dynamic `MEMExpHeap` carved from leftover Foreground Bucket space. Stores evictable GPU textures and caches. **Must be 100% evicted and released on ProcUI HOME Menu switch.** |
| **Tier 2 — Dedicated Spill Slabs** | **MEM2 (`mem2-rt` / `movie_slab`)** | 18–24+ MiB slabs | Dedicated `MEMExpHeap` slabs with strict **2-zone HEAD/TAIL segregation** (Section 5.3). Handles RT overflow, H.264 UVD video decoding, and evictable texture/scratch caches without touching general MEM2 `dlmalloc`. |
| **Tier 3 — Guest Arena & Native Reserve** | **MEM2 Default Heap** | 760 MiB retail arena + ≥ 82–84 MiB native reserve | Contiguous 4 MiB-aligned guest VA arena (`708 MiB` usable retail heap vs. `786 MiB` Cemu) + protected native MEM2 floor for OS, GX2, shader PAKs, and audio. |

### 5.2 Foreground Bucket (`MEM_BASE_HEAP_FG`) Borrowing & Clean ProcUI Release

After allocating the TV and GamePad (DRC) scanbuffers from `MEMGetBaseHeapHandle(MEM_BASE_HEAP_FG)`, ~30 MiB of Foreground Bucket memory remains unused. Carving a dynamic `MEMExpHeap` out of this remainder recovers ~30 MiB of zero-cost GPU texture/cache capacity on retail hardware.

**Mandatory ProcUI HOME Menu Release Sequence** (violating this order causes GPU hangs, black screens, or corrupted textures on resume):

```text
ProcUI Release Callback (HOME Menu / Applet Switch)
  1. Disable TV & DRC display scanout
  2. Flush ALL deferred Latte cb_inval_dirty / db_inval_dirty tiles
     (CRITICAL: must happen BEFORE GPU idle + CPU memcpy so relocated RTs never read stale tiles!)
  3. GX2Flush() + wait for GPU idle on Core 0 (GX2 Owner)
  4. Evict / relocate 100% of FG-bucket textures/caches & MEM1 RTs/textures/pinned depth -> MEM2
  5. Destroy dynamic FG ExpHeap & MEM1 ExpHeap; free TV/DRC scanbuffers
  6. Return full MEM1 and MEM_BASE_HEAP_FG to Cafe OS -> ProcUIDrawDoneRelease()

ProcUI Acquire Callback (Return to Title)
  1. Re-allocate TV & DRC scanbuffers from fresh MEM_BASE_HEAP_FG
  2. Idempotently re-initialize 32 MiB MEM1 ExpHeap (recovers cleanly even after a 1500 ms release timeout)
  3. Re-carve dynamic FG ExpHeap from remaining MEM_BASE_HEAP_FG
  4. Re-enable display scanout and resume GX2 command replay
```

> **Shutdown rule:** On exit (`_Exit(0)` after `ProcUIShutdown()`), do **not** call `GX2Shutdown()` or tear down MEM1/MEM2 GX2 objects on Core 0 after foreground release has already drained the GPU and returned MEM1/FG to Cafe OS.

### 5.3 2-Zone HEAD/TAIL `movie_slab` Anti-Fragmentation

Even with 15–20 MiB of total free space inside a MEM2 heap, interleaving small 16 KiB–512 KiB allocations (LZ4/Zstd scratch, small relocated textures, transient 576 KiB/1152 KiB render targets, shaders) with large contiguous render targets (2304 KiB / 3600 KiB / 4608 KiB) or hardware H.264 UVD decoder buffers fragments the heap into swiss cheese, causing catastrophic OOM failures.

**Solution:** Exploit Cafe OS `MEMAllocFromExpHeapEx(heap, size, alignment)` directional allocation across **MEM1**, **`mem2-rt`**, and **`movie_slab`**:
- **Positive alignment (`+align`) allocates from the HEAD** (low addresses growing upward).
- **Negative alignment (`-align`) allocates from the TAIL** (high addresses growing downward).

```text
movie_slab / mem2-rt / MEM1 ExpHeap Layout (Zero Swiss-Cheese Fragmentation)
[LOW ADDR]                                                               [HIGH ADDR]
+------------------------------+-----------------------+---------------------------+
| HEAD ZONE (+align)           |   Contiguous Free     |          TAIL ZONE (-align)|
| Large RTs >= 1536 KiB        |        Slack          | Small RTs (< 1536 KiB)     |
| (2304K / 3600K / 4608K)      |   (never punctured    | Evictable textures, VBOs,  |
| & H.264 UVD Decode Surfaces  |    by small allocs)   | Shaders, LZ4/Zstd scratch  |
+------------------------------+-----------------------+---------------------------+
   grows upward --->                                         <--- grows downward
```

```c
// Strict 2-zone HEAD/TAIL allocation inside a Cafe OS MEMExpHeap:
static void *slab_alloc_dir(MEMHeapHandle exp, size_t size, size_t align, bool from_head) {
    if (size == 0u)  size  = 4u;
    if (align < 4u)  align = 4u;
    int32_t exp_align = from_head ? (int32_t)align : -(int32_t)align;
    return MEMAllocFromExpHeapEx(exp, (uint32_t)size, exp_align);
}

// Large RTs (>= 1536 KiB) pack at HEAD (+align); small RTs (< 1536 KiB) pack at TAIL (-align)
void *slab_alloc_rt(MEMHeapHandle exp, size_t size, size_t align) {
    return slab_alloc_dir(exp, size, align, size >= (1536u << 10));
}

// Non-RT evictable textures, scratch buffers, VBOs, and shaders ALWAYS pack at TAIL (-align)
void *slab_alloc_cache_strict(MEMHeapHandle exp, size_t size, size_t align) {
    return slab_alloc_dir(exp, size, align, false); // Never silently spills to general MEM2!
}
```

**Additional slab hygiene rules:**
- **Strict spill isolation (`wiiu_mem2_dl_free_bytes()`):** Optional cache allocations (`alloc_strict`) and RT spill (`alloc_rt`) must **never** silently fall back into general MEM2 `dlmalloc` / newlib `_sbrk_r` when the slab is full. Gate any permitted raw `dlmalloc` fallback strictly on **`wiiu_mem2_dl_free_bytes()`** (which excludes dedicated `stg`/`gpu`/`movie` slabs so aggregate free-RAM numbers cannot mask `dlmalloc` starvation) alongside the native-MEM2 floor (≥ 82–84 MiB on ACNH-class layouts; `68–72 MiB` reserve on `856 MiB` `TXBC` hybrid titles).
- **NSO prefix-hole host slabs, `16 KiB` chunked `TXBC` cache & `MSF | B` sub-heap budgeting:** On retail `856 MiB` hybrid layouts, permanent host slabs placed inside reclaimed NSO prefix holes **must be excluded from `ptr_in_guest_arena()`** so GX2 never treats them as zero-copy guest arena memory, and the arena top must preserve at least a **`640 KiB` `VPOOL_SIZE` ASLR floor** (never `0`). Allocate 4 KiB `TXBC` page caches in **16 KiB chunks (`4 × 4 KiB`)** so `1024` slots (`4 MiB` Retail) occupy `dlmalloc`'s fragmented `fordblks` holes without touching contiguous `dl_tail` or starving `mem2-sub.gpu`, and size open-world sub-heaps (`ActorInstanceHeap` vs `BancModule`) cleanly above the `MSF | B` fragmentation cliff.
- **UVD 256 MiB segment awareness:** Hardware H.264 decoding (`h264.rpl`) requires its decode buffer to stay within a single 256 MiB physical segment (`base >> 28`). Reserve `movie_slab` early during boot, gate generic fallback allocations until the H.264 reservation flag is cleared (e.g., post-movie shrink < 18 MiB or existing-save skip), and use a lock-free seqlock (`geom_seq`) for fast `slab_owns(ptr)` checks.

### 5.4 Zero-Copy Linear vs. Tiled Surfaces & Cache Coherence

Espresso's CPU cores are **not** hardware-coherent with the Latte GPU. Choosing the right surface layout and cache-maintenance strategy avoids both CPU bottlenecks and visual corruption:

1. **Zero-Copy Vertex, Index & Constant Buffers (Direct Guest MEM2 Binding):**
   - **VBOs & IBOs:** Latte supports native little-endian hardware fetch via `GX2_INDEX_TYPE_U16_LE` / `GX2_INDEX_TYPE_U32_LE` and per-attribute `GX2_ENDIAN_SWAP_*` in fetch shaders. Bind static and multi-buffered guest little-endian VBOs/IBOs **zero-copy** straight out of the guest MEM2 arena.
   - **Latte `MEGA_FETCH=1` OOB quirk:** On real Wii U hardware, pad zero-copy VBO tail sizes slightly so `MEGA_FETCH=1` never faults or reads garbage past the final vertex element.
   - **Constant Buffers (`CB1` / UBOs):** Pre-pad shader constant sidecars to 256-byte alignment once at load time for zero-copy binding. For dynamic multi-buffered guest UBO rings, track zero-copy pages per frame and skip redundant `GX2Invalidate()` when neither immutable snapshots nor active VBO/IBO/zero-copy UBO pages overlap; recycle tracking cleanly across scene transitions.
2. **Hardware-Tiled Surfaces vs. Linear Staging Ring:**
   - **Render targets & static textures:** Always allocate in Latte-optimal tiled modes (`GX2_TILE_MODE_2D_TILED_THIN1` / `1D_TILED_THIN1`) for GPU texture-cache hit rate and HiZ efficiency.
   - **Upload staging:** Never allocate and free ad-hoc `GX2_TILE_MODE_LINEAR_ALIGNED` staging buffers in general MEM2 (they rapidly fragment the heap). Maintain a dedicated, bounded **MEM2 linear upload staging ring**, copy CPU data into it, `DCFlushRange()`, and issue `GX2CopySurface()` to tile on the GPU.
3. **Dynamic CPU-Plotted Linear Surfaces (Event-Driven `DCFlushRange`):**
   - Keep dynamically updated CPU-plotted surfaces (such as 2–8 MiB glyph font atlases written incrementally by the guest without explicit graphics flush calls) in `GX2_TILE_MODE_LINEAR_ALIGNED`.
   - Hook the guest's write-commit point and issue a targeted `DCFlushRange()` on the dirty byte range before bumping a generation counter. This eliminates per-frame full-atlas CPU hashing (reducing atlas sync overhead from **~32.1 ms → 0.00 ms** on real Wii U) and prevents stale Core 2 D-cache lines from leaving newly rasterized glyphs blank.

---

## 6. Automated Binary Contract Checklist

Never rely on manual code review to preserve Espresso + Cemu 2.6 invariants. Run a fast (<3 s) post-link verification gate (`verify_binary_contracts.py`) on every build against the compiled ELFs, `.o` objects, RPX/RPL outputs, and `Makefile`:

| # | Contract Check | Failure Trigger |
| :---: | :--- | :--- |
| **1** | **Zero `rA != 0` in `lwarx`/`stwcx.`** | Any `lwarx rD, rA, rB` or `stwcx. rS, rA, rB` with `rA != 0` in disassembly. |
| **2** | **Zero `r0` Clobber in Atomics** | Any `addi r0, r0, ...`, `lwarx r0` followed within 4 insns by `li r0, ...`, or inline asm combining `lwarx` + `addi`/`subi` with `"=&r"`/`"=r"` instead of `"=&b"`. |
| **3** | **Zero Forbidden Instructions** | Any occurrence of `eieio`, `dcbt`, `dcbtst`, or `dcbi` anywhere in RPX/RPL ELFs. |
| **4** | **Strict `-ffp-contract=off` & FMA Audit** | Missing `-ffp-contract=off` in any `Makefile` CFLAGS variable or `-flto` LDFLAGS; any emitted `fmadd*`/`fmsub*`/`fnmadd*`/`fnmsub*` without explicit `fmaf()` in the corresponding TU. |
| **5** | **Zero ELF TLS** | Any `R_PPC_*TLS*` relocation or non-zero `.tdata`/`.tbss` section in RPX/RPL ELFs. |
| **6** | **Stack Frame Safety** | Any runtime `stwu r1, -N(r1)` exceeding 14 KiB (outside explicit allowlist) or dynamic `stwux r1, r1, ...`. |
| **7** | **`.text.hot` Budget Cap** | Post-LTO `.text.hot` exceeding **1.35 MiB** (protects Core 1's 2 MiB unified L2). |
| **8** | **Production Profilers Off & Clean Exports** | Diagnostic profilers compiled out (`=0`), 0 strong undefined symbols (`nm -u`), and clean `readrpl -h` validation on every `.rpx`/`.rpl`. |
