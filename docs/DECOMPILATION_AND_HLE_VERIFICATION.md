# Clean-Room Selective Decompilation & Multi-Tier HLE Verification

This guide documents the reverse-engineering, selective clean-room High-Level Emulation (HLE), and multi-tier verification methodology proven across `acnh-wiiu-recomp` (**`Wave W.10.5-safe`**, 21 FPS outdoors / 26 FPS indoors on real Wii U) and `totk-wiiu-recomp` (**Active WIP — Retail `856 MiB` `10/10` Twin Gates PASS** across `deep_walk` & `pause_map`, 10/10 Espresso binary contracts, 22,430/22,430 audited 3D shaders, and 4-component Hardware-Twin critical-path verification).

Static recompilation alone gets a complex commercial game booting; **selective clean-room decompilation backed by bit-exact differential verification, static binary contracts, host SMP sanitizers, and a calibrated hardware-twin** is what makes it run fast, deterministically, and safely on 1.243 GHz three-core Espresso hardware.

---

## Table of Contents

1. [Hybrid Static Recompilation + Selective Clean-Room HLE](#1-hybrid-static-recompilation--selective-clean-room-hle)
2. [Bit-Exact Differential Verification (Unicorn ARM64 & Shadow HLE Oracle)](#2-bit-exact-differential-verification-unicorn-arm64--shadow-hle-oracle)
3. [Multi-Tier Regression Prevention Gates (Tier-0 & Tier-1)](#3-multi-tier-regression-prevention-gates-tier-0--tier-1)
4. [Calibrated Wii U Hardware-Twin & Automated Cemu 2.6 Certification](#4-calibrated-wii-u-hardware-twin--automated-cemu-26-certification)
5. [Real-Hardware Safety Discipline](#5-real-hardware-safety-discipline)
6. [End-to-End Verification Checklist](#6-end-to-end-verification-checklist)

---

## 1. Hybrid Static Recompilation + Selective Clean-Room HLE

### Why Not Full Manual Decompilation—and Why Not Pure Static Recompilation?

A modern Switch title contains over 100,000 functions spanning gameplay scripts, UI dialogs, save serialization, physics, rendering, and audio DSP. Two naive extremes fail in opposite ways:

- **Full manual decompilation** delivers optimal native code, but requires multi-year engineering effort before the title is even playable, and every hand-rewritten cold path introduces unnecessary bug surface.
- **Pure static AArch64-to-C recompilation** brings up the entire binary quickly, but emulating 64-bit registers (`Cpu` struct), software byte-swapping on little-endian guest memory, indirect vtable dispatch, and single-threaded Switch worker assumptions leaves enormous performance on the table on a 32-bit big-endian PowerPC 750CL (IBM Espresso).

### The 98/2 Hybrid Architecture

`switch-wiiu-recomp` combines both approaches according to the natural Pareto profile of game workloads:

```mermaid
flowchart LR
    A["Switch AArch64 NSOs (main, sdk, subsdk)"] --> B["Static Lifter (tools/recomp/gen.py)"]
    B --> C["~98-99% Cold & Warm Code -> Split RPLs (acnh_hot_0 + acnh_main_*)"]
    A --> D["Hot-Path Profiler (cpuprof)"]
    D --> E["~1-2% Hot Functions (~2,245 unique PCs) -> Clean-Room C HLE"]
    E --> F["hle_override() + NO_DIRECT_CALL in gen.py"]
    C --> G["Unified Runtime Dispatch"]
    F --> G
    G --> H["Native PowerPC Speed + 3-Core Espresso SMP"]
```

- **~98–99% automatic static lifting:** Cold gameplay logic, rare menus, event scripts, and initialization paths remain auto-lifted C partitioned into demand-loaded/resident CafeOS RPLs (`acnh_hot_0.rpl` pinned for Espresso's 2 MiB Core-1 L2 cache, plus cold `acnh_main_*.rpl` shards).
- **~1–2% selective clean-room HLE:** Roughly 2,200+ unique hot functions—matrix/quaternion math, skeletal animation, cloth/Havok physics kernels, frustum culling, scene graph traversal, `sead::ExpHeap` allocators, audio DSP mixers, Murmur3/crypto, and multi-core render/update job loops—are rewritten as clean-room native C routines compiled directly with PowerPC optimizations (`-O2`/`-O3`, `-ffp-contract=off`, paired-single/FPU scheduling, and native CafeOS/GX2/SMP primitives).

### Why Selective HLE Unlocks 3-Core Espresso SMP

Auto-lifted AArch64 code preserves the guest's exact memory layout and synchronization barriers, which serialize heavily on Espresso's weaker in-order/limited-OoO 750CL cores and asymmetric L2 caches (Core 1: 2 MiB; Cores 0 and 2: 512 KiB each). Hand-authoring the hot dispatchers and fan-out loops in native C makes it possible to:

1. **Eliminate emulated CPU-state overhead** in inner loops (keep loop invariants in real PowerPC GPRs/FPRs instead of `Cpu *c` struct spills).
2. **Batch endianness conversions and cache flushes**, avoiding redundant byte swaps and `DCFlushRange` storms.
3. **Fan out data-parallel game phases across all three Espresso cores** (for example, rendering/culling fan-out and actor/model/cloth worker queues running concurrently on Core 0 and Core 2 alongside Core 1).
4. **Reclaim L2 instruction-cache budget:** Pure-replacement HLEs that never call back into their lifted original can be placed in `EXCLUDE_FROM_HOT_EMIT`, removing dead lifted code from `acnh_hot_0.rpl` so hot remaining lifted functions stay L2-resident.

### The Atomic 3-Point Override Contract (`NO_DIRECT_CALL` + `hle_override()`)

Inside a single recompiled RPL, the code generator (`tools/recomp/gen.py`) optimizes intra-RPL calls by emitting direct C calls `f_<addr>(c)` instead of indirect runtime dispatch. That optimization creates a classic silent failure mode: **if a function is overridden with `hle_override(guest_pc, native_fn, name)` at runtime, any intra-RPL direct caller `f_<addr>(c)` silently bypasses the HLE and runs the slow lifted code instead.**

Even subtler are **1-instruction tail-branch thunks** (`b <target_addr>`): callers targeting the thunk address bypass an override registered only on `<target_addr>`.

Therefore, every new clean-room HLE must be committed atomically across three places:

1. **Runtime registration:** Register `hle_override(guest_pc, hle_fn, "name")` (or add the entry to the subsystem's static `GameHotHleEntry` table) in `runtime/`. Also override any 1-instruction branch thunks targeting `guest_pc`.
2. **Codegen guard (`NO_DIRECT_CALL`):** Add `guest_pc` (and any thunks) to `NO_DIRECT_CALL` (or `GAME_HOT_HLE_ADDRS`, which unions into `NO_DIRECT_CALL`) in `tools/recomp/gen.py`, forcing every caller to emit `rt_call` / `rt_tail` through the override table.
3. **Optional hot-emit exclusion (`EXCLUDE_FROM_HOT_EMIT`) + differential test:** Only if the HLE is a **pure replacement** (never invokes `dispatch_lookup(guest_pc)` to delegate back to lifted code), add `guest_pc` to `EXCLUDE_FROM_HOT_EMIT` to save `acnh_hot_0.rpl` L2 space, and add a bit-exact verification test.

This contract is mechanically enforced on every build by `tools/oracle/audit_registry.py` (see [Tier-0 Gates](#tier-0-fast-static--binary-contract-gates-5-seconds)).

---

## 2. Bit-Exact Differential Verification (Unicorn ARM64 & Shadow HLE Oracle)

Clean-room HLE must behave identically to the original AArch64 routine—not "close enough" visually. Subtle floating-point rounding drift breaks physics stability, cloth simulation convergence, collision queries, deterministic RNG sequences, and save-file hashes.

### The Golden Rule of Floating-Point Parity: `-ffp-contract=off` and 0-ULP

By default, GCC and Clang contract `a * b + c` into a single fused multiply-add instruction (`fmadd` / `fmadds` on PowerPC) with only one rounding step instead of two. If the original AArch64 instruction sequence executed an unfused `fmul` followed by `fadd`, contracting it on PowerPC introduces 1-ULP discrepancies that compound across matrix chains and iterative solvers.

- **Mandatory compiler flag:** Every runtime, RPL, host test, and oracle translation unit is compiled with `-ffp-contract=off`.
- **Explicit FMA only where AArch64 uses FMA:** When the original ARM64 instruction is `fmadd`/`fmsub`/`fnmadd`/`fnmsub`, the clean-room C implementation explicitly invokes `fmaf()` / `fma()` (or `__builtin_fmaf()`).
- **Enforced in binaries:** `verify_binary_contracts.py` disassembles all compiled PowerPC object files and fails the build if any non-`fmaf()` translation unit emits an unintended PowerPC FMA mnemonic (`fmadd`, `fmsub`, `fnmadd`, `fnmsub`, `fmadds`, `fmsubs`, `fnmadds`, `fnmsubs`).

### Layer A: Offline Bit-Exact Differential Fuzzing with Unicorn ARM64

Every HLE module (`runtime/hle/game_hot_hle*.c`) is paired with a Python differential test suite (`tools/test_game_hot_hle*.py`—61 Unicorn suites across the codebase) that validates the C implementation directly against the unmodified AArch64 machine code from the game's decrypted `exefs/main` NSO:

1. **Compile the real production C code on the host:** The test harness compiles the exact `runtime/hle/*.c` source using the real `runtime/include/cpu.h` and `guest_mem.h` headers with `cc -shared -fPIC -O2 -ffp-contract=off` into a shared library loaded via `ctypes`.
2. **Load the unmodified AArch64 NSO into Unicorn (`UC_ARCH_ARM64`):** Relocate the binary at its canonical guest base (`0x01000000`), map a scratch stack and heap arena matching the host `Cpu.mem` layout, and install trap stubs at `RET_LR` and any callee addresses (`guest_call` hooks mirror identical mock callbacks in both Unicorn and native C).
3. **Fuzz randomized + adversarial edge-case inputs (120+ cases per function):**
   - IEEE-754 corner cases: `-0.0`, `+0.0`, subnormals, `NaN`, `±Inf`, irrational floats specifically chosen to expose accidental FMA contraction (`a*b + c` differing at bit 0).
   - Boundary values: `0`, `1`, `UINT32_MAX`, `INT32_MIN`, `NULL` pointers, unaligned/adjacent struct layouts, empty arrays, maximum-capacity rings, and alias/self-overlap pointers (`dst == src`).
   - Deep state fixtures: synthetic bone hierarchies, collision grids, `ExpHeap` blocks, SARC/PBC chunks, and Murmur3 byte vectors.
4. **Compare full architectural state bit-for-bit:** After executing the same input through both Unicorn ARM64 and the host-compiled C HLE, assert **0-bit difference** across:
   - Return/output general-purpose registers (`X0–X7`, callee-saved preservation `X19–X30`, `SP`).
   - Output SIMD/FP registers (`V0–V7`, raw `uint32_t`/`uint64_t` bit representations—**0 ULP**).
   - Every modified byte in the guest stack and heap arena (`memcmp` on mutated memory regions).
   - Exact sequence and arguments of any outgoing `guest_call()` invocations.

```text
           Same Guest Arena Snapshot + Initial Cpu Registers
                     │                           │
                     ▼                           ▼
         ┌──────────────────────┐    ┌──────────────────────┐
         │   Unicorn ARM64      │    │  Host-Compiled C HLE │
         │ (Real exefs/main NSO)│    │ (-O2 -ffp-contract=off)│
         └──────────┬───────────┘    └───────────┬──────────┘
                    │                            │
                    └────────────┬───────────────┘
                                 ▼
              Bit-Exact Diff: X0-X30, V0-V31 (0 ULP),
               Guest Heap/Stack Bytes, Callee Trace
```

### Layer B: Shadow HLE Differential Oracle (`acnh_oracle`)

Unicorn catches single-function divergence on synthetic inputs, but some regressions only surface across multi-function interactions or realistic world data. The **Shadow HLE Differential Oracle** (`runtime/core/oracle.{h,c}`, built via `Makefile.oracle` and driven by `tools/oracle/run_oracle.py`) tests native HLEs directly against the **pure recompiled C code** inside a live host binary:

- **Zero production overhead:** Guarded behind `#ifdef ACNH_SHADOW_ORACLE` (`-DACNH_SHADOW_ORACLE=1 -O2 -ffp-contract=off`) and completely compiled out on Wii U (`__WIIU__`).
- **Thread-local HLE bypass (`g_oracle_bypass_hle`):** Setting `extern __thread int g_oracle_bypass_hle = 1` instructs `rt_dispatch`, `dispatch_slow`, `dispatch_resolve_static`, and `rt_hook` to bypass all HLE overrides, dispatch caches, and hooks—running the lifted Switch reference code directly in-process.
- **High-throughput differential fuzzing:** `run_oracle.py` builds `build/acnh_oracle` automatically if any `runtime/**/*.[ch]` file is newer, then runs `--fuzz-all --iters 2000 --world-probes --json`, enforcing:
  1. **Zero mismatches** across all 6 differential subsystems (20 cases), reporting `max_ulp` per case.
  2. **Throughput > 100,000 calls/sec**, allowing thousands of randomized iterations in seconds.
  3. **6 World-State Probes** (`fldunit`, `bfs`, `pbc`, `eventflow`, `save`, `audio`) returning structured JSON verifying real data-structure invariants on loaded static/world images.

---

## 3. Multi-Tier Regression Prevention Gates (Tier-0 & Tier-1)

Every single bug caught before flashing an SD card saves 15–30 minutes of console packaging, flashing, booting, and manual reproduction. The verification pipeline is structured as concentric rings ordered by speed and fault class.

```mermaid
flowchart TB
    T0["Tier-0 (~5s): verify_binary_contracts, audit_registry, gen_memory_budget, verify_vtable_coverage, verify_romfs_completeness"]
    T1["Tier-1 (host): run_host_tests (106 suites), replay_heap_trace (14 langs x 4 tiers), run_smp_san_suite (TSan/ASan/UBSan), run_oracle"]
    T2["Tier-2 (Cemu 2.6): wiiu_hardware_twin (static + runtime), test_cemu (APFS CoW, bot, Murmur3 save check, visual audit)"]
    T3["Tier-3 (Real Wii U): Archive baseline -> Crypto WUP verify -> F_NOCACHE SD SHA-256 -> Single-subsystem rollout"]

    T0 --> T1 --> T2 --> T3
```

### Tier-0: Fast Static & Binary Contract Gates (~5 seconds)

Tier-0 runs immediately after every build (`make verify-tier0`) with zero emulation required. A single failure halts promotion.

| Gate Script | Runtime | What It Inspects | Real Failure Classes Caught |
| :--- | :---: | :--- | :--- |
| **`verify_binary_contracts.py`** | `< 3.0s` | Single-pass `powerpc-eabi-objdump` / `readelf` / `nm` / `readrpl` over `acnh.elf`, `acnh_rt.elf`, all `.o` files, `Makefile`, inline asm, and staged title | 10 hard contracts (detailed below): invalid `lwarx`/`stwcx.`, `addi r0,r0`, forbidden PPC insns, TLS relocs, unintended FMA, profiling leaks, stack ceilings, undefined symbols, stale staged files |
| **`audit_registry.py`** | `< 0.5s` | AST-parses `tools/recomp/gen.py` (`NO_DIRECT_CALL`, `HOOKS`, `GAME_HOT_HLE_ADDRS`) and scans all `hle_override()`, `rt_register_hook()`, `hle_register()`, and static tables in `runtime/` | Silent HLE bypass caused by intra-RPL direct calls (`f_<addr>(c)`) or forgotten hook addresses; suppresses `#ifdef GAME_HOT_HLE_STANDALONE` / `#if 0` blocks accurately |
| **`gen_memory_budget.py --verify`** | `< 0.2s` | `specs/memory_budget.toml`, generated `memory_budget_gen.h`, and source constants in `loader.c`, `main_wiiu.c`, `rt.h` | Algebraic budget overflows across the 6 partitions (`cSys`, `cGfx`, `cRes`, `cSnd`, `cScene`, `cOthers`), UI child-heap overflows, 14-language `MsgHeapTextRes` shortfalls, or hand-edited C constants drifting from TOML |
| **`verify_vtable_coverage.py`** | `< 1.0s` | All `.data.rel.ro` / `.data` / `.rodata` pointers into `exefs/main` `.text`, generated `*_table.c`, staged `acnh_*.rpl`, and active HLE tables | Missing function-pointer targets (verifies **100.000%**: 76,042 C++ vtables / 95,232 `.text` pointers), unsorted dispatch tables (which break `dispatch_lookup()` binary search), and stale staged RPLs |
| **`verify_romfs_completeness.py`** | `< 1.0s` | `romfs_index.bin`, `romfs_*.pak`, `specs/resource_skip_policy.toml`, `loader.c` | WRFX v2 pack corruption or `>= 2047 MiB` CafeOS file-size limit violations, unsafe resource-skip rules across ~66,793 RomFS paths, unregistered skip-hook VAs, corrupt WLZ4/SARC/`pbc\0` collision assets (all 136 `FldOut*_pbc`), and 14-language message archive headroom regressions |

#### The 10 Checks Inside `verify_binary_contracts.py`

Because PowerPC 750CL (Espresso) and CafeOS RPL loaders have sharp architectural edges that Cemu often ignores, `verify_binary_contracts.py` statically enforces 10 binary invariants in one fast pass:

1. **`BAD_LWARX`**: Forbids `lwarx` / `stwcx.` with `rA != 0` (Espresso errata / CafeOS alignment and addressing hazards in atomic primitives).
2. **`LWARX_ADDI_R0`**: Detects `addi r0, r0, imm` (in PowerPC ISA, `rA = 0` in `addi` encodes the literal `0`, turning an atomic increment into `li r0, imm`!) and scans `runtime/` inline assembly for unsafe `"=&r"` constraints in `lwarx`+`addi` blocks (must use `"=&b"` to exclude `r0`).
3. **`FORBIDDEN`**: Rejects `eieio`, `dcbt`, `dcbtst`, and `dcbi` instructions that fault or misbehave on Espresso/CafeOS user space.
4. **`R_PPC_TLS`**: Enforces zero `R_PPC_*TLS*` relocations and zero-byte `.tdata`/`.tbss` sections (CafeOS RPLs do not support ELF thread-local relocations).
5. **`NO_FMA`**: Verifies `Makefile` applies `-ffp-contract=off` to all targets and confirms zero unintended FMA instructions across every translation unit that does not explicitly call `fmaf()`/`fma()`.
6. **`PROD_PROF_OFF`**: Confirms profiling instrumentation and debug-only hot-path counters are compiled out of release builds.
7. **`STACK_CEILINGS`**: Forbids dynamic stack probes (`stwux r1, r1, ...`) in runtime objects and linked ELF runtime symbols, caps CPU exception handlers (`handle_cpu_exception`, `exc_cb_*`) at **512 B**, and enforces a **14 KiB** frame ceiling on runtime functions (including post-LTO linked ELF symbols so `-flto` cannot silently inline-bloat a stack frame past CafeOS thread stack limits), with an explicit allowlist only for audited decompression buffers.
8. **`UNDEF_SYMS_READRPL`**: Runs `powerpc-eabi-nm` and `readrpl` to ensure zero unresolved runtime symbols and valid RPL import/export headers.
9. **`STAGED_TITLE`**: Checks hash parity between freshly built binaries (`build/acnh.rpx`, `acnh_hot_0.rpl`, etc.) and `build/title/code/`, and rejects stray host/test artifacts (`._*`, `.DS_Store`, `acnh_bot.txt`, `acnh_mem.cfg`, `acnh_gfx_*`, `acnh_prof.txt`).
10. **`SOURCE_FRESHNESS`**: Fails if any `runtime/*.[ch]` or `specs/*.toml` file is newer than the built `acnh.rpx`, preventing accidental verification or deployment of stale binaries.

> **Hybrid `TXBC` code-area gate (`--max-codesize-mib`):** On large-`.text` hybrid ports such as `totk-wiiu-recomp` (which stream cold `main`/`subsdk0`/`sdk` code via a **16 KiB chunked 4 KiB `TXBC` VM** alongside **5 Hot-AOT RPLs = `6,113` fns in `27.834 / 36.00 MiB` `cos.xml`**), enforce `verify_binary_contracts.py --max-codesize-mib 40` alongside the 10/10 binary contracts above so Code Area growth never silently eats retail `856 MiB` MEM2 headroom.

### Tier-1: Host Unit Tests, 14-Language Heap Replay & SMP Sanitizers

Once Tier-0 passes, Tier-1 validates functional correctness, worst-case memory behavior, and multi-threaded safety natively on the development host—where rich instrumentation runs at full speed.

#### 1. Parallel Host & Unicorn Differential Test Runner (`run_host_tests.py`)

`run_host_tests.py` automatically discovers all `tools/test_*.py` suites (106 suites total), classifies pure host C/Python unit tests versus Unicorn ARM64 differential suites via transitive AST import analysis (`requires_unicorn()`), and executes them concurrently across host CPU cores. It covers:

- 61 `test_game_hot_hle*.py` Unicorn bit-exact differential suites.
- GPU/GX2 subsystems (`test_gx2_replay_wavej.py`, `test_gx2_drs_cas.py`, `test_gx2_native_le.py`, `test_tex2d_pool.py`, `test_cmdbuf_trim_storm.py`, `test_ubo_ring_retirement.py`, `test_nvn_submit_lifetime.py`, `test_latte_strict.py`).
- Audio DSP, FontLL, HID touch/Amiibo NFC, save Murmur3/crypto, telemetry FDR, and Hardware-Twin self-tests.

#### 2. 14-Language × 4-Aroma-Tier Heap Trace Replay (`replay_heap_trace.py`)

Retail Wii U consoles running Aroma expose substantially less usable MEM2 (~853 MiB, and even less depending on active Aroma plugins/applets) than Cemu (~1,010 MiB), and localized message archives vary significantly across all 14 supported languages (`ja`, `en-US`, `en-GB`, `ru`, `ko`, `zh-Hans`, `zh-Hant`, `es`, `es-419`, `it`, `nl`, `fr`, `fr-CA`, `de`).

Testing 56 combinations (`14 languages × 4 MEM2 tiers`) manually on a console is impractical. Instead, `replay_heap_trace.py` compiles a native C simulator (`tools/sim/heap_replay.c`) and replays either captured `HTRC v1` binary heap traces or parsed runtime logs (`[wm]` watermarks, `ExpHeap::tryCreate`, resource/actor spill events) across:

- Exact per-language `Message/*_<region>.sarc.zs` uncompressed footprints from `romfs_index.bin`.
- Four retail Aroma `cOthers` tiers (`312 MiB`, `308 MiB`, `304 MiB`, `300 MiB`), applying the exact `loader.c` `lang_extra` and shortfall cascade.

All **56 memory scenarios execute in under 0.5 seconds**, catching OOM or spill regressions for every language before any console run.

#### 3. WUT-Mock TSan + ASan + UBSan SMP Sanitizer Suite (`run_smp_san_suite.py`)

On Wii U, a race condition in a lock-free ring buffer or a use-after-free during multi-core render fan-out manifests as a random crash 20 minutes into gameplay—and is virtually impossible to diagnose from a bare PowerPC exception dump.

To bring modern compiler sanitizers to Wii U runtime code, `tools/san/wut_mock/` provides lightweight POSIX `pthread` shims mirroring CafeOS `coreinit`, `gx2`, and `proc_ui` synchronization primitives (`OSMutex`, `OSFastMutex`, `OSCondition`, `OSEvent`, atomic fences, thread affinity/creation). `run_smp_san_suite.py` compiles and runs the concurrency harnesses (`tools/san/test_*.c`) under **two strict `-Wall -Wextra -Werror` sanitizer passes**:

| Pass | Compiler Flags | Runtime Options | Bugs Caught |
| :--- | :--- | :--- | :--- |
| **Pass 1: TSan** | `-std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=thread` | `TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1:detect_deadlocks=1"` | Data races, missing acquire/release memory ordering, lock-order inversions, deadlocks |
| **Pass 2: ASan + UBSan** | `-std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all` | `ASAN_OPTIONS="abort_on_error=1:detect_stack_use_after_return=1"`, `UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"` | Heap/stack buffer overflows, UAFs on retired GPU/FIFO descriptors, stack-use-after-return, misaligned access, signed integer overflow |

Core sanitizer harnesses verified across both passes (10/10 PASS):

- `test_gx2_fifo_desc_uaf.c` — Lock-free GX2 FIFO descriptor ring lifecycle & GPU retirement UAF stress.
- `test_ares_expheap_lifecycle.c` — Concurrent `Ares`/`sead::ExpHeap` allocation, eviction, and weak-ref teardown.
- `test_kernel_primitives.c` — Emulated Switch kernel mutexes, condvars, events, and wait queues under contention.
- `test_t22_fanout_lock_smp.c` — Three-core render SMP fan-out work stealing, barrier handoff, and lock contention (alongside extended harnesses `test_t22_render_smp.c` and `test_t12_amc_p23.c`).
- `test_gx2_mem2_frag_reclaim.c` — Retail-844 MiB MEM2 fragmentation, texture-pool eviction, and emergency reclaim under pressure.

---

## 4. Calibrated Wii U Hardware-Twin & Automated Cemu 2.6 Certification

### Why Cemu Alone Lies About Real Wii U Performance

Cemu 2.6 is invaluable for functional testing, but its host performance envelope systematically hides real Wii U bottlenecks:

| Dimension | Cemu 2.6 (Modern Host) | Retail Wii U (Espresso + Latte + Aroma) | Failure Mode Hidden by Cemu |
| :--- | :--- | :--- | :--- |
| **CPU IPC & Cache** | Multi-GHz JIT, huge L2/L3 caches | 1.243 GHz PPC 750CL; 32 KiB L1I/L1D; 2 MiB Core-1 L2; 512 KiB Core-0/2 L2 | Cold-RPL I-cache thrashing, L2 budget overflow, barrier stalls (`hwsync`/`lwsync`/`isync`) |
| **GPU & Bus** | Fast Vulkan/Metal host GPU (~4 ms/frame) | 550 MHz R600 Latte (~20–25 ms/frame), 32 MiB MEM1 eDRAM, 12.8 GB/s DDR3 | `DCFlushRange` bandwidth saturation, GX2 FIFO backpressure, `cmdbuf` overflow trims |
| **Usable MEM2** | ~1,010 MiB | ~853 MiB under Aroma (1 GiB nominal) | Retail MEM2 fragmentation, texture pool exhaustion, OOM cascades |
| **Storage I/O** | ~380–800 MB/s host SSD | ~10 MB/s SD/NAND | Asset streaming stalls, RomFS table reload hitches |

A concrete example from `acnh-wiiu-recomp`: capping hot RPL functions with `--hot-max-fns 550` looked harmless in Cemu (still ~26–30 FPS), yet evicted over 3,100 hot functions out of `acnh_hot_0.rpl` and caused a severe frame-time regression on real Espresso hardware.

### The Calibrated Wii U Hardware-Twin (`wiiu_hardware_twin.py`)

`tools/wiiu_hardware_twin.py` solves this gap in two stages:

#### Stage 1: Static Binary Hardware-Twin Audit (`audit-binary --strict`)

Before launching Cemu or touching hardware, the auditor inspects compiled PowerPC ELF/RPL artifacts and `cos.xml` against calibrated Espresso hardware budgets:

- **`acnh_hot_0.rpl` L2 residency gate:** Enforces `>= 2,000` hot functions, `>= 55.0%` coverage of the profiled hot set, and `.text <= 3.5 MiB` (sized to keep active working sets inside Core-1's 2 MiB L2 + L1I without thrashing).
- **Weighted memory-barrier budget:** Disassembles `acnh.elf` and counts synchronization barriers weighted by Espresso pipeline flush cost: `W_barrier = 1.0 * N_lwsync + 2.5 * N_hwsync + 0.5 * N_isync`. Enforces hard ceilings: `lwsync <= 1950`, `hwsync <= 285`, `isync <= 2250`, and `W_barrier <= 3700.0`.
- **Timebase read hygiene:** Verifies `acnh_read_tb32` compiles to `<= 2` instructions (`mftb` + `blr`, no accidental 64-bit carry loop or function-call overhead on hot timestamps).

#### Stage 2: Calibrated Runtime Espresso Predictor (`analyze-log` / `calibrate`)

Using runtime telemetry emitted in `[ACNH/5S]`, `[ACNH/C1]`, `[ACNH/C1W]`, `[ACNH/TWIN]`, `[ACNH/MEM]`, and `[cpuprof]` buckets (`cTitle`, `MainField`, `Indoor`, `All_3D`), the Hardware-Twin projects real Wii U `c1_active_ms` and FPS as an explicit uncertainty interval (`specs/wiiu_twin_calibration.json`):

1. **Base Espresso scaling:** Maps Cemu Core-1 active CPU time (`c1_active_ms`) to Espresso cycles via calibrated scaling factors (`k_c1_base = 2.4472`, refined into phase-split weights `k_game_base = 2.5143` for game simulation/render phases and `k_oth_base = 1.1881` for idle/other work) plus fixed frame-time overhead (`ft_overhead_ms = 5.991 ms`).
2. **Cold-RPL eviction penalty:** Models the exact frame-time cost (`cold_rpl_full_drop_ms = 6.69 ms` across the coverage delta) whenever hot-function coverage drops below the `85%` reference anchor.
3. **Barrier delta penalty:** Scales weighted barrier count delta from the reference baseline (`ref_weighted_barriers = 4026.5`) at `1.0 ms` per 1,000 weighted barriers (clamped to `[-3.0, +6.0] ms`).
4. **Espresso/Latte memory & SMP penalties:** Incorporates excess `cmdbuf` overflow trims (above 2 per 300 frames, scaled `3.5x` for Espresso), `DCFlushRange` (`0.004 ms/KiB` above `16 KiB/frame`) and `DCStoreRange` (`0.0005 ms/KiB` above `128 KiB/frame`) costs, FIFO stall fractions, and Render-SMP starvation penalties (`rdr >= 4.0 ms` with worker `rnd < 1.2 ms`).

Calibrated directly against paired Cemu and real retail Wii U telemetry runs:

- **2-anchor calibration (Wave W.6 & W.7):** Achieved **`RMSE = 0.805 FPS`** against real console measurements.
- **3-anchor phase-split recalibration (Wave W.6, W.7 & W.8.2):** Reduced residual error further to **`RMSE = 0.611 FPS`** (max absolute error `0.99 FPS`, and `+0.05 FPS` leave-one-wave-out generalization error predicting W.8.2 from W.6/W.7).

Every automated Cemu run now gates on `twin_gates_ok`—catching real-hardware regressions automatically before an SD card is ever touched.

#### Critical-Path Decomposition for Multi-Core Titles (`T_c1_main`, `T_cpu_crit`, `T_c0_replay`, `T_latte_gpu`)

On titles with heavy cross-core worker fan-out (like *Tears of the Kingdom*), projecting `T_c1_main` alone **hides worker-thread critical-path bottlenecks** whenever Cemu runs uncapped below the frame-rate cap. Modern Hardware-Twin reports therefore separate four orthogonal components honestly alongside raw Cemu FPS:

```text
T_frame_bottleneck_ms = max(T_c1_main, T_cpu_crit, T_c0_replay, T_latte_gpu)
```

Example snapshot from **`totk-wiiu-recomp`** (*Tears of the Kingdom* v1.0.0 — **Retail `856 MiB` (`--retail-856m-frag`) `10/10` Twin Gates PASS** across both `deep_walk` and `pause_map` with `0` TEX OOM, `0` `fb-tex`, `0` `upload incomplete`, `0` gameplay OOM; **22,430 / 22,430 audited 3D shaders**, **5 Hot-AOT RPLs = `6,113` fns**, **16 KiB chunked 4 KiB `TXBC` VM**; live Cemu Retail `856 MiB`: **`5.00–5.10 FPS`** sustained 3D, `5.62 FPS` peak, `444–566` draws/f, `17.7 FPS` Title Screen, **`30.0 FPS` Pause Menu**):

| Hardware-Twin Component | Projected Retail Time | Implied Ceiling / Role |
| :--- | :---: | :--- |
| **`T_c1_main`** | **`172.7–223.3 ms`** | Core 1 main thread active execution only (excludes kernel waits) |
| **`T_c0_replay`** | **`97.7–103.3 ms`** | Core 0 GX2 owner thread command-buffer replay (~`10 FPS` ceiling) |
| **`T_latte_gpu`** | **`38.2–38.7 ms`** | Projected Latte R700 GPU execution time (~`26 FPS` ceiling) |
| **`T_cpu_crit`** | **`603.0–667.0 ms`** | Uncapped full CPU critical path including worker-thread fan-out (~**`1.50–1.66 FPS`** projected real hardware — **primary remaining CPU optimization target**) |

Reporting all four metrics side-by-side prevents false optimism from single-core or Cemu-only FPS numbers and directs engineering effort strictly at the true bottleneck before deploying to retail hardware.

### Automated Isolated Cemu 2.6 Certification (`tools/packaging/test_cemu.py`)

`test_cemu.py` orchestrates fully reproducible, non-destructive end-to-end gameplay certification runs:

1. **APFS Copy-on-Write Title Isolation (`cp -cR`):** Clones the decrypted `build/title` directory into `<output>/title` instantaneously with zero extra disk usage, guaranteeing that concurrent background rebuilds can never corrupt or mutate a live Cemu run.
2. **Isolated Portable Cemu Profile & Hardware Policy Injection:** Stages an isolated Cemu data folder with bounded logging (`OSReport` and crash dumps enabled; spammy GX2/CoreinitFile logs disabled). Optional flags inject a temporary `sdcard/acnh_mem.cfg` (never mutating `build/title` or packaged WUPs):
   - `--retail-844m-frag`: Enforces `arena_mb=760`, `retail_mem_policy=1`, `mem2_target_total_mb=844`, and `mem2_frag_test=1` to reproduce retail Aroma MEM2 fragmentation inside Cemu.
   - `--wiiu-twin`: Injects Espresso/SD/Latte timing throttles (`wiiu_twin_io_mbps=16`, `wiiu_twin_io_seek_us=1500`, `wiiu_twin_gpu_retire_us=17000`) and enables `[ACNH/TWIN]` telemetry.
3. **Real-Time Fatal Crash Watcher:** Streams `log.txt` continuously and aborts immediately on `OSPanic`, `Error: signal`, `PPC stack trace`, `Unrecoverable error`, `SIGSEGV`, `SIGABRT`, `FATAL:`, `FDR_FATAL`, or `ACNH WII U CPU EXCEPTION`.
4. **Automated Gameplay Bot & Telemetry Invariants:** Drives deterministic scripted tours (title screen `cTitle` -> outdoor island traversal `MainField` -> building entry/exit `Indoor` -> save and exit `PHASE_DONE`), asserting zero gameplay `OOM-NULL`, zero `fatal-guard` trips, zero fallback textures (`fb-tex`), zero orange missing-shader artifacts, and zero audio-stale stalls.
5. **Read-Only AES-128-CTR + MurmurHash3 Save Integrity Verification (`check_save_integrity.py`):** After the bot saves, decrypts every saved `.dat` file using its paired `*Header.dat` parameter table (`AES-128-CTR`) and verifies **all 24 MurmurHash3 x86_32 (seed 0) regions** across `main.dat` (19 regions), `personal.dat` (2 regions), `postbox.dat`, `photo_studio_island.dat`, and `profile.dat`. The checker is strictly read-only—it never repairs hashes—so any silent memory corruption or save-thread race fails certification immediately.
6. **Automated TV + GamePad (DRC) Visual & Freeze Audits:** Captures screenshots for the owned Cemu PID at scheduled checkpoints (`--shot-at`), hashes consecutive TV frames with SHA-256 to detect visual hangs/freezes (`>= 40s` identical SHA-256 while frames stop advancing or before `PHASE_DONE`), and inspects pixel/render invariants before archiving screenshots, logs, and structured `result.json`.

---

## 5. Real-Hardware Safety Discipline

Even with Tier-0, Tier-1, TSan/ASan/UBSan, and a `0.6–0.8 FPS` RMSE Hardware-Twin, **Cemu cannot reproduce every real-console failure mode.** Retail Wii U deployment follows strict operational safeguards.

### What Cemu Still Cannot Reproduce

1. **True PowerPC Weak Memory Ordering & Reservation Granularity:** Host x86-64/ARM64 JIT translation does not faithfully model Espresso's exact store-gathering, `lwarx`/`stwcx.` cache-line reservation invalidations across cores, or stale cache lines when a `DCFlushRange` / `DCInvalidateRange` is missed.
2. **Real 3-Core Asymmetric Cache & Preemption Timing:** Core 1 has a 2 MiB L2 while Cores 0 and 2 have 512 KiB L2 caches and share OS background duties. Subtle lock-contention or worker-starvation timings that never trigger under host OS scheduling appear on real Espresso.
3. **True Aroma / CafeOS MEM2 Layout:** Real console MEM2 layout depends on Aroma environment plugins, OS foreground bucket fragmentation, and exact RPL `tempSize` peaks during `OSDynLoad_Acquire` (which is why stripping millions of redundant `R_PPC_NONE` relocations cut `tempSize` by >90% and materially improved real-console stability).
4. **Real Latte PM4 Ring & eDRAM Retirement:** Host graphics drivers buffer aggressively and never suffer real Latte command-buffer stall timing, GPU hang recovery, or eDRAM tiling/resolve alignment constraints.

### Four Mandatory Hardware Deployment Rules

#### Rule 1: Archive the Last Real-Hardware-Verified Build Before Every Deploy

Before overwriting `build/title/`, packaging a new WUP, or touching an SD card, snapshot the last known-good real-console build (`acnh.rpx`, `acnh_rt.rpl`, `acnh_hot_0.rpl`, `title.tmd`, and their SHA-256 manifest) into an immutable archive directory. If a new build exhibits a console-only regression, reverting to a verified binary takes seconds instead of guesswork.

#### Rule 2: Full Cryptographic WUP Self-Verification Before Copying

`tools/packaging/pack_console.py` does not trust its own encryption step blindly: after building the WUP package (`title.tik`, `title.tmd`, `title.cert`, and all `.app`/`.h3` content files), it **re-reads and decrypts the packaged output** using AES-128-CBC (Common Key), checking:
- `title.tmd` content-info and content-record SHA-256 digests,
- Full H0/H1/H2/H3 hash trees across every `.app` content chunk, and
- FST extraction and byte-exact parity against every source file.

#### Rule 3: `F_NOCACHE` Physical SD SHA-256 Readback Verification

Host operating systems aggressively cache writes to removable FAT32 SD cards. A copy command returning `0`—and even an immediate checksum computed from the host's warm page cache—does **not** prove the bytes actually landed intact on the physical NAND flash of the SD card. Flaky readers, premature ejection, or hidden macOS metadata (`._*` AppleDouble files, `.DS_Store`) routinely corrupt WUP installs.

Every SD deployment enforces:

1. **Diff-sync with unbuffered writes + `fsync()`:** Write updated WUP files cleanly and remove any stray `._*` / `.DS_Store` files (`appledouble=0`, `extra=0`).
2. **Physical readback with `F_NOCACHE`:** Re-open every file on the mounted SD volume using `fcntl(fd, F_NOCACHE, 1)` (bypassing the host OS buffer cache to force physical sector reads from the card) and verify **100% file-for-file SHA-256 parity** against the source WUP manifest (e.g., `31/31` files, `mismatches=0`).
3. **Clean unmount:** Always finish with a verified safe eject (`diskutil eject`) before removing the SD card.

#### Rule 4: Change One Subsystem at a Time on a Hardware-Verified Baseline

Never stack speculative changes across multiple high-risk subsystems (for example, changing the memory budget, rewriting an SMP lock, modifying shader emission, and altering GX2 ring retirement) in a single untested hardware drop:

- Anchor every iteration on a **real-hardware-verified baseline** with archived telemetry (`acnh_wiiu.log`).
- Isolate each wave to **one coherent subsystem** (e.g., a batch of 0-ULP Unicorn-verified HLEs, or a single GX2 memory optimization).
- Compare real-console telemetry directly against both the archived baseline and the Hardware-Twin prediction; if a discrepancy appears, feed the paired real-console log back into `wiiu_hardware_twin.py calibrate` so the twin grows more accurate over time.

---

## 6. End-to-End Verification Checklist

Use this progression before promoting any change to real Wii U hardware:

```bash
# 1. Build & strip redundant RPL relocations
make -j8 all

# 2. Tier-0 Static & Binary Contracts (~5s total)
python3 tools/verify_binary_contracts.py --require-staged
python3 tools/oracle/audit_registry.py
python3 tools/gen_memory_budget.py --verify
python3 tools/verify_vtable_coverage.py
python3 tools/verify_romfs_completeness.py
python3 tools/wiiu_hardware_twin.py audit-binary --strict

# 3. Tier-1 Host Tests, Heap Replay, SMP Sanitizers & Shadow Oracle
python3 tools/run_host_tests.py --all
python3 tools/replay_heap_trace.py --from-log <latest_log>
python3 tools/run_smp_san_suite.py
python3 tools/oracle/run_oracle.py --iters 2000

# 4. Tier-2 Automated Isolated Cemu 2.6 Certification + Hardware-Twin Gate
python3 tools/packaging/test_cemu.py --retail-844m-frag --wiiu-twin ...
python3 tools/check_save_integrity.py <isolated_cemu_save_dir>

# 5. Tier-3 Archive Baseline -> Crypto-Verified WUP -> F_NOCACHE SD SHA-256 -> Eject
python3 tools/packaging/pack_console.py ...
# (Sync to SD, verify 100% F_NOCACHE SHA-256 readback, 0 AppleDouble files, safe eject)
```

---

## Summary of Core Principles

- **Automate the 98%, perfect the 2%:** Lift the cold majority statically; invest human engineering exclusively in profiled hot paths, guarded mechanically by `NO_DIRECT_CALL` and `audit_registry.py`.
- **Treat 0-ULP parity as non-negotiable:** Compile with `-ffp-contract=off`, verify every HLE against real AArch64 execution in Unicorn, and cross-check live subsystems with the Shadow HLE Oracle.
- **Shift every possible bug left:** Catch PowerPC ISA hazards in 3 seconds (Tier-0), catch races and UAFs on the host under TSan/ASan/UBSan (Tier-1), and catch Espresso performance/memory regressions via a calibrated Hardware-Twin inside isolated Cemu runs (Tier-2).
- **Respect real hardware:** Archive verified baselines, cryptographically verify WUPs, validate physical SD sectors via `F_NOCACHE` SHA-256 readback, and ship one controlled subsystem change at a time.
