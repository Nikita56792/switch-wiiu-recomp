# switch-wiiu-recomp

**Clean-room Nintendo Switch (AArch64 / Horizon OS / NVN) to Nintendo Wii U (PowerPC32 Espresso / Cafe OS / Latte GX2) static recompilation, selective decompilation, runtime, shader/asset pipeline, and hardware-verification toolkit.**

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Target: Nintendo Wii U](https://img.shields.io/badge/Target-Nintendo%20Wii%20U%20(Cafe%20OS)-009AC7.svg)](#hardware-architecture-and-why-static-recompilation-works)
[![Source: Nintendo Switch](https://img.shields.io/badge/Source-Nintendo%20Switch%20(Horizon%20OS)-E60012.svg)](#hardware-architecture-and-why-static-recompilation-works)
[![Showcase: acnh-wiiu-recomp](https://img.shields.io/badge/Reference%20Port-acnh--wiiu--recomp%20(W.10.5--safe)-2EA44F.svg)](https://github.com/Nikita56792/acnh-wiiu-recomp)
[![WIP Port: totk-wiiu-recomp](https://img.shields.io/badge/Active%20WIP-totk--wiiu--recomp-orange.svg)](https://github.com/Nikita56792/totk-wiiu-recomp)

---

## Overview

`switch-wiiu-recomp` is a reusable, end-to-end engineering stack for porting retail Nintendo Switch software to native Nintendo Wii U executables (`.rpx` / `.rpl` / WUP). Rather than attempting real-time dynamic binary translation on 2012 PowerPC hardware, the toolkit lifts 64-bit AArch64 `.nso` binaries statically to portable C (optionally paired with a **4 KiB `TXBC` cold bytecode VM** for huge `~44 MiB` `.text` titles), compiles hot paths with devkitPPC into native 32-bit PowerPC Espresso machine code, lowers Horizon OS and NVN calls onto Cafe OS and Latte GX2, bakes Maxwell shaders and Switch assets offline, and validates every layer against calibrated Hardware-Twins, binary contracts, and sanitizers before deployment.

This toolkit was extracted from—and is continuously proven across—[`acnh-wiiu-recomp`](https://github.com/Nikita56792/acnh-wiiu-recomp) (*Animal Crossing: New Horizons*, **`Wave W.10.5-safe`** playable on real retail Wii U hardware) and [`totk-wiiu-recomp`](https://github.com/Nikita56792/totk-wiiu-recomp) (*The Legend of Zelda: Tears of the Kingdom* v1.0.0, **Active WIP — Retail `856 MiB` `10/10` Twin Gates PASS** across `deep_walk` & `pause_map` with live Retail `856 MiB` screenshot gallery). Its modular split between reusable toolchain/runtime (`switch-wiiu-recomp`) and game-specific repositories follows the same separation of concerns used by the `gd2cpp-wiiu` / `cafe-gd-runtime` / `buckshot-roulette-wiiu` architecture.

> **BYOA Only — Zero WUP/WUHB Downloads:** This repository and its companion builders contain clean-room source code and documentation only. End users supply their own legally dumped Switch game files; no prebuilt WUP/WUHB game packages, ROMs, `.bc`, `.zs`, `.rpx`, `.rpl`, or keys are distributed.

## Showcase & Port Status

| Port Repository | Target Title | Status & Milestone | Key Verified Metrics | Distribution (BYOA Only) |
| :--- | :--- | :--- | :--- | :--- |
| [`Nikita56792/acnh-wiiu-recomp`](https://github.com/Nikita56792/acnh-wiiu-recomp) | *Animal Crossing: New Horizons* (Switch v1.0.0) | **Playable — `Wave W.10.5-safe`** · [Gameplay (YouTube)](https://www.youtube.com/watch?v=qVywyFRl4sI) | **21 FPS** outdoors / **26 FPS** indoors on real retail Wii U; fixed `SoundUpdate` preCalc sync & `audren` `voice_apply_stop` stop→play reset; 7,459 audited shaders | Source + BYOA builders via [`parhelio-builders`](https://github.com/Nikita56792/parhelio-builders) & [`parhelio-launcher`](https://github.com/Nikita56792/parhelio-launcher) (zero WUP/WUHB links) |
| [`Nikita56792/totk-wiiu-recomp`](https://github.com/Nikita56792/totk-wiiu-recomp) | *The Legend of Zelda: Tears of the Kingdom* (Switch v1.0.0) | **Active WIP — Retail `856 MiB` `10/10` Twin Gates PASS** · [Screenshot Gallery](https://github.com/Nikita56792/totk-wiiu-recomp#screenshots) | **Retail `856 MiB` (`--retail-856m-frag`) `10/10` Twin Gates PASS** across both `deep_walk` & `pause_map` (`0` TEX OOM, `0` `fb-tex`, `0` `upload incomplete`, `0` gameplay OOM); **22,430 / 22,430 audited 3D shaders** (`0` `r600_audit.py` errors across `22,740` entries); **5 Hot-AOT RPLs** (`6,113` fns, `27.834 / 36.00 MiB` `cos.xml`); **16 KiB chunked 4 KiB `TXBC` VM** (`1024` slots = `4 MiB` Retail, `0` `dl_tail` fragmentation); Cemu Retail `856 MiB`: **`5.00–5.10 FPS`** sustained 3D (`5.62 FPS` peak, `444–566` draws/f), `17.7 FPS` Title Screen, **`30.0 FPS` Pause Menu**; Hardware Twin: `T_c1_main = 172.7–223.3 ms`, `T_c0_replay = 97.7–103.3 ms` (~10 FPS ceiling), `T_latte_gpu = 38.2–38.7 ms` (~26 FPS ceiling), `T_cpu_crit = 603.0–667.0 ms` (~`1.50–1.66 FPS` projected real HW — primary remaining CPU optimization target) | Clean-room source only (BYOA, zero WUP/WUHB links) |

### Recent Clean-Room Engineering Breakthroughs (TotK Retail `856 MiB` & ACNH)

- **16 KiB Chunked 4 KiB `TXBC` Cold Bytecode VM (`bc_vm`):** Switching cold demand-paged WLZ4 bytecode pages from `32 KiB → 4 KiB` eliminated **99.7%** of page misses (`527 → 1.56 miss/f`, **338× drop**, **~6× Core-1 speedup**), and allocating the 4 KiB page cache in **16 KiB chunks (`4 × 4 KiB`)** lets `1024` slots (`4 MiB` Retail) fit cleanly inside `dlmalloc`'s fragmented `fordblks` holes on Retail `856 MiB` with **`0` `dl_tail` fragmentation** and zero `mem2-sub.gpu` starvation (paired with 5 Hot-AOT RPLs = `6,113` fns in `27.834 / 36.00 MiB` `cos.xml`).
- **Maxwell → Latte R600 Shader Correctness (`NEW_CLAMP` + Integer Provenance + Sampler Lowerings):** Clamping HDR outputs via `(x == x) ? clamp(x, -65000.0, 65000.0) : 0.0` (`NEW_CLAMP`) instead of `SETGT_DX10 -> 0.0` zeroing prevents single-channel clamping blowouts (e.g., bright orange torchlight turning neon cyan `#50FFFF` when `R` overflows `65000`); static integer `as_f(rN)` provenance bypass (`int_regs`) + tightened `has_color_write`/`has_mrt_write` avoids corrupting integer/bit-packed MRT outputs; lowering `samplerCubeArray -> samplerCube`, `sampler2DMS -> sampler2D`, and `sampler1D -> sampler2D` (plus CF stack scalarization, FS GMem static KCache UBOs, and `CEMU_UNSUPPORTED_OP2` checks) scaled coverage to **22,430 / 22,430 audited 3D shaders (`0` errors across `22,740` entries)**.
- **Open-World NVN → Latte GX2 Parity & Retail `856 MiB` Budgeting:** Dimension-matched `2D_ARRAY`/`CUBE`/`3D` fallback textures, `BC1_RGB`/`RGB9E5F` `alpha_one` compMaps, `VBO_SWAP_FIELDS_MAX=16`, Real-Wii-U `CB|TEX`/`DB|TEX` cache invalidation & ProcUI foreground-epoch tracking, `ActorInstanceHeap` vs `BancModule` sub-heap budgeting above the `MSF | B` cliff, NSO prefix-hole host slabs (excluded from `ptr_in_guest_arena()`), `VPOOL_SIZE` `640 KiB` ASLR floor, **`WUSH` 64 B stubs**, `Font.bfarc` CJK subsetting, and `wiiu_mem2_dl_free_bytes()` spill guards.
- **Cafe OS Fixed-Priority Spinlock Starvation Avoidance & Hardware-Twin Critical-Path Split:** Escalate user-space spinlocks and contended `SVC 0x0B` (`SleepThread(0)`) to **100–250 µs sleeps** (never bare `OSYieldThread()`), report `T_c1_main`, `T_cpu_crit`, `T_c0_replay`, and `T_latte_gpu` independently alongside Cemu FPS, and enforce all **10/10 Espresso binary contracts** (`lwarx`/`stwcx.` `rA == 0`, `addi r0, r0`, zero `eieio`/`dcbt`/`dcbtst`/`dcbi`, `-ffp-contract=off`, zero ELF TLS, `cos.xml` ceiling).

```mermaid
flowchart LR
    A["Switch Dumps<br/>NSO + RomFS + Shaders"] --> B["recompiler/<br/>AArch64 -> C -> PPC32 .rpl"]
    A --> C["shaders/<br/>Maxwell -> GLSL -> R600"]
    A --> D["assets/<br/>ASTC/BC7 -> BC1-5, IMA-ADPCM, WLZ4"]
    B --> E["runtime/<br/>Horizon -> Cafe OS & NVN -> GX2"]
    C --> E
    D --> E
    E --> F["verification/<br/>HW-Twin, TSan/ASan, Cemu, WUP Crypto"]
    F --> G["Retail Wii U Hardware<br/>RPX / RPL / WUP"]
```

---

## Hardware Architecture and Why Static Recompilation Works

Porting a Nintendo Switch title to a Nintendo Wii U spans an instruction set change (AArch64 LE to PowerPC32 BE), a 3x reduction in main game memory, a shader ISA shift (NVIDIA Maxwell SASS to AMD Latte R600/R700 VLIW5), and an OS transition (64-bit Horizon microkernel to 32-bit Cafe OS).

| Subsystem | Nintendo Switch (Tegra X1) | Nintendo Wii U (Espresso + Latte) | Primary Porting Challenge |
| :--- | :--- | :--- | :--- |
| **CPU ISA & Endianness** | 3x ARM Cortex-A57 @ 1.02 GHz<br/>64-bit AArch64, Little-Endian | 3x IBM PowerPC 750CL Espresso @ 1.243 GHz<br/>32-bit PowerPC, Big-Endian | 64-bit to 32-bit addressing, LE/BE boundary marshaling, atomic semantics |
| **CPU Cache & SIMD** | 32 KiB I / 32 KiB D L1 per core, 2 MiB shared L2<br/>128-bit ARM NEON (32x 128-bit regs) | 32 KiB I / 32 KiB D L1 per core<br/>Asymmetric L2: 512 KiB (Core 0/2), **2 MiB (Core 1)**<br/>Paired-Singles (2x fp32) SIMD | Mapping NEON vectors to Paired-Singles and pinning hot game threads to Core 1's 2 MiB L2 |
| **Memory Topology** | ~3.2 GiB usable game RAM (4 GiB LPDDR4 total)<br/>Unified virtual address space | **1 GiB game MEM2** (DDR3) + **~30 MiB Foreground Bucket** + **32 MiB MEM1 eDRAM** | Fitting 3.2 GiB asset/heap budgets into 1 GiB MEM2 while keeping active render targets in MEM1 eDRAM |
| **GPU & Graphics API** | NVIDIA GM20B Maxwell (256 cores)<br/>NVN low-level API, ASTC / BC7 textures | AMD Latte R700/R600-class<br/>GX2 API, BC1–BC5 / uncompressed formats | Offline Maxwell-to-R600 transpilation, ASTC/BC7 transcoding, strict Latte register/state rules |
| **OS & Binary Model** | Horizon OS (`.nso` compressed ELFs, `nn::*` services) | Cafe OS (`.rpx` + `.rpl` dynamic modules, WUT / coreinit) | Partitioning huge monolithic binaries into `.rpl` modules within Cafe OS relocation and boot-memory limits |

### Why Static AArch64 → C → PPC32 + Selective C HLE Beats Dynamic JIT Emulation

Dynamic JIT emulation of Switch software on Wii U is fundamentally infeasible due to Cafe OS executable-memory restrictions, the RAM cost of a code cache inside a 1 GiB MEM2 budget, and the dispatch overhead of translating 64-bit AArch64 instructions at runtime on an in-order/limited-issue PowerPC 750CL core. `switch-wiiu-recomp` solves this through four architectural choices:

1. **Ahead-of-Time Static Recompilation (`AArch64 -> C -> PPC32`)**: Lifting `.nso` machine code to C lets GCC (`powerpc-eabi-gcc`) perform whole-function dead-flag elimination, constant folding, strength reduction, instruction scheduling, and native allocation across Espresso's 32 GPRs and 32 FPRs with zero runtime JIT latency or code-cache RAM tax.
2. **Selective C High-Level Emulation (HLE)**: Cold gameplay logic remains automatically recompiled for correctness and coverage, while profiled hot paths (scene culling, skeletal/cloth simulation, render command fan-out, physics broadphase, audio DSP mixing, font rasterization, heap allocators) are selectively decompiled into idiomatic native PowerPC C exploiting Paired-Singles SIMD and Core 1's 2 MiB L2 cache—recovering an order of magnitude in frame time without rewriting the whole title.
3. **Byte-Order & Memory-Model Discipline**: Endianness conversion is confined to guest-memory load/store boundaries and hardware descriptors, while AArch64 exclusives (`LDXR`/`STXR`) and LSE atomics lower cleanly to PowerPC `lwarx`/`stwcx.` reservation loops.
4. **Offline Shader & Asset Baking**: Expensive Maxwell SASS decompilation, Latte R600 bytecode generation, ASTC/BC7 texture decoding, BARS audio re-encoding, and archive repacking happen once on the host workstation, eliminating shader compilation stutter and decompression spikes on the Wii U.

---

## Core Subsystems

The toolkit comprises **~165 source files (~183K LOC)** organized into five core subsystems:

| Subsystem | Scope & Key Components | Production Highlights |
| :--- | :--- | :--- |
| **`recompiler/`** | NSO parser (`nso.py`), CFG analyzer (`analyze.py`), AArch64→C lifter (`lifter.py`, `gen.py` with profile JSON & `--hot-shards-spec`), NEON→Paired-Singles SIMD lowering (`simd_c.py`), 4 KiB `TXBC` cold bytecode packer (`bc_pack.py`), Cafe OS `.rpl` module partitioner (`rpl_pack.py`), `R_PPC_NONE` relocation stripper (`strip_rpl_none_relocs.py`). | Strips redundant `R_PPC_NONE` entries for **-92% relocations** and **-64 MiB boot-time zlib decompression overhead**; hybrid Hot-AOT + 4 KiB `TXBC` keeps 5 Hot-AOT RPLs (`6,113` fns) inside `27.834 / 36.00 MiB` `cos.xml`. |
| **`runtime/`** | Horizon OS → Cafe OS kernel, threading, IPC, and atomics (`kernel.c`, `ipc.c`, `cpu_atomics.c`, `dispatch.c`, `wiiu_platform.c`, `rpl_shared.h`); service implementations for `nn::fs`, `nn::audio`, `nn::hid`, `nn::vi`, `nn::nfc`, `nn::movie`, `nn::swkbd`, and `fontll`; full **NVN → Latte GX2** backend (command replay, Latte strict validator, 8-step 3D-only DRS, 1-pass Luma-FXAA 3.11, Direct HW Scanout, Foreground Bucket allocator). | Cleanly bridges 64-bit guest code and 32-bit Cafe OS hardware APIs with deterministic MEM1/MEM2/Foreground Bucket placement and Espresso `FPSCR[NI]=1` FTZ/DN fast paths. |
| **`shaders/`** | Offline Maxwell → GLSL → CafeGLSL → Latte R600 transpilation pipeline (`maxwell_cli.c`, `extract_and_audit.py` with multi-dict `ZsDic`, `maxwell_to_latte.py` with `NEW_CLAMP`, integer provenance & sampler-dim lowerings, `pack_cb1.py`, `gen_fxaa_present_gsh.py`) plus `r600_audit.py` static GPU bytecode verifier. | Proven in production across **7,459 ACNH shaders** and **22,430 / 22,430 TotK 3D shaders (`0` errors across `22,740` entries)** (validating GPR/CF limits, `CEMU_UNSUPPORTED_OP2`, sampler bindings, and Latte fetch/export contracts). |
| **`assets/`** | Offline asset bakers: ASTC/BC7→BC1–BC5 texture transcoder (`texdecode_cli.c`), BARS→IMA-ADPCM audio baker (`bars_ima_baker.c`), WRFX v2 WLZ4 streaming archive packer (`repack_fast_romfs.py`, `build_romfs_index.py`), Maxwell microcode stripper (`strip_maxwell_ucode.py`), and H.264 movie transcoder (`convert_movie.py`). | Replaces unsupported Switch GPU/DSP formats with hardware-native Latte BCn textures and Cafe OS AX/IMA-ADPCM audio streams while shrinking RomFS RAM footprint. |
| **`verification/`** | Wii U Hardware-Twin calibrated performance model (`wiiu_twin.c`), binary contract & 100% vtable coverage verifiers, WUT-mock TSan/ASan/UBSan sanitizer suite (`run_smp_san_suite.py`, `wut_mock/`), isolated Cemu 2.6 automation harness (`test_cemu.py`), and AES-CBC / TMD / H0–H3 crypto-verifying WUP packager (`pack_console.py`, `stage_title.py`). | Hardware-Twin model calibrated to real retail Wii U telemetry with **`RMSE = 0.805 FPS`**; catches SMP races, UAFs, and WUP integrity defects before flashing SD/USB media. |

---

## Repository Layout

```text
switch-wiiu-recomp/
├── recompiler/                  # Static AArch64 -> C -> PPC32 toolchain
│   ├── nso.py                   # Nintendo Switch NSO header/segment parser & decompressor
│   ├── analyze.py               # Control-flow graph (CFG), jump-table & function boundary analyzer
│   ├── lifter.py                # AArch64 instruction-to-C lifter & literal-pool folding
│   ├── simd_c.py                # ARM NEON -> Espresso Paired-Singles / zero-swap C SIMD backend
│   ├── gen.py                   # Profile-driven TU emitter, multi-shard hot AOT & HLE override routing
│   ├── bc_pack.py               # 4 KiB WLZ4-paged TXBC v1 cold bytecode VM archive packer
│   ├── rpl_pack.py              # Cafe OS multi-RPL code/symbol partitioner (streaming objdump audit)
│   └── strip_rpl_none_relocs.py # ELF/RPL R_PPC_NONE stripper (-92% relocs / -64 MiB boot zlib)
├── runtime/                     # On-console & host-testable Horizon OS + NVN -> GX2 runtime
│   ├── core/                    # Kernel, threading, IPC, atomics, dispatch, loader, platform glue
│   ├── services/                # nn::fs, nn::audio, nn::hid, nn::vi, nn::nfc, nn::movie, nn::swkbd, fontll
│   ├── nvn/                     # NVN API surface, frame graph, Tegra formats, GX2 command replay backend
│   │   └── gx2/                 # Latte strict validator, 8-step 3D-only DRS, Luma-FXAA 3.11, Direct HW Scanout, FG Bucket
│   └── include/                 # Shared runtime headers, ABI bridges & endian helpers
├── shaders/                     # Offline Maxwell SASS -> GLSL -> CafeGLSL -> Latte R600 pipeline
│   ├── maxwell_cli.c            # Maxwell shader binary decoder / IR extractor (generalized BAHS v9)
│   ├── extract_and_audit.py     # Shader extractor & multi-dict ZsDic Zstd archive scanner
│   ├── maxwell_to_latte.py      # Batch Maxwell -> GLSL -> CafeGLSL -> GX2 (.gsh) transpiler (NEW_CLAMP, int provenance, sampler lowerings)
│   ├── pack_cb1.py              # Uniform/constant-buffer layout packer for Latte ALU banks
│   ├── gen_fxaa_present_gsh.py  # 1-pass Luma-FXAA 3.11 presentation shader generator
│   └── r600_audit.py            # Static R600/R700 microcode verifier (22,430 TotK / 7,459 ACNH shaders, 0 errors)
├── assets/                      # Offline texture, audio, movie & archive conditioning tools
│   ├── texdecode_cli.c          # ASTC / BC7 -> BC1-BC5 & Wii U tiled surface transcoder
│   ├── bars_ima_baker.c         # BARS audio container -> IMA-ADPCM baker
│   ├── repack_fast_romfs.py     # WRFX v2 WLZ4 fast-streaming archive packer & index builder
│   ├── strip_maxwell_ucode.py   # Strips obsolete Maxwell GPU binaries from Switch shader archives
│   └── convert_movie.py         # Switch video -> Wii U hardware-decodable H.264 transcoder
├── verification/                # Calibrated modeling, sanitizers, Cemu harness & WUP crypto
│   ├── hardware_twin/           # Calibrated Wii U Hardware-Twin timing/memory model (RMSE = 0.805 FPS)
│   ├── contracts/               # Binary ABI contract, relocation & 100% vtable coverage verifiers
│   ├── san/                     # WUT-mock TSan/ASan/UBSan host concurrency & lifecycle test suite
│   ├── cemu/                    # Isolated Cemu 2.6 automated boot, render & regression harness
│   └── packaging/               # Title stager & AES-CBC / TMD / H0-H3 crypto-verifying WUP packager
├── templates/                   # Starter Makefiles, linker scripts, RPL export defs & title metadata templates
└── docs/                        # Deep-dive engineering manuals
    ├── SWITCH_TO_WIIU_GUIDE.md
    ├── ESPRESSO_POWERPC_OPTIMIZATION.md
    ├── NVN_TO_LATTE_GX2.md
    └── DECOMPILATION_AND_HLE_VERIFICATION.md
```

---

## Porting a New Switch Game to Wii U

Bringing a new Nintendo Switch title to real Wii U hardware follows a repeatable six-stage workflow. Start from the starter scaffolds in `templates/` and follow the four engineering guides in `docs/`:

1. **Extract & Analyze Target Binaries** — Parse the legally dumped Switch `.nso` executables with `recompiler/nso.py` and `recompiler/analyze.py` to recover function boundaries, jump tables, vtables, and imported `nn::*` SDK symbols. See [`docs/SWITCH_TO_WIIU_GUIDE.md`](docs/SWITCH_TO_WIIU_GUIDE.md).
2. **Lift to C & Partition into Cafe OS `.rpl` Modules** — Run `recompiler/lifter.py`, `recompiler/gen.py`, `recompiler/rpl_pack.py`, and `recompiler/strip_rpl_none_relocs.py` to emit devkitPPC-ready translation units and compact `.rpl` overlays that boot cleanly within Cafe OS memory limits.
3. **Bake Shaders & Assets Offline** — Transpile Maxwell shaders via `shaders/maxwell_to_latte.py` and verify every shader with `shaders/r600_audit.py`. Transcode unsupported ASTC/BC7 textures (`texdecode_cli.c`), bake BARS audio to IMA-ADPCM (`bars_ima_baker.c`), transcode H.264 cinematics (`convert_movie.py`), strip Maxwell microcode (`strip_maxwell_ucode.py`), and pack RomFS into WRFX v2 WLZ4 (`repack_fast_romfs.py`).
4. **Wire Horizon OS Services & NVN → Latte GX2** — Link the target against `runtime/` to map kernel threads, synchronization, IPC, filesystem, audio, input, and NVN command replay onto Cafe OS and Latte GX2, tuning MEM1 render-target residency, 8-step 3D-only DRS, Luma-FXAA 3.11, and Foreground Bucket allocations. See [`docs/NVN_TO_LATTE_GX2.md`](docs/NVN_TO_LATTE_GX2.md).
5. **Profile & Apply Selective C HLE for Espresso** — Capture frame telemetry using the Hardware-Twin model and runtime hooks, then selectively replace the highest-cost recompiled functions with native big-endian C implementations optimized for Espresso Paired-Singles SIMD and Core 1's 2 MiB L2 cache. See [`docs/ESPRESSO_POWERPC_OPTIMIZATION.md`](docs/ESPRESSO_POWERPC_OPTIMIZATION.md).
6. **Verify & Package for Retail Hardware** — Validate every HLE replacement and concurrency path with binary contract / 100% vtable coverage checks, host TSan/ASan/UBSan suites (`verification/san/`), and automated Cemu 2.6 runs (`verification/cemu/`), then build a crypto-verified WUP package (`AES-CBC`, TMD, H0–H3 hashes) for retail Wii U deployment. See [`docs/DECOMPILATION_AND_HLE_VERIFICATION.md`](docs/DECOMPILATION_AND_HLE_VERIFICATION.md).

### Engineering Documentation

| Guide | Focus |
| :--- | :--- |
| [`docs/SWITCH_TO_WIIU_GUIDE.md`](docs/SWITCH_TO_WIIU_GUIDE.md) | End-to-end porting handbook: NSO lifting, multi-RPL partitioning, **16 KiB chunked 4 KiB `TXBC` cold VM (`cos.xml <= 36–40 MiB`)**, **retail `856 MiB` prefix-hole reclamation, VAMM & `ActorInstanceHeap` vs `BancModule` (`MSF \| B`) budgeting**, offline asset/shader pipelines (`WUSH` 64 B, `Font.bfarc` CJK subsetting), and console packaging. |
| [`docs/ESPRESSO_POWERPC_OPTIMIZATION.md`](docs/ESPRESSO_POWERPC_OPTIMIZATION.md) | Espresso 750CL microarchitecture tuning: Paired-Singles SIMD & `FPSCR[NI]=1` FTZ/DN fast paths, Core 1 2 MiB L2 pinning, cache-line discipline, lock-free atomics, **Cafe OS spinlock starvation avoidance (100–250 µs sleep & `SVC 0x0B`)**, **16 KiB chunked `TXBC` `fordblks` allocation**, and `wiiu_mem2_dl_free_bytes()` memory guards. |
| [`docs/NVN_TO_LATTE_GX2.md`](docs/NVN_TO_LATTE_GX2.md) | NVN → Latte GX2 translation architecture: command-buffer replay, Latte strict validator rules, **Maxwell→R600 correctness (`NEW_CLAMP`, static int `as_f(rN)` provenance, `samplerCubeArray`/`2DMS`/`1D` lowerings, 22,430 audited shaders)**, **open-world GX2 parity (dimension-matched fallbacks, `BC1_RGB`/`RGB9E5F` `alpha_one`, `VBO_SWAP_FIELDS_MAX=16`, `CB\|TEX`/`DB\|TEX` & ProcUI epoch tracking)**, 8-step 3D-only DRS, Luma-FXAA 3.11, and Direct HW Scanout. |
| [`docs/DECOMPILATION_AND_HLE_VERIFICATION.md`](docs/DECOMPILATION_AND_HLE_VERIFICATION.md) | Verification discipline: calibrated Wii U Hardware-Twin modeling (**`RMSE = 0.805 FPS`** initial / **`0.611 FPS`** 3-wave + **4-component critical-path split `T_c1_main`/`T_cpu_crit`/`T_c0_replay`/`T_latte_gpu`** + **Retail `856 MiB` `10/10` Twin Gates PASS**), **10/10 Espresso binary ABI contracts**, 100% vtable coverage audits, WUT-mock TSan/ASan/UBSan testing, and Cemu/WUP automation. |

---

## Parhelio Links & Support

- **Website:** [parhelio.ru](https://parhelio.ru) (RU/CIS) · [global.parhelio.ru](https://global.parhelio.ru) (Global)
- **Documentation:** [Wii U Porting Methodologies (RU)](https://parhelio.ru/docs/wiiu/porting-methodologies/) · [EN](https://parhelio.ru/docs/en/wiiu/porting-methodologies/) · [Wii U Hardware Architecture (RU)](https://parhelio.ru/docs/wiiu/hardware-architecture/) · [EN](https://parhelio.ru/docs/en/wiiu/hardware-architecture/)
- **Reference Ports:** [`acnh-wiiu-recomp`](https://github.com/Nikita56792/acnh-wiiu-recomp) (`Wave W.10.5-safe`, playable · [Gameplay Video](https://www.youtube.com/watch?v=qVywyFRl4sI)) · [`totk-wiiu-recomp`](https://github.com/Nikita56792/totk-wiiu-recomp) (Active WIP — Retail `856 MiB` `10/10` Twin Gates PASS · [Screenshot Gallery](https://github.com/Nikita56792/totk-wiiu-recomp#screenshots))
- **BYOA Builders & Launcher:** [`parhelio-builders`](https://github.com/Nikita56792/parhelio-builders) · [`parhelio-launcher`](https://github.com/Nikita56792/parhelio-launcher) · [parhelio.ru/#launcher](https://parhelio.ru/#launcher)
- **Support / Donate:** [Boosty](https://boosty.to/parhelios/donate) · [ЮMoney](https://yoomoney.ru/to/4100119696403242)
- **Contact:** [help@parhelio.ru](mailto:help@parhelio.ru)

Independent project, not affiliated with Nintendo or original rights holders.

---

## Clean-Room & Legal Notice

`switch-wiiu-recomp` is a **100% clean-room** software project.

- This repository contains **zero** Nintendo ROMs, game binaries, `.bc`/`.zs`/`.rpx`/`.rpl` artifacts, shaders, textures, audio files, console firmware, cryptographic keys (`prod.keys`, title keys, common keys), proprietary SDK binaries, or **WUP/WUHB download links**.
- All recompilation, shader transpilation, asset conversion, and WUP packaging pipelines operate strictly on files legally dumped by the end user from hardware and software they own (**BYOA — Bring Your Own Assets**).
- *Nintendo Switch*, *Nintendo Wii U*, *Animal Crossing: New Horizons*, and *The Legend of Zelda: Tears of the Kingdom* are trademarks of Nintendo Co., Ltd. This project is an independent technical preservation and systems-engineering effort and is not affiliated with, endorsed by, or sponsored by Nintendo.

## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see the [LICENSE](LICENSE) file for the full license text.

This software is distributed in the hope that it will be useful, but **WITHOUT ANY WARRANTY**; without even the implied warranty of **MERCHANTABILITY** or **FITNESS FOR A PARTICULAR PURPOSE**. It is provided **"AS IS"** under the terms of the GNU General Public License v3.0.
