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

This toolkit was extracted from—and is continuously proven across—[`acnh-wiiu-recomp`](https://github.com/Nikita56792/acnh-wiiu-recomp) (*Animal Crossing: New Horizons*, **`Wave W.10.5-safe`** playable on real retail Wii U hardware) and [`totk-wiiu-recomp`](https://github.com/Nikita56792/totk-wiiu-recomp) (*The Legend of Zelda: Tears of the Kingdom* v1.0.0, **Active WIP** booting to live 3D `OpeningField / Beneath Hyrule Castle`). Its modular split between reusable toolchain/runtime (`switch-wiiu-recomp`) and game-specific repositories follows the same separation of concerns used by the `gd2cpp-wiiu` / `cafe-gd-runtime` / `buckshot-roulette-wiiu` architecture.

> **BYOA Only — Zero WUP/WUHB Downloads:** This repository and its companion builders contain clean-room source code and documentation only. End users supply their own legally dumped Switch game files; no prebuilt WUP/WUHB game packages, ROMs, `.bc`, `.zs`, `.rpx`, `.rpl`, or keys are distributed.

## Showcase & Port Status

| Port Repository | Target Title | Status & Milestone | Key Verified Metrics | Distribution (BYOA Only) |
| :--- | :--- | :--- | :--- | :--- |
| [`Nikita56792/acnh-wiiu-recomp`](https://github.com/Nikita56792/acnh-wiiu-recomp) | *Animal Crossing: New Horizons* (Switch v1.0.0) | **Playable — `Wave W.10.5-safe`** · [Gameplay (YouTube)](https://www.youtube.com/watch?v=qVywyFRl4sI) | **21 FPS** outdoors / **26 FPS** indoors on real retail Wii U; fixed `SoundUpdate` preCalc sync & `audren` `voice_apply_stop` stop→play reset; 7,459 audited shaders | Source + BYOA builders via [`parhelio-builders`](https://github.com/Nikita56792/parhelio-builders) & [`parhelio-launcher`](https://github.com/Nikita56792/parhelio-launcher) (zero WUP/WUHB links) |
| [`Nikita56792/totk-wiiu-recomp`](https://github.com/Nikita56792/totk-wiiu-recomp) | *The Legend of Zelda: Tears of the Kingdom* (Switch v1.0.0) | **Active WIP** | Boots to live 3D `OpeningField / Beneath Hyrule Castle` (**1,312 draws/f, 94 passes**); **4 KiB `TXBC`** **338×** page-miss drop (`527 → 1.56 miss/f`, **6×** Core-1 speedup); Hardware Twin: `T_c1_main = 204.42 ms` / `T_c0_replay = 160.88 ms` / `T_latte_gpu = 43.44 ms` / `T_cpu_crit = 954.88 ms`; Cemu **~2.9–3.3 FPS**; retail `856 MiB` reclamation & visual fixes in active progress | Clean-room source only (BYOA, zero WUP/WUHB links) |

### Recent Clean-Room Engineering Breakthroughs (TotK & ACNH)

- **4 KiB `TXBC` Cold Bytecode VM:** Switching cold demand-paged WLZ4 bytecode pages from `32 KiB → 4 KiB` eliminated **99.7%** of page misses (`527 → 1.56 miss/f`, **338× drop**) and delivered a **~6× Core-1 speedup** on large `~44 MiB` `.text` Switch titles while keeping `cos.xml` `max_codesize <= 40 MiB`.
- **Cafe OS Fixed-Priority Spinlock Starvation Avoidance:** Never spin calling bare `OSYieldThread()` (which only rotates same-priority threads on Cafe OS). Escalate user-space spinlocks to **100–250 µs sleeps** and honor `SVC 0x0B` (`SleepThread(0)`) yield semantics so lower-priority lock owners never starve.
- **Retail `856 MiB` MEM2 Prefix-Hole Reclamation & VAMM Engineering:** Stream `subsdk0`/`sdk` `.text` via `TXBC`, place permanent host slabs in reclaimed NSO prefix holes (strictly excluded from `ptr_in_guest_arena()`), keep a **`VPOOL_SIZE` `640 KiB` ASLR floor** (never `0`), compact shader metadata with **`WUSH` 64 B stubs**, subset **`Font.bfarc` CJK** atlases, and guard `dlmalloc` spills via **`wiiu_mem2_dl_free_bytes()`**.
- **Hardware-Twin Critical-Path Decomposition & 10/10 Espresso Binary Contracts:** Report `T_c1_main`, `T_cpu_crit`, `T_c0_replay`, and `T_latte_gpu` independently alongside Cemu FPS so worker-thread bottlenecks stay visible; enforce all 10 PowerPC/Cafe OS binary invariants (`lwarx`/`stwcx.` `rA == 0`, `addi r0, r0`, zero `eieio`/`dcbt`/`dcbtst`/`dcbi`, `-ffp-contract=off`, zero ELF TLS, `cos.xml <= 40 MiB`).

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
| **`recompiler/`** | NSO parser (`nso.py`), CFG analyzer (`analyze.py`), AArch64→C lifter (`lifter.py`, `gen.py`), NEON→Paired-Singles SIMD lowering (`simd_c.py`), Cafe OS `.rpl` module partitioner (`rpl_pack.py`), `R_PPC_NONE` relocation stripper (`strip_rpl_none_relocs.py`). | Strips redundant `R_PPC_NONE` entries for **-92% relocations** and **-64 MiB boot-time zlib decompression overhead** across multi-RPL builds. |
| **`runtime/`** | Horizon OS → Cafe OS kernel, threading, IPC, and atomics (`kernel.c`, `ipc.c`, `cpu_atomics.c`, `dispatch.c`, `wiiu_platform.c`); service implementations for `nn::fs`, `nn::audio`, `nn::hid`, `nn::vi`, `nn::nfc`, `nn::movie`, `nn::swkbd`, and `fontll`; full **NVN → Latte GX2** backend (command replay, Latte strict validator, 8-step 3D-only DRS, 1-pass Luma-FXAA 3.11, Direct HW Scanout, Foreground Bucket allocator). | Cleanly bridges 64-bit guest code and 32-bit Cafe OS hardware APIs with deterministic MEM1/MEM2/Foreground Bucket memory placement. |
| **`shaders/`** | Offline Maxwell → GLSL → CafeGLSL → Latte R600 transpilation pipeline (`maxwell_cli.c`, `maxwell_to_latte.py`, `pack_cb1.py`, `gen_fxaa_present_gsh.py`) plus `r600_audit.py` static GPU bytecode verifier. | Proven in production across **7,459 game shaders with 0 audit errors** (validating GPR/CF limits, sampler bindings, and Latte fetch/export contracts). |
| **`assets/`** | Offline asset bakers: ASTC/BC7→BC1–BC5 texture transcoder (`texdecode_cli.c`), BARS→IMA-ADPCM audio baker (`bars_ima_baker.c`), WRFX v2 WLZ4 streaming archive packer (`repack_fast_romfs.py`, `build_romfs_index.py`), Maxwell microcode stripper (`strip_maxwell_ucode.py`), and H.264 movie transcoder (`convert_movie.py`). | Replaces unsupported Switch GPU/DSP formats with hardware-native Latte BCn textures and Cafe OS AX/IMA-ADPCM audio streams while shrinking RomFS RAM footprint. |
| **`verification/`** | Wii U Hardware-Twin calibrated performance model (`wiiu_twin.c`), binary contract & 100% vtable coverage verifiers, WUT-mock TSan/ASan/UBSan sanitizer suite (`run_smp_san_suite.py`, `wut_mock/`), isolated Cemu 2.6 automation harness (`test_cemu.py`), and AES-CBC / TMD / H0–H3 crypto-verifying WUP packager (`pack_console.py`, `stage_title.py`). | Hardware-Twin model calibrated to real retail Wii U telemetry with **`RMSE = 0.805 FPS`**; catches SMP races, UAFs, and WUP integrity defects before flashing SD/USB media. |

---

## Repository Layout

```text
switch-wiiu-recomp/
├── recompiler/                  # Static AArch64 -> C -> PPC32 toolchain
│   ├── nso.py                   # Nintendo Switch NSO header/segment parser & decompressor
│   ├── analyze.py               # Control-flow graph (CFG), jump-table & function boundary analyzer
│   ├── lifter.py                # AArch64 instruction-to-C lifter & flag/register lowering
│   ├── simd_c.py                # ARM NEON -> Espresso Paired-Singles / scalar-C SIMD backend
│   ├── gen.py                   # Translation-unit emitter & HLE symbol override routing
│   ├── rpl_pack.py              # Cafe OS multi-RPL code/symbol partitioner
│   └── strip_rpl_none_relocs.py # ELF/RPL R_PPC_NONE stripper (-92% relocs / -64 MiB boot zlib)
├── runtime/                     # On-console & host-testable Horizon OS + NVN -> GX2 runtime
│   ├── core/                    # Kernel, threading, IPC, atomics, dispatch, loader, platform glue
│   ├── services/                # nn::fs, nn::audio, nn::hid, nn::vi, nn::nfc, nn::movie, nn::swkbd, fontll
│   ├── nvn/                     # NVN API surface, frame graph, Tegra formats, GX2 command replay backend
│   │   └── gx2/                 # Latte strict validator, 8-step 3D-only DRS, Luma-FXAA 3.11, Direct HW Scanout, FG Bucket
│   └── include/                 # Shared runtime headers, ABI bridges & endian helpers
├── shaders/                     # Offline Maxwell SASS -> GLSL -> CafeGLSL -> Latte R600 pipeline
│   ├── maxwell_cli.c            # Maxwell shader binary decoder / IR extractor
│   ├── maxwell_to_latte.py      # Batch Maxwell -> GLSL -> CafeGLSL -> GX2 (.gsh) transpiler
│   ├── pack_cb1.py              # Uniform/constant-buffer layout packer for Latte ALU banks
│   ├── gen_fxaa_present_gsh.py  # 1-pass Luma-FXAA 3.11 presentation shader generator
│   └── r600_audit.py            # Static R600/R700 microcode verifier (7,459 shaders, 0 errors)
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
| [`docs/SWITCH_TO_WIIU_GUIDE.md`](docs/SWITCH_TO_WIIU_GUIDE.md) | End-to-end porting handbook: NSO lifting, multi-RPL partitioning, **4 KiB `TXBC` cold VM (`cos.xml <= 40 MiB`)**, **retail `856 MiB` prefix-hole reclamation & VAMM engineering**, offline asset/shader pipelines (`WUSH` 64 B, `Font.bfarc` CJK subsetting), and console packaging. |
| [`docs/ESPRESSO_POWERPC_OPTIMIZATION.md`](docs/ESPRESSO_POWERPC_OPTIMIZATION.md) | Espresso 750CL microarchitecture tuning: Paired-Singles SIMD intrinsics, Core 1 2 MiB L2 pinning, cache-line discipline, lock-free atomics, **Cafe OS spinlock starvation avoidance (100–250 µs sleep & `SVC 0x0B`)**, and `wiiu_mem2_dl_free_bytes()` memory guards. |
| [`docs/NVN_TO_LATTE_GX2.md`](docs/NVN_TO_LATTE_GX2.md) | NVN → Latte GX2 translation architecture: command-buffer replay, Latte strict validator rules, Maxwell→R600 shader lowering (**`WUSH` 64 B stubs** & `pctl` collapse), `ptr_in_guest_arena()` prefix-hole exclusion, 8-step 3D-only DRS, Luma-FXAA 3.11, and Direct HW Scanout. |
| [`docs/DECOMPILATION_AND_HLE_VERIFICATION.md`](docs/DECOMPILATION_AND_HLE_VERIFICATION.md) | Verification discipline: calibrated Wii U Hardware-Twin modeling (**`RMSE = 0.805 FPS`** initial / **`0.611 FPS`** 3-wave + **4-component critical-path split `T_c1_main`/`T_cpu_crit`/`T_c0_replay`/`T_latte_gpu`**), **10/10 Espresso binary ABI contracts**, 100% vtable coverage audits, WUT-mock TSan/ASan/UBSan testing, and Cemu/WUP automation. |

---

## Parhelio Links & Support

- **Website:** [parhelio.ru](https://parhelio.ru) (RU/CIS) · [global.parhelio.ru](https://global.parhelio.ru) (Global)
- **Documentation:** [Wii U Porting Methodologies (RU)](https://parhelio.ru/docs/wiiu/porting-methodologies/) · [EN](https://parhelio.ru/docs/en/wiiu/porting-methodologies/) · [Wii U Hardware Architecture (RU)](https://parhelio.ru/docs/wiiu/hardware-architecture/) · [EN](https://parhelio.ru/docs/en/wiiu/hardware-architecture/)
- **Reference Ports:** [`acnh-wiiu-recomp`](https://github.com/Nikita56792/acnh-wiiu-recomp) (`Wave W.10.5-safe`, playable · [Gameplay Video](https://www.youtube.com/watch?v=qVywyFRl4sI)) · [`totk-wiiu-recomp`](https://github.com/Nikita56792/totk-wiiu-recomp) (Active WIP)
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
