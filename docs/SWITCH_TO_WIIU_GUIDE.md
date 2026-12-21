# Switch-to-Wii U Static Recompilation Engineering Handbook

> **Target Audience:** Systems engineers porting 64-bit Nintendo Switch titles (`NSO` / Horizon OS / `NVN`) to Nintendo Wii U (`RPX` + `RPL` / Cafe OS / `GX2`) with `switch-wiiu-recomp`.
>
> Every pattern, invariant, and hardware limit documented here is distilled from production engineering on `acnh-wiiu-recomp` (**`Wave W.10.5-safe`**, 21 FPS outdoors / 26 FPS indoors on retail Wii U) and `totk-wiiu-recomp` (*Tears of the Kingdom* v1.0.0, **Active WIP — Retail `856 MiB` `10/10` Twin Gates PASS** across `deep_walk` & `pause_map`, 22,430 audited shaders, 5 Hot-AOT RPLs + 16 KiB chunked 4 KiB `TXBC` VM).

---

## Table of Contents

1. [Feasibility Assessment & Memory Budgeting](#1-feasibility-assessment--memory-budgeting)
   - [1.5 Retail 856 MiB MEM2 Prefix-Hole Reclamation & VAMM Engineering](#15-retail-856-mib-mem2-prefix-hole-reclamation--vamm-engineering)
2. [Extracting & Analyzing Switch NSO Binaries](#2-extracting--analyzing-switch-nso-binaries)
3. [AArch64 -> C -> PowerPC32 Static Recompilation](#3-aarch64--c--powerpc32-static-recompilation)
4. [Cafe OS Code-Area Partitioning & Relocation Stripping](#4-cafe-os-code-area-partitioning--relocation-stripping)
   - [4.4 Hybrid AOT + 4 KiB TXBC Cold Bytecode VM (cos.xml <= 40 MiB)](#44-hybrid-aot--4-kib-txbc-cold-bytecode-vm-cosxml--40-mib)
5. [Wiring Horizon OS Services & Game-Specific HLE Overrides](#5-wiring-horizon-os-services--game-specific-hle-overrides)
6. [Console Packaging & Compliance](#6-console-packaging--compliance)
7. [Production Verification Checklist](#7-production-verification-checklist)

---

## 1. Feasibility Assessment & Memory Budgeting

Porting a Nintendo Switch title to Nintendo Wii U is primarily a **memory-architecture and cache-hierarchy** engineering problem rather than an ISA-translation problem. Before writing a single HLE stub, establish whether the target title can fit inside Wii U's non-negotiable physical memory envelope.

### 1.1 Hardware Delta: Switch (Erista/Mariko) vs. Wii U (Espresso/Latte)

| Subsystem | Nintendo Switch (Retail App Budget) | Nintendo Wii U (Retail App Budget) | Porting Implication |
| :--- | :--- | :--- | :--- |
| **CPU** | 3x usable Cortex-A57 (ARMv8.0-A, 64-bit LE, 1.02 GHz) | 3x Espresso PPC 750CL-derived (PPC32, 32-bit BE, 1.243 GHz) | 64-bit guest regs emulated in 32-bit pairs; guest memory requires byte-reversed loads/stores (`lwbrx`/`stwbrx`). |
| **L2 Cache** | 2 MiB shared L2 | **Asymmetric:** Core 0 = 512 KiB, **Core 1 = 2 MiB**, Core 2 = 512 KiB | Pin the main game/render loop and hot lifted code to **Core 1**; keep `.text.hot` strictly inside Core 1's 2 MiB L2. |
| **Main RAM** | ~3.2 GiB usable LPDDR4 (unified) | **1024 MiB MEM2** (shared between code, guest heap, GPU buffers, runtime) | Requires aggressive offline asset downsizing, zero-sum partition re-budgeting, and compact 32-bit guest VA layout. |
| **Fast eDRAM** | None | **32 MiB MEM1** (high-bandwidth on-package eDRAM) | Offload GX2 color/depth render targets and Hi-Z surfaces to MEM1 to relieve MEM2 bandwidth and capacity. |
| **System Overlay** | Dedicated OS memory | **~30–32 MiB usable Foreground Bucket** (`MEM_BASE_HEAP_FG`) | Store TV + GamePad (DRC) scan buffers here; **must be released** on HOME Menu (`ProcUI`). |
| **GPU / API** | Maxwell (`NVN`, ASTC/BCn, Tegra block-linear) | Latte Radeon R700 (`GX2`, BC1–BC5/RGBA, Latte macro-tiling) | Offline shader translation + offline ASTC/block-linear texture conversion and mip-0 trimming. |

### 1.2 The 1 GiB MEM2 Equation

On retail Wii U, Cafe OS allocates your title's static code area (`max_codesize` in `cos.xml`) **out of the same 1024 MiB MEM2 pool** that backs the default expanded heap:

```text
+-----------------------------------------------------------------------------+
|                         Wii U 1024 MiB Game MEM2                            |
+----------------------+-------------------------------+----------------------+
| Cafe OS Code Area    | Compact 32-bit Guest VA Arena | Native MEM2 Reserve  |
| cos.xml max_codesize | (Single contiguous allocation)| (~82-84 MiB floor)   |
| e.g. 148 MiB         | e.g. 760 MiB retail:          |  - GX2 cmd/ring bufs |
| (RPX + 11 RPLs +     |  [50 MiB] Fixed prefix        |  - Shader PAK cache  |
|  OSDynLoad scratch)  |   (NSO RO/RW, HLE, TLS, stack)|  - Native audio/DMA  |
|                      |  [ 2 MiB] Guest GPU VPool     |  - Runtime/OS structs|
|                      |  [708 MiB] Usable Guest Heap  |  - ~20 MiB safety    |
+----------------------+-------------------------------+----------------------+
      ~148-180 MiB                  760 MiB                   ~84-116 MiB
      (actual free pre-arena on retail Wii U w/ Aroma: ~842-846 MiB)
```

Separate hardware pools outside MEM2:
- **MEM1 (`32 MiB`, `33,554,432` bytes):** Wrap `MEMGetBaseHeapHandle(MEM_BASE_HEAP_MEM1)` in an expanded/frame heap strictly for active GX2 color/depth render targets. Never allocate persistent CPU-side game structures in MEM1 because MEM1 must be completely vacated when backgrounded via the HOME Menu.
- **Foreground Bucket (`~30 MiB` usable inside `MEM_BASE_HEAP_FG`):** Exclusively back GX2 TV and DRC scanout buffers (and transient swapchain staging). Like MEM1, every byte must be freed upon `PROCUI_MESSAGE_RELEASE_FOREGROUND`.

### 1.3 Feasibility Triage Before Starting a Port

Compute these four numbers from the extracted Switch title before committing to full bring-up:

1. **Code Footprint Multiplier:** AArch64-to-C-to-PPC32 static recompilation typically expands `.text` by **2.5x–4.0x** at `-Os` (and 4.5x–6.0x at `-O2`). A 35 MiB Switch `.text` NSO produces roughly 110–145 MiB of PPC32 `.text` across RPX + split RPLs. Verify `max_codesize` leaves at least `820+ MiB` of free MEM2 pre-arena.
2. **Working-Set Shrinkability:** Inspect the title's root heap partition table (e.g., `sead` / NintendoWare / Unreal pools). A Switch title allocating 2.2 GiB typically spends >60% on 1080p uncompressed/ASTC textures, high-bitrate Opus/PCM sound banks, and oversized staging pools. Confirm whether halving textures (`>= 256px` mip-0 drop), baking audio to 4-bit IMA-ADPCM, and redirecting GPU pools to native GX2 MEM1/MEM2 brings the CPU guest heap under `700 MiB`.
3. **32-bit Addressability Ceiling:** Our zero-overhead translator requires all guest virtual addresses (`NSO` segments, HLE trampolines, TLS, stacks, and guest heap) to reside inside a single `< 1 GiB` contiguous 32-bit VA window (e.g., `0x03200000..0x37800000`). Confirm the title does not hardcode sparse 64-bit pointer tags or multi-gigabyte `nn::os::AllocateAddressSpace` reservations that cannot be compacted.
4. **Dynamic Allocation Behavior on Boot:** Measure whether the title supports stepping down its root heap dynamically. On retail Wii U, available MEM2 before arena allocation fluctuates by 4–12 MiB depending on firmware state (Wii U Menu vs. Aroma plugin stack). Design the arena allocator to step down in `4 MiB` (`arena_align_bytes`) increments while protecting a hard native MEM2 reserve floor (`82–84 MiB`), absorbing any shortfall cleanly from a designated elastic partition.

### 1.4 Zero-Sum Executable Memory Budgets Across All Locales

Ad-hoc `#define` tweaks across multiple C files inevitably cause silent OOM regressions in non-English locales (especially CJK/Cyrillic/IME languages whose message archives and font atlases are 4–10 MiB larger). Solve this with a **single-source-of-truth TOML budget** (`specs/memory_budget.toml`) compiled and verified at build time (`tools/gen_memory_budget.py --verify`) into a generated C11 header (`runtime/include/generated/memory_budget_gen.h`) full of `_Static_assert` invariants.

Key production invariants from `acnh-wiiu-recomp`:

1. **Exact Root-Partition Sum Invariant:**
   The guest heap ceiling (`708 MiB` retail / `786 MiB` Cemu) minus fixed root overhead (`8 MiB` = `sead::SystemManagers` reserve + compact `nninitStartup` malloc arena, whose page-aligned tail also hosts fixed caches like an 864 KiB `16 x 54 KiB` collision cache) must equal the exact sum of the top-level engine partitions (`700.00 MiB` retail / `778.00 MiB` Cemu):
   ```toml
   [partitions]
   expected_retail_total = 734003200     # 700.00 MiB exact sum
   cothers_floor_retail  = 308281344     # 294.00 MiB shortfall absorb floor

   [partitions.retail]
   cSys    = 87556096                    #  83.50 MiB (down from ~192.9 MiB vanilla)
   cRes    = 99614720                    #  95.00 MiB (5-star island resource headroom)
   cSnd    = 35913728                    #  34.25 MiB (XLink + simultaneous UI .bars)
   cOthers = 348127232                   # 332.00 MiB (absorbs 4 MiB arena step-downs)
   # ... remaining top-level partitions sum strictly to expected_retail_total
   ```
2. **Zero-Sum Multi-Locale Invariant (All 14 Locales):**
   Message heaps (`MsgHeap(L) = base + msg_extra(L)`) vary significantly across Japanese, Korean, Simplified/Traditional Chinese, Russian, and European languages, plus IME dictionaries (`iWnn` = 256 KiB). Enforce a **zero-sum trade** between `MsgHeap(L)` and an adjacent pool (`ResUnitMgr(L)`):
   ```text
   For every locale L in all 14 supported languages:
       ResUnitMgr(L) + MsgHeap(L) == 49.75 MiB (50,944 KiB)   [constant!]
       UIStageHeap(L)             >= 14.50 MiB (14,848 KiB)   [hard floor]
       malloc_usable_after_cache  >= 512 KiB                  [hard floor]
   ```
   Verify all 14 locales mathematically inside `gen_memory_budget.py --verify` on every build. A budget change that passes English (`USen`) but starves `JPja` or `CNzh` fails the build immediately.

### 1.5 Retail `856 MiB` MEM2 Prefix-Hole Reclamation & VAMM Engineering

Larger Switch titles (e.g., *Tears of the Kingdom* v1.0.0, `~44 MiB` `.text` plus heavy `subsdk0`/`sdk` modules and Virtual Address Memory Management / alias pools) cannot rely on pure-AOT multi-RPL layouts consuming `148–151 MiB` of `cos.xml` Code Area. On retail Wii U (`842–856 MiB` free MEM2 pre-arena under Aroma), six clean-room reclamation rules proven in `totk-wiiu-recomp` recover tens of megabytes of usable guest RAM without sacrificing stability:

1. **Stream `subsdk0` and `sdk` `.text` via `TXBC`:** Instead of lifting and mapping full `subsdk0`/`sdk` code segments into permanent guest RAM and Cafe OS Code Area, stream cold segments on demand via the **4 KiB `TXBC` Cold Bytecode VM** (see [Section 4.4](#44-hybrid-aot--4-kib-txbc-cold-bytecode-vm-cosxml--40-mib)). This shrinks the fixed guest prefix dramatically and keeps `cos.xml` `max_codesize <= 40 MiB`.
2. **Place Permanent Host Slabs in Reclaimed NSO Prefix Holes — Excluded from `ptr_in_guest_arena()`:** Reclaimed `.text` ranges inside the low fixed prefix remain part of the contiguous allocation even when unused by guest code. You can safely carve permanent host runtime slabs inside those holes, **provided every reclaimed range is strictly excluded from `ptr_in_guest_arena()`**. Otherwise, GX2 texture eviction, `gx2_textures.c` upload/teardown paths, and deferred-free handlers will misclassify permanent host slab allocations as zero-copy guest arena memory (leaking or corrupting surfaces).
3. **Keep a `VPOOL_SIZE` `640 KiB` ASLR Floor (Never `0`):** When reclaiming space at the top of the guest arena for dynamic guest heap or VAMM alias pools, never shrink `VPOOL_SIZE` to `0`. Preserve at least a **`640 KiB` ASLR/shmem floor** so Horizon OS virtual-address/shared-memory allocations never collide with the heap ceiling.
4. **Compact Shader Archives with `WUSH` 64 B Stubs:** Offline-stripped Maxwell microcode stubs can be compacted from 256 B (`assets/strip_maxwell_ucode.py`) down to **64-byte `WUSH`/`HSUW` stubs** carrying only the hash and original constant-buffer offset/size metadata, paired with WUSH-backed `pctl` control-blob collapse inside `BNSH`/`BAHS` archives.
5. **`Font.bfarc` CJK Subsetting:** Subset unused multi-megabyte CJK glyph sets inside `Font.bfarc.zs` offline before packing WRFX v2, preserving required UI/system codepoints while trimming resident font memory on retail `856 MiB` MEM2.
6. **Guard Raw `dlmalloc` Spills with `wiiu_mem2_dl_free_bytes()`:** Total free MEM2 metrics that sum dedicated `stg`, `gpu`, and `movie` slabs mask starvation in the general default `dlmalloc` heap. Gate every optional raw `dlmalloc` spill strictly on **`wiiu_mem2_dl_free_bytes()`** (excluding dedicated slabs) plus a safety floor (e.g., `4–8 MiB`) to prevent `dlmalloc` starvation and cascading OOM storms.
7. **Budget Open-World Sub-Heaps Above the `MSF | B` Cliff (`ActorInstanceHeap` vs `BancModule`):** On open-world titles with large actor/world partition sub-heaps (e.g., `ActorInstanceHeap` vs `BancModule`), oversized secondary pools push parent allocators over the `MSF | B` contiguous allocation/fragmentation cliff on Retail `856 MiB` MEM2. Size world-stream sub-heaps explicitly above the cliff while preserving contiguous headroom for `mem2-sub.gpu` and `dl_tail`.
8. **Allocate `TXBC` Cold Page Caches in 16 KiB Chunks (`4 × 4 KiB`):** Never allocate a multi-megabyte cold bytecode cache as a single contiguous `malloc(4 MiB)` buffer on Retail `856 MiB` — that carves directly out of contiguous `dl_tail` and starves `mem2-sub.gpu`. Allocating the 4 KiB page cache in **16 KiB chunks (`4 × 4 KiB`)** allows `1024` slots (`4 MiB` Retail) to settle inside `dlmalloc`'s fragmented `fordblks` holes with **`0` `dl_tail` fragmentation** (see [Section 4.4](#44-hybrid-aot--4-kib-txbc-cold-bytecode-vm-cosxml--40-mib)).

---

## 2. Extracting & Analyzing Switch NSO Binaries

Switch executables (`exefs/rtld`, `exefs/main`, `exefs/subsdk*`, `exefs/sdk`) use the `NSO0` container format rather than standard ELF. Static recompilation depends on reconstructing an exact runtime memory image and discovering **100% of reachable code entry points** before lifting.

### 2.1 Parsing & Reconstructing the NSO Memory Image (`nso.py`)

`tools/recomp/nso.py` parses each `NSO0` module into a flat, page-aligned memory image:

1. **Header & Segment Decompression:** Validate the `NSO0` magic and read the `flags` bitmask at `+0x0C` (bits 0–2 indicate LZ4 block compression for `.text`, `.rodata`, and `.data` respectively), the 32-byte `build_id` at `+0x40`, the three `(file_off, mem_off, dec_size)` descriptors at `+0x10`, `+0x20`, `+0x30`, `bss_size` at `+0x3C`, and compressed sizes at `+0x60`. Decompress each segment via `lz4.block.decompress(data, uncompressed_size=dec_size)` and place it at `mem_off` in a zero-initialized `bytearray` rounded up to a `0x1000` page boundary.
2. **`MOD0` & ELF Dynamic Table Recovery:** Read the `MOD0` offset pointer at `text_off + 4`. From the `MOD0` header, extract relative offsets to `.dynamic`, `.bss`, `.eh_frame_hdr`, and `.eh_frame`. Walk `.dynamic` entries to collect:
   - `DT_SYMTAB` / `DT_STRTAB` / `DT_HASH` (dynamic symbols and string table)
   - `DT_RELA` / `DT_RELASZ` / `DT_JMPREL` / `DT_PLTRELSZ` (AArch64 relocations)
   - `DT_INIT`, `DT_FINI`, `DT_INIT_ARRAY`, `DT_FINI_ARRAY` (static constructors/destructors)

### 2.2 Four-Source Function Discovery & ISA Census (`analyze.py`)

Switch retail `main` binaries are stripped of local symbols; relying on `DT_SYMTAB` alone misses >95% of functions. `tools/recomp/analyze.py` unions four complementary discovery passes across `[text_lo, text_hi)` (4-byte aligned):

1. **`.eh_frame_hdr` Binary Search Table (`eh`):** Parse the DWARF pointer encodings (`sdata4`, `udata4`, `sdata8`, `udata8` with `DW_EH_PE_pcrel` / `DW_EH_PE_datarel`) to enumerate every FDE entry point and exact `(pc_begin, pc_begin + pc_range)` function bounds (`eh_frame_ranges()`). This recovers ~95–98% of C++ functions with exact boundaries.
2. **Dynamic ELF Symbols (`sym`):** Collect all defined symbols in `DT_SYMTAB` with `shndx != 0` and `(st_info & 0xF) == STT_FUNC (2)`.
3. **`R_AARCH64_RELATIVE` Code Pointers (`ptr`):** Scan all `RELA` relocations of type `R_AARCH64_RELATIVE (1027)` whose addend lands inside `.text`. This catches **Itanium C++ vtables**, secondary vtables, virtual thunks, static function-pointer lookup tables, and `init_array`/`fini_array` callbacks that lack unwind records (e.g., `noexcept` or hand-assembled leaf thunks).
4. **Direct `BL` Target Scan (`bl`):** Sweep every 32-bit instruction word in `.text` for AArch64 `BL` opcodes (`(w & 0xFC000000) == 0x94000000`), sign-extend the 26-bit immediate (`* 4`), and register all in-bounds targets.

Run the Capstone ARM64 census (`python3 tools/recomp/analyze.py exefs/main --census`) early to produce a complete mnemonic histogram and detect any undecodable words (inline literal pools or jump tables embedded in `.text`) before lifting.

### 2.3 Itanium C++ Vtables & The 100% Function-Pointer Coverage Invariant

Under static recompilation, a missing direct call fails at **compile/link time**, whereas a missing indirect call target (`BLR Xn` through a C++ vtable, delegate, or callback table) only surfaces as a **fatal runtime crash** hours into gameplay — often in a rare menu, dialogue branch, or save edge case.

To eliminate dispatch misses structurally, enforce the **100% Function-Pointer Coverage Invariant** as a blocking build gate via `tools/verify_vtable_coverage.py`:

```text
  exefs/main (.data.rel.ro / .data / .rodata / RELA / INIT_ARRAY / FINI_ARRAY)
        |
        v  Extract every reachable 64-bit pointer landing in main .text
  [ All Vtable Slots, Secondary Vtables, Thunks, Callback Arrays ]
        |
        +---> Check 1: Present in generated C tables (build/gen_turbo/main/*/*_table.c)
        +---> Check 2: Present in staged Wii U .rpl binaries (decompress SHF_RPL_ZLIB)
        +---> Check 3: Or covered by an active runtime HLE override / tiny-leaf table
        +---> Check 4: Every *_fn_addrs[] array is strictly ascending sorted
        +---> Check 5: Staged RPL tables match generated C tables (zero stale RPLs!)
```

`verify_vtable_coverage.py` handles all four AArch64 relocation classes (`R_AARCH64_ABS64=257`, `R_AARCH64_GLOB_DAT=1025`, `R_AARCH64_JUMP_SLOT=1026`, `R_AARCH64_RELATIVE=1027`), decompresses `SHF_RPL_ZLIB` (`0x08000000`) sections inside staged `.rpl` modules directly from disk, and verifies that even functions deliberately omitted from `hot_0.rpl` for L2 reclamation remain resolvable through the runtime HLE override registry (`hle_override` / `GameHotHleEntry` / `dispatch_try_tiny_leaf`). Wire it directly into your `Makefile` packaging target so no unverified binary can ever be packaged.

---

## 3. AArch64 -> C -> PowerPC32 Static Recompilation

The recompilation core (`tools/recomp/lifter.py`, `tools/recomp/simd_c.py`, and `tools/recomp/gen.py`) lowers AArch64 instructions into portable C11 functions `void f_<addr>(Cpu *c)` compiled by `powerpc-eabi-gcc` (devkitPPC) targeting Espresso (`-mcpu=750 -meabi -mhard-float -mpowerpc-gfxopt -Wa,-m750cl`).

### 3.1 Lifting Strategy (`lifter.py` & `simd_c.py`)

- **Strict Portable C11 (Zero Host Extensions):** Do not emit `__uint128_t` (unsupported on 32-bit PPC32 GCC) or Clang-only vector builtins. Wide integer multiplies (`UMULH`/`SMULH`), 128-bit shifts, and bit-reversals lower to compact C11 helpers.
- **IEEE-754 Bit-Exactness (`-ffp-contract=off`):** PowerPC 750 has hardware `fmadd`/`fmsub` instructions that GCC will opportunistically fuse unless prevented. Always pass `-ffp-contract=off` (and `#pragma STDC FP_CONTRACT OFF` in runtime C files) so AArch64 `FADD`/`FMUL` never silently fuses into FMA while explicit `FMADD`/`FMSUB` lowers to exact FMA helpers. This guarantees **0-ULP parity** against AArch64 hardware/oracle traces.
- **Compact AdvSIMD / Crypto / CRC32 Lowering (`simd_c.py`):** Inlining 128-bit NEON vector loops into every lifted AArch64 instruction causes massive `.text` bloat on PPC32. Instead, `simd_c.py` decodes ARMv8.0-A FP, AdvSIMD, AES/SHA Crypto, and CRC32 encodings at lift time and emits compact, bit-packed out-of-line calls (`v_bin_p(c, packed_desc)`, `sl_gen(c, ...)`) implemented in `runtime/core/simd_ops.c` with canonical little-endian `V128` lane layout. This keeps lifted code density tight while preserving identical execution on both big-endian Wii U and little-endian macOS/Linux host test runners.

### 3.2 64-Bit Guest Registers & Endian-Safe Guest Memory on PowerPC32

Espresso is a 32-bit **big-endian** CPU executing code translated from a 64-bit **little-endian** guest. Every guest memory access must therefore resolve the guest virtual address and swap endianness without blowing up instruction count.

#### Zero-Overhead 32-Bit Compact VA Translation

Instead of a software TLB or page table, reserve a single contiguous MEM2 arena backing the entire guest address range `[GUEST_LO, GUEST_HI)` and pre-bias a single global base pointer at boot:

```c
// runtime/include/guest_mem.h
// Initialized once at startup: g_guest_base = arena_ptr - GUEST_LO;
extern uint8_t *g_guest_base;

static inline __attribute__((always_inline)) void *g_ptr(uint64_t ga) {
    return (void *)(g_guest_base + (uint32_t)ga);
}
```

Every NSO segment (`main` at `0x01000000`, `sdk` at `0x05000000`), HLE stub range (`0x04AC0000`), TLS block (`0x04B40000`), HLE heap (`0x04BC0000`), guest stacks (`0x06300000`), and the `708 MiB` guest heap (`0x06400000+`) sit within one flat 32-bit virtual space. Address translation costs **zero branches and zero memory lookups** — just truncating the 64-bit guest register to its low 32-bit PPC register and indexing off `c->mem` (`g_guest_base`).

#### Single-Instruction `lwbrx` / `stwbrx` Byte-Reversed Loads & Stores

Naive C byte-swapping (`__builtin_bswap32(*(uint32_t *)(mem + ea))`) on GCC PPC32 often emits a separate `add` followed by `lwbrx rD, 0, rTmp` (or worse, shift-and-mask sequences on unaligned structs). Use indexed inline assembly helpers so `mem + ea` folds directly into Espresso's hardware indexed byte-reversed load/store unit:

```c
// Indexed 32-bit LE load: single `lwbrx` instruction (zero extra `add` or `bswap`)
static inline __attribute__((always_inline))
uint32_t le_ld32_off(const uint8_t *mem, uint32_t ea) {
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    uint32_t val;
    __asm__ (
        "lwbrx %[val], %[mem], %[ea]"
        : [val]"=r"(val)
        : [mem]"b"(mem), [ea]"b"(ea), "m"(*(const char (*)[])mem)
    );
    return val;
#else
    return le_ld32(mem + ea);
#endif
}

// 64-bit LE load: two `lwbrx` loads (low word at +0, high word at +4)
static inline __attribute__((always_inline))
uint64_t le_ld64(const void *p) {
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    const uint8_t *src = (const uint8_t *)p;
    uint32_t lo, hi, off4 = 4u;
    __asm__ (
        "lwbrx %0, 0, %2\n\t"
        "lwbrx %1, %2, %3"
        : "=&r"(lo), "=r"(hi)
        : "b"(src), "r"(off4), "m"(*(const char (*)[8])src)
    );
    return ((uint64_t)hi << 32) | lo;
#else
    uint64_t v; memcpy(&v, p, 8); return v;
#endif
}
```

Use matching `stwbrx` / `lhbrx` / `sthbrx` helpers for 16-bit and 32-bit writes, and mark pointer types `__attribute__((aligned(1), may_alias))` to avoid strict-aliasing miscompilations and unaligned-trap exceptions on PowerPC (note: Espresso handles unaligned integer `lwbrx`/`stwbrx` in hardware for cacheable MEM2, though float `lfs`/`stfs` must remain word-aligned or go through integer byte-swap registers).

### 3.3 Dynamic Indirect `BLR` Dispatch Architecture

Direct calls (`BL`) inside the same `.rpl` compile down to native PPC32 `bl f_<addr>` instructions. Indirect calls (`BLR Xn` — virtual methods, function pointers, C++ delegates, and cross-RPL calls) traverse a tiered, lock-free dispatcher (`runtime/core/dispatch.c`):

```text
  Lifted `BLR Xn` (target = pc)
        |
        +--> [Fast Path: Inline Per-Thread 2048-Entry Direct-Mapped dcache]
        |      Pointer stored inside unused `Cpu::x[31]` (0 extra struct offset!)
        |      Hit (~97%+ of virtual calls): 1 load + compare + `mtctr`/`bctrl`
        |
        +--> [Cold Miss Path: `dispatch_lookup(pc)` in root .rpx]
               1. Guard: reject NULL or corrupted upper-32-bit != 0 immediately.
               2. HLE Override Table: check active `hle_override()` slots
                  (if `fast_cacheable`, populate thread `dcache`).
               3. Tiny Pure Vtable Leaf Resolver (`dispatch_try_tiny_leaf`):
                  Dual 64-bit Bloom filter -> `switch` for tiny 1-3 insn leaves
                  (`ret`, `add x0, x0, #0x24; ret`, constant getters).
               4. Multi-Part Compact 32-bit Table Binary Search:
                  Walk registered `GameLibModule` parts sorted by `(lo asc, span asc)`
                  so narrow contiguous `main_N.rpl` ranges precede wide `hot_0.rpl`;
                  binary-search `uint32_t fn_addrs[]` -> `GuestFn fn_ptrs[]`.
```

**Why 32-bit `fn_addrs[]` matters:** Storing `uint32_t` guest addresses instead of `uint64_t` cuts the dispatch table `.rodata` footprint in half across 100,000+ lifted functions, directly saving both L2 cache lines and MEM2 code-area budget.

---

## 4. Cafe OS Code-Area Partitioning & Relocation Stripping

On desktop hosts, linking 150,000 lifted C functions into one executable is trivial. On Nintendo Wii U, a monolithic `.rpx` fails catastrophically due to three Cafe OS limits:
1. **PowerPC 24-bit relative branch range (`+/- 32 MiB`):** Linking `.text > 32 MiB` forces the linker to insert long-branch trampolines everywhere or fail relocation overflow checks.
2. **Code-area vs. heap zero-sum budget:** `cos.xml` `max_codesize` permanently reduces MEM2 available for your guest heap.
3. **`OSDynLoad` relocation bloat:** Standard `elf2rpl` output wastes tens of megabytes of disk and load-time RAM on dead relocations.

### 4.1 Clean Split-RPL Link Model (`rpl_pack.py`)

Partition lifted code into:
- **Root executable (`<game>.rpx`):** Contains Cafe OS bootstrap (`main_wiiu.c`), kernel/scheduler, NVN-to-GX2 translator, Horizon OS services, HLE overrides, and the indirect dispatcher.
- **Runtime bridge (`<game>_rt.rpl`):** Thin symbol-export bridge generated from `<game>_rt.def` (`rplexportgen`) exposing runtime helpers (`simd_ops`, `dispatch`, `cpu_atomics`, `rt_hook`) to lifted modules.
- **Profile-guided hot shard (`<game>_hot_0.rpl`):** Holds the ~2,000–4,000 hottest measured functions compiled at `-O2` (and innermost paired-single/hot tiers at `-O3` with `-fomit-frame-pointer -fno-math-errno -fno-trapping-math`).
- **Cold shards (`<game>_main_0.rpl` .. `<game>_main_N.rpl` + `<game>_sdk.rpl`):** Remaining functions split into contiguous address-range shards capped at `--max-text-mib 24` (safely below PowerPC's 32 MiB branch ceiling), compiled at `-Os -fno-jump-tables -fno-if-conversion -fno-if-conversion2` to maximize code density and eliminate `.rodata` jump-table relocations.

**The Zero-Cross-RPL Dependency Rule:**
Every split `.rpl` built by `tools/recomp/rpl_pack.py` obeys a strict star topology:

```text
                        +-------------------+
                        |    <game>.rpx     |  (root + HLE + GX2 + dispatch)
                        +---------+---------+
                                  |
                        +---------v---------+
                        |   <game>_rt.rpl   |  (ONLY import target for shards)
                        +---------+---------+
           +----------------------+----------------------+
           |                      |                      |
  +--------v--------+    +--------v--------+    +--------v--------+
  | <game>_hot_0.rpl|    | <game>_main_0   | .. | <game>_main_N   |
  |  (-O2 / -O3)    |    |     (-Os)       |    |     (-Os)       |
  +-----------------+    +-----------------+    +-----------------+
  Exports ONLY: `const GameLibModule *<game>_rpl_get_module(void)`
  Zero cross-RPL imports between hot_0 and main_0..N!
```

Each shard statically links tiny leaf `libgcc`/`newlib` helpers (`__ashldi3`, `_restgpr_*`, `memcpy`/`memset`/`setjmp`), exports **exactly one C entry point** (`<game>_rpl_get_module()`), and calls across shard boundaries exclusively via the fast `dcache` indirect dispatcher. This eliminates cross-RPL relocation webs, speeds up incremental rebuilds of a single shard to seconds, and guarantees deterministic `OSDynLoad_Acquire` load order.

### 4.2 Fat LTO & Espresso Core 1's 2 MiB Unified L2 Cache

Espresso's Core 1 has a **2 MiB unified L2 cache** (4x larger than Core 0/2's 512 KiB). At 1.243 GHz against MEM2 latency, L2 instruction-cache thrashing is the #1 frame-time bottleneck in statically recompiled titles.

Apply four disciplined L2-packing rules proven in `acnh-wiiu-recomp`:

1. **Build the root `.rpx` with Fat LTO (`-flto=auto -ffat-lto-objects` + `-fdisable-ipa-icf`):**
   Link-Time Optimization inlines cross-TU GX2/HLE/dispatch hot paths and eliminates `_savegpr`/`_restgpr` prologue/epilogue traffic. Always pass `-fdisable-ipa-icf` so Identical Code Folding never merges distinct HLE function addresses or hook sentinels.
2. **Enforce a Hard `.text.hot` Budget (`<= 1.35 MiB` post-LTO):**
   Place only Core 1's innermost frame-critical functions (hot HLEs, GX2 draw replay, `dcache` miss handler, hot SIMD primitives) into `.text.hot` (`__attribute__((section(".text.hot")))` or profile-guided placement). Move Core 0/2 worker code (e.g., async audio/animation workers) **out** of `.text.hot` (keeping `-O3` in normal `.text`) so Core 1's working code + hot data fits cleanly inside its 2 MiB L2.
3. **Never Pollute `hot_0.rpl` With Giant Low-Frequency Functions:**
   If profiling identifies a 3,000-instruction cold function taking 0.5% CPU once per frame, **do not** move it into `hot_0.rpl` (where it evicts dozens of tiny 1000x/frame callees from L2). Instead, compile that function at `-O2` inside a dedicated `*_t0.c` translation unit within its **native** `main_N.rpl` shard — full `-O2` speed at zero `hot_0` L2 cost.
4. **Reclaim L2 by Omitting Pure-Replacement HLEs from `hot_0.rpl`:**
   Once a hot lifted function is replaced 100% by a verified 0-ULP native C HLE (with zero production callers invoking its original lifted body), omit it from `hot_0.rpl` codegen. Keep wrapper/instrumented HLE targets in `hot_0.rpl` so wrapped original bodies retain `-O2` performance.

### 4.3 Stripping `R_PPC_NONE` Relocation Bloat (`strip_rpl_none_relocs.py`)

When linking Wii U `.rpl` modules, `powerpc-eabi-ld --emit-relocs` followed by `elf2rpl` converts resolved intra-module local branches and discarded relocations into 12-byte `R_PPC_NONE` (`r_type == 0`) tombstones inside `SHT_RELA` sections.

In large recompiled codebases, **`R_PPC_NONE` accounts for >92% of all relocation entries**:
- In `acnh-wiiu-recomp`, raw `elf2rpl` output contained **~5.65 million `R_PPC_NONE` tombstones**: **~15.8 MiB wasted on disk** and **~64.6 MiB of uncompressed temporary memory** required by Cafe OS `OSDynLoad` at load time!

Run `tools/recomp/strip_rpl_none_relocs.py` as a post-link step on every `.rpl`/`.rpx`. To remain 100% compliant with Cafe OS `OSDynLoad` (which strictly validates RPL CRCs and temp-buffer sizes), the stripper reproduces `devkitPro/wut`'s exact `elf2rpl` binary invariants:

1. **Byte-Exact Preservation:** Copy all non-`SHT_RELA` sections (`.text`, `.rodata`, `.data`, `.fexports`, `.fimport_*`, `.symtab`, `.strtab`) byte-for-byte untouched.
2. **Order-Preserving Filter + Non-Empty Sentinel:** Retain every `Elf32_Rela` entry with `(r_info & 0xFF) != 0` in exact order. If a non-empty `SHT_RELA` section contained *only* `R_PPC_NONE` entries, keep a single 12-byte `(0, 0, 0)` sentinel so `sh_size > 0` (matching `elf2rpl`'s `calculateSectionOffsets` invariant).
3. **Exact `SHF_RPL_ZLIB` Re-Encoding Rule:** Compress modified `SHT_RELA` sections with `SHF_RPL_ZLIB` (`0x08000000`) + big-endian `uint32_t` uncompressed length + `zlib.compress()` **if and only if** `len(uncompressed) >= 24` (`0x18`); otherwise store raw with `SHF_RPL_ZLIB` cleared.
4. **Recompute `SHT_RPL_FILEINFO.tempSize` (`+0x1C`):** First assert that the *input* RPL's `tempSize` matches `elf2rpl`'s `generateFileInfo` formula (fail loudly if an unknown `elf2rpl` format is encountered):
   ```python
   temp_size = sum(
       uncompressed_size + 0x80
       for sec in sections
       if sec.sh_addr < 0x02000000
       and not (sec.sh_addr == 0 and sec.sh_type in (SHT_RPL_CRCS, SHT_RPL_FILEINFO))
   )
   ```
   Then write the reduced `tempSize` after stripping `R_PPC_NONE` entries — cutting `OSDynLoad` peak scratch RAM by tens of megabytes and accelerating cold boot.
5. **Recompute `SHT_RPL_CRCS` (`0x80000003`):** Update every section's `zlib.crc32(decompressed_bytes) & 0xFFFFFFFF` entry (leaving `SHT_RPL_CRCS`'s own slot `0`).

### 4.4 Hybrid AOT + 4 KiB `TXBC` Cold Bytecode VM (`cos.xml <= 40 MiB`)

For Switch titles whose `.text` reaches `~44 MiB` (far larger than *Animal Crossing: New Horizons*), lifting 100% of functions ahead-of-time into `.rpl` shards pushes `cos.xml` `max_codesize` past sustainable retail MEM2 budgets and blows out boot/decompression times.

A **hybrid AOT + Cold Bytecode VM (`TXBC` v1)** solves both Code Area and I-cache residency simultaneously:

- **Hot Tier (AOT `.rpx`/`.rpl`):** Only profiled hot functions and native C HLEs compile to native PowerPC machine code, keeping total **`cos.xml` `max_codesize <= 36–40 MiB`** (e.g., **5 Hot-AOT RPLs = `6,113` functions** occupying `27.834 / 36.00 MiB` `cos.xml` in `totk-wiiu-recomp`), leaving far more of the `856 MiB` retail MEM2 pool for guest heap, VAMM alias pools, and GX2.
- **Cold Tier (`TXBC` v1 Demand-Paged Archive — `recompiler/bc_pack.py`):** Cold `main`, `subsdk0`, and `sdk` `.text` pages are packed offline into a 4 KiB WLZ4-compressed **`TXBC`** container streamed on demand through a compact, SMP-safe, pin-refcounted LRU page cache (`1024` slots = `4 MiB` Retail, `0 MiB` Cafe OS Code Area, zero `OSDynLoad`, zero `ICInvalidateRange`). The VM reuses the toolkit's existing `simd_ops.c` and `cpu_atomics.c` helpers for full ARMv8.0/LSE/NEON/Crypto semantics.
- **16 KiB Chunked Page-Cache Allocation (`4 × 4 KiB`):** Allocate the 4 KiB `TXBC` slot backing store in **16 KiB chunks** (each holding 4 slots) rather than a single contiguous 4–8 MiB allocation. On Retail `856 MiB` (`--retail-856m-frag`), 16 KiB chunks fit directly inside `dlmalloc`'s fragmented `fordblks` free holes without touching contiguous `dl_tail` or starving `mem2-sub.gpu` (`0` `dl_tail` fragmentation, `0` TEX OOM across `deep_walk` & `pause_map`).
- **Why Page Size (`32 KiB → 4 KiB`) Is a Game-Changer:** On `totk-wiiu-recomp` (*Tears of the Kingdom* v1.0.0, live 3D `OpeningField / Beneath Hyrule Castle`), large `32 KiB` cold pages caused severe thrashing and working-set bloat inside the bounded LRU cache. Shrinking `TXBC` page granularity from **`32 KiB` to `4 KiB`** (`BC_PAGE_SHIFT = 12`) eliminated **99.7% of page misses**:

| `TXBC` Page Size | Cold Page Misses / Frame | Miss Reduction | Core-1 Cold VM Impact |
| :--- | :---: | :---: | :--- |
| `32 KiB` pages | `527 miss/f` | baseline | Heavy WLZ4 decompression & LRU thrashing |
| **`4 KiB` pages (`16 KiB` chunked)** | **`1.56 miss/f`** | **`-99.7%` (`338×` drop)** | **`~6×` Core-1 speedup**; `1024` slots = `4 MiB` Retail inside `fordblks` (`0` `dl_tail` frag) |

> **Design rule:** Any cold bytecode VM operating under a `<= 4–8 MiB` console cache budget must default to **`4 KiB` pages allocated in `16 KiB` chunks (`4 × 4 KiB`)** (matching OS virtual-page locality and `dlmalloc` `fordblks` hole geometry) and fold `main`/`subsdk0`/`sdk` `LDR (literal)` constants at lift time (`recompiler/lifter.py`).

---

## 5. Wiring Horizon OS Services & Game-Specific HLE Overrides

A statically recompiled Switch title interacts with the outside world in two ways: (1) calling `sdk` / `nn::*` library symbols and Horizon OS `SVC`s (IPC, threads, events, memory), and (2) running hot game-engine routines that are far faster as native PPC32 C HLEs than lifted AArch64-on-PPC32.

### 5.1 Build-Time & Runtime Interception: `NO_DIRECT_CALL`, `hle_override()`, and `rt_register_hook()`

Never rely on fragile linker `--wrap` or weak-symbol tricks across split RPLs. Use three explicit, auditable interception mechanisms:

1. **Codegen Guard — `NO_DIRECT_CALL` (`tools/recomp/gen.py`):**
   Any guest address that may be overridden or wrapped at runtime **must** be added to `NO_DIRECT_CALL` in `gen.py`. When lifting a `BL target` where `target in NO_DIRECT_CALL`, the code generator refuses to emit a direct C call `f_<target>(c)` and instead emits an indirect call through the runtime dispatcher (`rt_call_site` / `dispatch_lookup`).
   - *Pure-replacement HLEs* go in both `NO_DIRECT_CALL` and the `hot_0` exclusion set (saving L2).
   - *Wrapper / profiler HLEs* go in `NO_DIRECT_CALL` **only**, keeping their lifted bodies emitted so the wrapper can call into the original lifted function via `dispatch_lookup()`.

2. **Native Function Replacement — `hle_override()` (`runtime/include/rt.h`):**
   Registers a native C `HostFn` (`void fn(Cpu *c)`) at a specific guest virtual address during startup before guest execution begins:
   ```c
   // Replace a hot Switch guest math/skinning/engine routine with native PPC32 C
   hle_override(0x0109BE90ull, hle_sead_matrix_mul_fast, "sead::Matrix34f::setMul");
   ```
   The dispatcher stores the override in an explicit table (`g_hle_slots[]`), flags pure overrides as `fast_cacheable` so the per-thread 2048-entry `dcache` hits directly on the native `HostFn` without re-checking the table, and exposes names to telemetry and stack traces.

3. **Non-Destructive Instrumentation — `rt_register_hook()` (`runtime/include/rt.h`):**
   Attaches a lightweight `RtHookFn` callback at a specific guest call site or entry point for frame-phase telemetry, memory-heap tracing, save-integrity diagnostics, or dynamic behavior patching without discarding the lifted implementation:
   ```c
   // Trace or patch a call site without replacing the entire lifted function
   rt_register_hook(0x02F5FB80ull, on_scene_transition_hook);
   ```

### 5.2 Bridging Horizon OS (`nn::*`) Services to Cafe OS / WUT

Horizon OS services communicate via CMIF IPC buffers (`a`/`b`/`c`/`x` descriptors) whose wire format is **strictly little-endian**. Always wrap IPC decoding/encoding in explicit endian-safe accessors (`ipc_in_u32`, `ipc_out_u64`, `ipc_in_buf`, `ipc_out_buf` in `runtime/include/hle_registry.h`) so identical service code runs on both big-endian Wii U and little-endian host unit tests.

| Horizon OS Service | Cafe OS / WUT Backend | Critical Production Implementation Notes |
| :--- | :--- | :--- |
| **`nn::fs`** | `coreinit/filesystem.h` (`FSClient`, `FSReadFileWithPos`) + SD/MLC save path | Route RomFS reads through the **WRFX v2** `.pak` virtual filesystem (64-byte aligned DMA buffers). Route SaveData to Wii U common/account save storage (`meta.xml` `common_save_size`). |
| **`nn::audio`** (`audren:u`, `audout:u`) | `sndcore2` (AX DSP 48 kHz, TV + GamePad DRC) | Run audio mixing/decoding on **Core 2 (`WIIU_CORE_IO`)**. Decode PCM16, FP32, and 4-bit DSP/IMA-ADPCM; omit heavy software I3DL2 reverb on Espresso. **Hardware pitfall:** AX DMA buffers must be 32-byte aligned, flushed via `DCFlushRange()`, and **never cross a 512 MiB physical bank boundary**. **ACNH `Wave W.10.5-safe` fixes:** keep `SoundUpdate` synchronized with pre-calc audio command submission (`preCalc` sync) and reset voice state cleanly on stop→play transitions inside `audren` (`voice_apply_stop`) to avoid silent or stuck voices. |
| **`nn::hid`** | `vpad` (Wii U GamePad) + `padscore` (Pro / Classic Controller) | Map GamePad touchscreen (`VPADTouchData`) to Horizon touch states, analog sticks + ZL/ZR/L3/R3 cleanly, and expose `ext_dev_urcc = 1` / `ext_dev_classic = 1` in `meta.xml`. |
| **`nn::vi`** | `gx2` (`GX2SwapScanBuffers`, `GX2WaitForVsync`) | Keep Core 1 as the sole GX2 command-queue owner (`g_gx2_in_rpc` / Core 1 command pump) to prevent Cafe OS GX2 thread-affinity deadlocks and race conditions. |
| **`nn::nfc`** (`nfp:user`) | `nn_nfp.rpl` (GamePad NFC / amiibo) | **Defer `OSDynLoad_Acquire("nn_nfp.rpl")` and `nn::nfp::Initialize()`** until the first `StartDetection()` call in foreground (zero boot overhead, graceful fallback if unavailable). Convert BE Wii U structs <-> LE CMIF structs; release NFC cleanly on ProcUI background transitions; never signal guest events while holding the NFC mutex. |
| **`nn::swkbd`** | Cafe OS `nn_swkbd` / virtual input bridge | Translate UTF-16LE Switch keyboard configs and result strings across endianness; honor IME locale buffer sizes (`iWnn`). |
| **`nn::movie`** | `h264.rpl` hardware decoder -> GX2 NV12 | Pre-transcode VP8/VP9/WebM Switch movies offline (`convert_movie.py`) to Cafe OS-compliant H.264 streams; decode directly into zero-copy NV12 GX2 textures to avoid CPU YUV-to-RGB conversion stalls. |

### 5.3 WRFX v2 Asset Packing & Offline Audio/Texture Downscaling

Shipping a raw Switch RomFS (often 10,000–30,000+ files) directly inside a Wii U title causes two fatal failures:
- **Wii U Error `157-9999` (FST overflow / install failure):** Large file trees bloat the encrypted WUP File System Table (`00000000.app`), triggering firmware rejection during installation or boot.
- **Severe I/O latency:** Cafe OS `FSOpenFile` / `FSCloseFile` across thousands of small files stalls streaming threads for seconds.

#### WRFX v2 Container Pipeline (`repack_fast_romfs.py`)

Pack the entire converted RomFS into a compact `WRFX v2` bundle (reducing the staged title tree to ~20–30 total files, keeping `00000000.app` well under `32 KiB`):
- **`romfs_index.bin`:** Retains the original RomFS directory/file hash tables and start-sorted 24-byte file records (`start`, `vsz`, `disk_sz`, `pak_id`, `pak_off`, `enc`), preserving **`O(log N)` binary search** inside `rom_read_bytes()` with zero changes to guest file paths.
- **`romfs_0..N.pak`:** Concatenates file payloads with **64-byte alignment** (enabling zero-copy Cafe OS `FSReadFileWithPos` DMA), clustered into three physical locality tiers:
  - **Tier 0 (Boot & Resident):** Cold-boot `.bars` banks, resident UI layouts (`Boot`, `Resident`, `Title`, `Loading`, `Swkbd`, `Common`), active locale message packs.
  - **Tier 1 (Title & World):** Core outdoor/scene models and shaders.
  - **Tier 2 (Remaining):** Long-tail assets and secondary locales.
- **Strict `.pak` Ceiling (`<= 1600 MiB`):** Caps every `.pak` file well below both the `2047 MiB` signed 32-bit `fseek`/WFS boundary and FAT32's 4 GiB limit (up to 16 `.pak` containers).

#### Offline Audio Pre-Baking (`bars_ima_baker.c` + `repack_fast_romfs.py`)

Decoding Switch Opus/high-bitrate `.bars` sound banks on-the-fly on Espresso causes severe frame drops during UI navigation and scene loads. Pre-bake all `.bars` audio banks offline into 4-bit IMA-ADPCM using the exact host-compiled C algorithm (`bars_ima_baker`), patch `FileMeta.size` (`le64`) directly inside the RomFS metadata tables, update the 24-byte WRFX v2 records (`vsz = disk_sz = baked_sz`, `enc = 0`), and emit an empty `BIMA v1` sidecar (`count = 0`). Runtime audio streaming then becomes pure aligned DMA + cheap integer ADPCM decode on Core 2.

#### Offline Texture Downscaling & Exact RSTB Recalculation (`downscale_wiiu_textures.py`)

1. **Convert & Strip Maxwell Data:** Linearize Tegra X1 block-linear textures, transcode ASTC to Latte-supported BC1/BC3/BC4/BC5/RGBA (`convert_romfs.py`), and strip unusable Maxwell shader microcode (`strip_maxwell_ucode.py`).
2. **Zero-Recompression Mip-0 Halving:** For every already-linearized (`tile_mode == 1`) BNTX texture in `Model/` and `Effect/` with `max(w, h) >= 256` and `mip_cnt >= 2`, drop mip 0 by slicing precomputed mips `1..N-1` directly (zero decode/re-encode quality loss!) and update `BRTI` headers, `BRTD` offsets, BNTX `_RLT`, FRES `_RLT`, and `SARC` tables. This cuts texture memory by up to **75%**.
3. **Exact Delta-Based RSTB Sync:** Many Nintendo titles size asset allocations from `System/Resource/ResourceSizeTable.srsizetable` (`RSTB`) rather than actual file sizes. Leaving Switch 1080p RSTB entries untouched causes `ares::ResourceMgr` to over-allocate 2x–8x RAM for your halved Wii U textures. Recompute RSTB entries offline using exact uncompressed-size deltas against the original Switch RomFS so guest heaps immediately realize every byte saved.

---

## 6. Console Packaging & Compliance

A title that boots in Cemu can still hard-lock or fail to install on retail Wii U hardware if XML schemas, meta assets, cryptographic hash trees, or HOME Menu lifecycle callbacks deviate from Cafe OS expectations.

### 6.1 `app.xml`, `cos.xml`, and `meta.xml` Invariants

Validate all three XML manifests automatically before packaging (`tools/packaging/pack_console.py`):

- **`code/app.xml`:**
  - Consistent 16-hex-char `title_id` (e.g., `0005000021AC0001`), `title_version`, `sdk_version` (`21301`), `app_type` (`80000000`), and **exact 64-hex-character `os_mask`** (truncated masks fail console boot).
- **`code/cos.xml`:**
  - `argstr`: exact root executable filename (`<game>.rpx`).
  - `max_size`: `80000000` (grants full game MEM2 access).
  - `max_codesize`: tuned tightly to your RPX + stripped RPLs (e.g., `09400000` = `148 MiB`, leaving `~876 MiB` of MEM2 pre-OS overhead). Oversizing wastes guest heap; undersizing causes `OSDynLoad_Acquire` OOM.
  - Stack sizes: explicitly raise `default_stack1_size` (e.g., `0x20000` = 128 KiB for Core 1 GX2/C++ call depth) and `exception_stack0/1/2_size` (`0x4000` = 16 KiB).
  - Permissions: include FS group `11` mask `0000000030BB3001` when SD-card telemetry/logging or external mod/save paths are required, alongside BSP/DK/USB/UHS groups.
- **`meta/meta.xml` & Meta Artwork:**
  - Declare `drc_use = 1`, `ext_dev_urcc = 1` (Wii U Pro Controller), `ext_dev_classic = 1`, and a generous `common_save_size` (e.g., `0x04000000` = 64 MiB for large Switch saves).
  - Generate compliant **uncompressed, bottom-left origin TGA 2.0** artwork (`iconTex.tga` 128x128, `bootTvTex.tga` 1280x720, `bootDrcTex.tga` 854x480, `bootLogoTex.tga`) with the mandatory 26-byte `TRUEVISION-XFILE.\0` footer, plus 48 kHz stereo big-endian PCM `bootSound.btsnd` and `bootMovie.h264`.

### 6.2 End-to-End Cryptographic Packaging & Verification (`pack_console.py`)

Never trust `NUSPacker` output blindly — silent key mismatches, corrupted `.h3` trees, or oversized FSTs only show up after copying gigabytes onto an SD card and watching WUP Installer fail on console. `tools/packaging/pack_console.py` enforces a hermetic build-and-verify pipeline:

1. **Sanitization & Error `157-9999` Pre-Flight Gates:**
   - Strip macOS junk (`.DS_Store`, `._*`) and reject symlinks anywhere in the staged title directory.
   - Assert `staged_file_count <= 256` (guaranteed by WRFX v2 `.pak` bundling).
2. **Key Handling & Packing:**
   - Read the Wii U Common Key directly from `otp.bin[0xE0:0xF0]` in memory; **never print, log, or embed keys** in scripts, build logs, or repositories.
   - Invoke `NUSPacker.jar` inside a private temporary directory.
3. **Post-Pack Error `157-9999` & FAT32 Gates:**
   - Assert `00000000.app` (the encrypted FST) is `<= 32,768` bytes (`32 KiB`).
   - Assert **every** `.app` file is strictly `< 4 GiB` (`4,294,967,295` bytes) for FAT32 SD compatibility (see Section 6.4).
4. **Independent Full-Tree Cryptographic Verification:**
   Decrypt the produced WUP package from scratch using `cryptography` (or `openssl`) AES-128-CBC (`-nopad`):
   - Validate `title.tmd` Title ID (`[0x18C:0x194]`) and `title_version` (`+0x1DC`) against `app.xml`.
   - Decrypt the Title Key from `title.tik[0x1BF:0x1CF]` using `CommonKey` and IV = `title_id || 0x00*8`.
   - Verify `TMD` content-info SHA-256 (`tmd[0x204:0xB04] == tmd[0x1E4:0x204]`) and every content-record group SHA-256.
   - For every hashed `.app` content + `.h3` sidecar:
     - Verify `SHA-1(.h3)` against the TMD content record hash.
     - For every `0x10000`-byte (`64 KiB`) block (`0x400`-byte encrypted hash block + `0xFC00` payload, or full-block AES-CBC): decrypt the `0x400` hash table (`hashes[1] ^= index & 0xFF`), decrypt the data block using `IV = hashes[h0pos : h0pos + 16]`, and verify all four levels of the hash tree:
       - **`H0`:** `SHA-1(data) == hashes[h0pos : h0pos + 20]`
       - **`H1`:** `SHA-1(hashes[0x000:0x140]) == hashes[h1pos : h1pos + 20]`
       - **`H2`:** `SHA-1(hashes[0x140:0x280]) == hashes[h2pos : h2pos + 20]`
       - **`H3`:** `SHA-1(hashes[0x280:0x3C0]) == h3[h3pos : h3pos + 20]`
   - Decrypt `00000000.app`, assert magic `b"FST\x00"` (proves the Common Key is authentic), walk the decrypted FST tree, and verify **every single packaged file byte-for-byte** against the staged source tree.

### 6.3 ProcUI & HOME Menu Lifecycle

Cafe OS expects every foreground title to service `ProcUI` continuously. Failing to pump `ProcUI` during long operations causes the Wii U to freeze when the user presses HOME or Power; failing to release MEM1 or the Foreground Bucket causes a black-screen deadlock when returning to the Wii U Menu.

Implement a three-phase `ProcUI` discipline (`runtime/core/main_wiiu.c`):

1. **Cold-Boot Pumping:** Pump `ProcUIProcessMessages(TRUE)` between every multi-second initialization stage (RPL `OSDynLoad_Acquire` loop, NSO loading, GX2/shader PAK init). If `PROCUI_STATUS_EXITING` arrives during boot, abort startup cleanly without initializing remaining subsystems.
2. **Foreground Release / Reacquire Callbacks:**
   - On **`PROCUI_MESSAGE_RELEASE_FOREGROUND`** (`ProcUIRegisterCallback`):
     1. Pause guest worker threads and drain the Core 1 GX2 queue.
     2. Unbind and destroy all GX2 scan buffers in the **Foreground Bucket** (`MEM_BASE_HEAP_FG`) and all render targets in **MEM1** (`MEM_BASE_HEAP_MEM1`).
     3. Shut down/release active `nn_nfp` (GamePad NFC) detection handles and silence AX voices.
     4. Call `GX2DrawDone()` and `ProcUIDrawDoneRelease()`.
   - On **`PROCUI_MESSAGE_ACQUIRE_FOREGROUND`**:
     1. Reacquire `MEM_BASE_HEAP_MEM1` and `MEM_BASE_HEAP_FG`, reallocate TV/DRC scan buffers and MEM1 render targets, and resume guest threads.
3. **Deterministic Exit Sequence:**
   When `ProcUIProcessMessages(TRUE)` returns `PROCUI_STATUS_EXITING`:
   1. Release MEM1 and Foreground Bucket buffers *before* stopping the Core 1 GX2 owner loop.
   2. Join audio/I/O/guest threads and flush async SD log ring buffers.
   3. Call `SYSRelaunchTitle(0, NULL)` if returning to HBL/Menu as required, call `ProcUIShutdown()`, and terminate atomically with `_Exit(0)`.

### 6.4 FAT32 4 GiB `.app` Chunking

Retail Wii U SD cards used with Aroma, WUP Installer GX2, and NUSspli are formatted **FAT32**, which enforces a hard **`4,294,967,295`-byte (4 GiB - 1)** single-file size limit. Furthermore, Cafe OS `FS` / WFS 32-bit `fseek` operations break above **`2047 MiB`** (`0x7FFF_FFFF` signed 32-bit byte offset).

Because `NUSPacker` bundles content files into `.app` containers whose encrypted size grows slightly due to `H0`–`H2` hash headers (`0x400` bytes per `0xFC00` payload, ~1.6% overhead), an unsplit 4+ GiB RomFS archive will either exceed `2047 MiB` at runtime or fail to copy onto an SD card altogether.

**Standard Rule:** Cap every WRFX v2 `.pak` shard at **`<= 1600 MiB`** (`repack_fast_romfs.py`). With `<= 1600 MiB` per `.pak`:
- Every `.pak` stays safely under the `2047 MiB` signed 32-bit `FSReadFileWithPos` / `fseek` boundary.
- Every resulting `.app` generated by `NUSPacker` stays well below FAT32's `4 GiB` limit (enforced automatically by `pack_console.py` before shipping).
- Up to 16 `.pak` shards comfortably accommodate up to `~25 GiB` of game data while keeping the WUP FST tiny (`< 10 KiB`).

---

## 7. Production Verification Checklist

Run every gate below before deploying a build to retail Wii U hardware:

| Gate | Tool / Check | Failure Mode Prevented |
| :--- | :--- | :--- |
| **Memory Budget Math** | `python3 tools/gen_memory_budget.py --verify` | Silent OOM in CJK/Cyrillic locales or retail 4 MiB arena step-downs. |
| **Vtable / Indirect Coverage** | `python3 tools/verify_vtable_coverage.py` | Late-game `BLR` dispatch crashes, unsorted tables, stale staged `.rpl`s. |
| **RPL `.text` & L2 Bounds** | `rpl_pack.py --max-text-mib 24` + `.text.hot <= 1.35 MiB` | PPC32 branch-range link failures and Core 1 2 MiB L2 cache thrashing. |
| **Relocation Stripping** | `python3 tools/recomp/strip_rpl_none_relocs.py` | ~64 MiB `OSDynLoad` temp-RAM waste and slow cold boots. |
| **Hybrid `TXBC` & `cos.xml <= 36–40 MiB`** | `16 KiB` chunked `4 KiB` `TXBC` cache (`bc_pack.py`) + `verify_binary_contracts.py --max-codesize-mib 40` | Cold-VM LRU thrashing (`527 → 1.56 miss/f` fix), `dl_tail` fragmentation, and retail `856 MiB` MEM2 Code Area exhaustion. |
| **Prefix-Hole, VPool, `MSF \| B` & `dlmalloc` Guards** | Exclude NSO prefix-hole host slabs from `ptr_in_guest_arena()`; `VPOOL_SIZE >= 640 KiB`; budget `ActorInstanceHeap` vs `BancModule` above `MSF \| B`; gate spills on `wiiu_mem2_dl_free_bytes()` | Misclassified GX2 host-slab frees, ASLR/shmem collisions, sub-heap fragmentation cliffs, and raw `dlmalloc` starvation OOM storms. |
| **0-ULP HLE Parity** | Host unit test suite + `-ffp-contract=off` | Physics/audio/animation drift between Switch AArch64 and Wii U PPC32. |
| **Error `157-9999` & FAT32** | `staged_files <= 256`, `00000000.app <= 32 KiB`, `max(.app) < 4 GiB` | WUP Installer rejection and FAT32 SD copy failures. |
| **Full Crypto Verification** | `python3 tools/packaging/pack_console.py` (AES-CBC + TMD + H0–H3 + FST) | Corrupt title installs, wrong Common Key, or truncated content blocks. |
| **Console Lifecycle** | HOME Menu suspend/resume during boot, title, and heavy gameplay | MEM1/Foreground Bucket leaks, NFC hangs, or shutdown freezes. |
