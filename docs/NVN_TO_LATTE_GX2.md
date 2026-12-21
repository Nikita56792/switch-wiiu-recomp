# Translating Nintendo Switch NVN (Maxwell) to Wii U GX2 (Latte / R700)

This guide is a production engineering reference distilled from `acnh-wiiu-recomp` (**`Wave W.10.5-safe`**) and `totk-wiiu-recomp` (**Active WIP — Retail `856 MiB` `10/10` Twin Gates PASS**, **22,430 / 22,430 audited 3D shaders**) for translating a modern Nintendo Switch **NVN** (NVIDIA Tegra X1 / Maxwell GM20B) graphics workload onto Nintendo Wii U **GX2** (AMD Latte / TeraScale 2 R700) running on a Big-Endian 3-core Espresso PowerPC 750CL CPU.

Every architectural choice, invariant, and workaround documented here reflects real hardware failures encountered and resolved on retail Wii U silicon and Cemu 2.6.

---

## 1. Architectural Translation: Switch NVN (Maxwell) to Wii U GX2 (Latte)

### 1.1 Hardware Impedance Mismatch

| Subsystem | Nintendo Switch (Tegra X1 / NVN) | Nintendo Wii U (Espresso + Latte / GX2) | Translation Impact |
| :--- | :--- | :--- | :--- |
| **CPU ISA & Endianness** | ARM64 (AArch64), Little-Endian | PowerPC 750CL (3 cores @ 1.243 GHz), Big-Endian | Guest vertex/index/uniform memory is LE; GPU reads BE unless per-resource `ENDIAN_SWAP` or explicit byte-swapping is configured. |
| **GPU Architecture** | Maxwell GM20B, unified shaders, bindless texture handles, SSBOs, compute | AMD TeraScale 2 (R600/R700 @ 550 MHz, 320 ALU, 16 TMU), VLIW5, bound descriptors, no native compute/SSBO | Offline shader translation + static R600 auditing; dynamic cbufs/GMem routed through `RGBA32UI` 2D textures; compute emulated or CPU-offloaded. |
| **Memory Topology** | 4 GiB unified LPDDR4 (CPU/GPU coherent) | 32 MiB **MEM1** eDRAM (fast RT/depth), ~844–855 MiB usable **MEM2** DDR3 (retail), ~29.7 MiB **Foreground Bucket** (reclaimed on HOME) | Explicit placement policy, RT pooling, Foreground Bucket eviction/relocation across ProcUI suspend/resume, and manual CPU/GPU cache coherency. |
| **Command Submission** | Multi-threaded command buffer recording (`NVNcommandBuffer`) + asynchronous queue submit | Single-threaded PM4 command ring owned by the `gx2.rpl` context (`GX2Init` thread) | Guest threads record portable NVN command lists; a dedicated **Core 0 GX2 Owner Thread** replays them into GX2 PM4 packets. |
| **Display & Scanout** | 720p handheld / 1080p docked, sRGB swapchain | 1280×720 TV + 854×480 DRC GamePad, UNORM scanbuffers with HW display scaler | 576p (1024×576) render canvas + 3D-only DRS + `GX2SetTVScale(1280, 720)` + `SRGB -> UNORM` descriptor normalization. |

### 1.2 Command Buffer Recording & Core 0 Owner-Thread Replay

Wii U's `gx2.rpl` driver maintains non-reentrant thread-local and global PM4 ring state. Calling `GX2*` APIs from arbitrary game worker threads causes silent command-stream corruption, torn register state, or GPU hangs.

To decouple multi-threaded Switch rendering (e.g., `ActorMultiCalc`, `ModelScene`, `Layer3D`, `DepthShadow` across Cores 1 and 2) from Latte's single-owner PM4 stream:

1. **Lock-Free Guest Recording**: Any guest core can record into an `NVNcommandBuffer` as a compact bytecode stream containing draws, state binds, barriers, copies, and descriptor references without touching `gx2.rpl`.
2. **Dedicated Core 0 Owner Thread (`AcnhGx2Owner`)**: `GX2Init` runs once on a pinned Core 0 thread (`g_gx2.owner_thread`). All PM4 packet generation, surface copies, shader binds, texture allocations, timestamp waits, and `GX2SwapScanBuffers` calls execute exclusively on this thread.
3. **Dual Producer-Consumer Queues**:
   - **Descriptor Ring (`s_desc_ring`)**: A bounded power-of-two ring buffer (`OSFastMutex`-protected producer tail `s_desc_write`, owner consumer cursor `s_desc_read`) for high-frequency, non-blocking metadata updates (texture/sampler pool registrations, view updates).
   - **Main GX2 FIFO (`s_fifo`, `GX2_FIFO_CAP`)**: Carries coarse jobs (`GX2_JOB_BATCH`, `GX2_JOB_SYNC_FN`, `GX2_JOB_EVICT_TEX_RANGE`, `GX2_JOB_DESTROY_*`, `GX2_JOB_DESC_SYNC`, `GX2_JOB_FENCE`, `GX2_JOB_FLUSH`).

```text
  Core 1 / Core 2 (Guest Game & Render Workers)
       │
       ├──► Record NVNcommandBuffer (CPU-only bytecode)
       ├──► Enqueue descriptor mutations ──► s_desc_ring [s_desc_write]
       └──► Submit batch / fence / destroy ──► s_fifo (captures desc_tail snapshot!)
                                                    │
                                                    ▼
  Core 0 (AcnhGx2Owner — Exclusive gx2.rpl Thread)
       │
       ├──► 1. gx2_drain_desc_ops_to(job.desc_tail)  // Exact causal ordering
       ├──► 2. Replay NVN bytecode ──► Latte GX2 PM4 commands
       ├──► 3. Coalesced DCStoreRange/dcbst + PPC `sync` before Draw/Flush
       └──► 4. GX2Flush() + bounded timestamp tracking & deferred-free reaping
```

### 1.3 Descriptor & FIFO Lifetime Safety

Asynchronous replay introduces two subtle use-after-free (UAF) and ordering hazards that must be structurally eliminated:

1. **Causal Descriptor Ordering (`desc_tail` Snapshotting)**:
   When a producer thread pushes a job onto `s_fifo` via `fifo_publish_tail_locked()`, it atomically captures the current `desc_ring_write_tail()` into the FIFO slot. Before the Core 0 owner thread replays a `GX2_JOB_BATCH` or runs a `GX2_JOB_SYNC_FN`, it unconditionally drains `s_desc_ring` up to that exact `desc_tail` (`gx2_drain_desc_ops_to`). This guarantees every texture handle, sampler slot, and descriptor update visible before `nvnQueueSubmitCommands` is materialized before the first draw references it, without taking the main RPC lock per descriptor write.
2. **Command Buffer & Resource Lifetime Across In-Flight Batches**:
   - At submission time, `nvn_cmdbuf_on_submit(handles, count, batch_seq)` records the active submission sequence on every submitted (and nested) command buffer so guest code cannot reset or free command memory still queued for Core 0 replay.
   - Destroying a texture backend (`gx2_destroy_tex_backend_on_owner`), sampler backend, or shader program (`gx2_shaders_forget_program` + `gx2_replay_forget_program`) never frees GPU-referenced allocations directly from a guest thread. Destruction is routed onto `s_fifo`, executed in FIFO order on Core 0, and surface memory is held in the deferred-free ring until `GX2GetRetiredTimeStamp() >= retire_ts`.
   - Synchronous RPC calls (`gx2_exec_on_owner`) block the caller on `rpc_done_cv` until Core 0 finishes, ensuring stack-allocated argument structs remain valid for the entire callback lifetime (and abort cleanly on `rpc_shutdown` or ProcUI foreground release).
   - **Verification**: Run the production `gx2_device.c` state machine directly on host pthreads under ThreadSanitizer, AddressSanitizer, and UndefinedBehaviorSanitizer (`test_gx2_fifo_desc_uaf.c`) to stress concurrent batch submission, descriptor ring wraparound, fence eviction, and ProcUI release races.

### 1.4 Raw-LE VBO/IBO Vertex Caching in the Foreground Bucket

Guest Switch vertex and index buffers reside in Little-Endian guest memory. Naively byte-swapping every vertex stream on Espresso's CPU per draw call burns milliseconds of Core 0 time and thrashes DDR3 bandwidth. Instead, exploit Latte's hardware vertex/index endianness conversion together with a Foreground Bucket (`MEM_BASE_HEAP_FG`) cache:

- **Hardware-Assisted Raw-LE Streaming**:
  - When generating a `GX2FetchShader` (`gx2_fetch_shader_get_ex`), precompute per-stream `StreamSwapInfo` (`VboSwapField` runs, sized with **`VBO_SWAP_FIELDS_MAX = 16`** to cover complex open-world multi-attribute vertex declarations without overflow) once per `FetchCacheEntry`. Formats supported directly by Latte's hardware endian swap (`ENDIAN_SWAP_8_IN_16`, `ENDIAN_SWAP_8_IN_32`, or 8-bit `ENDIAN_SWAP_NONE`) can be uploaded as raw LE bytes without CPU byte-swapping.
  - Only mixed-width or non-native packed formats fall back to precomputed field-level swap passes.
- **Foreground Bucket (`~29.7 MiB`) Placement & Pressure Scaling**:
  - Static and semi-static vertex/index buffers (`>= 1024 B`) are cached in the Foreground Bucket (keeping MEM2 free for textures, shaders, and audio) with dynamic budget scaling:
    - **VBO Cache**: `5.0 MiB` (`RAW_LE_VBO_CACHE_MAX_BYTES`) when MEM2 headroom is healthy, stepping down smoothly to `2.0 MiB` (`LOW`), `1.0 MiB` (`FLOOR`), and `512 KiB` (`MOVIE`) during H.264 movie playback drains so OOM is impossible.
    - **IBO Cache**: `512 KiB` (`RAW_LE_IBO_CACHE_MAX_BYTES`).
  - **L1 Direct-Mapped Fast Path**: A 32-slot direct-mapped hit cache sits in front of the main Raw-LE hash table for `O(1)` lookup of recurring mesh bindings within a frame.
  - **Dynamic-Churn Ban Ring (`RawLeDynEntry`, 128 entries)**: Per-frame streaming/skinning VBOs whose contents mutate repeatedly are recorded in a 128-entry ring with an `expire_frame`. Banned ranges bypass the persistent VBO cache and stream directly through the transient per-frame UBO/vertex ring buffer, preventing cache thrashing and unnecessary FG allocations.
  - Because Cafe OS reclaims the entire Foreground Bucket on HOME suspend, `gx2_replay_release_fg_on_owner()` discards all FG-backed VBO/IBO cache entries cleanly on release (they are 100% reconstructible from guest RAM on resume).

---

## 2. Offline Maxwell → GLSL → CafeGLSL → Latte R600 Shader Pipeline

Wii U has no JIT shader compiler suitable for translating thousands of Maxwell binaries at runtime without massive stutters and MEM2 exhaustion. The entire shader corpus is therefore translated, compiled, statically audited, patched, and packed offline.

### 2.1 End-to-End Pipeline Architecture

```text
  Switch RomFS (.szs / .zs / BNSH / NVN binaries)
       │
       ▼  1. maxwell_cli.c (Native C scanner & translator)
       │     • Decompresses Yaz0, extracts NVN Maxwell code + CB1 compiler constants
       │     • Computes FNV-1a 64-bit code hash (matches runtime shader_code_hash)
       │     • Translates Maxwell SASS → GLSL 420 + JSON reflection metadata
       │
       ▼  2. maxwell_to_latte.py (Parallel orchestrator & GLSL legalizer)
       │     • Synthesizes render-state variants (flip_y, depth_minus_one, flip_x, rscale)
       │     • Remaps Maxwell cbuf slots (0..17) → sequential GX2 UBOs or RGBA32UI 2D textures
       │     • Eliminates unsupported constructs (int64, SSBOs, dynamic UBO indexing, ELSE)
       │     • Invokes CafeGLSL (`glslcompiler`) → raw GFD (.gsh) binaries
       │
       ▼  3. r600_audit.py (Static R600/R700 hardware verifier & binary auto-patcher)
       │     • Disassembles & inspects raw R700 control-flow, ALU, TEX, VTX microcode
       │     • Fails build on hardware-hanging patterns; auto-patches register/ABI bugs
       │
       ├──► 4a. wiiu_shaders.pak ('WSPK', Big-Endian sorted directory + 64B-aligned .gsh)
       └──► 4b. pack_cb1.py → wiiu_shader_cb1.bin ('WCB1', sorted compiler-constant sidecar)
```

In production across `acnh-wiiu-recomp` (**7,459 VS/FS shader pairs**, 5,106 CB1 blocks) and `totk-wiiu-recomp` (**22,430 / 22,430 audited 3D shaders**, **0 `r600_audit.py` errors across 22,740 packed entries**), this pipeline achieves 100% static audit compliance.

### 2.2 Static R600/R700 Verification, Shader Correctness & Auto-Patching Rules (`maxwell_to_latte.py` & `r600_audit.py`)

CafeGLSL targets the official Wii U GPU compiler, but translated Maxwell GLSL routinely triggers subtle TeraScale 2 microcode hazards and HDR/MRT semantic bugs that execute fine in emulators yet corrupt visuals or hard-hang real Latte silicon (or vice versa). `maxwell_to_latte.py` and `r600_audit.py` enforce the following build-time transformations and gates on every `.gsh` binary:

1. **Zero Constant-Buffer `VFETCH` on `RID:128..159` (Real Latte Hang Prevention)**:
   - Regex check: `\bVFETCH\b.*\bRID:(?:12[89]|1[345]\d)\b`.
   - When a GLSL uniform block is dynamically indexed (or exceeds R700 KCache limits), CafeGLSL emits vertex-fetch instructions targeting constant-buffer resource IDs `128..159`, which reliably hangs retail Wii U hardware.
   - **Fix**: `maxwell_to_latte.py` detects dynamic-indexed cbufs and Maxwell Global Memory (`GMem`) buffers and lowers provably static FS `GMem` loads directly to a compile-time KCache `FsGMem` UBO (`fs_cbuf_map[17]`, consuming **0 texture units**), while promoting remaining dynamic cbufs/GMem to `GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32` 2D textures (`256×16` for cbufs, `256×256` for GMem) fetched via `texelFetch()`. In `ShaderPakEntry`, bit 7 (`SHADER_PAK_BIND_TEX_FLAG = 0x80`) in `vs_cbuf_map`, `fs_cbuf_map`, or `vs_gmem_bind` instructs the runtime to bind the buffer as a 2D texture at slot `val & 0x7F` instead of a GX2 UBO.
2. **HDR Output Sanitization (`NEW_CLAMP`) & Static Integer Provenance (`int_regs`)**:
   - **`NEW_CLAMP` (`_latte_sanitize_c0`):** Always sanitize floating-point HDR/G-buffer outputs with `(x == x) ? clamp(x, -65000.0, 65000.0) : 0.0` rather than a `SETGT_DX10`-style threshold test that zeroes any channel with `|x| > 65000`. Zeroing overflowing channels causes severe single-channel color blowouts (for example, bright orange torchlight turning neon cyan `#50FFFF` when `R` exceeds `65000` and collapses to `0` while `G`/`B` survive). Clamping preserves bright hues while scrubbing `NaN` (`x != x`) cleanly to `0.0`.
   - **Static Integer `as_f(rN)` Provenance Bypass (`int_regs`) + Tightened `has_color_write`/`has_mrt_write`:** Fragment shaders writing MRT outputs (`c0..c7`) often pack integer IDs, masks, or half-float bit patterns through `as_f(rN)` registers. Running `_latte_sanitize_c0` on integer/bit-packed channels flushes small integers (`1..0x007FFFFF`) to `0` under FTZ and clamps bitmasks `>= 0x477DE800`. `prune_latte_nan_guards_in_body()` tracks MAY-be-integer provenance (`int_regs`) across CFG joins (joining by union on `if`/`else` and preserving updates across lowered `if (pc == N)` cases) and skips `_latte_sanitize_c0` on proven integer/bit-packed outputs while tightening `has_color_write` (`c[0-7][0-3]`) and `has_mrt_write` (`c[1-7][0-3]`) so 3D MRT passes are never misclassified as 2D UI shaders.
3. **Latte Sampler Dimension Lowerings & 16-TMU Overflow Protection (`_lower_latte_sampler_dims`)**:
   - Latte GX2 lacks native hardware equivalents for several Maxwell sampler dimensions. `maxwell_to_latte.py` lowers them 1:1 with `gx2_textures.c` (after DRS `uvs()` analysis so promoted textures are never mistaken for DRS-scaled 2D RTs):
     - `samplerCubeArray[Shadow]` → `samplerCube[Shadow]` (drops 4th array-layer component, synthesizes `ivec3(textureSize(...), 1)`).
     - `sampler2DMS` / `isampler2DMS` / `usampler2DMS` → `sampler2D` / `isampler2D` / `usampler2D` (resolved 1× LOD 0 `texelFetch`).
     - `sampler1D[Shadow]` → `sampler2D[Shadow]` (promoted to `N×1` 2D texture sampled at `v = 0.5`).
   - Enforces GX2's 16-TMU ceiling (`SHADER_PAK_MAX_TEX == 16`), reserving slots for dynamic-cbuf textures first and prioritizing cubemaps and deferred lighting prepass samplers over secondary `sampler2D` slots if a shader exceeds 16 samplers.
4. **Zero `ELSE`, CF Stack Scalarization, `CEMU_UNSUPPORTED_OP2` & Control-Flow Limits**:
   - `scalarize_cf_stacks()` rewrites Maxwell `ssy`/`pbk`/`pcnt` arrays into branchless `uvec4` shift registers, eliminating R600 ALU `dst_rel == 1` (`MOVA_INT` + relative GPR writes) that crash Cemu 2.6 when combined with `TEX_RESINFO`/`TEX_SET_CUBEMAP_INDEX`.
   - `_sanitize_cemu_uint_pred_cmps()` rewrites unsigned `<`/`<=`/`>`/`>=` predicate comparisons via the exact bijection `int(u ^ 0x80000000u)` so CafeGLSL never emits Cemu-unsupported R600 ALU OP2 `PRED_SETGT_UINT` (`0x1E`) or `PRED_SETGE_UINT` (`0x1F`), verified statically by `r600_audit.py`'s `CEMU_UNSUPPORTED_OP2` scanner.
   - `_transform_lmem_for_r600()` packs `uint lmem[256]` into 4-wide `uvec4 lmem[64..16]` on register-allocation / `MEM_SCRATCH` pressure.
   - Hard limits enforced both offline and at runtime (`L7`): combined `VS GPR + PS GPR <= 248`, CF stack depth `<= 256`, and verified active `CF_ALU` KCache banks.
5. **GFD (`Gfx2` / `BLK{`) Register & Microcode Auto-Patches**:
   - **MRT `cb_shader_control` (`0x2823C`) vs `cb_shader_mask`**: Auto-patched whenever a fragment shader writes `>= 2` render targets so every exported color target bit is enabled in the Latte Color Block.
   - **SPI VS/PS Interface Alignment**: Enforces `num_spi_vs_out_id <= 10` matching `ceil(n_exports / 4)`, matches `num_spi_ps_input_cntl` to `spi_ps_in_control_0 & 0x3F`, aligns `noperspective` VS/PS varyings, and patches `FRONT_FACE_ENA` interpolation control slots to `0x780`.
   - **TEX Clause Mask Sanitization**: Patches `TEX_SAMPLE*` instructions with `SRC_SEL == 7` (`SQ_SEL_MASK`) to `0` (`SQ_SEL_X`), preserves `TEX_GATHER4` when `--allow-gather4` is set for native hardware shaders, and repairs `TEX_SAMPLE_C_L` coordinate swizzles that corrupt shadow sampling on real hardware.
   - **`EXP` / `EXP_DONE` Burst Expansion (`expand_r600_exp_burst`)**: Expands R600 export instructions with `BURST_COUNT > 0` into individual `burst=0` exports, inserts a `CF_NOP` after `EOP` if needed to preserve 16-byte (2-qword) clause alignment, and relocates all ALU/TEX/VTX clause addresses and CF branch targets (`0x04..0x12`). This produces 100% identical behavior on real Latte while fixing Cemu's `LatteDecompiler` omitting tail export slots on macOS/MoltenVK.
   - Every patched entry sets `SHADER_PAK_FLAG_R600_PATCHED (1 << 7)` so the runtime validator refuses unverified binaries.

### 2.3 Compiler-Constant Sidecar Packing (`pack_cb1.py` → `wiiu_shader_cb1.bin`)

Maxwell shaders frequently embed immutable constant pools (hardware cbuf slot 1 / `CB1`) appended directly after the SASS bytecode inside the Switch archive. Rather than parsing Switch archives at runtime or duplicating constants across shader pairs:

- `pack_cb1.py` deduplicates all raw `CB1` blocks by 64-bit FNV-1a shader hash into a compact Big-Endian binary (`WCB1` v1):
  - `Wcb1Header` (16 B): `magic ('WCB1')`, `version (1)`, `count`, `data_bytes`.
  - Sorted `Wcb1Entry[]` (16 B each): `(uint64_t hash, uint32_t data_off, uint32_t raw_size)`.
  - Concatenated 4-byte-aligned raw constant payload.
- At startup (`gx2_shaders.c`), the runtime loads the sidecar once, repacks each non-empty constant block to `256 B` alignment (`GX2_UNIFORM_BLOCK_ALIGNMENT`) inside a single contiguous MEM2 allocation, and executes one `GX2Invalidate(CPU | UNIFORM_BLOCK)` across the entire buffer.
- Runtime lookups (`gx2_shader_cb1_lookup`) binary-search `s_cb1_entries` and return a direct **zero-copy** GPU-ready pointer for `GX2Set*UniformBlock`.

### 2.4 Streaming `wiiu_shaders.pak` (`<= 64 KiB` Load Footprint)

Loading a multi-megabyte shader archive monolithically into MEM2 wastes scarce console RAM and triggers heap fragmentation during boot.

- **Binary Format (`shader_pak.h`, `WSPK` v1, all Big-Endian)**:
  - Fixed 32-byte `ShaderPakHeader` (`magic='WSPK'`, `version=1`, `entry_count`, `entry_size=160`, `data_offset`, `total_size`).
  - Sorted array of 160-byte `ShaderPakEntry` records indexed by `(vs_hash, fs_hash, key_flags)` containing full reflection (`vs_attr_mask`, `vs_cbuf_mask`, `fs_cbuf_mask`, `fs_omap_target`, `vs_cbuf_map[18]`, `fs_cbuf_map[18]`, `vs_tex_map[16]`, `fs_tex_map[16]`, `fs_tex_handle_off[16]`, `vs_rscale_bind_plus1`, `vs_tex_slot_plus1[3]`, GPR/stack telemetry, and 64-byte-aligned `gsh_offset`/`gsh_size`).
- **Bounded `<= 64 KiB` Streaming Loader**:
  - On Wii U, `gx2_shaders.c` opens `wiiu_shaders.pak` via a dedicated Cafe OS `FSClient` (`PakFsReader`) backed by a single 64-byte-aligned **`PAK_FS_BOUNCE_SIZE = 65536` (64 KiB)** DMA bounce buffer and a **`PAK_GSH_SCRATCH_SIZE = 65536` (64 KiB)** GFD unpack scratch buffer.
  - At init, the directory table is streamed in `<= 64 KiB` chunks (`chunk_cap = 65536 / 160 = 409` entries per read) directly into the compact `s_pak_slots` metadata array—avoiding a ~1.28 MiB temporary file-read spike at startup.
  - Individual `.gsh` microcode blobs are demand-loaded on first draw match into the 64 KiB scratch buffer, parsed into aligned `GX2VertexShader` / `GX2PixelShader` objects, and evicted by LRU (`evict_pak_slot` / `gx2_shader_trim_to`) whenever MEM2 pressure demands headroom.

### 2.5 `WUSH` 64 B Shader Stubs & `pctl` Control-Blob Collapse

For massive Switch titles with tens of thousands of shader stages inside guest `BNSH`/`BAHS` archives, retaining raw Maxwell SASS bytecode—or even the 256-byte `WUSH`/`HSUW` stubs emitted by [`assets/strip_maxwell_ucode.py`](../assets/strip_maxwell_ucode.py)—consumes precious retail `856 MiB` MEM2.

In `totk-wiiu-recomp`, offline shader compaction tightens these further:
- **64-byte `WUSH`/`HSUW` stubs:** Replace raw Maxwell shader code with compact **64 B** hash stubs retaining just the `"WUSH"`/`"HSUW"` markers, 64-bit FNV code hash, and original constant-buffer offset/size fields (zero runtime Maxwell bytecode in RAM).
- **WUSH-backed `pctl` collapse:** Deduplicate and collapse the ~2 KiB NVN control (`pctl`) blobs associated with WUSH-backed stages into a single shared dummy `pctl` per archive (referencing it via negative signed offsets inside `BAHS`, while preserving non-WUSH stages verbatim). Pair with offline **`Font.bfarc` CJK subsetting** to drop unused multi-megabyte glyph atlases from resident MEM2.

---

## 3. Cache Coherency & GPU Retirement on Real Latte vs Cemu

Coherency bugs are the #1 cause of visual corruption and crashes that pass completely undetected on Cemu yet fail immediately on retail Wii U hardware.

### 3.1 CPU→GPU Coherency: Real Latte (`DCStoreRange` / `dcbst` + `sync`) vs Cemu (`GX2Invalidate`)

On retail Wii U, Espresso's L1/L2 caches are **not** hardware-snooped by Latte's GPU memory controller. Conversely, Cemu runs on an x86/ARM host where PowerPC cache-management instructions (`dcbst`, `DCStoreRange`) are no-ops for host GPU texture/buffer mirrors; Cemu intercepts `GX2Invalidate` calls instead.

| Path | Real Wii U (Espresso PPC750CL + Latte) | Cemu 2.6 (Host Vulkan/OpenGL) |
| :--- | :--- | :--- |
| **Per-Draw Dynamic UBO / VBO / IBO / Tex2D Pools** | Zero-RFO streaming copy (`ppc_copy_zero_dcbst`: `dcbz` + 4×`lfd`/`stfd` + inline `dcbst` per 32-byte line) or `DCStoreRange(ptr, size)` on dirty ranges, setting `s_ring_dirty_sync = true`. Issue a **single PowerPC `sync`** immediately before the PM4 `Draw` or `GX2Flush`. Zero per-draw `GX2Invalidate` cross-RPL overhead! | Must call `GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE / CPU_UNIFORM_BLOCK / CPU_ATTRIBUTE_BUFFER, ptr, sz)` on dirty slices so Cemu re-uploads its host shadow memory. |
| **Forbidden Primitives** | **Never** use `DCFlushRange` (evicts valid lines from L1/L2 unnecessarily, hurting subsequent reads) or bare `eieio` (does not guarantee store visibility to non-coherent DMA/GPU masters on 750CL). | Skipping `GX2Invalidate` leaves Cemu reading stale GPU textures/UBOs even if guest RAM is up to date. |

> **Rule of Thumb**: Gate the fast `dcbst`/`DCStoreRange` + deferred `sync` path strictly on real Wii U hardware detection (`g_gx2_is_real_wiiu`), while keeping `GX2Invalidate(CPU_*)` active on Cemu.
>
> **Real-Wii-U `CB|TEX` & `DB|TEX` Invalidation + ProcUI Foreground-Epoch Tracking:** Whenever a shader samples a texture that was recently rendered as a color or depth target, real Latte silicon requires paired **`GX2Invalidate(COLOR_BUFFER | TEXTURE)` (`CB|TEX`)** or **`GX2Invalidate(DEPTH_BUFFER | TEXTURE)` (`DB|TEX`)** barriers — invalidating `COLOR_BUFFER`/`DEPTH_BUFFER` alone without `TEXTURE` leaves stale L1/L2 texture-cache lines on real hardware. Pair this with a monotonic **ProcUI foreground-epoch counter** stamped onto resident MEM1/FG surface caches so any pending upload or descriptor cached before a HOME suspend/resume cycle is unambiguously detected and re-synced across foreground epochs.

### 3.2 Mandatory `GX2Invalidate(CB | DB)` Before `GX2Flush` on ProcUI HOME Release

During normal rendering, Latte defers flushing modified render-target tiles out of its internal Color Block (CB) and Depth Block (DB) caches until a subsequent shader reads them as a texture (`cb_inval_dirty` / `db_inval_dirty`).

When the user presses the **HOME** button (`ProcUI` foreground release), Cafe OS demands that the application release 100% of MEM1 and the Foreground Bucket. Before destroying MEM1, the runtime must CPU-`memcpy` persistent MEM1 render targets (e.g., UI canvases, custom-design textures) into MEM2.

**Critical Sequence in `gx2_fg_release_and_park_on_owner()`**:
```c
gx2_replay_end_active_pass();
gx2_tex_flush_pending_uploads();
gx2_flush_staged_cpu_to_gpu_hook();
GX2SetTVEnable(GX2_FALSE);
GX2SetDRCEnable(GX2_FALSE);

// MANDATORY: Flush all dirty Latte CB/DB cache tiles into MEM1/MEM2
// strictly BEFORE GX2Flush() + GPU idle wait!
GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_DEPTH_BUFFER, NULL, 0);
GX2Flush();
OSTime sub = GX2GetLastSubmittedTimeStamp();
gx2_note_flush_on_owner(sub);
if (sub > 0) {
    (void)gx2_wait_timestamp_bounded((uint64_t)sub, 250000000ull, GX2_WAIT_SITE_DRAIN_COMPLETE);
}
```
If `GX2Invalidate(COLOR_BUFFER | DEPTH_BUFFER)` is omitted (or placed *after* `GX2Flush`), Latte retires the frame while the most recent rendered tiles still sit unflushed in CB/DB caches—causing the subsequent CPU `memcpy` out of MEM1 to copy stale or black checkerboard tiles. After waiting for GPU idle, the CPU also calls `wiiu_dcache_invalidate(old_img, sz)` before reading MEM1 so Espresso's CPU cache does not serve pre-GPU bytes.

### 3.3 GPU Timestamp Retirement & Preventing Cascading Over-Eviction on OOM

Every GPU surface allocation carries a retirement timestamp (`retire_ts`) corresponding to the last PM4 submission that referenced it. Normally, freeing a texture or render target pushes its backing pointer onto `s_deferred_free` (4,096-entry ring) or `s_rt_recycle` so the allocator never stalls the GPU mid-frame.

**The Cascading Over-Eviction Bug**:
Suppose an OOM rescue path (`gx2_tex_reclaim_mem2_for_alloc_ex` or MEM1 RT fallback) loops over idle surfaces to reclaim `N` bytes, calling a helper that enqueues evicted pointers onto `s_deferred_free` instead of freeing them synchronously. Because `s_deferred_free` is only reaped later, **the heap reports 0 newly freed bytes on the next loop iteration**. The OOM loop assumes it hasn't freed enough memory and keeps evicting live, hot textures and RTs—wiping the entire cache and causing massive reload stutters or secondary OOMs.

**Production Rule**:
1. On any MEM1 or MEM2 allocation miss, **first reap all already-retired entries** (`r->retire_ts <= GX2GetRetiredTimeStamp()`) from `s_rt_recycle` and `s_deferred_free` directly back to `wiiu_mem1_free` / `wiiu_mem2_free` (**zero GPU stall**).
2. When evicting idle surfaces during OOM reclamation, **synchronously free** any evicted surface whose `retire_ts <= retired` immediately, and stop the eviction loop as soon as `mem_has_room(need_contig, need_total, align)` succeeds. Only unretired (`retire_ts > retired`) victims require deferring or a bounded GPU drain.

### 3.4 Mid-Draw Lazy Tier Allocation: Avoiding `gx2_shader_trim_to(0)` UAF

Dynamic UBO-as-texture pools (used to eliminate `VFETCH RID:128..159`) use tiered slab pools (`TEX2D_TIER_XS`, `TEX2D_TIER_XS_EXT`, etc.) where overflow tiers are lazily allocated on demand inside `bind_stage_ubos_full()`—**in the middle of executing a draw call while `Gx2ShaderProg *sp` is live on the stack**.

**The Hidden Reentrancy Crash**:
Calling the general allocator `wiiu_mem2_alloc()` inside a mid-draw lazy init path can hit low MEM2 headroom and invoke `wiiu_mem2_alloc_emergency_reclaim()`. Emergency reclaim calls `gx2_shader_trim_to(0)` to free cached shader programs—**destroying the active `sp` currently being bound by the caller**, resulting in an immediate Use-After-Free / PowerPC Data Storage Interrupt (DSI) crash.

**Production Contract**:
- All mid-draw lazy pool allocations MUST call strictly non-reclaiming **`wiiu_mem2_movie_alloc(half_bytes, align)`** (allocates from `movie_slab` or raw default heap without ever invoking emergency reclaim callbacks).
- On `NULL`, the lazy initializer frees any partial half-buffer (`h == 1` cleanup), leaks `0` bytes, and returns `false` so the caller wraps cleanly onto the existing primary tier ring.
- **Retail `856 MiB` `dlmalloc` & prefix-hole safety:** Outside mid-draw paths, gate any optional raw `dlmalloc` texture/RT spill strictly on **`wiiu_mem2_dl_free_bytes()`** (excluding dedicated `stg`/`gpu`/`movie` slabs so aggregate free counts never mask default-heap starvation). Whenever permanent host slabs are placed in reclaimed NSO prefix holes, **exclude those exact ranges from `ptr_in_guest_arena()`** so GX2 eviction and deferred-free logic never misclassify host slab buffers as zero-copy guest arena memory.

---

## 4. Resolution Scaling, Anti-Aliasing & Scanout Optimization

Latte's 550 MHz TeraScale 2 core (16 TMUs, ~17 GB/s MEM2 DDR3 bandwidth vs fast 32 MiB MEM1 eDRAM) is primarily fill-rate and bandwidth constrained on complex Switch scenes. Achieving locked frame pacing with sharp visuals requires coordinating 3D-only DRS, single-pass FXAA, and zero-copy hardware scanout.

### 4.1 8-Step 3D-Only Dynamic Resolution Scaling (`56.25%–100%`)

Instead of scaling the entire framebuffer (which blurs 2D HUD elements and small UI text), DRS applies **exclusively to whitelisted 3D scene render targets** (e.g., `1024×576` HDR/color/depth and rscale-verified `512×288` half-res targets). Because the Switch engine tonemaps/composites 3D buffers into the full `1024×576` swapchain before drawing 2D UI, **all UI, dialogue, and menus remain crisp at full native resolution**.

All 8 steps are quantized to exact **64×36 Latte tile-aligned increments** on `1024×576` (and exact integer dimensions on `512×288` half-res RTs):

| Step | Scale | 3D Resolution (`1024×576` Base) | Half-Res (`512×288`) | Pixel Fill % | Operating Regime |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | `0.5625` | `576 × 324` (`9×64 × 9×36`) | `288 × 162` | `31.64%` | **Heavy Outdoor Emergency** (strictly gated: `>= 700` draws & GPU EMA `> 28.5 ms` ×6 frames) |
| `1` | `0.6250` | `640 × 360` (`10×64 × 10×36`) | `320 × 180` | `39.06%` | **Panic Floor** (`< 700` draws; lowest step that keeps FXAA active) |
| `2` | `0.6875` | `704 × 396` (`11×64 × 11×36`) | `352 × 198` | `47.27%` | **Outdoor Auto Floor** (`>= 600` draws) |
| `3` | `0.7500` | `768 × 432` (`12×64 × 12×36`) | `384 × 216` | `56.25%` | **Preemptive Outdoor Start** (`>= 800` draws) |
| `4` | `0.8125` | `832 × 468` (`13×64 × 13×36`) | `416 × 234` | `66.02%` | Intermediate outdoor / transition |
| `5` | `0.8750` | `896 × 504` (`14×64 × 14×36`) | `448 × 252` | `76.56%` | **Interior Auto Floor** (`< 600` draws: tents, houses, airport) |
| `6` | `0.9375` | `960 × 540` (`15×64 × 15×36`) | `480 × 270` | `87.89%` | Light 3D scenes |
| `7` | `1.0000` | `1024 × 576` (`16×64 × 16×36`) | `512 × 288` | `100.00%` | Menus, title screens, light scenes, Cemu default |

### 4.2 1-Pass Luma-FXAA 3.11 Console & DRS-Aware GPU Hysteresis

Contrast Adaptive Sharpening (CAS) amplifies staircased jaggies when 3D DRS drops below `100%`. Replacing CAS with a custom **branchless 1-pass Luma-FXAA 3.11 Console** shader (`gen_fxaa_present_gsh.py`, compiled via CafeGLSL and verified by `r600_audit.py`) eliminates edge shimmer while keeping UI text legible:

- **R700 Microcode Efficiency**: `nstack = 0` (zero CF stack pushes), strictly **2 TEX clauses** (5-tap luma neighborhood `M/NW/NE/SW/SE` + 4-tap `±0.5` inner / `±2.0` outer directional taps), ~`0.6 ms` TMU cost, and `0` extra MEM2 framebuffers (shares the exact `CasUbo` binding `0` and `sampler2D _MainTex` binding `0`).
- **Quality & Safety Guards**:
  - Clamps all sample coordinates to `[0, drsScale - 0.5 * rcpFrame]` so sub-100% DRS never bleeds unrendered border texels.
  - Dark contrast floor `max(0.0312, lumaMax * 0.125)` with `smoothstep(edgeThresh, edgeThresh * 1.5, lumaRange)` catches soft upscaled silhouettes without edge popping.
  - Branchless `[lumaMin, lumaMax]` guard (`step(lumaMin, lumaB) * step(lumaB, lumaMax)`) rejects wide outer blurs that would smudge 1px UI glyphs.
- **DRS-Aware Asymmetric Hysteresis** (strictly driven by GPU time—never inflated by CPU EMA):
  - **Hard DRS Floor (`0.625f`)**: Below `0.625f` (i.e. `0.5625f` emergency DRS), FXAA turns OFF immediately to reclaim TMU time.
  - **DRS `< 100%` (`0.625f..0.9375f`)**: Turns OFF after **4 consecutive frames `>= 28.5 ms`** (routing directly to zero-cost Direct HW Scanout); turns back ON after **30 consecutive frames `<= 24.5 ms`**.
  - **DRS `== 100%`**: Turns OFF after **4 consecutive frames `>= 23.0 ms`**; turns back ON after **30 consecutive frames `<= 20.0 ms`**.

### 4.3 Direct 576p Hardware Scanout & `SRGB -> UNORM` Normalization

Whenever the swapchain is a full `1024×576` RGBA8/SRGB surface and FXAA is OFF (or bypassed by config), the present path skips the fullscreen post-pass blit completely—saving ~`0.6–1.2 ms` of GPU time and eliminating a full-frame DDR3/MEM1 read-write round trip:

1. **Hardware Display Upscaling (`GX2SetTVScale`)**:
   Configure the TV color buffer at `1024×576` (`576p`, matching the exact 16:9 aspect ratio) while keeping the TV scanbuffer at `1280×720` (`720p`) and calling **`GX2SetTVScale(1280, 720)`**. Latte's display controller upscales `1024×576` to `1280×720` on TV (and downscales to `854×480` on GamePad DRC) in fixed-function hardware at zero shader cost.
   > **Gotcha**: `GX2SetTVScale(1280, 720)` must be called both during initial device setup **and re-applied on every ProcUI foreground re-acquire** (`fg_acq_owner`), or Cafe OS resets the display scale after returning from HOME.
2. **Mandatory `SRGB -> UNORM` Descriptor Normalization (`gx2_scanout_copy_cb`)**:
   Switch games typically render final display-referred sRGB bytes into an `SRGB_R8_G8_B8_A8` swapchain surface. However, both real Latte TV/DRC scanbuffers and Cemu's Vulkan host swapchain expect raw `UNORM` bytes during `GX2CopyColorBufferToScanBuffer`. Passing an `SRGB` descriptor causes double-gamma linearization or washed-out/crushed gamma discrepancies between real hardware and Cemu.
   ```c
   static inline void gx2_scanout_copy_cb(const GX2ColorBuffer *cb) {
       GX2ColorBuffer scan_cb = *cb;
       if (scan_cb.surface.format == GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8) {
           scan_cb.surface.format = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
           GX2InitColorBufferRegs(&scan_cb);
       }
       GX2CopyColorBufferToScanBuffer(&scan_cb, GX2_SCAN_TARGET_TV);
       if (g_gx2.drc_enabled) {
           GX2CopyColorBufferToScanBuffer(&scan_cb, GX2_SCAN_TARGET_DRC);
       }
   }
   ```
   Always restore `GX2ContextState`, `GX2_SHADER_MODE_UNIFORM_BLOCK`, and `HalfZ` cleanly around any present pass (FXAA or fallback CAS) on real hardware.

---

## 5. Texture & Render-Target Lifecycle

### 5.1 CPU-Painted Dynamic Canvases (`skip_lin_rt_flag` + `O(1)` `linear_hash`)

Switch games frequently allocate linear textures (`t->flags & 0x40`) inside CPU-writable memory pools (`pool_flags & 0x06`) for dynamic font atlases, UI icons, and CPU-painted canvases (such as custom pattern editors).

1. **Deferring RT Promotion (`skip_lin_rt_flag`)**:
   In `gx2_textures.c`, NVN flag `0x40` often overlaps with compressible/RT heuristics. Promoting CPU-writable linear textures eagerly to Render Targets wastes scarce MEM1/MEM2 RT pool space and breaks live CPU edit tracking. When `!alias_src_b && !for_rt && !is_depth && !is_compressed && !t->was_rt`, `(t->flags & 0x40) != 0`, no explicit RT flags (`0x01 | 0x08 | 0x200 | NVN_TEX_HOST_WINDOW`) are set, and the backing NVN pool is CPU-accessible (`pool_flags & 0x06`, not GPU-only `0x80`), set **`skip_lin_rt_flag = true`**. The texture stays a regular linear non-RT texture; if a later pass genuinely binds it as a color attachment, `gx2_tex_ensure_color_target()` promotes it cleanly on demand.
2. **`O(1)` Per-Backend Dirty Detection (`linear_hash`)**:
   Each `Gx2TexBackendAlloc` embeds `uint64_t linear_hash` and `bool linear_hash_valid` directly at fixed offset (zero hash-table lookups per bind). Whenever a CPU-writable linear texture is bound for sampling, the runtime computes a 4-way unrolled 16-byte/step hash over **every visible byte** of `[0, row_bytes) × height` (never row/word sub-sampling, because sparse glyph or brush edits easily fall between sampled offsets). If `h == alloc->linear_hash`, the upload is skipped in `O(1)`; otherwise the dirty bytes are re-uploaded and `linear_hash` is updated.

### 5.2 Persistent `was_gpu_owned` Across Eviction

Once the GPU renders to or copies into a texture (`tex_promote_gpu_owned`), its canonical pixel data lives on the GPU—not in guest CPU RAM. If memory pressure later evicts its `Gx2TexBackend` (or if it was previously allocated in the volatile Foreground Bucket), two invariants must hold:

1. **Promotion & Foreground Bucket Evacuation**: `tex_promote_gpu_owned(t, b)` sets `b->gpu_owned = true`, persistently stamps **`t->was_gpu_owned = true`** (and `t->was_rt = true` for RTs) on the guest `NvnTexture` descriptor, subtracts its MEM2 size from `s_tracked_nonrt_mem2_bytes` so eviction accounting never drifts, and immediately calls `relocate_fg_backend_to_mem2_ex()` if the surface currently lives in the Foreground Bucket.
2. **Survival Across Eviction/Rebind**: When an evicted `NvnTexture` is reconstructed on a future draw, `if (alias_src_b || t->was_gpu_owned) b->gpu_owned = true;` ensures the recreated backend never mistakenly reloads stale/uninitialized guest CPU bytes over GPU-owned state or re-enters the Foreground Bucket non-RT cache.

### 5.3 MEM1 → MEM2 Relocation Across ProcUI HOME Suspend/Resume

Because Cafe OS reclaims 100% of MEM1 and the Foreground Bucket whenever the user opens the **HOME Menu**, simply discarding all MEM1 textures would erase persistent GPU-rendered UI elements, player thumbnails, and custom-design (`oekaki`) canvases that the game never redraws unless invalidated.

During `gx2_textures_release_mem1_on_owner()` (strictly after `GX2Invalidate(CB|DB)` + `GX2Flush()` + GPU idle wait):
1. Transient/evictable scratch RTs are freed immediately.
2. Persistent MEM1 render targets and GPU-owned canvases are preserved by **`relocate_mem1_backend_to_mem2(Gx2TexBackend *b)`**:
   - Allocates a 256B-aligned destination buffer in MEM2 via the fallback chain: `wiiu_mem2_rt_alloc()` → `wiiu_mem2_movie_alloc_rt()` (when not draining for video) → `wiiu_mem2_alloc()`.
   - Executes `wiiu_dcache_invalidate(old_img, sz)` so Espresso's CPU cache reads fresh Latte-flushed MEM1 bytes.
   - `memcpy(dst, old_img, sz)` copies both primary image and mipmap surfaces into MEM2.
   - Issues `GX2Invalidate(CPU | TEXTURE | COLOR_BUFFER | DEPTH_BUFFER, dst, sz)` so Latte sees the relocated surface immediately upon resume.
   - Updates `b->tex.surface.image = dst`, clears `b->image_mem1 = false`, decrements `s_primary_rt_mem1_count`, and frees `old_img` back to MEM1 before `wiiu_mem1_release_foreground()` tears down the MEM1 ExpHeap.
   - Analogous belt-and-suspenders `relocate_fg_backend_to_mem2()` safeguards any remaining `gpu_owned`/`is_rt` FG allocations before `wiiu_fg_release_foreground()`.

When the user closes the HOME Menu and ProcUI re-acquires the foreground, MEM1 and FG heaps are re-initialized, scanbuffers and `GX2SetTVScale(1280, 720)` are restored, and all persistent UI/custom-design canvases render intact on Frame 1.

### 5.4 Hardware Invariant Validator (`gx2_latte_strict.c`)

Because Cemu tolerates many violations that hard-lock or corrupt retail Wii U silicon, `gx2_latte_strict.c` (`ACNH_LATTE_STRICT`) provides a portable **C11 hardware contract validator with zero WUT header dependencies**. It compiles identically under host `clang` unit tests, Cemu builds, and retail `powerpc-eabi-gcc` builds, enforcing **10 Real-Wii-U Latte Rules (`L1–L10`)** at draw, copy, allocate, and free boundaries:

| Rule | Error Code | Real Latte Hardware Contract Enforced |
| :--- | :--- | :--- |
| **L1** | `LATTE_ERR_COMPMAP_REGS` | `SQ_TEX_RESOURCE_WORD4` `DST_SEL_X/Y/Z/W` registers match the texture's `compMap`. |
| **L2** | `LATTE_ERR_ENDIAN_SWAP` | `SQ_TEX_RESOURCE_WORD4` `ENDIAN_SWAP` matches the surface format and CPU-BE/LE upload path. |
| **L3** | `LATTE_ERR_A2M_1X_AA` | `AlphaToMask` is forbidden whenever any bound color buffer uses `AA_MODE1X`. |
| **L4** | `LATTE_ERR_CTX_CLOBBER` | `ctx_valid`, `GX2_SHADER_MODE_UNIFORM_BLOCK`, `HalfZ`, and RT bindings must be restored after clears and `GX2CopySurface`. |
| **L5** | `LATTE_ERR_ALIGN` | Hardware alignment & size bounds for UBO (`256 B`), VBO/IBO, shader code (`256 B`), surfaces, and scanbuffers. |
| **L6** | `LATTE_ERR_MEM_BOUNDS` | `[ptr, ptr + size)` lies strictly inside MEM1, MEM2, or FG bounds, and `is_mem1` metadata matches the physical range. |
| **L7** | `LATTE_ERR_SHADER_LIMITS` | `VS + PS GPR <= 248`, CF stack `<= 256`, `r600_patched != 0`, and `FLOAT_R32*` textures use point filtering. |
| **L8** | `LATTE_ERR_PASS_ORDER` | Forbids `GX2CopySurface` or `GX2ExpandDepthBuffer` mid-render-pass, and forbids sampling unexpanded HiZ depth surfaces. |
| **L9** | `LATTE_ERR_LIFETIME_TAINT` | Tracks `Gx2TexTaint` + 2-frame retire timestamps to catch premature free/reuse, uninitialized reads, and RT feedback loops. |
| **L10** | `LATTE_ERR_CACHE_COH` | `CohShadowEntry` FNV-64 shadow hashing verifies CPU→GPU flushes and CB/DB→TEX `gpu_inval_seq` ordering. |

---

### 5.5 Open-World Texture Format & Fallback Parity (`2D_ARRAY`/`CUBE`/`3D`, `BC1_RGB`/`RGB9E5F` `alpha_one`)

Large open-world Switch engines bind heterogeneous sampler arrays, volumetric fog/LUT 3D textures, reflection cubemaps, and RGB-only compressed/HDR formats alongside standard `2D` assets. Two GX2 backend contracts prevent silent GPU hangs and alpha/lighting corruption:

1. **Dimension-Matched Fallback Textures (`2D_ARRAY`, `CUBE`, `3D`, `2D`):** Never bind a `GX2_SURFACE_DIM_TEXTURE_2D` dummy texture to a shader unit declared as `sampler2DArray`, `samplerCube`, or `sampler3D` when a descriptor slot is unbound or evicted. Maintain dedicated dimension-matched `1×1` fallback textures (`2D`, `2D_ARRAY`, `CUBE`, `3D`) in `gx2_textures.c` so Latte's `SQ_TEX_RESOURCE_WORD0` `DIM` field always matches the shader's `TEX` instruction type (`0` `fb-tex` mismatches and zero hardware sampler faults).
2. **`BC1_RGB` & `RGB9E5F` `alpha_one` CompMap Rule:** Switch `BC1_RGB` (opaque DXT1 without 1-bit alpha) and shared-exponent `RGB9E5F` HDR textures guarantee `alpha == 1.0` on Maxwell. On Latte GX2, force `SQ_SEL_1` (`GX2_COMP_SEL_1`) in the W channel of the texture's `compMap` (`alpha_one`) for `BC1_RGB` and `RGB9E5F` surfaces so punch-through / metallic / sky-radiance shaders never read `0.0` alpha from 3-channel formats.

---

## 6. Production Checklist for New NVN → GX2 Ports

1. **Pin `gx2.rpl` to Core 0**: Never invoke GX2 from guest render workers; couple a bounded descriptor ring with FIFO `desc_tail` snapshots, `VBO_SWAP_FIELDS_MAX = 16`, and verify under host TSan/ASan.
2. **Audit Every Shader Offline**: Block `VFETCH RID:128..159`, `ELSE`, `dst_rel`+`TEX` hazards, `CEMU_UNSUPPORTED_OP2`, and GPR/stack overflows in CI (`r600_audit.py`), enforce `NEW_CLAMP` + static integer `as_f(rN)` provenance + `samplerCubeArray`/`2DMS`/`1D` lowerings (`maxwell_to_latte.py`), expand `EXP` bursts for Cemu parity, and stream `.pak` indices in `<= 64 KiB` chunks.
3. **Respect Real-Silicon Coherency**: Use `dcbz`/`dcbst` or `DCStoreRange` + single `sync` on real Wii U, emit paired `CB|TEX` / `DB|TEX` invalidations, track ProcUI foreground epochs, keep `GX2Invalidate(CPU_*)` on Cemu, and always flush `GX2Invalidate(CB | DB)` **before** `GX2Flush` on ProcUI release.
4. **Never Reclaim Shaders Mid-Draw**: Route mid-draw lazy pool allocations through a strictly non-reclaiming allocator (`wiiu_mem2_movie_alloc`), and synchronously free already-retired surfaces during OOM reclamation.
5. **Pair 3D-Only Tile-Aligned DRS with FXAA & Direct Scanout**: Quantize 3D DRS to `64×36` tiles, gate 1-pass Luma-FXAA on GPU time (never CPU EMA), and normalize `SRGB -> UNORM` before `GX2CopyColorBufferToScanBuffer` with `GX2SetTVScale(1280, 720)`.
6. **Protect Dynamic, Persistent & Open-World Surfaces**: Use `skip_lin_rt_flag` + full-byte `linear_hash` for CPU-painted linear canvases, persist `was_gpu_owned` across evictions, bind dimension-matched `2D_ARRAY`/`CUBE`/`3D` fallbacks, force `alpha_one` compMaps on `BC1_RGB`/`RGB9E5F`, relocate persistent MEM1/FG surfaces to MEM2 on HOME suspend, and gate regressions with `gx2_latte_strict.c`.
