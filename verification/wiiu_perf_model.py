#!/usr/bin/env python3
"""Calibrated Real Wii U Hardware Performance Model & Cemu-to-Wii-U Predictor for acnh-wiiu.

Translates Cemu 2.6 Retail-712M (Apple Silicon / x86-64) ACNH telemetry logs (`acnh_wiiu.log`)
into Real Nintendo Wii U hardware (Espresso 1.243 GHz 3-core PPC 750CL + Latte 550 MHz R600
320-ALU / 16-TMU / 32 MiB MEM1 / 855 MiB retail usable MEM2 [850 MiB Aroma] / 12.8 GB/s DDR3)
frame-time, FPS, memory-headroom, storage-loading, and 30-FPS Pass/Fail gate projections.

Calibrated directly against Real Wii U hardware boots (`real_wiiu_20261204_v7.log`,
`real_wiiu_20261205_v10.log`, and `real_wiiu_wave_o_boot8/acnh_wiiu.log` vs Cemu `v20`):
  - Core 1 (post-HLE native C + lifted guest CPU):
      * 3D Airport (`cDeparture`) / `cCharaMake`: k_guest = 4.20x + 2.0 ms AX bus floor (VSync-capped Cemu floor 29.0 ms)
      * Playable Outdoor Island (`cFrontOfAirPort` / `MainField`): k_guest = 4.65x + 2.0 ms AX bus floor (VSync-capped Cemu floor 42.0 ms)
      * Island Flyover (`cMainFieldDemoLanding`): k_guest = 4.70x + 2.0 ms AX bus floor (VSync-capped Cemu floor 45.0 ms)
      * Note: when Cemu is VSync-capped at 30 FPS (`cpu_wait_ms >= 18 ms`, `cpu_work_ms < 8 ms`),
        Core 1 finishes behind Core 2's `AcnhPresent` VSync wait, collapsing Cemu `cpu_work_ms`
        to ~1-4 ms; the model applies the measured real-Espresso floor instead of extrapolating noise.
  - Core 0 (native C HLE / GX2 replay):
      * k_rep = 10.50x default (configurable via `--k-rep`)
  - Latte 550 MHz GPU:
      * k_gpu_scale = 1.65x default (matches real Latte `v7`/`boot8`: Airport 22.8 vs 22.6 ms, Island 25.9 vs 26.3 ms)
  - Retail 1 GiB MEM2 headroom (from Cemu 2.6 Retail 712M arena):
      * Retail 855M: `real_wiiu_m2_free = cemu_712m_m2_free - 148 MiB`
      * Aroma  850M: `real_wiiu_m2_free = cemu_712m_m2_free - 153 MiB`
      * Retail heap table: `[96, 59, 65, 19, 106, 305]` (650 / 660 MiB)
  - Real Wii U IOS-FS throughput: `5.4-7.6 MB/s`, `~10 ms/rd`

Supports:
  - `[ACNH/5S]` 5-second averaged telemetry (`fps`, `draws`, `passes`, `cpu_work_ms`,
    `cpu_wait_ms`, `rep_ms`, `gpu_ms`, `drs`, `mem1_free`, `mem2_free`)
  - `[cpuprof]` & `[cpuprof/self|pc|incl|wk]` sampling profiler summaries
  - `[stage] RequestChangeStage` stage/phase transitions
  - `[perf-hooks]` dynamic throttle & prop-cull counters
  - Legacy `[ACNH] GX2 f=...`, `[prof] replay=...`, `[prof] cnts/f:...`, `[prof/pass] ...`,
    `[mem] ...`, `[loader] ...`, `[wm] ...`, `[heap] ...`, `[fs] ...` log lines
  - `--gate-30fps` Real Wii U 30-FPS Pass/Fail Gate evaluation
  - `--budgets` calibrated Cemu target ceilings for 24 FPS min & 30 FPS locked
  - `--calibrate <hw.log> <cemu.log>` 2-point real-hardware calibration

Usage:
  python3 tools/wiiu_perf_model.py --gate-30fps /tmp/cemu_prof_airport/acnh_wiiu.log
  python3 tools/wiiu_perf_model.py --gate-30fps --k-rep 6.0 /tmp/cemu_prof_island/run/acnh_wiiu.log
  python3 tools/wiiu_perf_model.py build/real_wiiu_boot7.log
  python3 tools/wiiu_perf_model.py --budgets
  python3 tools/wiiu_perf_model.py --calibrate build/real_wiiu_boot7.log /tmp/cemu_prof_airport/acnh_wiiu.log
"""
import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None

MEMORY_BUDGET_TOML = Path(__file__).resolve().parents[1] / "specs" / "memory_budget.toml"


def _parse_toml_fallback(text: str) -> dict:
    """Regex fallback TOML parser for specs/memory_budget.toml when tomllib is unavailable."""
    root: dict = {}
    cur: dict = root
    for raw in text.splitlines():
        line = re.sub(r"#.*$", "", raw).strip()
        if not line:
            continue
        if line.startswith("[[") and line.endswith("]]"):
            key = line[2:-2].strip()
            lst = root.setdefault(key, [])
            item: dict = {}
            lst.append(item)
            cur = item
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = root
            for part in line[1:-1].strip().split("."):
                cur = cur.setdefault(part.strip(), {})
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*=\s*(.+)$", line)
        if not m:
            continue
        k, v_str = m.group(1), m.group(2).strip()
        if v_str.startswith('"') and v_str.endswith('"'):
            cur[k] = v_str[1:-1]
        else:
            cur[k] = int(v_str, 0)
    return root


def _clean_mib(val_bytes: int) -> int | float:
    mib = val_bytes / 1048576.0
    return int(mib) if mib.is_integer() else round(mib, 2)


def _load_memory_budget(toml_path: Path = MEMORY_BUDGET_TOML) -> dict:
    """Load specs/memory_budget.toml dynamically so heap tables & Aroma floors never drift."""
    defaults = {
        "retail_heap_table": [95, 60, 67.5, 28.75, 112.75, 312],
        "cemu_heap_table": [117, 104, 68, 29, 122, 338],
        "fixed_prefix_mib": 50,
        "vpool_mib": 2,
        "retail_guest_size_mib": 736,
        "retail_heap_max_mib": 684,
        "cemu_guest_size_mib": 838,
        "retail_threshold_mib": 750,
        "root_overhead_retail_mib": 8,
        "root_overhead_cemu_mib": 8,
        "mem2_non_arena_ideal_mib": 128,
        "mem2_non_arena_min_mib": 100,
        "mem2_aroma_floor_mib": 844.0,
        "cothers_floor_retail_mib": 294,
        "cothers_floor_cemu_mib": 256,
        "app_static_reserve_retail_mib": 0.125,
        "app_static_reserve_cemu_mib": 4.0,
        "expected_retail_total_mib": 676,
    }
    if not toml_path.is_file():
        return defaults
    text = toml_path.read_text(encoding="utf-8", errors="replace")
    spec = tomllib.loads(text) if tomllib is not None else _parse_toml_fallback(text)
    names = ("cSys", "cGfx", "cRes", "cSnd", "cScene", "cOthers")
    hw = spec.get("hardware", {})
    arena = spec.get("arena", {})
    root = spec.get("root_overhead", {})
    part = spec.get("partitions", {})
    part_ret = part.get("retail", {})
    part_cemu = part.get("cemu", {})
    sub = spec.get("subheaps", {})

    # Aroma floor: 844 MiB real Wii U w/ Aroma (~844-846 MiB; >= 840 MiB TOML pre-arena floor).
    pre_floor_mib = float(hw.get("mem2_free_pre_arena_floor", 840 << 20)) / 1048576.0
    aroma_floor_mib = max(844.0, pre_floor_mib)

    ret_table = [_clean_mib(int(part_ret[k])) for k in names] if all(k in part_ret for k in names) else defaults["retail_heap_table"]
    cemu_table = [_clean_mib(int(part_cemu[k])) for k in names] if all(k in part_cemu for k in names) else defaults["cemu_heap_table"]
    root_ret = _clean_mib(int(root.get("sys_mgr_reserve_retail", 6 << 20)) + int(root.get("malloc_arena_retail", 2 << 20)))
    root_cemu = _clean_mib(int(root.get("sys_mgr_reserve_cemu", 2 << 20)) + int(root.get("malloc_arena_cemu", 6 << 20)))

    return {
        "retail_heap_table": ret_table,
        "cemu_heap_table": cemu_table,
        "fixed_prefix_mib": int(arena.get("fixed_prefix_bytes", 50 << 20)) >> 20,
        "vpool_mib": int(arena.get("vpool_bytes", 2 << 20)) >> 20,
        "retail_guest_size_mib": int(arena.get("retail_guest_size", 736 << 20)) >> 20,
        "retail_heap_max_mib": int(arena.get("retail_heap_max", 684 << 20)) >> 20,
        "cemu_guest_size_mib": int(arena.get("cemu_guest_size", 838 << 20)) >> 20,
        "retail_threshold_mib": int(arena.get("retail_threshold", 750 << 20)) >> 20,
        "root_overhead_retail_mib": root_ret,
        "root_overhead_cemu_mib": root_cemu,
        "mem2_non_arena_ideal_mib": int(hw.get("mem2_non_arena_ideal", 128 << 20)) >> 20,
        "mem2_non_arena_min_mib": int(hw.get("mem2_non_arena_min", 100 << 20)) >> 20,
        "mem2_aroma_floor_mib": aroma_floor_mib,
        "cothers_floor_retail_mib": _clean_mib(int(part.get("cothers_floor_retail", 294 << 20))),
        "cothers_floor_cemu_mib": _clean_mib(int(part.get("cothers_floor_cemu", 256 << 20))),
        "app_static_reserve_retail_mib": int(sub.get("app_static_reserve_retail", 128 << 10)) / 1048576.0,
        "app_static_reserve_cemu_mib": int(sub.get("app_static_reserve_cemu", 4 << 20)) / 1048576.0,
        "expected_retail_total_mib": _clean_mib(int(part.get("expected_retail_total", 676 << 20))),
    }


_MEM_BUDGET = _load_memory_budget()

# ---------------------------------------------------------------------------
# Hardware constants: Real Wii U SoC (Espresso + Latte)
# Calibrated from build/real_wiiu_boot4..7.log + specs/memory_budget.toml
# ---------------------------------------------------------------------------
LATTE_CLOCK_MHZ = 550.0
LATTE_VLIW5_SLOTS_PER_CLK = 64.0     # 320 scalar ALUs = 64 VLIW5 bundles/cycle
LATTE_TMUS_PER_CLK = 16.0            # 16 texture mapping units/cycle
LATTE_EFF_ROPS_PER_CLK = 4.0         # 8 ROPs nominal, ~4 effective w/ HDR/blend
WIIU_REAL_USABLE_MEM2_MIB = 855.0    # Measured real_wiiu_boot4..7.log: 855 MiB retail
WIIU_AROMA_MEM2_MIB = float(_MEM_BUDGET["mem2_aroma_floor_mib"])  # 844 MiB Aroma worst-case floor
CEMU_712M_TO_RETAIL_855_DELTA = 148  # real_wiiu_m2_free = cemu_712m_m2_free - 148 MiB (retail 855M)
CEMU_712M_TO_AROMA_844_DELTA = CEMU_712M_TO_RETAIL_855_DELTA + int(round(WIIU_REAL_USABLE_MEM2_MIB - WIIU_AROMA_MEM2_MIB))  # -159 MiB (Aroma 844M)
WIIU_MEM1_TOTAL_KIB = 32768.0        # 32 MiB on-die eDRAM
WIIU_FRAME_OVERHEAD_MS = 1.5         # OS thread switch + GX2 swap + driver sync
WIIU_AX_BUS_FLOOR_MS = 2.0           # Live AX audio bus floor measured on real Wii U hardware

# Retail & Cemu heap tables loaded dynamically from specs/memory_budget.toml
RETAIL_HEAP_NAMES = ("cSys", "cGfx", "cRes", "cSnd", "cScene", "cOthers")
RETAIL_HEAP_TABLE = list(_MEM_BUDGET["retail_heap_table"])
CEMU_HEAP_TABLE = list(_MEM_BUDGET["cemu_heap_table"])

# Calibrated per-scene Espresso 1.243 GHz Core 1 multipliers
# (calibrated from real_wiiu_wave_p_v26_boot9 + real_wiiu_wave_o_boot8 vs Cemu v26/v20)
# Legacy fallback when c1_active_ms is absent:
SCENE_K_GUEST = {
    "boot": 2.00,
    "menu_2d": 2.00,
    "airport": 4.20,       # 3D Airport (cDeparture)
    "charamake": 4.20,     # 3D CharaMake (cCharaMake)
    "island": 4.65,        # Playable Outdoor Island
    "flyover": 4.70,       # Island Flyover (cMainFieldDemoLanding)
}

# VSync-immune c1_active_ms -> Real Wii U Core 1 multipliers
# Legacy pre-Wave-Q (boot9 vs Cemu wave_q_baseline_v26_c1active, raw_le_cache=0):
#   - Title/Menu: boot9 8.4ms vs c1_act 11.4ms (0.56x measured -> 0.85x conservative)
#   - 3D Airport: boot9 29.2ms vs c1_act 18.3ms (1.49x measured -> 1.60x conservative)
#   - CharaMake : boot9 39.8ms vs c1_act 18.5ms (2.05x measured -> 2.10x conservative)
#   - Flyover   : boot9 49.8ms vs c1_act 18.7ms (2.56x measured -> 2.60x conservative)
#   - Island    : boot9 66.9ms vs c1_act 32.4ms (2.00x measured -> 2.10x conservative)
SCENE_K_C1_ACTIVE = {
    "boot": 1.00,
    "menu_2d": 0.85,
    "airport": 1.60,
    "charamake": 2.10,
    "flyover": 2.60,
    "island": 2.10,
}

# Post-Wave-Q/R/S VSync-immune c1_active_ms -> Real Wii U Core 1 multipliers (raw_le_cache=1):
# Recalibrated against Real Wii U hardware boots (wave_q17_tent3 + wave_r_test1 + 36.7-min
# wave_s_test1) vs paired Cemu 844M-frag logs (wave_q17_day1_clean/xray, wave_r_newgame_cert2,
# wave_s_newgame_cert/day1_cert). Wave Q/R/S host-friendly C optimizations cut Cemu c1_active_ms
# by ~19-22% across all scenes while Espresso L2/DDR3 stalls stayed closer on Airport & Island
# and dropped strongly on Flyover:
#   - Title/Menu: Q17/R/S 8.0-8.7ms vs c1_act 7.0-9.2ms (LS=0.76x, med=0.73x -> 0.75x)
#   - 3D Airport: R/S 29.1-29.6ms vs c1_act 13.8-14.5ms (LS=1.90x, med=1.93x -> 1.92x)
#   - CharaMake : R/S 34.5-37.8ms vs c1_act 14.7-15.1ms (LS=2.29x, med=2.29x -> 2.28x)
#   - Flyover   : S 36.4ms vs 15.5ms (2.22x), R 34.4ms vs 17.3ms (1.88x) -> 2.15x
#   - Island    : Q17 62.2ms vs 26.1-27.5ms (2.18-2.31x), S 65.2ms vs 26.8ms (2.36x) -> 2.30x
SCENE_K_C1_ACTIVE_RAW_LE_CACHE = {
    "boot": 1.00,
    "menu_2d": 0.75,
    "airport": 1.92,
    "charamake": 2.28,
    "flyover": 2.15,
    "island": 2.30,
}

# Measured real Espresso Core 1 floors (boot9 ground truth) used ONLY on legacy logs
# without c1_active_ms when Cemu is VSync-capped at 30 FPS (cpu_wait_ms >= 18 ms and cpu_work_ms < 8 ms).
SCENE_VSYNC_CAPPED_C1_FLOOR_MS = {
    "airport": 28.5,       # boot9 real Wii U Airport median: 27.9-29.2 ms
    "charamake": 39.8,     # boot9 real Wii U CharaMake median: 39.8 ms
    "flyover": 49.8,       # boot9 real Wii U Flyover median: 49.8 ms
    "island": 66.5,        # boot9 real Wii U Playable Island median: 66.6 ms (pk 81.1 ms)
}

# Calibrated per-scene Core 0 GX2 replay multipliers:
# - Legacy pre-Wave-Q (boot9 vs Cemu v26, raw_le_cache=0): Island suffers coh_snap ubo_ring wraps (17.2x).
# - Post-Wave-Q/R/S (raw_le_cache=1): recalibrated against Real Wii U wave_q17_tent3 + wave_r_test1 +
#   36.7-min wave_s_test1. Zero-copy raw_le_cache + Wave Q/R/S replay optimizations slashed Espresso
#   Core 0 per-draw cost so high-draw/low-pass scenes (Flyover 11.1ms, Island 14.1-15.4ms) dropped
#   from 13.0x to 5.40x / 5.20x, while 29-pass interiors (Airport 15.2ms, CharaMake 16.9ms) dropped
#   to 8.50x / 7.50x.
SCENE_K_REP = {
    "boot": 4.00,
    "menu_2d": 9.00,
    "airport": 12.65,      # boot9 17.3ms / v26 1.38ms = 12.54x
    "charamake": 12.00,    # boot9 23.3ms / v26 1.94ms = 12.0x
    "flyover": 13.00,      # boot9 31.0ms / v26 2.33ms = 13.3x (wraps=1, reuse_waits=0)
    "island": 17.20,       # boot9 46.3ms / v26 2.65ms = 17.5x (wraps=2, reuse_waits=1)
}
SCENE_K_REP_RAW_LE_CACHE = {
    "boot": 4.00,
    "menu_2d": 6.20,       # Q17/R/S real 9.15-9.26ms / Cemu 1.18-1.82ms (multi-window LS=6.24x)
    "airport": 8.50,       # R/S real 15.15-15.20ms / Cemu 1.71-1.85ms (S_ng=8.89x, R_ng2=8.19x, med=8.54x)
    "charamake": 7.50,     # R/S real 16.92-16.95ms / Cemu 1.97-2.37ms (med=7.34x, S_d1=7.55x)
    "flyover": 5.40,       # Wave S real 11.14ms / Cemu 1.96ms = 5.68x (R_ng1=3.78x)
    "island": 5.20,        # Wave S cFrontOfAirPort 15.38/3.08=4.99x (all 4.63x), Q17 6.43-6.87x, R_d1 4.3-5.1x
}

SCENE_ORDER = [
    "Boot/Load",
    "Title/Menu (2D UI)",
    "Title / Broadcast 3D (cTitle)",
    "3D Airport (cDeparture)",
    "3D CharaMake (cCharaMake)",
    "3D Dream / Interior (cDreamTkk)",
    "Island Flyover (cMainFieldDemoLanding)",
    "Playable Outdoor Island (MainField)",
]

SCENE_META = {
    "Boot/Load": {
        "key": "boot", "is_3d": False,
        "gate_core1_ms": 30.0, "gate_core0_ms": 28.0, "gate_gpu_ms": 28.0, "gate_work_ms": 31.5, "gate_fps": 29.5,
    },
    "Title/Menu (2D UI)": {
        "key": "menu_2d", "is_3d": False,
        "gate_core1_ms": 30.0, "gate_core0_ms": 28.0, "gate_gpu_ms": 28.0, "gate_work_ms": 31.5, "gate_fps": 29.5,
    },
    "Title / Broadcast 3D (cTitle)": {
        "key": "island", "is_3d": True,
        "gate_core1_ms": 29.5, "gate_core0_ms": 24.0, "gate_gpu_ms": 26.0, "gate_work_ms": 31.5, "gate_fps": 29.5,
    },
    "3D Airport (cDeparture)": {
        "key": "airport", "is_3d": True,
        "gate_core1_ms": 29.5, "gate_core0_ms": 24.0, "gate_gpu_ms": 26.0, "gate_work_ms": 31.5, "gate_fps": 29.5,
    },
    "3D CharaMake (cCharaMake)": {
        "key": "charamake", "is_3d": True,
        "gate_core1_ms": 29.5, "gate_core0_ms": 24.0, "gate_gpu_ms": 26.0, "gate_work_ms": 31.5, "gate_fps": 29.5,
    },
    "3D Dream / Interior (cDreamTkk)": {
        "key": "charamake", "is_3d": True,
        "gate_core1_ms": 29.5, "gate_core0_ms": 24.0, "gate_gpu_ms": 26.0, "gate_work_ms": 31.5, "gate_fps": 29.5,
    },
    "Island Flyover (cMainFieldDemoLanding)": {
        "key": "flyover", "is_3d": True,
        "gate_core1_ms": 29.5, "gate_core0_ms": 24.0, "gate_gpu_ms": 26.0, "gate_work_ms": 31.5, "gate_fps": 29.5,
    },
    "Playable Outdoor Island (MainField)": {
        "key": "island", "is_3d": True,
        "gate_core1_ms": 29.5, "gate_core0_ms": 24.0, "gate_gpu_ms": 26.0, "gate_work_ms": 31.5, "gate_fps": 29.5,
    },
}

# Calibrated Espresso / Latte defaults (Wave Q17 + R + 36.7-min Wave S + legacy boot9/boot8)
DEFAULT_CALIB = {
    "k_guest": None,         # None => use SCENE_K_C1_ACTIVE[_RAW_LE_CACHE] (when c1_active_ms present) or SCENE_K_GUEST
    "ax_floor_ms": WIIU_AX_BUS_FLOOR_MS,
    "k_rep": None,           # None => use per-scene SCENE_K_REP_RAW_LE_CACHE (8.5/7.5/5.4/5.2x) or legacy SCENE_K_REP (boot9)
    "k_gpu_scale": 1.65,     # Calibrated Latte 550 MHz GPU scale (matches real Q17/R/S & boot9)
    "c_draw_ms100": 0.38,    # GPU setup/cmd cost per 100 draws on Latte (ms)
    "c_rp_ms": 0.35,         # Extra cost per RenderPass switch beyond 4 base passes (ms; Wave S 29-pass interiors vs 19-22p outdoors)
    "c_fill_576p": 6.6,      # Base 576p 3D scene fill/shader cost at 1.0x shader complexity (ms)
}

# Shader optimization profiles (baseline Wave 8 vs Agent 7 R600 compiler optimizations)
# Measured directly on hot ACNH shaders via CafeGLSL + r600_audit.py:
#   Park_UBER_All opaque  866b32cb: GPR 40->31, ALU 460->297 (-35%), TLD 21->6, SMP 23->18
#   Park_UBER_All foliage 804ee7db: GPR 42->28, ALU 484->327 (-32%), TLD 21->6, SMP 22->17, early discard hoisted
#   Skinned VS            ac2ba09b: GPR 26->20, ALU 254->131 (-48%), TLD 48->12 (-75%)
#   Park_Proc DOF         ff0ab6d7: ALU 526->246 (-53%), KCache splits 94->2 (-98%)
#   VarietyOcean          fdde5e2a: GPR 26->23, TLD 35->6 (-83%)
SHADER_PROFILES = {
    "baseline": {
        "label": "Wave 8 Baseline (40-43 GPR PS, 9-tap PCF, CB1 UBO, scalar cbr TEX_LD)",
        "c_shader": 1.68,          # Structural shader multiplier (40-43 GPR, 4-5 wf/SIMD, 9-tap PCF)
        "ps_alu_groups": 310.0,    # Screen-weighted avg PS VLIW5 ALU groups (460-484 UBER + lighter sky/UI)
        "ps_tex_ops": 31.0,        # Screen-weighted avg TEX ops (23 SMP + 21 TLD on UBER, less on sky)
        "ps_gprs": 41,             # 4-5 wf/SIMD occupancy
        "vs_alu_groups": 165.0,    # Weighted avg VS ALU groups (skinned 254 + static 90)
        "vs_tex_ld": 18.0,         # Weighted avg VS TEX_LD (skinned 48)
        "occ_penalty": 1.32,       # Wavefront occupancy latency stall factor at 41 GPR (4 wf/SIMD)
        "postfx_576p_ms": 5.2,     # DOF (94 KCache splits) + bloom + tone + CAS @ 576p
        "shadow_pass_ms": 2.4,     # 768x768 depth shadow pass (234 draws)
        "discard_overdraw": 1.22,  # Late foliage discard executes full albedo/normal before kill
    },
    "optimized": {
        "label": "Agent 7 Optimized (25-35 GPR PS, 4-tap PCF, folded CB1, uvec4 cbr, hoisted discard)",
        "c_shader": 0.92,          # 6-8 wf/SIMD, 4-tap PCF (-56% shadow TMU), folded CB1, pruned NaN
        "ps_alu_groups": 198.0,    # -36% ALU groups (measured 460->297, 484->327, 388->240)
        "ps_tex_ops": 14.8,        # -52% TMU ops (4-tap PCF + uvec4 cb8 21->6)
        "ps_gprs": 31,             # 6-8 wf/SIMD occupancy (measured 40->31, 42->28, 34->25)
        "vs_alu_groups": 96.0,     # -42% VS ALU groups (measured skinned 254->131)
        "vs_tex_ld": 4.5,          # Skinned VS 48 -> 12 TEX_LD (-75%!)
        "occ_penalty": 1.04,       # High occupancy (6-8 wf/SIMD) hides TMU latency
        "postfx_576p_ms": 2.6,     # DOF CB1 folded (94->2 KCache splits, -53% ALU) + uvs_rt + CAS
        "shadow_pass_ms": 1.7,     # Optimized shadow depth VS/PS
        "discard_overdraw": 1.03,  # Early hoisted discard skips 7 textures + ~70 ALU on empty leaf quads
    },
}

# Calibrated Cemu 2.6 Retail-712M ceilings for Real Wii U (from real_wiiu_boot4..7.log)
CEMU_BUDGETS = {
    "24fps_min": {
        "label": "24 FPS Minimum (41.67 ms Wii U budget, 39.0 ms target)",
        "wiiu_work_ms": 39.0,
        "wiiu_core1_ms": 37.5,
        "wiiu_core0_ms": 37.5,
        "draws_per_f": 1100,       # Total draws/f (incl. shadow/UI)
        "begin_rp": 24,
        "wiiu_gpu_ms": 34.0,
        "cemu_712m_m2_free_mb": 173,  # >= 25 MiB on retail 855M (-148 MiB) / >= 20 MiB on Aroma 850M (-153 MiB)
    },
    "30fps_locked": {
        "label": "30 FPS Locked (33.33 ms Wii U budget, 30.0 ms stage target w/ 3.3 ms headroom)",
        "wiiu_work_ms": 31.5,
        "wiiu_core1_ms": 30.0,
        "wiiu_core0_ms": 30.0,
        "draws_per_f": 750,        # Keep <= 750 draws/f (<= 550 main 3D + <= 120 shadow + <= 80 post/UI)
        "begin_rp": 18,
        "wiiu_gpu_ms": 28.0,
        "cemu_712m_m2_free_mb": 173,  # >= 25 MiB on retail 855M (-148 MiB) / >= 20 MiB on Aroma 850M (-153 MiB)
    },
}

# ---------------------------------------------------------------------------
# Log parsers ([ACNH/5S], [cpuprof], [stage], [perf-hooks], [ACNH] GX2, [prof], [mem], [fs])
# ---------------------------------------------------------------------------
TS_PREFIX_RE = re.compile(r"^\[\+([\d.]+)s\s+C(\d+)\]\s*(.*)$")

# Primary 5-second averaged telemetry emitted by gx2_device.c:
# [ACNH/5S] f=2497 fps=26.4 draws=157 passes=46 cpu_work_ms=37.67 cpu_wait_ms=0.23 rep_ms=2.51 gpu_ms=10.89 drs=100% mem1_free=2069K mem2_free=213M [dep=184 max_ms=42.1] [c1_active_ms=12.40]
ACNH_5S_RE = re.compile(
    r"\[ACNH/5S\]\s+f=(\d+)\s+fps=([\d.]+)\s+draws=([\d.]+)\s+passes=([\d.]+)\s+"
    r"cpu_work_ms=([\d.]+)\s+cpu_wait_ms=([\d.]+)\s+rep_ms=([\d.]+)\s+gpu_ms=([\d.]+)\s+"
    r"drs=(\d+)%\s+mem1_free=(\d+)K\s+mem2_free=(\d+)M"
    r"(?:\s+dep=([\d.]+))?(?:\s+max_ms=([\d.]+))?(?:\s+c1_active_ms=([\d.]+))?"
)

# [stage] RequestChangeStage TargetStage='cDeparture' (phase=BOOT_WAIT)
STAGE_CHANGE_RE = re.compile(
    r"\[stage\]\s+RequestChangeStage\s+TargetStage='([^']*)'(?:\s+\(phase=([^)]*)\))?"
)

# [perf-hooks] f=2007 cpu_ema=62.1ms pres=1.00 draws=583 warm=0 | shd=1404/271([calc=1404/0 ]cuts=0) env=631/342(clamp=0) cloth=329/628 wao=143/830(cuts=0) [catchup=0] prop_cull=29331/100238(shd=0)
PERF_HOOKS_RE = re.compile(
    r"\[perf-hooks\]\s+f=(\d+)\s+cpu_ema=([\d.]+)ms\s+pres=([\d.]+)\s+draws=(\d+)\s+warm=(\d+)\s*\|\s*"
    r"shd=(\d+)/(\d+)\((?:calc=\d+/\d+\s+)?cuts=(\d+)\)\s+env=(\d+)/(\d+)\(clamp=(\d+)\)\s+"
    r"cloth=(\d+)/(\d+)\s+wao=(\d+)/(\d+)\(cuts=(\d+)\)"
    r"(?:\s+catchup=(\d+))?"
    r"(?:\s+prop_cull=(\d+)/(\d+)\(shd=(\d+)\))?"
)

# Hitch & stability log telemetry
TEX2D_POOL_RE = re.compile(r"\[gx2/tex2d\]\s+frame=(\d+)\s+t2w=(\d+)")
LRU_EVICT_RE = re.compile(r"\[gx2\]\s+LRU evicted\s+(\d+)\s+cold textures")
GX2_RING_RE = re.compile(r"\[gx2/ring\]\s+frame=(\d+)\s+wraps=(\d+)\s+reuse_waits=(\d+)\s+wait_us=(\d+)")
OOB_GUARD_RE = re.compile(r"\[oob-guard #(\d+)\]")
GX2_FEAT_RE = re.compile(r"\[gx2/hw\]\s+wave_q_features:\s*(.*)")

# ACNH_CPUPROF sampling profiler emitted by kernel.c:
# [cpuprof] f=2580 samp=1134 (cpu=987[87%] wait=147[13%] rpc=0[0%] wk_avg=1.43)
# [cpuprof/self] 0x0176d7e0:27.1% ...
CPUPROF_HDR_RE = re.compile(
    r"\[cpuprof\]\s+f=(\d+)\s+samp=(\d+)\s+\("
    r"cpu=(\d+)\[(\d+)%\]\s+wait=(\d+)\[(\d+)%\]\s+rpc=(\d+)\[(\d+)%\]\s+wk_avg=([\d.]+)\)"
)
CPUPROF_SUB_RE = re.compile(r"\[cpuprof/(self|pc|incl|wk)\]\s*(.*)")
CPUPROF_ITEM_RE = re.compile(r"(\S+?):([\d.]+)%")

# Legacy/60-frame [ACNH] GX2 format:
# [ACNH] GX2 f=3240 | fps=12.3 (avg=81.5 min=41.1 max=101.6 | cpu=81.2 rep=7.2 pres=0.0 gpu=15.4 wait=18.8 flip=0.1 ld=188%) d=1202(1) p=59 clr=13 up=0 drn=0 | 1024x576 drs=100% lag=0 | M2=38M M1=2580K fb=0(g=12)
GX2_FRAME_RE = re.compile(
    r"(?:\[ACNH\]\s+GX2|\[gx2\])\s+f=(\d+)\s*\|\s*fps=([\d.]+)\s*"
    r"\(avg=([\d.]+)\s+min=([\d.]+)\s+max=([\d.]+)\s*\|\s*"
    r"cpu=([\d.]+)\s+rep=([\d.]+)\s+pres=([\d.]+)(?:\s+gpu=([\d.]+))?\s+wait=([\d.]+)\s+flip=([\d.]+)\s+ld=(\d+)%\)\s*"
    r"d=(\d+)\((\d+)\)(?:\s+p=(\d+))?\s+clr=(\d+)\s+up=(\d+)\s+drn=(\d+)\s*\|\s*"
    r"(\d+)x(\d+)\s+drs=(\d+)%\s+lag=(-?\d+)\s*\|\s*"
    r"M2=(\d+)M\s+M1=(\d+)K\s+fb=(\d+)(.*)"
)

PROF_REPLAY_RE = re.compile(r"\[prof\]\s+replay=([\d.]+)ms\s*\((.+)\)")
PROF_CNTS_RE = re.compile(
    r"\[prof\]\s+cnts/f:\s+draws=([\d.]+)\(dep=([\d.]+)\)\s+skip=([\d.]+)\([^)]*\)\s+"
    r"sp=(\d+)/(\d+)\s+ubo\(([^)]+)\)\s+gmem=(\d+)/(\d+)\s+btex=([\d.]+)\s+ring=(\d+)K\s+drs=(\d+)%"
)
PROF_PASS_RE = re.compile(
    r"\[prof/pass\]\s+rt=(\d+)\s+(\d+)x(\d+)\s+fmt=(0x[0-9a-fA-F]+)\s+dep=(\d+)\s*:\s*draws=(\d+)\s+time=([\d.]+)ms"
)
MEM_BEFORE_RE = re.compile(r"\[mem\]\s+before guest arena:\s+MEM2 free=(\d+)\s*MiB.*MEM1 free=(\d+)\s*MiB")
MEM_BALLOON_RE = re.compile(
    r"\[mem2/test\]\s+retail balloon pinned=(\d+)\s*MiB.*target=(\d+)\s*MiB"
)
GX2_HW_RE = re.compile(r"\[gx2/hw\]\s+real_wiiu=([01])(?:\s+\(init_mem2=(\d+)\s*MiB\))?")
MEM_CFG_OVERRIDE_RE = re.compile(r"\[mem\]\s+acnh_mem\.cfg override:\s+arena_mb=(\d+)")
MEM_ARENA_RE = re.compile(
    r"\[mem\]\s+guest arena:.*size=(\d+)\s*MiB.*heap_max=(\d+)\s*MiB.*MEM2 free after=(\d+)\s*MiB"
    r"(?:.*reserve=(\d+)\s*MiB(?:,\s*min=(\d+)\s*MiB)?)?"
)
LOADER_BUDGET_RE = re.compile(
    r"\[loader\]\s+patched ACNH v1\.0\.0 heap budgets.*?\(total\s+([\d.]+)\s*MiB\s*/\s*([\d.]+)\s*MiB heap\):\s*"
    r"cSys=([\d.]+)\s+cGfx=([\d.]+)\s+cRes=([\d.]+)\s+cSnd=([\d.]+)\s+cScene=([\d.]+)\s+cOthers=([\d.]+)\s*MiB"
)
WM_HEAP_RE = re.compile(
    r"\[wm\]\s+(AppStaticHeap|cOthers|Scene|UIStageHeap|ResUnitMgr|StaticResUnitMgr|agl::WorkHeap)\s+"
    r"@0x[0-9a-fA-F]+\s+total=\s*(\d+)K\s+used=\s*(\d+)K\s+free=\s*(\d+)K"
)
SWAP_INT_RE = re.compile(r"\[gx2\]\s+dynamic swap interval\s*->\s*(\d+)\s*\(([^,]+),\s*draws=(\d+)\)")
HEAP_CREATE_RE = re.compile(r"\[heap\]\s+ExpHeap::tryCreate\('([^']+)',\s*([\d.]+)\s*MiB")
FS_INDEX_RE = re.compile(r"\[fs\]\s+loaded\s+WRFX.*:\s*(\d+)\s+files.*?(\d+)\s*MB")
FS_IO_STATS_RE = re.compile(
    r"\[fs\]\s+io_stats\(([^)]+)\):\s+reads=(\d+)\s+disk_mb=([\d.]+)\s+out_mb=([\d.]+)\s+"
    r"io_ms=([\d.]+)\s+decomp_ms=([\d.]+)\s+lz4_misses=(\d+)\s+"
    r"save_reads=(\d+)\s+save_mb=([\d.]+)\s+save_ms=([\d.]+)"
)
RPL_DONE_RE = re.compile(r"\[boot\]\s+total gamelib parts registered:\s*(\d+)")
SCENE_CREATE_RE = re.compile(r"\[bot-scene\]\s+Scene #(\d+)\s+created")
EXTRA_KV_RE = re.compile(r"\b([a-zA-Z][a-zA-Z0-9_]*)=([-+]?\d+(?:\.\d+)?)(%|ms|K|M)?\b")


def parse_acnh_log(path: Path) -> dict:
    """Parse an acnh_wiiu.log (Cemu 2.6 Retail-712M or Real Wii U) into structured telemetry."""
    text = path.read_text(errors="replace")
    windows_5s = []
    frames = []
    stage_events = []
    perf_hooks = []
    cpuprof = []
    cur_cpuprof = None

    prof_replays = []
    prof_cnts = []
    pass_snapshots = []  # list of (timestamp, list_of_pass_dicts)
    cur_pass_ts = None
    cur_passes = []
    swap_events = []
    heaps = []

    cur_stage = ""
    cur_phase = ""

    mem_info = {
        "initial_mem2_mib": None,
        "initial_mem1_mib": None,
        "balloon_pinned_mib": None,
        "balloon_target_mib": None,
        "gx2_real_wiiu": None,
        "gx2_init_mem2_mib": None,
        "arena_cfg_override_mib": None,
        "guest_arena_mib": None,
        "heap_max_mib": None,
        "mem2_after_arena_mib": None,
        "reserve_mib": None,
        "reserve_min_mib": None,
        "patched_budgets": None,
        "wm_peaks": {},
    }
    fs_info = {
        "rpl_done_ts": None,
        "io_stats": [],
        "scene_ts": {},
    }
    stability_raw = {
        "t2w_events": 0,
        "t2w_wraps": 0,
        "t2w_max_burst": 0,
        "lru_evict_events": 0,
        "lru_evict_textures": 0,
        "lru_evict_max_batch": 0,
        "ring_wrap_events": 0,
        "ring_total_wraps": 0,
        "ring_reuse_waits": 0,
        "ring_max_wait_us": 0,
        "ring_total_wait_us": 0,
        "oob_guard_events": 0,
    }
    hw_features = {
        "raw_le_cache": False,
        "early_flush": False,
    }

    for raw_line in text.splitlines():
        ts = 0.0
        core = -1
        line = raw_line
        mts = TS_PREFIX_RE.match(raw_line)
        if mts:
            ts = float(mts.group(1))
            core = int(mts.group(2))
            line = mts.group(3)

        # Flush grouped [prof/pass] block when a non-pass line arrives
        if cur_passes and "[prof/pass]" not in line:
            pass_snapshots.append((cur_pass_ts, cur_passes))
            cur_passes = []
            cur_pass_ts = None

        # [stage] RequestChangeStage
        mst = STAGE_CHANGE_RE.search(line)
        if mst:
            cur_stage = mst.group(1)
            cur_phase = mst.group(2) or ""
            stage_events.append({"ts": ts, "core": core, "stage": cur_stage, "phase": cur_phase})
            continue

        # [ACNH/5S] 5-second averaged telemetry
        m5 = ACNH_5S_RE.search(line)
        if m5:
            fps = float(m5.group(2))
            cpu_work = float(m5.group(5))
            cpu_wait = float(m5.group(6))
            rep_ms = float(m5.group(7))
            gpu_ms = float(m5.group(8))
            windows_5s.append({
                "ts": ts,
                "core": core,
                "source": "ACNH/5S",
                "stage": cur_stage,
                "phase": cur_phase,
                "f": int(m5.group(1)),
                "fps": fps,
                "avg_ms": (1000.0 / fps) if fps > 0.0 else 0.0,
                "min_ms": 0.0,
                "max_ms": float(m5.group(13)) if m5.group(13) else 0.0,
                "draws": float(m5.group(3)),
                "dep_draws": float(m5.group(12)) if m5.group(12) else 0.0,
                "passes": float(m5.group(4)),
                "cpu_work_ms": cpu_work,
                "cpu_wait_ms": cpu_wait,
                "c1_active_ms": float(m5.group(14)) if m5.group(14) else None,
                "cpu_ms": cpu_work,
                "wait_ms": cpu_wait,
                "rep_ms": rep_ms,
                "pres_ms": 0.0,
                "gpu_ms": gpu_ms,
                "drs_pct": int(m5.group(9)),
                "m1_free_kb": int(m5.group(10)),
                "m2_free_mb": int(m5.group(11)),
                "w": 1024,
                "h": 576,
                "rt_fb": 0,
            })
            continue

        # [perf-hooks]
        mph = PERF_HOOKS_RE.search(line)
        if mph:
            perf_hooks.append({
                "ts": ts,
                "core": core,
                "stage": cur_stage,
                "phase": cur_phase,
                "f": int(mph.group(1)),
                "cpu_ema_ms": float(mph.group(2)),
                "pressure": float(mph.group(3)),
                "draws": int(mph.group(4)),
                "warm": int(mph.group(5)),
                "shd_run": int(mph.group(6)),
                "shd_skip": int(mph.group(7)),
                "shd_cuts": int(mph.group(8)),
                "env_run": int(mph.group(9)),
                "env_skip": int(mph.group(10)),
                "env_clamp": int(mph.group(11)),
                "cloth_run": int(mph.group(12)),
                "cloth_skip": int(mph.group(13)),
                "wao_run": int(mph.group(14)),
                "wao_skip": int(mph.group(15)),
                "wao_cuts": int(mph.group(16)),
                "catchup": int(mph.group(17)) if mph.group(17) else 0,
                "prop_culled": int(mph.group(18)) if mph.group(18) else 0,
                "prop_tested": int(mph.group(19)) if mph.group(19) else 0,
                "prop_shd": int(mph.group(20)) if mph.group(20) else 0,
            })
            continue

        # [gx2/tex2d] pool wraps & [gx2] LRU evictions
        mt2w = TEX2D_POOL_RE.search(line)
        if mt2w:
            wraps = int(mt2w.group(2))
            if wraps > 0:
                stability_raw["t2w_events"] += 1
                stability_raw["t2w_wraps"] += wraps
                if wraps > stability_raw["t2w_max_burst"]:
                    stability_raw["t2w_max_burst"] = wraps
            continue

        mlru = LRU_EVICT_RE.search(line)
        if mlru:
            ev = int(mlru.group(1))
            stability_raw["lru_evict_events"] += 1
            stability_raw["lru_evict_textures"] += ev
            if ev > stability_raw["lru_evict_max_batch"]:
                stability_raw["lru_evict_max_batch"] = ev
            continue

        mring = GX2_RING_RE.search(line)
        if mring:
            wraps = int(mring.group(2))
            rwaits = int(mring.group(3))
            wus = int(mring.group(4))
            stability_raw["ring_wrap_events"] += 1
            stability_raw["ring_total_wraps"] += wraps
            stability_raw["ring_reuse_waits"] += rwaits
            stability_raw["ring_total_wait_us"] += wus
            if wus > stability_raw["ring_max_wait_us"]:
                stability_raw["ring_max_wait_us"] = wus
            continue

        moob = OOB_GUARD_RE.search(line)
        if moob:
            stability_raw["oob_guard_events"] += 1
            continue

        mfeat = GX2_FEAT_RE.search(line)
        if mfeat:
            ftxt = mfeat.group(1)
            if "raw_le_cache=1" in ftxt:
                hw_features["raw_le_cache"] = True
            if "early_flush=1" in ftxt:
                hw_features["early_flush"] = True
            continue

        # [cpuprof] header and [cpuprof/self|pc|incl|wk]
        mcph = CPUPROF_HDR_RE.search(line)
        if mcph:
            cur_cpuprof = {
                "ts": ts,
                "core": core,
                "stage": cur_stage,
                "phase": cur_phase,
                "f": int(mcph.group(1)),
                "samp": int(mcph.group(2)),
                "cpu": int(mcph.group(3)),
                "cpu_pct": int(mcph.group(4)),
                "wait": int(mcph.group(5)),
                "wait_pct": int(mcph.group(6)),
                "rpc": int(mcph.group(7)),
                "rpc_pct": int(mcph.group(8)),
                "wk_avg": float(mcph.group(9)),
                "self": [],
                "pc": [],
                "incl": [],
                "wk": [],
            }
            cpuprof.append(cur_cpuprof)
            continue

        mcps = CPUPROF_SUB_RE.search(line)
        if mcps and cur_cpuprof is not None:
            kind = mcps.group(1)
            items = [(im.group(1), float(im.group(2))) for im in CPUPROF_ITEM_RE.finditer(mcps.group(2))]
            cur_cpuprof[kind] = items
            continue

        # [ACNH] GX2 / [gx2] 60-frame snapshot
        mf = GX2_FRAME_RE.search(line)
        if mf:
            extra_raw = mf.group(26) or ""
            extras = {}
            for km in EXTRA_KV_RE.finditer(extra_raw):
                extras[km.group(1)] = float(km.group(2))
            cpu_ms = float(mf.group(6))
            wait_ms = float(mf.group(10))
            frames.append({
                "ts": ts,
                "core": core,
                "source": "ACNH GX2",
                "stage": cur_stage,
                "phase": cur_phase,
                "f": int(mf.group(1)),
                "fps": float(mf.group(2)),
                "avg_ms": float(mf.group(3)),
                "min_ms": float(mf.group(4)),
                "max_ms": float(mf.group(5)),
                "cpu_work_ms": cpu_ms,
                "cpu_wait_ms": wait_ms,
                "cpu_ms": cpu_ms,
                "rep_ms": float(mf.group(7)),
                "pres_ms": float(mf.group(8)),
                "gpu_ms": float(mf.group(9)) if mf.group(9) else 0.0,
                "wait_ms": wait_ms,
                "flip_ms": float(mf.group(11)),
                "ld_pct": int(mf.group(12)),
                "draws": float(mf.group(13)),
                "win_draws": int(mf.group(14)),
                "passes": float(mf.group(15)) if mf.group(15) else 0.0,
                "clears": int(mf.group(16)),
                "uploads": int(mf.group(17)),
                "drains": int(mf.group(18)),
                "w": int(mf.group(19)),
                "h": int(mf.group(20)),
                "drs_pct": int(mf.group(21)),
                "lag": int(mf.group(22)),
                "m2_free_mb": int(mf.group(23)),
                "m1_free_kb": int(mf.group(24)),
                "rt_fb": int(mf.group(25)),
                "extras": extras,
            })
            continue

        mpr = PROF_REPLAY_RE.search(line)
        if mpr:
            sub = {}
            for km in EXTRA_KV_RE.finditer(mpr.group(2)):
                sub[km.group(1)] = float(km.group(2))
            prof_replays.append({"ts": ts, "stage": cur_stage, "replay_ms": float(mpr.group(1)), "sub": sub})
            continue

        mpc = PROF_CNTS_RE.search(line)
        if mpc:
            prof_cnts.append({
                "ts": ts,
                "stage": cur_stage,
                "draws": float(mpc.group(1)),
                "dep_draws": float(mpc.group(2)),
                "skip": float(mpc.group(3)),
                "sp_same": int(mpc.group(4)),
                "sp_miss": int(mpc.group(5)),
                "gmem_hit": int(mpc.group(7)),
                "gmem_miss": int(mpc.group(8)),
                "btex": float(mpc.group(9)),
                "ring_kb": int(mpc.group(10)),
                "drs_pct": int(mpc.group(11)),
            })
            continue

        mpp = PROF_PASS_RE.search(line)
        if mpp:
            if cur_pass_ts is None:
                cur_pass_ts = ts
            cur_passes.append({
                "rt": int(mpp.group(1)),
                "w": int(mpp.group(2)),
                "h": int(mpp.group(3)),
                "fmt": mpp.group(4),
                "dep": int(mpp.group(5)),
                "draws": int(mpp.group(6)),
                "time_ms": float(mpp.group(7)),
            })
            continue

        mmb = MEM_BEFORE_RE.search(line)
        if mmb:
            mem_info["initial_mem2_mib"] = int(mmb.group(1))
            mem_info["initial_mem1_mib"] = int(mmb.group(2))
            continue

        mbal = MEM_BALLOON_RE.search(line)
        if mbal:
            mem_info["balloon_pinned_mib"] = int(mbal.group(1))
            mem_info["balloon_target_mib"] = int(mbal.group(2))
            continue

        mhw = GX2_HW_RE.search(line)
        if mhw:
            mem_info["gx2_real_wiiu"] = int(mhw.group(1))
            if mhw.group(2):
                mem_info["gx2_init_mem2_mib"] = int(mhw.group(2))
            continue

        mco = MEM_CFG_OVERRIDE_RE.search(line)
        if mco:
            mem_info["arena_cfg_override_mib"] = int(mco.group(1))
            continue

        mma = MEM_ARENA_RE.search(line)
        if mma:
            mem_info["guest_arena_mib"] = int(mma.group(1))
            mem_info["heap_max_mib"] = int(mma.group(2))
            mem_info["mem2_after_arena_mib"] = int(mma.group(3))
            if mma.group(4):
                mem_info["reserve_mib"] = int(mma.group(4))
            if mma.group(5):
                mem_info["reserve_min_mib"] = int(mma.group(5))
            continue

        mlb = LOADER_BUDGET_RE.search(line)
        if mlb:
            mem_info["patched_budgets"] = {
                "total": float(mlb.group(1)),
                "heap_max": float(mlb.group(2)),
                "cSys": float(mlb.group(3)),
                "cGfx": float(mlb.group(4)),
                "cRes": float(mlb.group(5)),
                "cSnd": float(mlb.group(6)),
                "cScene": float(mlb.group(7)),
                "cOthers": float(mlb.group(8)),
            }
            continue

        mwm = WM_HEAP_RE.search(line)
        if mwm:
            hname = mwm.group(1)
            tot_m = int(mwm.group(2)) / 1024.0
            used_m = int(mwm.group(3)) / 1024.0
            free_m = int(mwm.group(4)) / 1024.0
            prev = mem_info["wm_peaks"].get(hname)
            if prev is None or used_m > prev["used_mib"]:
                mem_info["wm_peaks"][hname] = {
                    "total_mib": round(tot_m, 2),
                    "used_mib": round(used_m, 2),
                    "free_mib": round(free_m, 2),
                }
            continue

        msw = SWAP_INT_RE.search(line)
        if msw:
            swap_events.append({
                "ts": ts,
                "interval": int(msw.group(1)),
                "reason": msw.group(2).strip(),
                "draws": int(msw.group(3)),
            })
            continue

        mhp = HEAP_CREATE_RE.search(line)
        if mhp:
            heaps.append((ts, mhp.group(1), float(mhp.group(2))))
            continue

        mrpl = RPL_DONE_RE.search(line)
        if mrpl and fs_info["rpl_done_ts"] is None:
            fs_info["rpl_done_ts"] = ts
            continue

        msc = SCENE_CREATE_RE.search(line)
        if msc:
            fs_info["scene_ts"][int(msc.group(1))] = ts
            continue

        mfs = FS_INDEX_RE.search(line)
        if mfs:
            fs_info["ts"] = ts
            fs_info["files"] = int(mfs.group(1))
            fs_info["size_mb"] = int(mfs.group(2))
            continue

        mio = FS_IO_STATS_RE.search(line)
        if mio:
            fs_info["io_stats"].append({
                "ts": ts,
                "tag": mio.group(1),
                "reads": int(mio.group(2)),
                "disk_mb": float(mio.group(3)),
                "out_mb": float(mio.group(4)),
                "io_ms": float(mio.group(5)),
                "decomp_ms": float(mio.group(6)),
                "lz4_misses": int(mio.group(7)),
                "save_reads": int(mio.group(8)),
                "save_mb": float(mio.group(9)),
                "save_ms": float(mio.group(10)),
            })
            continue

    if cur_passes:
        pass_snapshots.append((cur_pass_ts, cur_passes))

    def _pair_auxiliary(rows: list[dict], max_dt: float):
        for r in rows:
            best_c = None
            best_dt = max_dt
            for pc in prof_cnts:
                dt = abs(pc["ts"] - r["ts"])
                if dt <= best_dt:
                    best_dt = dt
                    best_c = pc
            r["prof_cnts"] = best_c

            best_p = None
            best_pdt = max_dt
            for pts, plist in pass_snapshots:
                dt = abs(pts - r["ts"])
                if dt <= best_pdt:
                    best_pdt = dt
                    best_p = plist
            r["passes_detail"] = best_p

            best_ph = None
            best_phdt = 2.0
            for ph in perf_hooks:
                dt = abs(ph["ts"] - r["ts"])
                if dt <= best_phdt:
                    best_phdt = dt
                    best_ph = ph
            r["perf_hook"] = best_ph

    _pair_auxiliary(frames, 3.0)
    _pair_auxiliary(windows_5s, 4.5)

    # Enrich [ACNH/5S] windows with nearest [ACNH] GX2 resolution, rt_fb, pres_ms, max_ms
    for w5 in windows_5s:
        nearby = [fr for fr in frames if (w5["ts"] - 5.2) <= fr["ts"] <= (w5["ts"] + 0.8)]
        if nearby:
            w5["w"] = int(statistics.median(fr["w"] for fr in nearby))
            w5["h"] = int(statistics.median(fr["h"] for fr in nearby))
            w5["rt_fb"] = max(fr["rt_fb"] for fr in nearby)
            w5["pres_ms"] = statistics.median(fr["pres_ms"] for fr in nearby)
            w5["max_ms"] = max(w5.get("max_ms", 0.0), max(fr["max_ms"] for fr in nearby))

    # Real Wii U hardware detection:
    # Prefer explicit `[gx2/hw] real_wiiu=0/1` (immune to Cemu `--retail-844m-frag` MEM2 balloon!);
    # fall back to initial_mem2_mib <= 920 ONLY when no retail balloon was pinned.
    has_balloon = mem_info["balloon_target_mib"] is not None
    if mem_info["gx2_real_wiiu"] is not None:
        is_real_hw = (mem_info["gx2_real_wiiu"] == 1)
    else:
        is_real_hw = (
            not has_balloon
            and mem_info["initial_mem2_mib"] is not None
            and mem_info["initial_mem2_mib"] <= 920
        )
    is_cemu_844m_balloon = (not is_real_hw) and has_balloon
    is_cemu_712m = (
        not is_real_hw
        and not is_cemu_844m_balloon
        and mem_info["guest_arena_mib"] is not None
        and mem_info["guest_arena_mib"] <= 740
    )

    return {
        "path": str(path),
        "is_real_hw": is_real_hw,
        "is_cemu_712m": is_cemu_712m,
        "is_cemu_844m_balloon": is_cemu_844m_balloon,
        "windows_5s": windows_5s,
        "frames": frames,
        "stage_events": stage_events,
        "perf_hooks": perf_hooks,
        "cpuprof": cpuprof,
        "prof_replays": prof_replays,
        "prof_cnts": prof_cnts,
        "pass_snapshots": pass_snapshots,
        "swap_events": swap_events,
        "mem_info": mem_info,
        "heaps": heaps,
        "fs_info": fs_info,
        "stability_raw": stability_raw,
        "hw_features": hw_features,
    }


# ---------------------------------------------------------------------------
# Scene classification & warm-window filtering
# ---------------------------------------------------------------------------
def classify_window_scene(row: dict, is_real_hw: bool) -> str:
    """Classify a single telemetry window into a canonical 2D or 3D ACNH scene.

    Uses `[stage] RequestChangeStage` when present, combined with draw/pass/CPU signatures
    so 3D Airport (`cDeparture`, draws=65-134) and `cCharaMake` (draws=135-300) are classified
    as 3D scenes rather than 2D Title/Menu, and Island Flyover (`cMainFieldDemoLanding`) is
    distinguished from Playable Outdoor Island (`cFrontOfAirPort` / `MainField` / 3D `cTitle`).
    """
    draws = row["draws"]
    passes = row.get("passes", 0.0)
    cpu_w = row.get("cpu_work_ms", row.get("cpu_ms", 0.0))
    stage = (row.get("stage") or "").strip()
    stage_l = stage.lower()
    f = row.get("f", 0)

    # 1. Boot / Loading screens (low draw count / loading spinner)
    if f < 10 or draws <= 55:
        return "Boot/Load"
    if draws <= 64 and passes > 0 and passes <= 20:
        return "Boot/Load"

    # 2. Explicit stage-guided 3D classification
    if stage:
        dep_d = row.get("dep_draws", 0.0)
        if "demolanding" in stage_l or "flyover" in stage_l:
            if draws >= 150:
                return "Island Flyover (cMainFieldDemoLanding)"
            return "Boot/Load"
        if "openingmovie" in stage_l:
            # Right after RequestChangeStage('cOpeningMovie'), the last Airport window can still
            # flush (draws >= 65 with depth-shadow draws >= 5), followed by the movie/fade
            # (draws <= 55), followed by the 2D Title/Island selection UI (draws >= 65, dep < 5).
            if draws >= 65 and dep_d >= 5:
                return "3D Airport (cDeparture)"
            if draws >= 65:
                return "Title/Menu (2D UI)"
            return "Boot/Load"
        if "charamake" in stage_l:
            return "3D CharaMake (cCharaMake)"
        if stage_l == "cdeparture" or "departure" in stage_l:
            # Loading fade inside cDeparture has draws <= 55 (handled above).
            # Character creation / photo sub-scene inside cDeparture has draws >= 160.
            # Steady 3D Airport counter scene has draws=65-159.
            if draws >= 160 and (passes >= 20 or passes == 0 or cpu_w >= 15.0):
                return "3D CharaMake (cCharaMake)"
            if draws >= 65 and (passes >= 20 or passes == 0 or cpu_w >= 15.0):
                return "3D Airport (cDeparture)"
            return "Boot/Load"
        if "dream" in stage_l:
            # K.K. Slider Dream sequence (cDreamTkk, draws=60-190, dep=7-35, passes=28-33)
            # followed by Day-1 morning wakeup back onto Playable Outdoor Island (draws > 300)
            # without emitting a new RequestChangeStage event.
            if draws > 300:
                return "Playable Outdoor Island (MainField)"
            if draws >= 56 and (dep_d >= 3 or cpu_w >= 15.0):
                return "3D Dream / Interior (cDreamTkk)"
            return "Boot/Load"
        if any(k in stage_l for k in ("cfrontofairport", "mainfield", "cfield")):
            if draws >= 150 and (passes >= 14 or passes == 0):
                return "Playable Outdoor Island (MainField)"
            if 65 <= draws < 150 and dep_d >= 5 and passes >= 20:
                return "3D Dream / Interior (cDreamTkk)"
            return "Boot/Load"
        if stage_l == "ctitle" or "title" in stage_l:
            # cTitle initially fades out the 2D menu (draws ~83, cpu_work < 15 ms), then renders
            # the live 3D title camera / Isabelle's Broadcast (draws >= 300). Keep separated from
            # Playable Outdoor Island (MainField) so Broadcast & Island Walk are reported honestly.
            if draws >= 300:
                return "Title / Broadcast 3D (cTitle)"
            if 135 <= draws < 300 and cpu_w >= 15.0:
                return "3D CharaMake (cCharaMake)"
            return "Title/Menu (2D UI)"
        if stage_l == "cgrowup":
            # Right after RequestChangeStage('cGrowUp'), the final cTitle 3D window can flush
            # (draws >= 300, or 3D fade with dep >= 5), followed by 2D transition/menu windows.
            if draws >= 300 or (draws >= 150 and dep_d >= 5):
                return "Title / Broadcast 3D (cTitle)"
            return "Title/Menu (2D UI)"
        if stage_l == "cdatecheck":
            return "Title/Menu (2D UI)"
        # Any other named 3D interior/island stage
        if draws > 300:
            return "Playable Outdoor Island (MainField)"
        if 135 <= draws <= 300:
            return "3D CharaMake (cCharaMake)"
        if 65 <= draws <= 134 and (cpu_w >= 20.0 or (not is_real_hw and cpu_w >= 15.0)):
            return "3D Airport (cDeparture)"
        return "Title/Menu (2D UI)"

    # 3. Fallback when no [stage] line was logged (e.g., older real_wiiu_boot4/6 logs)
    if draws > 300:
        return "Playable Outdoor Island (MainField)"
    if 135 <= draws <= 300:
        return "3D CharaMake (cCharaMake)"
    if 65 <= draws <= 134:
        # Distinguish 3D Airport (cDeparture, heavy 3D CPU work >= 20 ms) from 2D Boot/GrowUp menu
        # (draws ~84-86, passes ~53, cpu_work 1.6-16 ms).
        cpu_thresh = 22.0 if is_real_hw else 15.0
        if cpu_w >= cpu_thresh:
            return "3D Airport (cDeparture)"
        return "Title/Menu (2D UI)"
    return "Title/Menu (2D UI)"


def classify_and_filter_windows(rows: list[dict], is_real_hw: bool) -> dict[str, dict]:
    """Group telemetry windows by ACNH scene and drop cold load/pipeline-compile spikes.

    Also strips pre-fade Flyover tail windows that flush right after
    `RequestChangeStage('cFrontOfAirPort')` BEFORE the internal loading valley
    (`draws <= 100` or `passes <= 13`) — preventing Flyover frames from polluting
    Playable Outdoor Island metrics (boot8/boot9/v26).
    """
    valid_rows = [r for r in rows if not (r.get("f", 0) <= 1 and r.get("fps", 0.0) <= 0.0)]

    # Detect Flyover -> cFrontOfAirPort loading valley boundary so pre-valley fade-out
    # windows stay assigned to Island Flyover instead of leaking into Playable Island.
    pre_valley_flyover_ids: set[int] = set()
    saw_flyover = False
    i = 0
    while i < len(valid_rows):
        st = (valid_rows[i].get("stage") or "").strip().lower()
        if "demolanding" in st or "flyover" in st:
            saw_flyover = True
            i += 1
            continue
        if saw_flyover and any(k in st for k in ("cfrontofairport", "mainfield", "cfield")):
            # Scan this cFrontOfAirPort segment to see if a loading valley appears after initial draws>=150
            seg_end = i
            while seg_end < len(valid_rows) and (valid_rows[seg_end].get("stage") or "").strip().lower() == st:
                seg_end += 1
            valley_idx = None
            for j in range(i, seg_end):
                rj = valid_rows[j]
                if rj["draws"] <= 100 or (rj.get("passes", 0.0) > 0 and rj.get("passes", 0.0) <= 13):
                    valley_idx = j
                    break
            if valley_idx is not None and valley_idx > i:
                for j in range(i, valley_idx):
                    if valid_rows[j]["draws"] >= 150:
                        pre_valley_flyover_ids.add(j)
            saw_flyover = False
            i = seg_end
            continue
        i += 1

    groups_raw: dict[str, list[dict]] = defaultdict(list)
    for idx, r in enumerate(valid_rows):
        if idx in pre_valley_flyover_ids:
            sname = "Island Flyover (cMainFieldDemoLanding)"
        else:
            sname = classify_window_scene(r, is_real_hw)
        groups_raw[sname].append(r)

    ordered_names = [n for n in SCENE_ORDER if n in groups_raw] + [
        n for n in groups_raw if n not in SCENE_ORDER
    ]

    out = {}
    for name in ordered_names:
        srows = groups_raw[name]
        if not srows:
            continue
        meta = SCENE_META.get(name, {
            "key": "island", "is_3d": True,
            "gate_core1_ms": 30.0, "gate_core0_ms": 30.0, "gate_gpu_ms": 28.0, "gate_fps": 29.5,
        })
        is_3d = meta["is_3d"]
        if is_real_hw:
            warm = [r for r in srows if r.get("max_ms", 0.0) < 1500.0 and r["fps"] > 0.5] or srows
        else:
            med_cpu = statistics.median(r["cpu_work_ms"] for r in srows)
            spike_cap = max(250.0, med_cpu * 3.0)
            clean = [
                r for r in srows
                if (r.get("max_ms", 0.0) == 0.0 or r["max_ms"] < spike_cap) and r["fps"] >= 2.0
            ]
            if not clean:
                clean = [r for r in srows if r.get("max_ms", 0.0) < 1000.0] or srows
            # For long 3D captures (>= 5 windows), drop initial 12s cold shader-cache warmup
            if is_3d and len(clean) >= 5:
                t0 = clean[0]["ts"]
                post_warm = [r for r in clean if r["ts"] >= t0 + 12.0]
                warm = post_warm if len(post_warm) >= 2 else clean
            else:
                warm = clean

        stages_seen = sorted({r["stage"] for r in srows if r.get("stage")})
        out[name] = {
            "raw": srows,
            "warm": warm,
            "scene_key": meta["key"],
            "is_3d": is_3d,
            "meta": meta,
            "stages_seen": stages_seen,
        }
    return out


# ---------------------------------------------------------------------------
# GPU Models: (A) Structural Slime Formula + (B) Latte 550 MHz ALU/TMU Model
# ---------------------------------------------------------------------------
def summarize_passes(rows: list[dict]) -> dict:
    """Extract median pass counts (active BeginRP, main 3D draws, shadow draws, post-FX/UI passes)."""
    rp_counts = []
    main3d_draws = []
    shadow_draws = []
    postfx_passes = []
    ui_draws = []
    for r in rows:
        plist = r.get("passes_detail") or r.get("passes")
        if not isinstance(plist, list) or not plist:
            continue
        active = [p for p in plist if p["draws"] > 0]
        rp_counts.append(len(active))
        m3d = sum(p["draws"] for p in active if p["w"] >= 640 and p["fmt"] == "0x3f" and p["dep"] == 0)
        shd = sum(p["draws"] for p in active if p["dep"] == 1 and p["rt"] == 0)
        pfx = sum(1 for p in active if p["fmt"] in ("0x3f", "0xa", "0x1", "0x11") and p["w"] <= 1024 and p["draws"] <= 12)
        ui = sum(p["draws"] for p in active if p["fmt"] in ("0x25", "0x3d"))
        main3d_draws.append(m3d)
        shadow_draws.append(shd)
        postfx_passes.append(pfx)
        ui_draws.append(ui)
    return {
        "begin_rp": int(round(statistics.median(rp_counts))) if rp_counts else 0,
        "main3d_draws": int(round(statistics.median(main3d_draws))) if main3d_draws else 0,
        "shadow_draws": int(round(statistics.median(shadow_draws))) if shadow_draws else 0,
        "postfx_passes": int(round(statistics.median(postfx_passes))) if postfx_passes else 0,
        "ui_draws": int(round(statistics.median(ui_draws))) if ui_draws else 0,
    }


def estimate_latte_gpu_structural(
    draws: float,
    shadow_draws: float,
    begin_rp: int,
    w: int,
    h: int,
    drs_scale: float,
    sprof: dict,
    calib: dict,
    is_3d: bool,
) -> float:
    """Model A: Structural Slime/Methodology formula tailored to ACNH on Latte 550 MHz."""
    if not is_3d:
        pix_ratio = (w * h * drs_scale * drs_scale) / (1024.0 * 576.0)
        return (draws / 100.0) * 0.60 + pix_ratio * 1.4 + max(0, begin_rp - 2) * 0.25

    eff_pix_ratio = (w * h * drs_scale * drs_scale) / (1024.0 * 576.0)
    draw_ms = (draws / 100.0) * calib["c_draw_ms100"]
    rp_ms = max(0, begin_rp - 4) * calib["c_rp_ms"]
    fill_shader_ms = eff_pix_ratio * calib["c_fill_576p"] * sprof["c_shader"] * sprof["discard_overdraw"]
    shadow_ms = sprof["shadow_pass_ms"] * (shadow_draws / 234.0) if shadow_draws > 0 else 0.0
    postfx_ms = sprof["postfx_576p_ms"] * eff_pix_ratio
    total = (draw_ms + rp_ms + fill_shader_ms + shadow_ms + postfx_ms) * calib["k_gpu_scale"]
    return total


def estimate_latte_gpu_analytical(
    draws: float,
    main3d_draws: float,
    shadow_draws: float,
    begin_rp: int,
    target_w: int,
    target_h: int,
    sprof: dict,
    calib: dict,
    is_3d: bool,
) -> dict:
    """Model B: First-principles Latte 550 MHz R600 ALU/TMU/ROP analytical GPU model."""
    pixels = float(target_w * target_h)
    pix_scale_576 = pixels / (1024.0 * 576.0)
    if not is_3d:
        gpu_ms = (draws / 100.0) * 0.55 + pix_scale_576 * 1.3 + max(0, begin_rp - 2) * 0.22
        return {
            "total_ms": gpu_ms,
            "main3d_ms": gpu_ms * 0.7,
            "alu_ms": gpu_ms * 0.3,
            "tmu_ms": gpu_ms * 0.3,
            "vs_ms": gpu_ms * 0.1,
            "shadow_ms": 0.0,
            "postfx_ms": gpu_ms * 0.2,
            "setup_rp_ms": gpu_ms * 0.1,
        }

    # Main 3D pass: typical ACNH outdoor overdraw ~1.85x (after Early-Z, scaled by late-discard tax)
    eff_overdraw = 1.85 * sprof["discard_overdraw"]
    shaded_pixels = pixels * eff_overdraw

    # PS ALU throughput: 64 VLIW5 bundles/clk @ 550 MHz = 35.2e9 bundles/s (75% sustained VLIW packing)
    alu_rate = LATTE_VLIW5_SLOTS_PER_CLK * LATTE_CLOCK_MHZ * 1e6 * 0.75
    ps_alu_ms = (shaded_pixels * sprof["ps_alu_groups"] / alu_rate) * 1000.0 * sprof["occ_penalty"]

    # PS TMU throughput: 16 TMUs @ 550 MHz = 8.8e9 texops/s (80% cache-hit sustained rate)
    tmu_rate = LATTE_TMUS_PER_CLK * LATTE_CLOCK_MHZ * 1e6 * 0.80
    ps_tmu_ms = (shaded_pixels * sprof["ps_tex_ops"] / tmu_rate) * 1000.0 * (0.85 + 0.15 * sprof["occ_penalty"])

    # PS ROP / MEM1 bandwidth floor: 4 eff ROPs @ 550 MHz = 2.2e9 pix/s
    rop_rate = LATTE_EFF_ROPS_PER_CLK * LATTE_CLOCK_MHZ * 1e6
    ps_rop_ms = (shaded_pixels * 1.5 / rop_rate) * 1000.0

    # VS cost: ~180 verts/draw avg across main3d + shadow draws (skinned + static)
    eff_3d_draws = main3d_draws if main3d_draws > 0 else draws * 0.72
    total_verts = (eff_3d_draws + shadow_draws) * 180.0
    vs_alu_ms = (total_verts * sprof["vs_alu_groups"] / alu_rate) * 1000.0
    vs_tmu_ms = (total_verts * sprof["vs_tex_ld"] / tmu_rate) * 1000.0
    vs_ms = max(vs_alu_ms, vs_tmu_ms) + 0.35 * min(vs_alu_ms, vs_tmu_ms)

    # On R600, ALU and TMU overlap partially inside the same wavefront pool
    main3d_ps_ms = max(ps_alu_ms, ps_tmu_ms, ps_rop_ms) + 0.28 * min(ps_alu_ms, ps_tmu_ms)
    main3d_ms = main3d_ps_ms + vs_ms

    shadow_ms = sprof["shadow_pass_ms"] * (shadow_draws / 234.0) if shadow_draws > 0 else 0.0
    postfx_ms = sprof["postfx_576p_ms"] * pix_scale_576
    setup_rp_ms = (draws / 100.0) * 0.24 + max(0, begin_rp - 4) * 0.16

    total_ms = (main3d_ms + shadow_ms + postfx_ms + setup_rp_ms) * calib["k_gpu_scale"]
    return {
        "total_ms": total_ms,
        "main3d_ms": main3d_ms * calib["k_gpu_scale"],
        "alu_ms": ps_alu_ms * calib["k_gpu_scale"],
        "tmu_ms": ps_tmu_ms * calib["k_gpu_scale"],
        "vs_ms": vs_ms * calib["k_gpu_scale"],
        "shadow_ms": shadow_ms * calib["k_gpu_scale"],
        "postfx_ms": postfx_ms * calib["k_gpu_scale"],
        "setup_rp_ms": setup_rp_ms * calib["k_gpu_scale"],
    }


def resolve_k_guest(calib: dict, scene_key: str, is_3d: bool) -> float:
    """Resolve effective legacy k_guest multiplier (CLI override or calibrated scene default)."""
    if calib.get("k_guest") is not None:
        return float(calib["k_guest"])
    return SCENE_K_GUEST.get(scene_key, 4.20 if is_3d else 2.00)


def resolve_k_c1_active(calib: dict, scene_key: str, is_3d: bool, hw_features: dict | None = None) -> float:
    """Resolve effective VSync-immune c1_active_ms multiplier."""
    if calib.get("k_guest") is not None:
        return float(calib["k_guest"])
    if hw_features and hw_features.get("raw_le_cache"):
        return SCENE_K_C1_ACTIVE_RAW_LE_CACHE.get(scene_key, 2.30 if is_3d else 0.75)
    return SCENE_K_C1_ACTIVE.get(scene_key, 2.20 if is_3d else 1.55)


def resolve_k_rep(calib: dict, scene_key: str, is_3d: bool, hw_features: dict | None = None) -> float:
    """Resolve effective Core 0 GX2 replay multiplier (CLI override or per-scene calibrated default)."""
    if calib.get("k_rep") is not None:
        return float(calib["k_rep"])
    if hw_features and hw_features.get("raw_le_cache"):
        return SCENE_K_REP_RAW_LE_CACHE.get(scene_key, 5.20 if is_3d else 6.20)
    return SCENE_K_REP.get(scene_key, 13.00 if is_3d else 9.00)


def predict_wiiu_window(
    rows: list[dict],
    pass_summary: dict,
    shader_profile_key: str,
    calib: dict,
    is_3d: bool,
    target_res: tuple[int, int] | None = None,
    scene_key: str = "island",
    is_real_hw: bool = False,
    hw_features: dict | None = None,
) -> dict:
    """Predict Real Wii U Espresso CPU + Latte GPU + frame pacing for a warm scene window."""
    c_fps = statistics.median(r["fps"] for r in rows)
    c_avg = statistics.median(r["avg_ms"] for r in rows) if any(r.get("avg_ms", 0.0) > 0 for r in rows) else (1000.0 / c_fps if c_fps > 0 else 0.0)
    c_cpu = statistics.median(r.get("cpu_work_ms", r["cpu_ms"]) for r in rows)
    c_wait = statistics.median(r.get("cpu_wait_ms", r["wait_ms"]) for r in rows)
    c1_act_vals = [r["c1_active_ms"] for r in rows if r.get("c1_active_ms") is not None and r["c1_active_ms"] > 0.05]
    c_c1_active = statistics.median(c1_act_vals) if c1_act_vals else None
    c_rep = statistics.median(r["rep_ms"] for r in rows)
    c_pres = statistics.median(r.get("pres_ms", 0.0) for r in rows)
    c_gpu = statistics.median(r.get("gpu_ms", 0.0) for r in rows)
    c_draws = statistics.median(r["draws"] for r in rows)
    c_passes = statistics.median(r.get("passes", 0.0) for r in rows)
    c_w = int(statistics.median(r.get("w", 1024) for r in rows))
    c_h = int(statistics.median(r.get("h", 576) for r in rows))
    c_drs = statistics.median(r["drs_pct"] for r in rows) / 100.0

    # Use [ACNH/5S] draws & dep_draws directly when present; fallback to [prof] cnts/f for legacy logs
    has_5s = any(r.get("source") == "ACNH/5S" for r in rows)
    cnts_draws = [r["prof_cnts"]["draws"] for r in rows if r.get("prof_cnts")]
    cnts_dep = [r["prof_cnts"]["dep_draws"] for r in rows if r.get("prof_cnts")]
    s5_dep = [r["dep_draws"] for r in rows if r.get("dep_draws", 0.0) > 0.0]
    eff_draws = c_draws if has_5s else (statistics.median(cnts_draws) if cnts_draws else c_draws)
    eff_dep = (
        statistics.median(s5_dep) if s5_dep else
        (statistics.median(cnts_dep) if cnts_dep else float(pass_summary["shadow_draws"]))
    )
    begin_rp = pass_summary["begin_rp"] or (int(round(c_passes * 0.45)) if c_passes > 10 else (20 if is_3d else 4))

    use_c1_active = (not is_real_hw) and (c_c1_active is not None)
    k_guest_eff = resolve_k_c1_active(calib, scene_key, is_3d, hw_features) if use_c1_active else resolve_k_guest(calib, scene_key, is_3d)
    k_rep_eff = resolve_k_rep(calib, scene_key, is_3d, hw_features)
    ax_floor_ms = float(calib.get("ax_floor_ms", WIIU_AX_BUS_FLOOR_MS))

    # 1. Espresso CPU projection (calibrated from real_wiiu_wave_p_v26_boot9 + boot8 vs Cemu v26/v20):
    # - Preferred (VSync-immune): c1_active_ms * k_c1_active + 2.0 ms AX floor
    # - Legacy (no c1_active_ms): cpu_work_ms * k_guest + 2.0 ms AX floor, with boot9 VSync-capped floor
    # - Core 0 GX2 replay: (rep_ms + pres_ms) * SCENE_K_REP[scene]
    c1_vsync_capped = False
    if is_real_hw:
        t_core1_guest = c_cpu
        t_core0_rep = c_rep + c_pres
    else:
        if use_c1_active:
            t_core1_guest = c_c1_active * k_guest_eff + ax_floor_ms
        else:
            t_core1_guest = c_cpu * k_guest_eff + ax_floor_ms
            if calib.get("k_guest") is None and is_3d and c_wait >= 18.0 and c_cpu < 8.0:
                floor_ms = SCENE_VSYNC_CAPPED_C1_FLOOR_MS.get(scene_key)
                if floor_ms is not None and t_core1_guest < floor_ms:
                    t_core1_guest = floor_ms
                    c1_vsync_capped = True
        t_core0_rep = (c_rep + c_pres) * k_rep_eff
    # Core 0 saturation (>22 ms replay) steals Core 0's AMC/SMP helper capacity from Core 1.
    c0_c1_coupling_ms = (0.20 * max(0.0, t_core0_rep - 22.0)) if (is_3d and not is_real_hw) else 0.0
    t_core1_eff = t_core1_guest + c0_c1_coupling_ms
    t_cpu_wiiu = max(t_core1_eff, t_core0_rep)

    # 2. Latte 550 MHz GPU projection (both Structural & Analytical at 576p/504p/432p):
    sprof = SHADER_PROFILES[shader_profile_key]
    rw, rh = target_res if target_res else (c_w, c_h)
    drs_for_res = 1.0 if target_res else c_drs

    gpu_struct_ms = estimate_latte_gpu_structural(
        eff_draws, eff_dep, begin_rp, rw, rh, drs_for_res, sprof, calib, is_3d
    )
    gpu_anal = estimate_latte_gpu_analytical(
        eff_draws, float(pass_summary["main3d_draws"]), eff_dep, begin_rp, rw, rh, sprof, calib, is_3d
    )
    gpu_anal_ms = gpu_anal["total_ms"]
    t_gpu_wiiu = c_gpu if (is_real_hw and c_gpu > 0.0) else (0.5 * (gpu_struct_ms + gpu_anal_ms))

    # 3. Async 3-stage pipeline (Core 1 || Core 0 -> Latte GPU) + OS/GX2 swap overhead.
    # Validated directly against Real Wii U Q17/R/S (36.7-min Wave S: Airport 24.6 FPS at
    # cpu=29.6ms/rep=15.2ms/gpu=24.4ms, CharaMake 23.0 FPS, Flyover 24.9-28.4 FPS, Island 14.7-15.2 FPS)
    # and legacy boot9: Core 0 feeds Latte incrementally as Core 1 records passes, so Latte retirement
    # spans ~0.95*rep + gpu with early_flush=1 (1.00*rep + gpu without early_flush), reducing real-HW
    # pipeline FPS self-consistency MAE from 2.77 FPS down to 0.55 FPS.
    # Also, on Real Wii U, Latte cannot retire until >= 2.3 ms after Core 0 finishes feeding it.
    overlap_k = 0.95 if (hw_features and hw_features.get("early_flush")) else 1.00
    t_gpu_eff = max(t_gpu_wiiu, t_core0_rep + 2.3) if is_3d else t_gpu_wiiu
    t_gpu_finish_ms = (overlap_k * t_core0_rep + t_gpu_wiiu) if is_3d else t_gpu_wiiu
    gpu_backpressure = max(0.0, t_gpu_finish_ms - t_cpu_wiiu)
    if is_real_hw:
        t_work = max(t_cpu_wiiu, t_gpu_eff, t_gpu_finish_ms)
        if c_fps > 0.0:
            t_work = max(t_work, 1000.0 / c_fps)
    else:
        t_work = max(t_cpu_wiiu, t_gpu_eff, t_gpu_finish_ms) + WIIU_FRAME_OVERHEAD_MS

    # 4. Frame pacing under ACNH's 30 Hz soft cap:
    #    - Uncapped (smooth 30-Hz-capped average): 1000 / max(33.333, t_work)
    #    - Swap1Q (shipped SwapInterval=1, 60 Hz HW flip w/ 30 FPS cap): 60 / max(2, ceil(t_work / 16.6667)) -> 30/20/15/12/10 fps
    #    - Swap2Q (strict SwapInterval=2, 30 Hz HW flip): 60 / (2 * max(1, ceil(t_work / 33.3334))) -> 30/15/10/7.5 fps
    fps_swap2_smooth = c_fps if is_real_hw else (1000.0 / max(33.333, t_work))
    vblanks_s1_cap30 = max(2, int(math.ceil(t_work / 16.6667)))
    fps_swap1_cap30_quant = 60.0 / vblanks_s1_cap30
    vblanks_s2 = 2 * max(1, int(math.ceil(t_work / 33.3334)))
    fps_swap2_quant = 60.0 / vblanks_s2

    fps_swap1_smooth = c_fps if is_real_hw else (1000.0 / max(16.667, t_work))
    vblanks_s1 = max(1, int(math.ceil(t_work / 16.6667)))
    fps_swap1_quant = 60.0 / vblanks_s1

    bottleneck = "CPU (Core 1 guest)" if t_core1_eff >= max(t_core0_rep, t_gpu_finish_ms, t_gpu_eff) else (
        "CPU (Core 0 replay)" if t_core0_rep >= t_gpu_wiiu else "GPU (Latte 550 MHz)"
    )

    return {
        "cemu": {
            "fps": c_fps, "avg_ms": c_avg, "cpu_ms": c_cpu, "wait_ms": c_wait,
            "c1_active_ms": c_c1_active,
            "rep_ms": c_rep, "pres_ms": c_pres, "gpu_ms": c_gpu,
            "draws": eff_draws, "passes": c_passes, "dep_draws": eff_dep,
            "begin_rp": begin_rp, "w": c_w, "h": c_h,
            "drs_pct": int(round(c_drs * 100)),
        },
        "wiiu": {
            "res": f"{rw}x{rh}",
            "k_guest_eff": k_guest_eff,
            "k_rep_eff": k_rep_eff,
            "ax_floor_ms": ax_floor_ms,
            "use_c1_active": use_c1_active,
            "c1_vsync_capped": c1_vsync_capped,
            "t_core1_guest_ms": t_core1_eff,
            "t_core1_base_ms": t_core1_guest,
            "t_core0_hle_ms": t_core0_rep,
            "t_core0_rep_ms": t_core0_rep,
            "t_cpu_ms": t_cpu_wiiu,
            "t_gpu_struct_ms": gpu_struct_ms,
            "t_gpu_anal_ms": gpu_anal_ms,
            "t_gpu_anal_detail": gpu_anal,
            "t_gpu_ms": t_gpu_wiiu,
            "t_gpu_eff_ms": t_gpu_eff,
            "t_gpu_finish_ms": t_gpu_finish_ms,
            "gpu_backpressure_ms": gpu_backpressure,
            "t_work_ms": t_work,
            "fps_swap2_smooth": fps_swap2_smooth,
            "fps_swap1_cap30_quant": fps_swap1_cap30_quant,
            "fps_swap2_quant": fps_swap2_quant,
            "fps_swap1_smooth": fps_swap1_smooth,
            "fps_swap1_quant": fps_swap1_quant,
            "bottleneck": bottleneck,
        },
    }


def _sim_main_wiiu_arena(free_before_mib: int, reserve_mib: int, reserve_min_mib: int) -> dict:
    """Mirror runtime/core/main_wiiu.c allocate_guest_arena() & specs/memory_budget.toml."""
    fixed_prefix = int(_MEM_BUDGET["fixed_prefix_mib"])          # 50 MiB
    vpool_mib = int(_MEM_BUDGET["vpool_mib"])                    # 2 MiB
    guest_size = int(_MEM_BUDGET["cemu_guest_size_mib"])         # 838 MiB
    ideal_min_arena = int(_MEM_BUDGET["retail_guest_size_mib"])  # 736 MiB (50 + 2 + 684)
    retail_thresh = int(_MEM_BUDGET["retail_threshold_mib"])     # 750 MiB
    target = guest_size
    if free_before_mib > reserve_mib and target > free_before_mib - reserve_mib:
        target = (free_before_mib - reserve_mib) & ~3
        if target < ideal_min_arena and free_before_mib >= ideal_min_arena + reserve_min_mib:
            target = ideal_min_arena
    heap_max = max(0, (target - fixed_prefix - vpool_mib) & ~1)
    # Root overhead from specs/memory_budget.toml [root_overhead] (8 MiB both retail & Cemu: 6M+2M / 2M+6M).
    root_overhead = (
        _MEM_BUDGET["root_overhead_retail_mib"]
        if heap_max < retail_thresh
        else _MEM_BUDGET["root_overhead_cemu_mib"]
    )
    max_total = max(0, heap_max - root_overhead)
    non_arena_budget = max(0, free_before_mib - target)
    return {
        "free_before_mib": free_before_mib,
        "arena_mib": target,
        "heap_max_mib": heap_max,
        "root_overhead_mib": root_overhead,
        "max_total_mib": max_total,
        "non_arena_budget_mib": non_arena_budget,
    }


# Total watermark-verified AppStaticHeap child trims applied automatically by loader.c in retail mode
# (heap_max < 750 MiB) relative to Cemu 838M defaults.
RETAIL_APP_STATIC_TRIM_MIB = 48.75


def _sim_loader_cothers(max_total_mib: int | float, base_budgets: dict | None, heap_max_mib: int | None = None) -> dict:
    """Mirror runtime/core/loader.c retail-adaptive heap budgets synced from specs/memory_budget.toml."""
    retail_thresh = int(_MEM_BUDGET["retail_threshold_mib"])
    retail_mode = (heap_max_mib is not None and heap_max_mib < retail_thresh) or (heap_max_mib is None and max_total_mib < (retail_thresh - 10))
    if retail_mode:
        fixed5 = list(RETAIL_HEAP_TABLE[:5])
        cothers = max(RETAIL_HEAP_TABLE[5], round(max_total_mib - sum(fixed5), 2))
        b = fixed5 + [cothers]
        cothers_floor = _MEM_BUDGET["cothers_floor_retail_mib"]
        app_reserve = float(_MEM_BUDGET["app_static_reserve_retail_mib"])
    elif base_budgets:
        b = [
            base_budgets["cSys"],
            base_budgets["cGfx"],
            base_budgets["cRes"],
            base_budgets["cSnd"],
            base_budgets["cScene"],
            base_budgets["cOthers"],
        ]
        cothers_floor = _MEM_BUDGET["cothers_floor_cemu_mib"]
        app_reserve = float(_MEM_BUDGET["app_static_reserve_cemu_mib"])
    else:
        b = list(CEMU_HEAP_TABLE)
        cothers_floor = _MEM_BUDGET["cothers_floor_cemu_mib"]
        app_reserve = float(_MEM_BUDGET["app_static_reserve_cemu_mib"])

    total = round(sum(b), 2)
    scaled_all = False
    if total > max_total_mib > 0:
        shortfall = round(total - max_total_mib, 2)
        if b[5] > cothers_floor:
            cut = min(shortfall, round(b[5] - cothers_floor, 2))
            b[5] = round(b[5] - cut, 2)
            total = round(total - cut, 2)
        if total > max_total_mib:
            scaled_all = True
            b = [round(x * max_total_mib / total, 2) for x in b]
            total = round(sum(b), 2)
    b = [int(x) if float(x).is_integer() else round(float(x), 2) for x in b]
    total_clean = int(total) if float(total).is_integer() else round(float(total), 2)
    return {
        "retail_mode": retail_mode,
        "total_mib": total_clean,
        "table": list(b),
        "cSys": b[0],
        "cGfx": b[1],
        "cRes": b[2],
        "cSnd": b[3],
        "cScene": b[4],
        "cOthers": b[5],
        "app_static_mib": round(max(0.0, float(b[5]) - app_reserve), 2),
        "scaled_all": scaled_all,
    }


def analyze_memory_and_loading(parsed: dict, calib: dict | None = None) -> dict:
    """Evaluate real 1 GiB MEM2 headroom (retail 855M / Aroma 850M), retail heaps, MEM1, and IOS-FS loading."""
    if calib is None:
        calib = DEFAULT_CALIB
    mem = parsed["mem_info"]
    fs_info = parsed["fs_info"]
    windows_5s = parsed["windows_5s"]
    frames = parsed["frames"]
    all_samples = windows_5s or frames
    is_hw = parsed["is_real_hw"]
    is_cemu_712m = parsed["is_cemu_712m"]
    is_cemu_844m = parsed.get("is_cemu_844m_balloon", False)

    m2_vals = [f["m2_free_mb"] for f in (windows_5s + frames) if f.get("m2_free_mb", 0) > 0]
    m1_vals = [f["m1_free_kb"] for f in (windows_5s + frames) if f.get("m1_free_kb", 0) > 0]
    min_m2_free = min(m2_vals, default=0)
    last_m2_free = all_samples[-1]["m2_free_mb"] if all_samples else 0
    min_m1_free_kb = min(m1_vals, default=0)
    max_rt_fb = max((f.get("rt_fb", 0) for f in (frames or windows_5s)), default=0)

    init_m2 = mem["initial_mem2_mib"] or (int(WIIU_REAL_USABLE_MEM2_MIB) if is_hw else 1014)
    after_arena_m2 = mem["mem2_after_arena_mib"]
    ghost_ram_mb = 0.0 if is_hw else max(0.0, float(init_m2) - WIIU_REAL_USABLE_MEM2_MIB)
    naive_static_delta = float(min_m2_free) - ghost_ram_mb

    if after_arena_m2 is not None:
        non_arena_used_raw = max(0.0, float(after_arena_m2 - min_m2_free))
    else:
        non_arena_used_raw = max(0.0, float(init_m2 - (mem["guest_arena_mib"] or 712) - min_m2_free))

    # Retail cache caps save ~11-12 MiB vs Cemu (16M vs 24M shader cache, 12M vs 16M tex cache)
    retail_cache_cap_delta = 0.0 if is_hw else 11.0
    non_arena_est_retail = max(0.0, non_arena_used_raw - retail_cache_cap_delta)

    # Dynamic guest_arena sizing on real retail Wii U (855 MiB measured, 844 MiB Aroma floor)
    reserve_mib = mem["reserve_mib"] if mem["reserve_mib"] is not None else int(_MEM_BUDGET["mem2_non_arena_ideal_mib"])
    reserve_min_mib = mem["reserve_min_mib"] if mem["reserve_min_mib"] is not None else int(_MEM_BUDGET["mem2_non_arena_min_mib"])
    retail_855 = _sim_main_wiiu_arena(int(WIIU_REAL_USABLE_MEM2_MIB), reserve_mib, reserve_min_mib)
    retail_844 = _sim_main_wiiu_arena(int(WIIU_AROMA_MEM2_MIB), reserve_mib, reserve_min_mib)

    if is_hw:
        retail_non_arena_free_855 = float(min_m2_free)
        aroma_delta = max(0.0, float(init_m2) - WIIU_AROMA_MEM2_MIB)
        retail_non_arena_free_844 = float(min_m2_free) - aroma_delta
        mem2_formula = "measured on real Wii U hardware"
    elif is_cemu_844m:
        bal_target = float(mem["balloon_target_mib"])
        retail_non_arena_free_844 = float(min_m2_free) - (bal_target - WIIU_AROMA_MEM2_MIB)
        retail_non_arena_free_855 = retail_non_arena_free_844 + (WIIU_REAL_USABLE_MEM2_MIB - WIIU_AROMA_MEM2_MIB)
        mem2_formula = f"measured directly on Cemu retail-{int(bal_target)}M balloon ({min_m2_free}M Aroma / +11M retail 855M)"
    elif is_cemu_712m:
        # Calibrated direct Cemu Retail -> Real Wii U formula from real_wiiu_boot4..7.log:
        #   retail 855M: real_wiiu_m2_free = cemu_712m_m2_free - 148 MiB
        #   Aroma  844M: real_wiiu_m2_free = cemu_712m_m2_free - 159 MiB
        retail_non_arena_free_855 = float(min_m2_free - CEMU_712M_TO_RETAIL_855_DELTA)
        retail_non_arena_free_844 = float(min_m2_free - CEMU_712M_TO_AROMA_844_DELTA)
        mem2_formula = f"cemu_retail ({min_m2_free}M) - {CEMU_712M_TO_RETAIL_855_DELTA}M (855M) / -{CEMU_712M_TO_AROMA_844_DELTA}M (844M)"
    else:
        retail_non_arena_free_855 = float(retail_855["non_arena_budget_mib"]) - non_arena_est_retail
        retail_non_arena_free_844 = float(retail_844["non_arena_budget_mib"]) - non_arena_est_retail
        mem2_formula = "dynamic non-arena projection (legacy >736M Cemu arena)"

    if retail_non_arena_free_855 < 0:
        mem2_status = (
            f"NATIVE MEM2 OOM RISK ({retail_non_arena_free_855:+.0f} MiB on 855M retail!)"
        )
    elif retail_non_arena_free_855 < 20:
        mem2_status = f"CRITICAL TIGHT ({retail_non_arena_free_855:+.0f} MiB free on 855M retail)"
    elif retail_non_arena_free_855 < 35:
        mem2_status = f"SAFE-TIGHT ({retail_non_arena_free_855:+.0f} MiB free on 855M retail)"
    else:
        mem2_status = f"SAFE ({retail_non_arena_free_855:+.0f} MiB free on 855M retail)"

    # Retail Guest Heap / cOthers check synced from specs/memory_budget.toml
    wm_peaks = mem.get("wm_peaks", {})
    wm_app_used = wm_peaks.get("AppStaticHeap", {}).get("used_mib")
    wm_cothers_used = wm_peaks.get("cOthers", {}).get("used_mib")
    retail_heaps_855 = _sim_loader_cothers(retail_855["max_total_mib"], mem.get("patched_budgets"), retail_855["heap_max_mib"])
    retail_heaps_844 = _sim_loader_cothers(retail_844["max_total_mib"], mem.get("patched_budgets"), retail_844["heap_max_mib"])

    log_heap_max = mem.get("heap_max_mib") or (int(_MEM_BUDGET["retail_heap_max_mib"]) if (is_hw or is_cemu_712m) else 786)
    projected_retail_app_used = None
    if wm_app_used is not None:
        if not is_hw and log_heap_max >= int(_MEM_BUDGET["retail_threshold_mib"]) and retail_heaps_855["retail_mode"]:
            projected_retail_app_used = round(max(0.0, wm_app_used - RETAIL_APP_STATIC_TRIM_MIB), 1)
        else:
            projected_retail_app_used = round(wm_app_used, 1)

    table_str = f"{retail_heaps_855['table']} ({retail_heaps_855['total_mib']}/{retail_855['heap_max_mib']} MiB)"
    cothers_starved = False
    cothers_deficit_mib = 0.0
    cothers_floor_mib = _MEM_BUDGET["cothers_floor_retail_mib"]
    if projected_retail_app_used is not None and retail_heaps_855["app_static_mib"] < projected_retail_app_used:
        cothers_starved = True
        cothers_deficit_mib = round(projected_retail_app_used - retail_heaps_855["app_static_mib"], 1)
        cothers_status = (
            f"GUEST HEAP STARVATION RISK: table={table_str}, "
            f"AppStatic={retail_heaps_855['app_static_mib']}M < demand {projected_retail_app_used:.1f}M (-{cothers_deficit_mib:.1f}M)"
        )
    elif retail_heaps_855["scaled_all"]:
        cothers_starved = True
        cothers_deficit_mib = float(max(0, cothers_floor_mib - retail_heaps_855["cOthers"]))
        cothers_status = f"SCALED ALL 6 HEAPS: table={table_str}"
    elif projected_retail_app_used is not None:
        surplus_855 = retail_heaps_855["app_static_mib"] - projected_retail_app_used
        surplus_844 = retail_heaps_844["app_static_mib"] - projected_retail_app_used
        cothers_status = (
            f"OK (table {table_str} | 855M AppStatic={retail_heaps_855['app_static_mib']}M vs "
            f"{projected_retail_app_used:.1f}M [{surplus_855:+.1f}M]; Aroma 844M [{surplus_844:+.1f}M])"
        )
    else:
        cothers_status = f"OK (retail table {table_str}, cOthers={retail_heaps_855['cOthers']}M >= {cothers_floor_mib}M floor)"

    # Component-based Real-Wii-U Loading Time Model (calibrated from real_wiiu_boot4..7.log IOS-FS: 5.4-7.6 MB/s, ~10 ms/rd)
    t_rpl_done = fs_info.get("rpl_done_ts") or 1.57
    t_first_frame = all_samples[0]["ts"] if all_samples else 0.0
    t_first_title = next((f["ts"] for f in all_samples if f["draws"] > 55), None)
    t_first_3d = next(
        (f["ts"] for f in all_samples if SCENE_META.get(classify_window_scene(f, is_hw), {}).get("is_3d")),
        None,
    )

    scene_load_cemu_s = None
    t_scene3_start = fs_info.get("scene_ts", {}).get(3)
    if t_scene3_start is None and parsed["stage_events"]:
        # Use first 3D target stage request (cDeparture / cTitle / MainField) as scene load start
        st_3d = [
            s["ts"] for s in parsed["stage_events"]
            if s["stage"].lower() in ("cdeparture", "ctitle", "ccharamake", "cmainfielddemolanding", "cfrontofairport", "mainfield")
        ]
        if st_3d:
            t_scene3_start = st_3d[0]
    if t_scene3_start is None and t_first_title is not None:
        post_title_s0 = [s["ts"] for s in parsed["swap_events"] if s["interval"] == 0 and s["ts"] > t_first_title + 2.0]
        if post_title_s0:
            t_scene3_start = post_title_s0[0]
    t_scene3_end = None
    if t_scene3_start is not None:
        if t_first_3d and t_first_3d > t_scene3_start:
            t_scene3_end = t_first_3d
        else:
            post_s3_s1 = [s["ts"] for s in parsed["swap_events"] if s["interval"] == 1 and s["ts"] > t_scene3_start]
            if post_s3_s1:
                t_scene3_end = post_s3_s1[0]
    if t_scene3_start is not None and t_scene3_end is not None and t_scene3_end > t_scene3_start:
        scene_load_cemu_s = t_scene3_end - t_scene3_start

    used_unlocked_or_60hz_load = any(s["interval"] in (0, 1) for s in parsed["swap_events"])
    vsync_tax = 1.0 if used_unlocked_or_60hz_load else 1.8

    io_snaps = fs_info.get("io_stats", [])
    has_fs_telemetry = len(io_snaps) > 0

    def _snap_near(target_ts: float | None) -> dict | None:
        if not io_snaps or target_ts is None:
            return None
        earlier = [s for s in io_snaps if s["ts"] <= target_ts + 2.5]
        return earlier[-1] if earlier else io_snaps[0]

    # Calibrated Real Wii U IOS-FS throughput & latency from real_wiiu_boot4..7.log:
    #   boot4: 7.1 MB/s (10.7 ms/rd), boot6: 7.6 MB/s (10.8 ms/rd), boot7: 5.4 MB/s (15.2 ms/rd)
    STORAGE_PROFILES = {
        "mlc": (7.6, 0.0090),   # Real Wii U IOS-FS MLC / fast SD: ~7.6 MB/s, ~9.0 ms/rd
        "usb": (6.5, 0.0100),   # Real Wii U IOS-FS USB 2.0:       ~6.5 MB/s, ~10.0 ms/rd
        "sd":  (5.4, 0.0105),   # Real Wii U IOS-FS Front SD:      ~5.4 MB/s, ~10.5 ms/rd
    }
    RPL_TOTAL_MB = 66.4
    NSO_IDX_MB = 18.2

    k_guest_boot = resolve_k_guest(calib, "boot", False)
    k_boot_cpu = k_guest_boot

    def _project_phase(
        cemu_s: float,
        rpl_cemu_s: float,
        rpl_mb: float,
        disk_mb: float,
        reads: int,
        cemu_io_s: float,
        cemu_decomp_s: float | None,
        fixed_vsync_s: float,
        telemetry_source: str,
    ) -> dict:
        if is_hw:
            return {
                "cemu_s": round(cemu_s, 1),
                "mlc_s": round(cemu_s, 1),
                "usb_s": round(cemu_s, 1),
                "sd_s": round(cemu_s, 1),
                "disk_mb": round(disk_mb, 1),
                "reads": reads,
                "source": telemetry_source,
            }
        non_rpl_cemu = max(0.0, cemu_s - rpl_cemu_s - fixed_vsync_s)
        active_cpu_cemu = max(0.0, non_rpl_cemu - cemu_io_s)
        if cemu_decomp_s is not None:
            dec_s = min(active_cpu_cemu, cemu_decomp_s)
            guest_s = max(0.0, active_cpu_cemu - dec_s)
            # Measured boot4..7 LZ4 decomp on Espresso ~6.5x Cemu, lifted boot CPU ~1.25x
            cpu_wiiu = dec_s * 6.5 + guest_s * k_guest_boot
        else:
            cpu_wiiu = active_cpu_cemu * k_boot_cpu

        out = {
            "cemu_s": round(cemu_s, 1),
            "disk_mb": round(rpl_mb + disk_mb, 1),
            "reads": reads,
            "cpu_wiiu_s": round(cpu_wiiu, 1),
            "fixed_vsync_s": round(fixed_vsync_s, 1),
            "source": telemetry_source,
        }
        for sk, (bw_mbps, seek_s) in STORAGE_PROFILES.items():
            rpl_wiiu = (rpl_mb / bw_mbps + 0.50) if rpl_mb > 0 else 0.0
            # IOS-FS per-read IPC overhead dominates small reads (measured ~10 ms/rd)
            io_wiiu = max(disk_mb / bw_mbps, reads * seek_s) if disk_mb > 0 else 0.0
            active_wiiu = max(cpu_wiiu, io_wiiu) + 0.35 * min(cpu_wiiu, io_wiiu)
            total_s = (rpl_wiiu + active_wiiu + fixed_vsync_s) * vsync_tax
            out[f"{sk}_s"] = round(total_s, 1)
            if sk == "mlc":
                out["mlc_rpl_s"] = round(rpl_wiiu, 1)
                out["mlc_io_s"] = round(io_wiiu, 1)
        return out

    # Phase 1: Boot -> First Frame
    boot_ff = None
    s_boot = _snap_near(t_first_frame) if t_first_frame > 0 else None
    if t_first_frame > 0:
        if s_boot:
            ff_disk_mb = NSO_IDX_MB + s_boot["disk_mb"] + s_boot["save_mb"]
            ff_reads = s_boot["reads"] + s_boot["save_reads"] + 16
            ff_io_cemu = (s_boot["io_ms"] + s_boot["save_ms"]) / 1000.0 + 0.08
            ff_dec_cemu = s_boot["decomp_ms"] / 1000.0
            src = "measured [fs] io_stats"
        else:
            ff_disk_mb = NSO_IDX_MB + 88.0
            ff_reads = 600
            ff_io_cemu = 0.25
            ff_dec_cemu = None
            src = "calibrated est (no [fs] io_stats)"
        boot_ff = _project_phase(
            t_first_frame, t_rpl_done, RPL_TOTAL_MB,
            ff_disk_mb, ff_reads, ff_io_cemu, ff_dec_cemu, 0.0, src,
        )

    # Phase 2: First Frame -> Title/Boot Menu
    ff_to_title = None
    boot_title = None
    if t_first_title is not None and t_first_frame > 0 and t_first_title > t_first_frame:
        dt_ft = t_first_title - t_first_frame
        s_title = _snap_near(t_first_title)
        if s_title and s_boot:
            ft_disk_mb = max(0.0, (s_title["disk_mb"] + s_title["save_mb"]) - (s_boot["disk_mb"] + s_boot["save_mb"]))
            ft_reads = max(0, (s_title["reads"] + s_title["save_reads"]) - (s_boot["reads"] + s_boot["save_reads"]))
            ft_io_cemu = max(0.0, ((s_title["io_ms"] + s_title["save_ms"]) - (s_boot["io_ms"] + s_boot["save_ms"])) / 1000.0)
            ft_dec_cemu = max(0.0, (s_title["decomp_ms"] - s_boot["decomp_ms"]) / 1000.0)
            src_ft = "measured [fs] io_stats"
        else:
            ft_disk_mb = 31.4
            ft_reads = 200
            ft_io_cemu = 0.15
            ft_dec_cemu = None
            src_ft = "calibrated est (no [fs] io_stats)"
        fixed_splash_s = min(4.0, dt_ft * 0.25)
        ff_to_title = _project_phase(
            dt_ft, 0.0, 0.0, ft_disk_mb, ft_reads, ft_io_cemu, ft_dec_cemu, fixed_splash_s, src_ft,
        )
        if boot_ff:
            boot_title = {
                "cemu_s": round(t_first_title, 1),
                "mlc_s": round(boot_ff["mlc_s"] + ff_to_title["mlc_s"], 1),
                "usb_s": round(boot_ff["usb_s"] + ff_to_title["usb_s"], 1),
                "sd_s": round(boot_ff["sd_s"] + ff_to_title["sd_s"], 1),
                "disk_mb": round(boot_ff["disk_mb"] + ff_to_title["disk_mb"], 1),
                "reads": boot_ff["reads"] + ff_to_title["reads"],
                "mlc_rpl_s": boot_ff.get("mlc_rpl_s", 0.0),
                "mlc_io_s": round(boot_ff.get("mlc_io_s", 0.0) + ff_to_title.get("mlc_io_s", 0.0), 1),
                "cpu_wiiu_s": round(boot_ff.get("cpu_wiiu_s", 0.0) + ff_to_title.get("cpu_wiiu_s", 0.0), 1),
                "fixed_vsync_s": round(ff_to_title.get("fixed_vsync_s", 0.0), 1),
                "source": src_ft,
            }

    # Phase 3: Stage Request -> 3D Scene Load
    scene_island = None
    if scene_load_cemu_s is not None:
        s_s3_0 = _snap_near(t_scene3_start)
        s_s3_1 = _snap_near(t_scene3_end)
        if s_s3_0 and s_s3_1 and s_s3_1["ts"] > s_s3_0["ts"]:
            s3_disk_mb = max(0.0, (s_s3_1["disk_mb"] + s_s3_1["save_mb"]) - (s_s3_0["disk_mb"] + s_s3_0["save_mb"]))
            s3_reads = max(0, (s_s3_1["reads"] + s_s3_1["save_reads"]) - (s_s3_0["reads"] + s_s3_0["save_reads"]))
            s3_io_cemu = max(0.0, ((s_s3_1["io_ms"] + s_s3_1["save_ms"]) - (s_s3_0["io_ms"] + s_s3_0["save_ms"])) / 1000.0)
            s3_dec_cemu = max(0.0, (s_s3_1["decomp_ms"] - s_s3_0["decomp_ms"]) / 1000.0)
            src_s3 = "measured [fs] io_stats"
        else:
            s3_disk_mb = 25.0
            s3_reads = 150
            s3_io_cemu = 0.15
            s3_dec_cemu = None
            src_s3 = "calibrated est (no [fs] io_stats)"
        scene_island = _project_phase(
            scene_load_cemu_s, 0.0, 0.0, s3_disk_mb, s3_reads, s3_io_cemu, s3_dec_cemu, 0.0, src_s3,
        )

    # Measured IOS-FS bandwidth summary if [fs] io_stats exists
    measured_io = None
    if io_snaps:
        last_io = io_snaps[-1]
        if last_io["io_ms"] > 0 and last_io["reads"] > 0:
            measured_io = {
                "reads": last_io["reads"],
                "disk_mb": last_io["disk_mb"],
                "io_ms": last_io["io_ms"],
                "decomp_ms": last_io["decomp_ms"],
                "mb_per_s": round(last_io["disk_mb"] / (last_io["io_ms"] / 1000.0), 2),
                "ms_per_read": round(last_io["io_ms"] / last_io["reads"], 2),
            }

    return {
        "init_m2_mib": init_m2,
        "after_arena_m2_mib": after_arena_m2,
        "guest_arena_mib": mem["guest_arena_mib"],
        "heap_max_mib": mem["heap_max_mib"],
        "is_cemu_712m": is_cemu_712m,
        "mem2_formula": mem2_formula,
        "ghost_ram_mib": round(ghost_ram_mb, 1),
        "cemu_min_m2_free_mib": min_m2_free,
        "cemu_last_m2_free_mib": last_m2_free,
        "non_arena_used_raw_mib": round(non_arena_used_raw, 1),
        "non_arena_est_retail_mib": round(non_arena_est_retail, 1),
        "reserve_mib": reserve_mib,
        "reserve_min_mib": reserve_min_mib,
        "retail_855": retail_855,
        "retail_844": retail_844,
        "retail_heaps_855": retail_heaps_855,
        "retail_heap_table": retail_heaps_855["table"],
        "wm_app_static_used_mib": wm_app_used,
        "wm_cothers_used_mib": wm_cothers_used,
        "cothers_starved": cothers_starved,
        "cothers_deficit_mib": cothers_deficit_mib,
        "cothers_status": cothers_status,
        "real_wiiu_min_m2_free_mib": round(retail_non_arena_free_855, 1),
        "real_wiiu_aroma_844_m2_free_mib": round(retail_non_arena_free_844, 1),
        "naive_static_delta_mib": round(naive_static_delta, 1),
        "mem2_status": mem2_status,
        "min_m1_free_kib": min_m1_free_kb,
        "max_mem2_rt_fallbacks": max_rt_fb,
        "used_60hz_load": used_unlocked_or_60hz_load,
        "has_fs_telemetry": has_fs_telemetry,
        "measured_io": measured_io,
        "boot_to_first_frame": boot_ff,
        "first_frame_to_title": ff_to_title,
        "boot_to_title": boot_title,
        "scene_load_to_3d": scene_island,
    }


# ---------------------------------------------------------------------------
# [cpuprof] & [perf-hooks] summaries
# ---------------------------------------------------------------------------
def summarize_cpuprof_for_rows(parsed: dict, rows: list[dict]) -> dict | None:
    """Aggregate [cpuprof] sampling windows overlapping the given scene rows."""
    cprofs = parsed.get("cpuprof", [])
    if not cprofs or not rows:
        return None
    t_lo = min(r["ts"] for r in rows) - 4.5
    t_hi = max(r["ts"] for r in rows) + 2.5
    matched = [c for c in cprofs if t_lo <= c["ts"] <= t_hi and c["samp"] > 0]
    if not matched:
        return None

    agg = {k: defaultdict(list) for k in ("self", "pc", "incl", "wk")}
    for c in matched:
        for k in agg:
            for sym, pct in c[k]:
                agg[k][sym].append(pct)

    def _top(d: dict, n: int = 5) -> list[tuple[str, float]]:
        ranked = [(sym, sum(vals) / len(matched)) for sym, vals in d.items()]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return [(s, round(v, 1)) for s, v in ranked[:n]]

    return {
        "windows": len(matched),
        "cpu_pct": round(statistics.median(c["cpu_pct"] for c in matched), 1),
        "wait_pct": round(statistics.median(c["wait_pct"] for c in matched), 1),
        "rpc_pct": round(statistics.median(c["rpc_pct"] for c in matched), 1),
        "wk_avg": round(statistics.median(c["wk_avg"] for c in matched), 2),
        "top_self": _top(agg["self"], 5),
        "top_pc": _top(agg["pc"], 5),
        "top_incl": _top(agg["incl"], 5),
        "top_wk": _top(agg["wk"], 4),
    }


def summarize_perf_hooks_for_rows(rows: list[dict]) -> dict | None:
    """Summarize [perf-hooks] stats paired to a scene's windows."""
    phs = [r["perf_hook"] for r in rows if r.get("perf_hook")]
    if not phs:
        return None
    last = phs[-1]
    first = phs[0]
    shd_r = max(0, last["shd_run"] - first["shd_run"]) if len(phs) > 1 else last["shd_run"]
    shd_s = max(0, last["shd_skip"] - first["shd_skip"]) if len(phs) > 1 else last["shd_skip"]
    env_r = max(0, last["env_run"] - first["env_run"]) if len(phs) > 1 else last["env_run"]
    env_s = max(0, last["env_skip"] - first["env_skip"]) if len(phs) > 1 else last["env_skip"]
    cl_r = max(0, last["cloth_run"] - first["cloth_run"]) if len(phs) > 1 else last["cloth_run"]
    cl_s = max(0, last["cloth_skip"] - first["cloth_skip"]) if len(phs) > 1 else last["cloth_skip"]
    wao_r = max(0, last["wao_run"] - first["wao_run"]) if len(phs) > 1 else last["wao_run"]
    wao_s = max(0, last["wao_skip"] - first["wao_skip"]) if len(phs) > 1 else last["wao_skip"]
    pc_c = max(0, last["prop_culled"] - first["prop_culled"]) if len(phs) > 1 else last["prop_culled"]
    pc_t = max(0, last["prop_tested"] - first["prop_tested"]) if len(phs) > 1 else last["prop_tested"]

    def _pct(skip: int, run: int) -> float:
        tot = skip + run
        return round(100.0 * skip / tot, 1) if tot > 0 else 0.0

    return {
        "cpu_ema_ms": round(statistics.median(p["cpu_ema_ms"] for p in phs), 1),
        "pressure": round(statistics.median(p["pressure"] for p in phs), 2),
        "shd_skip_pct": _pct(shd_s, shd_r),
        "env_skip_pct": _pct(env_s, env_r),
        "cloth_skip_pct": _pct(cl_s, cl_r),
        "wao_skip_pct": _pct(wao_s, wao_r),
        "prop_cull_pct": round(100.0 * pc_c / pc_t, 1) if pc_t > 0 else 0.0,
        "catchup": last["catchup"],
    }


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = min(len(s) - 1, int(math.ceil(k)))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def analyze_hitches_and_stability(parsed: dict, groups: dict, mem_load: dict) -> dict:
    """Audit raw (unfiltered) 3D frame-time hitches, freezes, tex2d_pool stalls, and LRU evictions."""
    sr = parsed.get("stability_raw") or {}
    all_3d_max: list[float] = []
    per_scene: dict[str, dict] = {}
    for gname, gdata in groups.items():
        if not gdata.get("is_3d"):
            continue
        raw_rows = gdata.get("raw") or []
        peaks = [float(r["max_ms"]) for r in raw_rows if r.get("max_ms", 0.0) > 0.0]
        if not peaks:
            peaks = [float(r["avg_ms"]) for r in raw_rows if r.get("avg_ms", 0.0) > 0.0]
        all_3d_max.extend(peaks)
        per_scene[gname] = {
            "windows": len(raw_rows),
            "p50_max_ms": round(_percentile(peaks, 50.0), 1),
            "p95_max_ms": round(_percentile(peaks, 95.0), 1),
            "worst_ms": round(max(peaks), 1) if peaks else 0.0,
            "hitch_60ms": sum(1 for x in peaks if x >= 60.0),
            "freeze_250ms": sum(1 for x in peaks if x >= 250.0),
        }

    return {
        "windows_3d": len(all_3d_max),
        "p50_max_ms": round(_percentile(all_3d_max, 50.0), 1),
        "p95_max_ms": round(_percentile(all_3d_max, 95.0), 1),
        "worst_hitch_ms": round(max(all_3d_max), 1) if all_3d_max else 0.0,
        "hitch_60ms_windows": sum(1 for x in all_3d_max if x >= 60.0),
        "freeze_250ms_windows": sum(1 for x in all_3d_max if x >= 250.0),
        "t2w_wraps": int(sr.get("t2w_wraps", 0)),
        "t2w_events": int(sr.get("t2w_events", 0)),
        "t2w_max_burst": int(sr.get("t2w_max_burst", 0)),
        "lru_evict_events": int(sr.get("lru_evict_events", 0)),
        "lru_evict_textures": int(sr.get("lru_evict_textures", 0)),
        "lru_evict_max_batch": int(sr.get("lru_evict_max_batch", 0)),
        "ring_wrap_events": int(sr.get("ring_wrap_events", 0)),
        "ring_total_wraps": int(sr.get("ring_total_wraps", 0)),
        "ring_reuse_waits": int(sr.get("ring_reuse_waits", 0)),
        "ring_max_wait_us": int(sr.get("ring_max_wait_us", 0)),
        "oob_guard_events": int(sr.get("oob_guard_events", 0)),
        "rt_fb": int(mem_load.get("max_mem2_rt_fallbacks", 0)),
        "per_scene": per_scene,
    }


def print_hitch_audit(stab: dict):
    """Print the [Hitch & Freeze Stability Audit] block (never hides raw spikes!)."""
    print("\n  [Hitch & Freeze Stability Audit (Unfiltered 3D Windows)]")
    if stab["windows_3d"] > 0:
        print(
            f"    - 3D Peak Frame : p50={stab['p50_max_ms']:.1f}ms | p95={stab['p95_max_ms']:.1f}ms | "
            f"worst={stab['worst_hitch_ms']:.1f}ms | hitches(>=60ms)={stab['hitch_60ms_windows']}/{stab['windows_3d']} | "
            f"freezes(>=250ms)={stab['freeze_250ms_windows']}/{stab['windows_3d']}"
        )
    else:
        print("    - 3D Peak Frame : no 3D windows captured")
    t2w_tag = "PASS (0 GPU stalls)" if stab["t2w_wraps"] == 0 else f"WARN ({stab['t2w_wraps']} GPU wait-ts stalls, max_burst={stab['t2w_max_burst']})"
    ring_tag = (
        "PASS (0 ring stalls)" if stab.get("ring_reuse_waits", 0) == 0
        else f"FAIL ({stab['ring_reuse_waits']} reuse_waits, max={stab['ring_max_wait_us']/1000.0:.1f}ms)"
    )
    oob_tag = "0" if stab.get("oob_guard_events", 0) == 0 else f"{stab['oob_guard_events']} WARN"
    print(
        f"    - Pool/LRU/RT   : tex2d_pool wraps t2w={stab['t2w_wraps']} [{t2w_tag}] | "
        f"LRU evicts={stab['lru_evict_events']} ({stab['lru_evict_textures']} tex, max_batch={stab['lru_evict_max_batch']}) | "
        f"RT fallbacks fb={stab['rt_fb']}"
    )
    print(
        f"    - Ring/OOB      : ubo_ring wraps={stab.get('ring_total_wraps', 0)} [{ring_tag}] | "
        f"oob-guard={oob_tag}"
    )
    for gname, sd in stab.get("per_scene", {}).items():
        print(
            f"        * {gname:38s}: p50={sd['p50_max_ms']:5.1f}ms p95={sd['p95_max_ms']:6.1f}ms "
            f"worst={sd['worst_ms']:6.1f}ms (>=60ms:{sd['hitch_60ms']}/{sd['windows']}, >=250ms:{sd['freeze_250ms']}/{sd['windows']})"
        )


# ---------------------------------------------------------------------------
# --gate-30fps Real Wii U 30-FPS Pass/Fail Gate
# ---------------------------------------------------------------------------
def evaluate_gate_30fps(
    path: Path,
    calib: dict,
    shader_profile: str = "optimized",
) -> dict:
    """Evaluate a Cemu 2.6 Retail-712M (or Real Wii U) log against 30-FPS Real Wii U Pass/Fail thresholds."""
    parsed = parse_acnh_log(path)
    primary_rows = parsed["windows_5s"] or parsed["frames"]
    source_tag = "ACNH/5S" if parsed["windows_5s"] else "ACNH GX2"
    groups = classify_and_filter_windows(primary_rows, parsed["is_real_hw"])
    mem_load = analyze_memory_and_loading(parsed, calib)
    stability = analyze_hitches_and_stability(parsed, groups, mem_load)

    hw_features = parsed.get("hw_features") or {}
    ax_floor = float(calib.get("ax_floor_ms", WIIU_AX_BUS_FLOOR_MS))
    sprof_key = "optimized" if shader_profile == "both" else shader_profile

    scene_results = []
    any_3d_fail = False
    has_3d_scene = False

    for gname, gdata in groups.items():
        warm = gdata["warm"]
        raw = gdata["raw"]
        meta = gdata["meta"]
        is_3d = gdata["is_3d"]
        scene_key = gdata["scene_key"]
        ps = summarize_passes(warm)

        pred = predict_wiiu_window(
            warm, ps, sprof_key, calib, is_3d,
            target_res=(1024, 576),
            scene_key=scene_key,
            is_real_hw=parsed["is_real_hw"],
            hw_features=hw_features,
        )
        c = pred["cemu"]
        w = pred["wiiu"]

        c1_limit = meta["gate_core1_ms"]
        c0_limit = meta["gate_core0_ms"]
        gpu_limit = meta["gate_gpu_ms"]
        work_limit = meta.get("gate_work_ms", 31.5)
        fps_limit = meta["gate_fps"]

        cemu_cpu_ceil = (c1_limit - ax_floor) / w["k_guest_eff"]
        cemu_rep_ceil = c0_limit / w["k_rep_eff"]

        pass_c1 = w["t_core1_guest_ms"] <= c1_limit
        pass_c0 = w["t_core0_rep_ms"] <= c0_limit
        pass_gpu = w["t_gpu_ms"] <= gpu_limit
        pass_work = w["t_work_ms"] <= work_limit
        pass_fps = (w["fps_swap2_quant"] >= fps_limit) and (w["fps_swap2_smooth"] >= fps_limit)

        scene_pass = pass_c1 and pass_c0 and pass_gpu and pass_work and pass_fps
        if is_3d:
            has_3d_scene = True
            if not scene_pass:
                any_3d_fail = True

        fails = []
        if not pass_c1:
            fails.append(f"C1(+{w['t_core1_guest_ms'] - c1_limit:.1f}ms)")
        if not pass_c0:
            fails.append(f"C0(+{w['t_core0_rep_ms'] - c0_limit:.1f}ms)")
        if not pass_gpu:
            fails.append(f"GPU(+{w['t_gpu_ms'] - gpu_limit:.1f}ms)")
        if not pass_work:
            fails.append(f"WORK({w['t_work_ms']:.1f}>{work_limit:.1f}ms)")
        if not pass_fps and not fails:
            fails.append(f"FPS_Q({w['fps_swap2_quant']:.1f}<{fps_limit:.1f})")

        scene_results.append({
            "scene": gname,
            "scene_key": scene_key,
            "is_3d": is_3d,
            "stages_seen": gdata["stages_seen"],
            "warm_count": len(warm),
            "raw_count": len(raw),
            "cemu": c,
            "wiiu": w,
            "thresholds": {
                "core1_ms": c1_limit,
                "core0_ms": c0_limit,
                "gpu_ms": gpu_limit,
                "work_ms": work_limit,
                "fps": fps_limit,
                "cemu_cpu_ceil_ms": round(cemu_cpu_ceil, 1),
                "cemu_rep_ceil_ms": round(cemu_rep_ceil, 2),
            },
            "checks": {
                "core1": pass_c1,
                "core0": pass_c0,
                "gpu": pass_gpu,
                "work": pass_work,
                "fps": pass_fps,
            },
            "pass": scene_pass,
            "fail_reasons": fails,
            "cpuprof": summarize_cpuprof_for_rows(parsed, warm) if is_3d else None,
            "perf_hooks": summarize_perf_hooks_for_rows(warm) if is_3d else None,
        })

    # Memory gates: Retail 855M >= 25 MiB, Aroma 844M >= 14 MiB, MEM1 >= 512 KiB
    mem2_855_pass = mem_load["real_wiiu_min_m2_free_mib"] >= 25.0
    mem2_844_pass = mem_load["real_wiiu_aroma_844_m2_free_mib"] >= 14.0
    mem1_pass = mem_load["min_m1_free_kib"] >= 512
    mem_pass = mem2_855_pass and mem2_844_pass and mem1_pass
    ring_pass = (stability.get("ring_reuse_waits", 0) == 0)
    t2w_pass = (stability.get("t2w_wraps", 0) == 0)

    overall_pass = has_3d_scene and (not any_3d_fail) and mem_pass and ring_pass and t2w_pass
    return {
        "path": str(path),
        "source": source_tag,
        "is_real_hw": parsed["is_real_hw"],
        "is_cemu_712m": parsed["is_cemu_712m"],
        "is_cemu_844m_balloon": parsed.get("is_cemu_844m_balloon", False),
        "hw_features": hw_features,
        "shader_profile": sprof_key,
        "k_rep": calib.get("k_rep"),
        "k_gpu_scale": float(calib["k_gpu_scale"]),
        "ax_floor_ms": ax_floor,
        "stage_events": parsed["stage_events"],
        "scenes": scene_results,
        "mem_and_load": mem_load,
        "stability": stability,
        "mem_checks": {
            "retail_855_pass": mem2_855_pass,
            "aroma_844_pass": mem2_844_pass,
            "mem1_pass": mem1_pass,
            "ring_pass": ring_pass,
            "t2w_pass": t2w_pass,
            "pass": mem_pass and ring_pass and t2w_pass,
        },
        "overall_pass": overall_pass,
    }


def print_gate_30fps(res: dict):
    """Print a clean, readable 30-FPS Real Wii U Pass/Fail Gate report."""
    p = Path(res["path"])
    mode = (
        "REAL WII U HARDWARE" if res["is_real_hw"] else
        "CEMU RETAIL-844M-FRAG -> REAL WII U" if res.get("is_cemu_844m_balloon") else
        "CEMU 2.6 RETAIL-712M -> REAL WII U" if res["is_cemu_712m"] else
        "CEMU -> REAL WII U"
    )
    ml = res["mem_and_load"]
    mc = res["mem_checks"]

    hf = res.get("hw_features") or {}
    c1_tbl = SCENE_K_C1_ACTIVE_RAW_LE_CACHE if hf.get("raw_le_cache") else SCENE_K_C1_ACTIVE
    rep_tbl = SCENE_K_REP_RAW_LE_CACHE if hf.get("raw_le_cache") else SCENE_K_REP
    cal_tag = "Wave Q17/R/S raw_le_cache" if hf.get("raw_le_cache") else "real_wiiu_wave_p_v26_boot9 + boot8"
    k_rep_str = (
        f"{res['k_rep']:.2f}x(override)" if res.get("k_rep") is not None else
        f"{rep_tbl['airport']:.2f}/{rep_tbl['charamake']:.1f}/{rep_tbl['flyover']:.1f}/{rep_tbl['island']:.1f}x"
        f"({'raw_le_cache' if hf.get('raw_le_cache') else 'boot9'})"
    )
    print("=" * 118)
    print(f"REAL WII U 30-FPS PASS/FAIL GATE | {p.name} ({mode} | telemetry={res['source']})")
    print(
        f"  Calibration ({cal_tag}): c1_active={c1_tbl['airport']:.2f}/{c1_tbl['charamake']:.2f}/{c1_tbl['flyover']:.2f}/{c1_tbl['island']:.2f}x "
        f"+ {res['ax_floor_ms']:.1f}ms AX | k_rep={k_rep_str} | k_gpu={res['k_gpu_scale']:.2f}x ({res['shader_profile']} @576p)"
    )
    if res["stage_events"]:
        st_str = " -> ".join(f"{e['stage']}@{e['ts']:.1f}s" for e in res["stage_events"])
        print(f"  Stages observed: {st_str}")
    print("=" * 118)

    hdr = (
        f"{'Scene':38s} {'N':>4s} | {'Cemu cpu/rep/drw':>17s} | "
        f"{'Core1':>7s} {'Core0':>7s} {'Latte':>7s} {'Work':>7s} | "
        f"{'Proj FPS (S1Q/S2Q)':>18s} | {'Gate':>4s}  {'Details'}"
    )
    print(hdr)
    print("-" * 127)

    for sc in res["scenes"]:
        c = sc["cemu"]
        w = sc["wiiu"]
        th = sc["thresholds"]
        n_str = f"{sc['warm_count']}/{sc['raw_count']}"
        cpu_disp = c["c1_active_ms"] if w.get("use_c1_active") else c["cpu_ms"]
        cemu_str = f"{cpu_disp:5.1f}/{c['rep_ms']:4.1f}/{c['draws']:4.0f}"
        fps_str = f"{w['fps_swap2_smooth']:4.1f}({w['fps_swap1_cap30_quant']:4.1f}/{w['fps_swap2_quant']:4.1f})"
        gate_str = "PASS" if sc["pass"] else "FAIL"
        if sc["pass"]:
            detail = f"OK ({w['bottleneck']})"
        else:
            detail = ", ".join(sc["fail_reasons"]) + f" | ceil cpu<={th['cemu_cpu_ceil_ms']:.1f} rep<={th['cemu_rep_ceil_ms']:.2f}"
        if w.get("use_c1_active"):
            detail += " [c1_act]"
        elif w.get("c1_vsync_capped"):
            detail += " [VSync-capped C1 floor]"
        tag_3d = "*" if sc["is_3d"] else " "
        print(
            f"{tag_3d}{sc['scene']:37s} {n_str:>4s} | {cemu_str:>17s} | "
            f"{w['t_core1_guest_ms']:6.1f}m {w['t_core0_rep_ms']:6.1f}m {w['t_gpu_ms']:6.1f}m {w['t_work_ms']:6.1f}m | "
            f"{fps_str:>18s} | {gate_str:>4s}  {detail}"
        )

    print("-" * 127)
    print("  (* = 3D scene evaluated for Overall 30-FPS Gate; Proj FPS = Uncapped 30Hz-cap smooth (Swap1Q 60Hz / Swap2Q 30Hz quantized, 30.0 required); ceilings: C1<=29.5m, C0<=24.0m, GPU<=26.0m, Work<=31.5m)")

    # Memory & Retail Heap Gate row
    m855_st = "PASS" if mc["retail_855_pass"] else "FAIL"
    m844_st = "PASS" if mc["aroma_844_pass"] else "FAIL"
    m1_st = "PASS" if mc["mem1_pass"] else "FAIL"
    print("\n  [Retail Memory & Heap Gate]")
    print(
        f"    - MEM2 Headroom : Cemu min={ml['cemu_min_m2_free_mib']}M -> "
        f"Retail 855M={ml['real_wiiu_min_m2_free_mib']:+.0f}M [{m855_st} >=25M] | "
        f"Aroma 844M={ml['real_wiiu_aroma_844_m2_free_mib']:+.0f}M [{m844_st} >=14M] ({ml['mem2_formula']})"
    )
    print(
        f"    - Retail Heaps  : {ml['retail_heap_table']} ({ml['retail_heaps_855']['total_mib']}/{ml['retail_855']['heap_max_mib']} MiB) | "
        f"MEM1 min={ml['min_m1_free_kib']}K [{m1_st} >=512K] | RT fallbacks fb={ml['max_mem2_rt_fallbacks']}"
    )

    # 3D scene [perf-hooks] & [cpuprof] diagnostics
    for sc in res["scenes"]:
        if not sc["is_3d"]:
            continue
        ph = sc.get("perf_hooks")
        cp = sc.get("cpuprof")
        if ph or cp:
            print(f"\n  [3D Telemetry: {sc['scene']}]")
        if ph:
            print(
                f"    - [perf-hooks]  : cpu_ema={ph['cpu_ema_ms']:.1f}ms pres={ph['pressure']:.2f} | "
                f"skip%: shd={ph['shd_skip_pct']:.0f}% env={ph['env_skip_pct']:.0f}% "
                f"cloth={ph['cloth_skip_pct']:.0f}% wao={ph['wao_skip_pct']:.0f}% | "
                f"prop_cull={ph['prop_cull_pct']:.1f}% catchup={ph['catchup']}"
            )
        if cp:
            self_s = " ".join(f"{k}:{v:.1f}%" for k, v in cp["top_self"][:4])
            incl_s = " ".join(f"{k}:{v:.1f}%" for k, v in cp["top_incl"][:4])
            wk_s = " ".join(f"{k}:{v:.1f}%" for k, v in cp["top_wk"][:3])
            print(
                f"    - [cpuprof]     : n={cp['windows']} cpu={cp['cpu_pct']:.0f}% wait={cp['wait_pct']:.0f}% "
                f"rpc={cp['rpc_pct']:.0f}% wk_avg={cp['wk_avg']:.2f}"
            )
            if self_s:
                print(f"        self: {self_s}")
            if incl_s:
                print(f"        incl: {incl_s}")
            if wk_s:
                print(f"        wk  : {wk_s}")

    if res.get("stability"):
        print_hitch_audit(res["stability"])

    verdict = "PASS" if res["overall_pass"] else "FAIL"
    print("\n" + "=" * 118)
    print(f"  OVERALL 30-FPS REAL WII U GATE: {verdict}")
    print("=" * 118 + "\n")


def print_budgets(calib: dict | None = None):
    if calib is None:
        calib = DEFAULT_CALIB
    k_rep = float(calib["k_rep"]) if calib.get("k_rep") is not None else SCENE_K_REP_RAW_LE_CACHE["island"]
    ax_floor = float(calib.get("ax_floor_ms", WIIU_AX_BUS_FLOOR_MS))
    c1a = SCENE_K_C1_ACTIVE_RAW_LE_CACHE
    print("=" * 98)
    print("CEMU 2.6 RETAIL TARGET CEILINGS FOR REAL WII U (CALIBRATED FROM real_wiiu_wave_s_test1 + Q17/R)")
    print(
        f"  Core 1 c1_act : {c1a['airport']:.2f}x (Airport) | {c1a['charamake']:.2f}x (Chara) | {c1a['flyover']:.2f}x (Flyover) | {c1a['island']:.2f}x (Island) + {ax_floor:.1f} ms AX floor"
    )
    print(
        f"  Core 0 k_rep  : {k_rep:.2f}x (Island raw_le_cache; Airport {SCENE_K_REP_RAW_LE_CACHE['airport']:.2f}x) | Latte k_gpu: {calib['k_gpu_scale']:.2f}x | "
        f"Retail MEM2 delta: -{CEMU_712M_TO_RETAIL_855_DELTA}M (855M) / -{CEMU_712M_TO_AROMA_844_DELTA}M (844M Aroma)"
    )
    print(
        f"  Retail Heaps  : {RETAIL_HEAP_TABLE} "
        f"({_MEM_BUDGET['expected_retail_total_mib']}/{_MEM_BUDGET['retail_heap_max_mib']} MiB, "
        f"root_overhead={_MEM_BUDGET['root_overhead_retail_mib']} MiB) | IOS-FS: 5.4-7.6 MB/s, ~10 ms/rd"
    )
    print("=" * 98)
    for key in ("24fps_min", "30fps_locked"):
        b = CEMU_BUDGETS[key]
        c1_lim = b["wiiu_core1_ms"]
        c0_lim = b["wiiu_core0_ms"]
        air_c = (c1_lim - ax_floor) / c1a["airport"]
        isl_c = (c1_lim - ax_floor) / c1a["island"]
        fly_c = (c1_lim - ax_floor) / c1a["flyover"]
        rep_c = c0_lim / k_rep
        rep_c_air = c0_lim / SCENE_K_REP_RAW_LE_CACHE["airport"]
        print(f"\n  [{b['label']}]")
        print(f"    - Cemu Core 1 c1_active_ms (Airport, {c1a['airport']:.2f}x)     : <= {air_c:5.1f} ms  (Wii U Core 1 <= {c1_lim:.1f} ms)")
        print(f"    - Cemu Core 1 c1_active_ms (Playable Isl, {c1a['island']:.2f}x): <= {isl_c:5.1f} ms  (Wii U Core 1 <= {c1_lim:.1f} ms)")
        print(f"    - Cemu Core 1 c1_active_ms (Flyover, {c1a['flyover']:.2f}x)     : <= {fly_c:5.1f} ms  (Wii U Core 1 <= {c1_lim:.1f} ms)")
        print(f"    - Cemu Core 0 rep_ms (Island k_rep={k_rep:.2f}x)        : <= {rep_c:5.2f} ms  (Airport {SCENE_K_REP_RAW_LE_CACHE['airport']:.2f}x: <= {rep_c_air:.2f} ms)")
        print(f"    - Draws/frame (draws=)                          : <= {b['draws_per_f']:5d}     (keep shadow dep <= 150, main 3D <= 550)")
        print(f"    - Active RenderPasses/f                         : <= {b['begin_rp']:5d}     (avoid MEM1->MEM2 RT fallbacks: fb=0)")
        print(f"    - Real Latte 550 MHz GPU                        : <= {b['wiiu_gpu_ms']:5.1f} ms  (Agent 7 optimized shaders + 576p/504p DRS)")
        print(f"    - Cemu 712M Free MEM2 (mem2_free=)              : >= {b['cemu_712m_m2_free_mb']:5d} MiB (>=25M retail 855M / >=14M Aroma 844M)")
    print()


def run_calibration(hw_path: Path, cemu_path: Path, ax_floor_ms: float = WIIU_AX_BUS_FLOOR_MS):
    """2-point calibration from paired Real Wii U hardware log and Cemu 2.6 Retail-712M log."""
    hw = parse_acnh_log(hw_path)
    cm = parse_acnh_log(cemu_path)
    hw_rows = hw["windows_5s"] or hw["frames"]
    cm_rows = cm["windows_5s"] or cm["frames"]
    hw_g = classify_and_filter_windows(hw_rows, is_real_hw=True)
    cm_g = classify_and_filter_windows(cm_rows, is_real_hw=False)

    print("=" * 116)
    print(f"2-POINT REAL-WII-U CALIBRATION: HW={hw_path.name} vs CEMU={cemu_path.name}")
    print("=" * 116)
    k_guests = []
    k_reps = []
    k_gpus = []
    base_calib = dict(DEFAULT_CALIB)
    base_calib["k_gpu_scale"] = 1.0
    for gname in SCENE_ORDER:
        if gname == "Boot/Load" or gname not in hw_g or gname not in cm_g:
            continue
        hr = hw_g[gname]["warm"]
        cr = cm_g[gname]["warm"]
        h_cpu = statistics.median(r["cpu_work_ms"] for r in hr)
        c_cpu = statistics.median(r["cpu_work_ms"] for r in cr)
        c1_acts = [r["c1_active_ms"] for r in cr if r.get("c1_active_ms") is not None and r["c1_active_ms"] > 0.05]
        c_c1_act = statistics.median(c1_acts) if c1_acts else None
        c_wait = statistics.median(r.get("cpu_wait_ms", r.get("wait_ms", 0.0)) for r in cr)
        h_rep = statistics.median(r["rep_ms"] + r.get("pres_ms", 0.0) for r in hr)
        c_rep = statistics.median(r["rep_ms"] + r.get("pres_ms", 0.0) for r in cr)
        h_gpu = statistics.median(r.get("gpu_ms", 0.0) for r in hr)
        h_fps = statistics.median(r["fps"] for r in hr)
        kg = max(0.0, h_cpu - ax_floor_ms) / max(c_cpu, 0.1)
        k_act = (max(0.0, h_cpu - ax_floor_ms) / max(c_c1_act, 0.1)) if c_c1_act else None
        kr = h_rep / max(c_rep, 0.1)
        ps = summarize_passes(cr)
        pred_1x = predict_wiiu_window(cr, ps, "optimized", base_calib, hw_g[gname]["is_3d"], (1024, 576), hw_g[gname]["scene_key"], False, cm.get("hw_features"))
        base_gpu = pred_1x["wiiu"]["t_gpu_ms"]
        kgpu = (h_gpu / base_gpu) if (base_gpu > 0.1 and h_gpu > 0.1) else 0.0
        vsync_sat = (c_c1_act is None) and (hw_g[gname]["is_3d"] and c_wait >= 18.0 and c_cpu < 8.0)
        if hw_g[gname]["is_3d"]:
            if k_act is not None:
                k_guests.append(k_act)
            elif not vsync_sat:
                k_guests.append(kg)
            k_reps.append(kr)
            if kgpu > 0.0:
                k_gpus.append(kgpu)
        sat_note = f" [k_c1_act={k_act:.2f}x from c1_act={c_c1_act:.2f}ms]" if k_act is not None else (" [Cemu VSync-capped!]" if vsync_sat else "")
        print(
            f"  [{gname:38s}] HW: {h_fps:4.1f}fps (cpu={h_cpu:5.1f} rep={h_rep:5.1f} gpu={h_gpu:4.1f}) | "
            f"Cemu: (cpu={c_cpu:4.1f} wait={c_wait:4.1f} rep={c_rep:4.1f}) => k_guest={kg:5.2f}x, k_rep={kr:5.2f}x, k_gpu={kgpu:.2f}x{sat_note}"
        )
    if not k_reps:
        print("  ERROR: No overlapping 3D scenes found between both logs.")
        return
    med_kg = statistics.median(k_guests) if k_guests else SCENE_K_GUEST["island"]
    med_kr = statistics.median(k_reps)
    med_kgpu = statistics.median(k_gpus) if k_gpus else DEFAULT_CALIB["k_gpu_scale"]
    print(f"\n  Calibrated 3D Espresso/Latte multipliers: k_guest={med_kg:.2f}x (+ {ax_floor_ms:.1f}ms AX floor), k_rep={med_kr:.2f}x, k_gpu={med_kgpu:.2f}x")
    print(f"  Suggested CLI override: --k-guest {med_kg:.2f} --k-rep {med_kr:.2f} --k-gpu {med_kgpu:.2f}")


def summarize_log(
    path: Path,
    calib: dict,
    shader_profile: str = "both",
    as_json: bool = False,
):
    parsed = parse_acnh_log(path)
    primary_rows = parsed["windows_5s"] or parsed["frames"]
    source_tag = "ACNH/5S" if parsed["windows_5s"] else "ACNH GX2"
    if not primary_rows:
        print(f"[wiiu_perf_model] No [ACNH/5S] or [ACNH] GX2 samples found in {path}", file=sys.stderr)
        return

    groups = classify_and_filter_windows(primary_rows, parsed["is_real_hw"])
    mem_load = analyze_memory_and_loading(parsed, calib)
    stability = analyze_hitches_and_stability(parsed, groups, mem_load)

    if as_json:
        out_j = {
            "path": str(path),
            "source": source_tag,
            "is_real_hw": parsed["is_real_hw"],
            "is_cemu_712m": parsed["is_cemu_712m"],
            "windows": len(primary_rows),
            "stage_events": parsed["stage_events"],
            "mem_and_load": mem_load,
            "stability": stability,
            "regimes": {},
        }
        for gname, gdata in groups.items():
            ps = summarize_passes(gdata["warm"])
            is_3d = gdata["is_3d"]
            skey = gdata["scene_key"]
            out_j["regimes"][gname] = {
                "scene_key": skey,
                "is_3d": is_3d,
                "stages_seen": gdata["stages_seen"],
                "warm_count": len(gdata["warm"]),
                "raw_count": len(gdata["raw"]),
                "baseline_576p": predict_wiiu_window(gdata["warm"], ps, "baseline", calib, is_3d, (1024, 576), skey, parsed["is_real_hw"], parsed.get("hw_features")),
                "optimized_576p": predict_wiiu_window(gdata["warm"], ps, "optimized", calib, is_3d, (1024, 576), skey, parsed["is_real_hw"], parsed.get("hw_features")),
                "optimized_504p": predict_wiiu_window(gdata["warm"], ps, "optimized", calib, is_3d, (896, 504), skey, parsed["is_real_hw"], parsed.get("hw_features")),
                "optimized_432p": predict_wiiu_window(gdata["warm"], ps, "optimized", calib, is_3d, (768, 432), skey, parsed["is_real_hw"], parsed.get("hw_features")),
                "perf_hooks": summarize_perf_hooks_for_rows(gdata["warm"]),
                "cpuprof": summarize_cpuprof_for_rows(parsed, gdata["warm"]),
            }
        print(json.dumps(out_j, indent=2))
        return

    mode_str = (
        "REAL WII U HARDWARE" if parsed["is_real_hw"] else
        "CEMU RETAIL-844M-FRAG -> REAL WII U" if parsed.get("is_cemu_844m_balloon") else
        "CEMU 2.6 RETAIL-712M -> REAL WII U" if parsed["is_cemu_712m"] else
        "CEMU -> REAL WII U PROJECTION"
    )
    hf = parsed.get("hw_features") or {}
    c1_tbl = SCENE_K_C1_ACTIVE_RAW_LE_CACHE if hf.get("raw_le_cache") else SCENE_K_C1_ACTIVE
    rep_tbl = SCENE_K_REP_RAW_LE_CACHE if hf.get("raw_le_cache") else SCENE_K_REP
    kg_desc = (
        f"{calib['k_guest']:.2f}x (override)"
        if calib.get("k_guest") is not None
        else f"c1_act={c1_tbl['airport']:.2f}/{c1_tbl['charamake']:.2f}/{c1_tbl['flyover']:.2f}/{c1_tbl['island']:.2f}x (legacy {SCENE_K_GUEST['airport']:.2f}/{SCENE_K_GUEST['island']:.2f}x)"
    )
    kr_desc = (
        f"{calib['k_rep']:.2f}x (override)"
        if calib.get("k_rep") is not None
        else f"{rep_tbl['airport']:.2f}/{rep_tbl['charamake']:.1f}/{rep_tbl['flyover']:.1f}/{rep_tbl['island']:.1f}x ({'raw_le_cache' if hf.get('raw_le_cache') else 'boot9'})"
    )
    print("=" * 106)
    print(f"ACNH-WIIU PERFORMANCE MODEL | {path.name} ({mode_str}, {len(primary_rows)} {source_tag} windows)")
    print(
        f"  Multipliers: k_guest={kg_desc} + {calib['ax_floor_ms']:.1f}ms AX floor | "
        f"k_rep={kr_desc} | k_gpu={calib['k_gpu_scale']:.2f}x"
    )
    if parsed["stage_events"]:
        st_str = " -> ".join(f"{e['stage']}@{e['ts']:.1f}s" for e in parsed["stage_events"])
        print(f"  Stages: {st_str}")
    print("=" * 106)

    for gname, gdata in groups.items():
        warm = gdata["warm"]
        raw = gdata["raw"]
        ps = summarize_passes(warm)
        is_3d = gdata["is_3d"]
        skey = gdata["scene_key"]
        warm_tag = f"warm {len(warm)}/{len(raw)}" if len(warm) != len(raw) else f"n={len(warm)}"

        if parsed["is_real_hw"]:
            cfps = statistics.median(r["fps"] for r in warm)
            ccpu = statistics.median(r["cpu_work_ms"] for r in warm)
            cwait = statistics.median(r["cpu_wait_ms"] for r in warm)
            crep = statistics.median(r["rep_ms"] for r in warm)
            cgpu = statistics.median(r.get("gpu_ms", 0.0) for r in warm)
            cd = statistics.median(r["draws"] for r in warm)
            cp = statistics.median(r.get("passes", 0.0) for r in warm)
            print(
                f"  [{gname:38s}] ({warm_tag:10s}) | MEASURED HW: {cfps:5.1f} FPS | "
                f"cpu={ccpu:5.1f}ms wait={cwait:4.1f}ms rep={crep:5.1f}ms gpu={cgpu:5.1f}ms draws={cd:4.0f} passes={cp:2.0f}"
            )
            continue

        base_576 = predict_wiiu_window(warm, ps, "baseline", calib, is_3d, (1024, 576), skey, False, hf)
        c = base_576["cemu"]
        c1a_str = f" c1_act={c['c1_active_ms']:5.2f}ms" if c.get("c1_active_ms") is not None else ""
        print(
            f"\n  [{gname}] ({warm_tag}) | Cemu: {c['fps']:4.1f}fps "
            f"(cpu_work={c['cpu_ms']:5.1f}ms{c1a_str} wait={c['wait_ms']:4.1f}ms rep={c['rep_ms']:4.1f}ms gpu={c['gpu_ms']:4.1f}ms) | "
            f"draws={c['draws']:.0f}(dep={c['dep_draws']:.0f}) passes={c['passes']:.0f} RP={c['begin_rp']} {c['w']}x{c['h']} drs={c['drs_pct']}%"
        )

        if not is_3d:
            w = base_576["wiiu"]
            st = "PASS (30 FPS)" if w["t_work_ms"] <= 33.33 else f"OVER (+{w['t_work_ms'] - 33.33:.1f}ms)"
            print(
                f"    -> Wii U (k_g={w['k_guest_eff']:.2f}x, k_r={w['k_rep_eff']:.1f}x): "
                f"CPU={w['t_cpu_ms']:5.1f}ms (C1={w['t_core1_guest_ms']:.1f} C0={w['t_core0_rep_ms']:.1f}) | "
                f"GPU={w['t_gpu_ms']:4.1f}ms | Work={w['t_work_ms']:5.1f}ms | "
                f"Uncapped={w['fps_swap2_smooth']:4.1f}fps (Swap1Q:{w['fps_swap1_cap30_quant']:4.1f} Swap2Q:{w['fps_swap2_quant']:4.1f}) [{st}]"
            )
            continue

        profiles_to_show = ["baseline", "optimized"] if shader_profile == "both" else [shader_profile]
        for pk in profiles_to_show:
            print(f"    Shader Profile: {SHADER_PROFILES[pk]['label']}")
            res_list = [(1024, 576), (896, 504), (768, 432)] if pk == "optimized" else [(1024, 576)]
            for rw, rh in res_list:
                p = predict_wiiu_window(warm, ps, pk, calib, True, (rw, rh), skey, False, hf)
                w = p["wiiu"]
                ad = w["t_gpu_anal_detail"]
                st = (
                    "30 FPS LOCKED" if w["t_work_ms"] <= 31.5 else
                    "30 FPS TIGHT" if w["t_work_ms"] <= 33.33 else
                    "24-29 FPS" if w["t_work_ms"] <= 41.67 else
                    f"OVER (+{w['t_work_ms'] - 33.33:.1f}ms)"
                )
                print(
                    f"      @{rw:4d}x{rh:<3d}: C1={w['t_core1_guest_ms']:5.1f}ms({w['k_guest_eff']:.2f}x+AX) "
                    f"C0={w['t_core0_rep_ms']:5.1f}ms({w['k_rep_eff']:.1f}x) | "
                    f"GPU={w['t_gpu_ms']:4.1f}ms [S={w['t_gpu_struct_ms']:4.1f}/A={w['t_gpu_anal_ms']:4.1f} "
                    f"(3D={ad['main3d_ms']:4.1f} shd={ad['shadow_ms']:3.1f} pfx={ad['postfx_ms']:3.1f})] | "
                    f"Work={w['t_work_ms']:5.1f}ms | Uncapped={w['fps_swap2_smooth']:4.1f}fps (Swap1Q:{w['fps_swap1_cap30_quant']:4.1f} Swap2Q:{w['fps_swap2_quant']:4.1f}) | "
                    f"{w['bottleneck']} [{st}]"
                )

        # Show paired [perf-hooks] & [cpuprof] for 3D scenes
        ph = summarize_perf_hooks_for_rows(warm)
        if ph:
            print(
                f"    [perf-hooks] cpu_ema={ph['cpu_ema_ms']:.1f}ms pres={ph['pressure']:.2f} | "
                f"skip%: shd={ph['shd_skip_pct']:.0f}% env={ph['env_skip_pct']:.0f}% "
                f"cloth={ph['cloth_skip_pct']:.0f}% wao={ph['wao_skip_pct']:.0f}% | "
                f"prop_cull={ph['prop_cull_pct']:.1f}%"
            )
        cp = summarize_cpuprof_for_rows(parsed, warm)
        if cp:
            self_s = " ".join(f"{k}:{v:.1f}%" for k, v in cp["top_self"][:4])
            incl_s = " ".join(f"{k}:{v:.1f}%" for k, v in cp["top_incl"][:4])
            print(
                f"    [cpuprof]    n={cp['windows']} cpu={cp['cpu_pct']:.0f}% wait={cp['wait_pct']:.0f}% "
                f"rpc={cp['rpc_pct']:.0f}% wk_avg={cp['wk_avg']:.2f} | self: {self_s}"
            )
            if incl_s:
                print(f"                 incl: {incl_s}")

    # Memory & Loading summary
    print("\n  [MEM2 & MEM1 Real-Hardware Headroom Check]")
    r855 = mem_load["retail_855"]
    r844 = mem_load["retail_844"]
    rh855 = mem_load["retail_heaps_855"]
    print(
        f"    - Initial MEM2 free: {mem_load['init_m2_mib']} MiB "
        f"(arena={mem_load['guest_arena_mib']} MiB, after_arena={mem_load['after_arena_m2_mib']} MiB | "
        f"Cemu delta vs retail 855M: -{mem_load['ghost_ram_mib']:.0f} MiB)"
    )
    print(
        f"    - Retail MEM2 Projection ({mem_load['mem2_formula']}):"
    )
    print(
        f"        * 855 MiB Retail: arena={r855['arena_mib']}M (heap={r855['heap_max_mib']}M) -> "
        f"net free={mem_load['real_wiiu_min_m2_free_mib']:+.0f} MiB [{mem_load['mem2_status']}]"
    )
    print(
        f"        * 844 MiB Aroma : arena={r844['arena_mib']}M (heap={r844['heap_max_mib']}M) -> "
        f"net free={mem_load['real_wiiu_aroma_844_m2_free_mib']:+.0f} MiB"
    )
    print(
        f"    - Retail Heap Table: {rh855['table']} ({rh855['total_mib']}/{r855['heap_max_mib']} MiB: "
        f"cSys={rh855['cSys']} cGfx={rh855['cGfx']} cRes={rh855['cRes']} cSnd={rh855['cSnd']} "
        f"cScene={rh855['cScene']} cOthers={rh855['cOthers']}) | {mem_load['cothers_status']}"
    )
    print(
        f"    - Min MEM1 free: {mem_load['min_m1_free_kib']} KiB / 32768 KiB | "
        f"MEM2 RT fallbacks: fb={mem_load['max_mem2_rt_fallbacks']}"
    )

    print("\n  [Storage & Boot Loading Time Projection (Real Wii U IOS-FS: 5.4-7.6 MB/s, ~10 ms/rd)]")
    load_mode = (
        "Unlocked/60Hz SwapInterval active during loads (optimal)"
        if mem_load["used_60hz_load"]
        else "WARNING: 30Hz VSync active during loads (1.8x penalty!)"
    )
    mio = mem_load.get("measured_io")
    io_extra = (
        f" | log [fs] io_stats: {mio['disk_mb']:.1f} MB in {mio['reads']} reads ({mio['mb_per_s']:.1f} MB/s, {mio['ms_per_read']:.2f} ms/rd)"
        if mio else ""
    )
    print(f"    - Load pacing: {load_mode}{io_extra}")
    for lbl, key in [
        ("Boot -> First Frame", "boot_to_first_frame"),
        ("First Frame -> Title", "first_frame_to_title"),
        ("Boot -> Title Screen", "boot_to_title"),
        ("Stage -> 3D Scene", "scene_load_to_3d"),
    ]:
        io = mem_load.get(key)
        if io:
            goal_tag = ""
            if key == "boot_to_title":
                goal_tag = " [PASS <=60s]" if io["mlc_s"] <= 60.0 else f" [OVER 60s target by +{io['mlc_s'] - 60.0:.1f}s]"
            detail = ""
            if "mlc_io_s" in io and "cpu_wiiu_s" in io:
                rpl_part = f"rpl={io['mlc_rpl_s']:.1f}s " if io.get("mlc_rpl_s", 0) > 0 else ""
                vs_part = f" vsync={io['fixed_vsync_s']:.1f}s" if io.get("fixed_vsync_s", 0) > 0 else ""
                detail = f"  ({rpl_part}io={io['mlc_io_s']:.1f}s [{io['disk_mb']:.0f}MB] cpu={io['cpu_wiiu_s']:.1f}s{vs_part})"
            print(
                f"    - {lbl:20s}: Cemu={io['cemu_s']:5.1f}s -> "
                f"Wii U MLC(7.6M/s)={io['mlc_s']:5.1f}s | USB(6.5M/s)={io['usb_s']:5.1f}s | SD(5.4M/s)={io['sd_s']:5.1f}s"
                f"{detail}{goal_tag}"
            )
    print_hitch_audit(stability)
    print()


def main():
    ap = argparse.ArgumentParser(description="Calibrated Real Wii U Hardware Performance Model for acnh-wiiu")
    ap.add_argument("logs", nargs="*", type=Path, help="Path(s) to acnh_wiiu.log")
    ap.add_argument("--gate-30fps", action="store_true", help="Evaluate Cemu 2.6 Retail-712M log(s) against calibrated 30-FPS Real Wii U Pass/Fail Gate")
    ap.add_argument("--budgets", action="store_true", help="Print calibrated Cemu target ceilings for 24 FPS min & 30 FPS locked")
    ap.add_argument("--calibrate", nargs=2, metavar=("HW_LOG", "CEMU_LOG"), type=Path, help="2-point real-hardware calibration")
    ap.add_argument("--shader-profile", choices=("baseline", "optimized", "both"), default="both")
    ap.add_argument("--k-guest", type=float, default=None, help="Override lifted guest CPU multiplier (default: calibrated 4.20x Airport/Chara, 4.65x Island, 4.70x Flyover)")
    ap.add_argument("--k-rep", type=float, default=None, help="Override Core 0 GX2 replay multiplier (default: per-scene boot9 calibrated)")
    ap.add_argument("--k-hle", type=float, default=None, help="Backward-compatible alias for --k-rep")
    ap.add_argument("--ax-floor", type=float, default=DEFAULT_CALIB["ax_floor_ms"], help="Live AX bus floor on real Wii U in ms (default: 2.0)")
    ap.add_argument("--k-gpu", type=float, default=DEFAULT_CALIB["k_gpu_scale"], help="Latte GPU scale multiplier")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args()

    calib = dict(DEFAULT_CALIB)
    calib["k_guest"] = args.k_guest
    calib["k_rep"] = args.k_hle if args.k_hle is not None else args.k_rep
    calib["ax_floor_ms"] = args.ax_floor
    calib["k_gpu_scale"] = args.k_gpu

    if args.budgets:
        print_budgets(calib)
        if not args.logs and not args.calibrate and not args.gate_30fps:
            return

    if args.calibrate:
        run_calibration(args.calibrate[0], args.calibrate[1], ax_floor_ms=calib["ax_floor_ms"])
        if not args.logs:
            return

    default_log = Path(__file__).resolve().parents[1] / "build/cemu_x64_root/cemu-isolated/portable/sdcard/acnh_wiiu.log"
    logs = args.logs or [default_log]

    if args.gate_30fps:
        results = []
        missing_any = False
        for p in logs:
            if not p.is_file():
                print(f"[wiiu_perf_model] Not found: {p}", file=sys.stderr)
                missing_any = True
                continue
            res = evaluate_gate_30fps(p, calib, shader_profile=args.shader_profile)
            results.append(res)
            if not args.json:
                print_gate_30fps(res)
        if args.json:
            print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
        overall_pass = bool(results) and (not missing_any) and all(r["overall_pass"] for r in results)
        sys.exit(0 if overall_pass else 1)

    for p in logs:
        if p.is_file():
            summarize_log(p, calib, shader_profile=args.shader_profile, as_json=args.json)
        else:
            print(f"[wiiu_perf_model] Not found: {p}", file=sys.stderr)


if __name__ == "__main__":
    main()
