#!/usr/bin/env python3
"""Comprehensive unit & real-calibration test suite for tools/wiiu_hardware_twin.py.

Covers:
  1. Real paired W.6, W.7 & W.8.2 Cemu <-> Real Wii U calibration on disk (RMSE <= 0.7 FPS,
     max fit error <= ±1.05 FPS, W.7 vs W.6 regression detection, W.8.2 phase-split accuracy,
     Indoor scene classification, platform auto-detection).
  2. Synthetic [ACNH/TWIN], [ACNH/C1], [ACNH/C1W], [ACNH/MEM], and [cpuprof] parsing,
     including W.8 kwait/c1_wall accounting and all 6 additive Espresso penalty terms.
  3. Static binary gates (TWIN_HOT_RPL_COVERAGE, TWIN_HOT_RPL_TEXT_BUDGET,
     TWIN_BARRIER_BUDGET, TWIN_TB32_INLINE) + synthetic ELF32/RPL parsing + live ELF/RPL audit.
  4. Runtime Hardware-Twin gates (TWIN_C1_ACTIVE_REGRESSION, TWIN_RENDER_SMP_ACTIVE,
     TWIN_ROM_TABLES_RESIDENT with movie-drain exemption, TWIN_CMDBUF_NO_THRASH,
     TWIN_NO_UPLOAD_INCOMPLETE, TWIN_NO_GAMEPLAY_OOM with net-stub/MoviePlayer exemption).
  5. Public API (`audit_binary`, `analyze_log`, `analyze_cemu_run`, `format_summary`)
     and CLI subcommands (`audit-binary`, `analyze-log`, `calibrate`).
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import wiiu_hardware_twin as twin  # noqa: E402

DIAG_DIR = REPO_ROOT / "build" / "diagnostics"
CAL_PATH = REPO_ROOT / "specs" / "wiiu_twin_calibration.json"


def _build_synthetic_elf32(
    path: Path,
    *,
    text_bytes: int,
    fn_names: list[str],
    ppc_insns: list[int] | None = None,
    fn_offsets: list[int] | None = None,
) -> None:
    """Build a minimal big-endian ELF32 with `.text`, `.symtab`, `.strtab`, `.shstrtab`."""
    shstr_parts = [b"\0", b".text\0", b".symtab\0", b".strtab\0", b".shstrtab\0"]
    shstr_offs = {}
    cur = 0
    for part in shstr_parts:
        shstr_offs[part.rstrip(b"\0").decode()] = cur
        cur += len(part)
    shstrtab = b"".join(shstr_parts)

    if ppc_insns:
        raw_code = b"".join(struct.pack(">I", i) for i in ppc_insns)
        pad_nops = max(0, (text_bytes - len(raw_code) + 3) // 4)
        text_data = (raw_code + b"\x60\x00\x00\x00" * pad_nops)[: max(text_bytes, len(raw_code))]
    else:
        text_data = b"\x60\x00\x00\x00" * max(1, text_bytes // 4)
        text_data = text_data[:text_bytes]

    strtab_buf = bytearray(b"\0")
    syms_buf = bytearray(16)  # STN_UNDEF
    for idx, nm in enumerate(fn_names):
        st_name = len(strtab_buf)
        strtab_buf.extend(nm.encode("ascii") + b"\0")
        st_info = (1 << 4) | 2  # STB_GLOBAL | STT_FUNC
        off_val = fn_offsets[idx] if (fn_offsets and idx < len(fn_offsets)) else idx * 4
        syms_buf.extend(struct.pack(">IIIBBH", st_name, 0x02000000 + off_val, 4, st_info, 0, 1))
    strtab = bytes(strtab_buf)
    symtab = bytes(syms_buf)

    # Layout: 52-byte EHDR + sections + 5*40-byte SHDRs
    off_text = 64
    off_sym = off_text + len(text_data)
    off_str = off_sym + len(symtab)
    off_shstr = off_str + len(strtab)
    off_shdrs = (off_shstr + len(shstrtab) + 3) & ~3

    ehdr = struct.pack(
        ">16sHHIIIIIHHHHHH",
        b"\x7fELF\x01\x02\x01\x00" + b"\0" * 8,
        2,          # ET_EXEC
        20,         # EM_PPC
        1,          # EV_CURRENT
        0x02000000, # e_entry
        0,          # e_phoff
        off_shdrs,  # e_shoff
        0,          # e_flags
        52,         # e_ehsize
        0,          # e_phentsize
        0,          # e_phnum
        40,         # e_shentsize
        5,          # e_shnum
        4,          # e_shstrndx
    )

    shdrs = b"".join([
        struct.pack(">IIIIIIIIII", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        struct.pack(">IIIIIIIIII", shstr_offs[".text"], 1, 0x6, 0x02000000, off_text, len(text_data), 0, 0, 4, 0),
        struct.pack(">IIIIIIIIII", shstr_offs[".symtab"], 2, 0, 0, off_sym, len(symtab), 3, 1, 4, 16),
        struct.pack(">IIIIIIIIII", shstr_offs[".strtab"], 3, 0, 0, off_str, len(strtab), 0, 0, 1, 0),
        struct.pack(">IIIIIIIIII", shstr_offs[".shstrtab"], 3, 0, 0, off_shstr, len(shstrtab), 0, 0, 1, 0),
    ])

    blob = bytearray(off_shdrs)
    blob[0:52] = ehdr
    blob[off_text : off_text + len(text_data)] = text_data
    blob[off_sym : off_sym + len(symtab)] = symtab
    blob[off_str : off_str + len(strtab)] = strtab
    blob[off_shstr : off_shstr + len(shstrtab)] = shstrtab
    blob.extend(shdrs)
    path.write_bytes(bytes(blob))


class TestRealCalibrationAndRegression(unittest.TestCase):
    """Test 3-point calibration against REAL archived W.6, W.7 & W.8.2 Cemu <-> Wii U logs."""

    def test_calibration_fit_within_1_5_fps(self) -> None:
        self.assertTrue(CAL_PATH.is_file(), f"Missing calibration file: {CAL_PATH}")
        cal = twin.calibrate(diagnostics_dir=DIAG_DIR, out_path=None)

        # Verify 3-point provenance & model parameters
        self.assertEqual(cal.get("calibration_anchors"), ["W.6", "W.7", "W.8.2"])
        for k in ("w6_wiiu", "w7_cemu_tour", "w8_2_wiiu", "w8_2_cemu_tour"):
            self.assertIn(k, cal["provenance"])
        mp = cal["model_params"]
        self.assertGreater(mp["k_c1_base"], 2.0)
        self.assertLess(mp["k_c1_base"], 2.8)
        self.assertGreater(mp["k_game_base"], 2.2)
        self.assertLess(mp["k_game_base"], 2.8)
        self.assertGreater(mp["k_oth_base"], 0.8)
        self.assertLess(mp["k_oth_base"], 1.6)
        self.assertGreaterEqual(mp["cold_rpl_full_drop_ms"], 5.5)
        self.assertLessEqual(mp["cold_rpl_full_drop_ms"], 7.0)

        # Verify ALL 8 paired residuals across W.6, W.7 & W.8.2 fit cleanly (RMSE <= 0.7 FPS, max <= 1.05 FPS)
        res = cal["residuals"]
        self.assertEqual(len(res["pairs"]), 8)
        self.assertLessEqual(res["max_abs_err_fps"], 1.05, f"Max fit error too large: {res}")
        self.assertLessEqual(res["rmse_fps"], 0.7, f"RMSE too large: {res}")

        for pair in res["pairs"]:
            self.assertLessEqual(
                abs(pair["err_fps"]),
                1.05,
                f"Pair {pair['pair']} exceeded ±1.05 FPS: err={pair['err_fps']}",
            )

        # Verify saved JSON on disk matches live calibration
        disk_cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
        self.assertAlmostEqual(
            disk_cal["model_params"]["k_c1_base"],
            cal["model_params"]["k_c1_base"],
            places=3,
        )
        self.assertAlmostEqual(
            disk_cal["model_params"]["k_game_base"],
            cal["model_params"]["k_game_base"],
            places=3,
        )
        self.assertAlmostEqual(
            disk_cal["model_params"]["k_oth_base"],
            cal["model_params"]["k_oth_base"],
            places=3,
        )
        self.assertLessEqual(disk_cal["residuals"]["rmse_fps"], 0.7)
        self.assertLessEqual(disk_cal["residuals"]["max_abs_err_fps"], 1.05)

    def test_platform_auto_detection_on_real_logs(self) -> None:
        w6_wiiu = twin.analyze_log(DIAG_DIR / "real_wiiu_wave_w6_test1" / "acnh_wiiu.log", calibration_path=CAL_PATH)
        w7_wiiu = twin.analyze_log(DIAG_DIR / "real_wiiu_wave_w7_test1" / "acnh_wiiu.log", calibration_path=CAL_PATH)
        w82_wiiu = twin.analyze_log(DIAG_DIR / "real_wiiu_wave_w8_2_test1" / "acnh_wiiu.log", calibration_path=CAL_PATH)
        w6_cemu = twin.analyze_log(DIAG_DIR / "wave_w6_final_tour_cert" / "acnh_wiiu.log", calibration_path=CAL_PATH)
        w7_cemu = twin.analyze_log(DIAG_DIR / "wave_w7_island_tour_cert_clean" / "acnh_wiiu.log", calibration_path=CAL_PATH)
        w82_cemu = twin.analyze_log(DIAG_DIR / "wave_w8_2_island_tour_cert" / "acnh_wiiu.log", calibration_path=CAL_PATH)

        self.assertEqual(w6_wiiu["platform"], "real_wiiu")
        self.assertEqual(w7_wiiu["platform"], "real_wiiu")
        self.assertEqual(w82_wiiu["platform"], "real_wiiu")
        self.assertEqual(w6_cemu["platform"], "cemu")
        self.assertEqual(w7_cemu["platform"], "cemu")
        self.assertEqual(w82_cemu["platform"], "cemu")

        self.assertEqual(w6_wiiu["telemetry"]["log_hot_fn_count"], 3712)
        self.assertEqual(w7_wiiu["telemetry"]["log_hot_fn_count"], 550)
        self.assertEqual(w82_wiiu["telemetry"]["log_hot_fn_count"], 3230)
        self.assertEqual(w82_cemu["telemetry"]["log_hot_fn_count"], 3230)

    def test_w7_vs_w6_regression_detection(self) -> None:
        w6_cemu = twin.analyze_log(
            DIAG_DIR / "wave_w6_final_tour_cert" / "acnh_wiiu.log",
            calibration_path=CAL_PATH,
        )
        w7_cemu = twin.analyze_log(
            DIAG_DIR / "wave_w7_island_tour_cert_clean" / "acnh_wiiu.log",
            baseline=w6_cemu,
            calibration_path=CAL_PATH,
        )

        # W.6 lacks [ACNH/C1] -> scalar fallback; W.7 has [ACNH/C1] -> phase_split_game_oth
        self.assertEqual(w6_cemu["prediction"]["base_scaling_method"], "c1_active_scalar")
        self.assertEqual(w7_cemu["prediction"]["base_scaling_method"], "phase_split_game_oth")

        # W.7 Cemu stayed 30.1 FPS, yet Hardware-Twin MUST catch the real Wii U regression
        # (Real HW W.6 -> W.7: MainField 14.55 -> 14.20 FPS / +3.58 ms; cTitle 18.65 -> 15.90 FPS)
        self.assertGreater(
            w6_cemu["prediction"]["predicted_mainfield_fps_mid"],
            w7_cemu["prediction"]["predicted_mainfield_fps_mid"] + 0.5,
        )
        self.assertGreater(
            w7_cemu["prediction"]["predicted_mainfield_c1_ms_mid"],
            w6_cemu["prediction"]["predicted_mainfield_c1_ms_mid"] + 2.5,
        )
        self.assertGreater(
            w6_cemu["prediction"]["predicted_ctitle_fps_mid"],
            w7_cemu["prediction"]["predicted_ctitle_fps_mid"] + 1.5,
        )
        self.assertGreater(w7_cemu["prediction"]["penalties"]["cold_rpl_penalty_ms"], 5.0)
        self.assertGreater(w7_cemu["prediction"]["penalties"]["smp_starvation_penalty_ms"], 0.5)

        self.assertFalse(w7_cemu["twin_gates_ok"])
        self.assertFalse(w7_cemu["gates"]["TWIN_C1_ACTIVE_REGRESSION"]["passed"])
        self.assertFalse(w7_cemu["gates"]["TWIN_RENDER_SMP_ACTIVE"]["passed"])
        self.assertFalse(w7_cemu["gates"]["TWIN_ROM_TABLES_RESIDENT"]["passed"])

        # Real W.7 Wii U log vs Real W.6 Wii U baseline also catches regression & broken Render SMP
        w6_hw = twin.analyze_log(DIAG_DIR / "real_wiiu_wave_w6_test1" / "acnh_wiiu.log", calibration_path=CAL_PATH)
        w7_hw = twin.analyze_log(
            DIAG_DIR / "real_wiiu_wave_w7_test1" / "acnh_wiiu.log",
            baseline=w6_hw,
            calibration_path=CAL_PATH,
        )
        self.assertFalse(w7_hw["gates"]["TWIN_C1_ACTIVE_REGRESSION"]["passed"])
        self.assertFalse(w7_hw["gates"]["TWIN_RENDER_SMP_ACTIVE"]["passed"])
        self.assertFalse(w6_hw["gates"]["TWIN_NO_GAMEPLAY_OOM"]["passed"])  # W.6 had 4 Layout OOM-NULLs
        self.assertTrue(w7_hw["gates"]["TWIN_NO_GAMEPLAY_OOM"]["passed"])   # W.7 had only 3 benign net stubs

        # Format summary smoke check
        summary = twin.format_summary(w7_cemu)
        self.assertIn("TWIN_RENDER_SMP_ACTIVE", summary)
        self.assertIn("TWIN_C1_ACTIVE_REGRESSION", summary)
        self.assertIn("MainField FPS:", summary)

    def test_w8_2_real_hardware_prediction_and_gates(self) -> None:
        w7_cemu = twin.analyze_log(
            DIAG_DIR / "wave_w7_island_tour_cert_clean" / "acnh_wiiu.log",
            calibration_path=CAL_PATH,
        )
        w82_cemu = twin.analyze_log(
            DIAG_DIR / "wave_w8_2_island_tour_cert" / "acnh_wiiu.log",
            calibration_path=CAL_PATH,
        )
        w82_hw = twin.analyze_log(
            DIAG_DIR / "real_wiiu_wave_w8_2_test1" / "acnh_wiiu.log",
            calibration_path=CAL_PATH,
        )

        # Phase-aware model must match W.8.2 Real Wii U within ±0.5 FPS (MainField) and ±0.6 FPS (cTitle)
        self.assertEqual(w82_cemu["prediction"]["base_scaling_method"], "phase_split_game_oth")
        self.assertLessEqual(
            abs(w82_cemu["prediction"]["predicted_mainfield_fps_mid"] - 18.80),
            0.5,
            f"W.8.2 MainField prediction drifted: {w82_cemu['prediction']}",
        )
        self.assertLessEqual(
            abs(w82_cemu["prediction"]["predicted_ctitle_fps_mid"] - 22.50),
            0.6,
            f"W.8.2 cTitle prediction drifted: {w82_cemu['prediction']}",
        )
        # W.8.2 Cemu must project >= +4.0 FPS gain over W.7 Cemu (real HW gained +4.60 FPS)
        self.assertGreater(
            w82_cemu["prediction"]["predicted_mainfield_fps_mid"],
            w7_cemu["prediction"]["predicted_mainfield_fps_mid"] + 4.0,
        )

        # W.8.2 Cemu passes all 6 runtime gates (trims max=4.0 <= 5)
        self.assertTrue(w82_cemu["twin_gates_ok"], f"Unexpected W.8.2 Cemu gate failure: {w82_cemu['failed_gates']}")
        self.assertTrue(w82_cemu["gates"]["TWIN_CMDBUF_NO_THRASH"]["passed"])

        # W.8.2 Real Wii U catches cmdbuf overflow trim storm (max=11.0 > 5) while passing SMP & RomFS gates
        self.assertFalse(w82_hw["gates"]["TWIN_CMDBUF_NO_THRASH"]["passed"])
        self.assertEqual(w82_hw["gates"]["TWIN_CMDBUF_NO_THRASH"]["value"], 11.0)
        self.assertTrue(w82_hw["gates"]["TWIN_RENDER_SMP_ACTIVE"]["passed"])
        self.assertTrue(w82_hw["gates"]["TWIN_ROM_TABLES_RESIDENT"]["passed"])

    def test_indoor_classification_real_and_synthetic(self) -> None:
        # 1. W.8.2 Real Wii U: captures all 52 true Resident Services Tent frames (incl. draws=101..149)
        w82_hw = twin.parse_runtime_log(DIAG_DIR / "real_wiiu_wave_w8_2_test1" / "acnh_wiiu.log")
        self.assertTrue(w82_hw["has_heap_scene_markers"])
        self.assertEqual(w82_hw["buckets"]["MainField"]["count"], 39)
        self.assertAlmostEqual(w82_hw["buckets"]["MainField"]["fps"]["median"], 18.8, places=2)
        self.assertEqual(w82_hw["buckets"]["Indoor"]["count"], 52)
        self.assertAlmostEqual(w82_hw["buckets"]["Indoor"]["draws"]["median"], 150.0, places=1)
        self.assertAlmostEqual(w82_hw["buckets"]["Indoor"]["fps"]["median"], 22.2, places=2)

        # 2. W.8.2 Cemu Tour: captures true Tent frames (draws~140) without outdoor low-draw pollution
        w82_cemu = twin.parse_runtime_log(DIAG_DIR / "wave_w8_2_island_tour_cert" / "acnh_wiiu.log")
        self.assertEqual(w82_cemu["buckets"]["MainField"]["count"], 57)
        self.assertEqual(w82_cemu["buckets"]["Indoor"]["count"], 8)
        self.assertAlmostEqual(w82_cemu["buckets"]["Indoor"]["draws"]["median"], 140.0, places=1)

        # 3. W.7 Real Wii U never entered a building -> Indoor count must be 0, MainField untouched
        w7_hw = twin.parse_runtime_log(DIAG_DIR / "real_wiiu_wave_w7_test1" / "acnh_wiiu.log")
        self.assertEqual(w7_hw["buckets"]["MainField"]["count"], 5)
        self.assertEqual(w7_hw["buckets"]["MainField_all3d"]["count"], 9)
        self.assertEqual(w7_hw["buckets"]["Indoor"]["count"], 0)

        # 4. W.6 Real Wii U preserves MainField/cTitle while cleanly separating its 4 indoor visits
        w6_hw = twin.parse_runtime_log(DIAG_DIR / "real_wiiu_wave_w6_test1" / "acnh_wiiu.log")
        self.assertEqual(w6_hw["buckets"]["MainField"]["count"], 56)
        self.assertAlmostEqual(w6_hw["buckets"]["MainField"]["fps"]["median"], 14.55, places=2)
        self.assertEqual(w6_hw["buckets"]["cTitle"]["count"], 4)
        self.assertEqual(w6_hw["buckets"]["Indoor"]["count"], 35)
        self.assertAlmostEqual(w6_hw["buckets"]["Indoor"]["draws"]["median"], 159.0, places=1)

        # 5. Synthetic log WITH heap markers: indoor draws=101..149 captured, 2D fade draws=41 ignored,
        #    and outdoor draws=480 kept out of Indoor
        syn_heap = "\n".join([
            "[+10.00s C1] [stage] RequestChangeStage TargetStage='cMainFieldPlayerHouse' (phase=BOOT_WAIT)",
            "[+12.00s C1] [heap] ExpHeap::tryCreate('PageHolder_cMapMini', 0.00 MiB, parent=0x2179c770, lr=0x02da819c)",
            "[+20.00s C0] [ACNH/5S] f=300 fps=18.8 draws=820 passes=22 cpu_work_ms=48.0 cpu_wait_ms=5.0 c1_active_ms=47.0",
            "[+25.00s C0] [ACNH/5S] f=400 fps=19.0 draws=480 passes=20 cpu_work_ms=47.0 cpu_wait_ms=5.0 c1_active_ms=46.0",
            "[+30.00s C1] [heap] ExpHeap::tryCreate('IndoorActorIdr', 0.00 MiB, parent=0x1a85ffd0, lr=0x01040860)",
            "[+31.00s C0] [ACNH/5S] f=500 fps=30.0 draws=41 passes=4 cpu_work_ms=1.0 cpu_wait_ms=30.0 c1_active_ms=5.0",
            "[+35.00s C0] [ACNH/5S] f=600 fps=22.4 draws=105 passes=14 cpu_work_ms=43.0 cpu_wait_ms=2.0 c1_active_ms=42.0",
            "[+40.00s C0] [ACNH/5S] f=700 fps=22.0 draws=142 passes=14 cpu_work_ms=43.5 cpu_wait_ms=2.0 c1_active_ms=42.5",
            "[+45.00s C0] [ACNH/5S] f=800 fps=21.8 draws=168 passes=14 cpu_work_ms=44.0 cpu_wait_ms=2.0 c1_active_ms=43.0",
            "[+50.00s C1] [heap] ExpHeap::tryCreate('PageHolder_cMapMini', 0.00 MiB, parent=0x2179c770, lr=0x02da819c)",
            "[+55.00s C0] [ACNH/5S] f=900 fps=18.6 draws=520 passes=20 cpu_work_ms=48.5 cpu_wait_ms=5.0 c1_active_ms=47.5",
        ])
        # 6. Synthetic log WITHOUT heap markers: draws<650 fallback and explicit indoor stage both work
        syn_no_heap = "\n".join([
            "[+10.00s C1] [stage] RequestChangeStage TargetStage='cMainFieldPlayerHouse' (phase=BOOT_WAIT)",
            "[+20.00s C0] [ACNH/5S] f=300 fps=30.0 draws=820 passes=22 cpu_work_ms=14.0 cpu_wait_ms=19.0 c1_active_ms=21.0",
            "[+25.00s C0] [ACNH/5S] f=400 fps=30.0 draws=420 passes=18 cpu_work_ms=12.0 cpu_wait_ms=21.0 c1_active_ms=19.0",
            "[+30.00s C1] [stage] RequestChangeStage TargetStage='cTentInterior' (phase=REGRESSION_TOUR)",
            "[+35.00s C0] [ACNH/5S] f=500 fps=30.0 draws=110 passes=12 cpu_work_ms=10.0 cpu_wait_ms=23.0 c1_active_ms=18.0",
        ])
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "syn_heap.log"
            p1.write_text(syn_heap, encoding="utf-8")
            r1 = twin.parse_runtime_log(p1)
            self.assertEqual(r1["buckets"]["MainField"]["count"], 1)
            self.assertEqual(r1["buckets"]["MainField_all3d"]["count"], 3)
            self.assertEqual(r1["buckets"]["Indoor"]["count"], 3)
            self.assertAlmostEqual(r1["buckets"]["Indoor"]["draws"]["median"], 142.0, places=1)

            p2 = Path(td) / "syn_no_heap.log"
            p2.write_text(syn_no_heap, encoding="utf-8")
            r2 = twin.parse_runtime_log(p2)
            self.assertFalse(r2["has_heap_scene_markers"])
            self.assertEqual(r2["buckets"]["MainField"]["count"], 1)
            self.assertEqual(r2["buckets"]["Indoor"]["count"], 2)


class TestSyntheticParsingAndPenalties(unittest.TestCase):
    """Test parsing of [ACNH/TWIN], [ACNH/C1], [ACNH/C1W], [ACNH/MEM], [cpuprof] and penalty math."""

    def test_synthetic_w8_twin_c1_c1w_cpuprof_parsing(self) -> None:
        log_text = "\n".join([
            "[+0.00s C0] [platform] SD log ready: /vol/external01/acnh_wiiu.log | MEM1=0xf4000000(32M) MEM2=0x10d50000(1010M)",
            "[+0.10s C1] [dispatch] registered gamelib part 'hot_0' (base=0x01000000, 3226 fns: 0x010001c0..0x032012f0)",
            "[+9.00s C0] [fs] io_stats(32M): reads=80 disk_mb=40.00 out_mb=70.00 io_ms=80.0 decomp_ms=120.0 lz4_misses=2",
            "[+20.00s C1] [stage] RequestChangeStage TargetStage='cTitle' (phase=BOOT_WAIT)",
            "[+25.00s C0] [ACNH/5S] f=600 fps=30.0 draws=550 passes=22 cpu_work_ms=8.00 cpu_wait_ms=25.00 rep_ms=2.00 gpu_ms=3.00 drs=100% mem1_free=16000K mem2_free=18M dep=20 max_ms=33.4 c1_active_ms=17.50",
            "[+25.00s C0] [ACNH/C1] f=600 amc=5.5 mdl=3.0 rdr=3.5 shd=0.0 ui=0.2 sub=0.0 oth=7.3 | smp amc_c0=1.5/100 amc_c2=2.0/120 rnd_c0=0.9/50 rnd_c2=0.8/45 shd_c2=0.1/2",
            "[+25.00s C0] [ACNH/C1W] f=600 kwait=2.0 c1_wall=19.5 (act=17.5) | sum=12.2 oth=7.3 wait=25.0 rep=2.0",
            "[+40.00s C1] [stage] RequestChangeStage TargetStage='cMainFieldPlayerHouse' (phase=TITLE_SCREEN)",
            "[+45.00s C0] [ACNH/5S] f=900 fps=30.0 draws=850 passes=24 cpu_work_ms=14.00 cpu_wait_ms=19.00 rep_ms=2.10 gpu_ms=3.80 drs=100% mem1_free=15000K mem2_free=16M dep=40 max_ms=33.4 c1_active_ms=22.00",
            "[+45.00s C0] [ACNH/C1] f=900 amc=8.5 mdl=3.2 rdr=4.5 shd=0.0 ui=0.2 sub=0.0 oth=8.6 | smp amc_c0=2.8/400 amc_c2=3.4/420 rnd_c0=1.2/180 rnd_c2=1.4/190 shd_c2=0.2/5",
            "[+45.00s C0] [ACNH/C1W] f=900 kwait=3.0 c1_wall=25.0 (act=22.0) | sum=16.4 oth=8.6 wait=19.0 rep=2.1",
            "[+45.01s C0] [ACNH/TWIN] f=900 win=300 trims=1 trim_ms=0.4 dcf=12 dcf_kb=1024 dcs=40 dcs_kb=4096 fifo_w=0 fifo_max_us=0 tbl_ev=0 vbo_ev=0 tex_ev=0 uib_n=1 uib_ms=320 sim_io_ms=12.5 sim_gpu_ms=0.0 timing=1",
            "[+45.02s C0] [ACNH/MEM] mem1_free=15000K mem2_free=16M movie_free=11M",
            "[+45.03s C0] [cpuprof/mod] acnh_hot_0.rpl:80.0% acnh_main_0.rpl:4.0% acnh_main_1.rpl:6.0% acnh.rpx:7.0% acnh_rt.rpl:3.0%",
            "[+46.00s C1] [evflow] 0x1465450('Ftr_MailBox' entry='Root', lr=0x015edc5c) -> ret=1",
            "[+46.10s C2] [heap] ExpHeap::tryCreate('cPost', 0.00 MiB, parent=0x2179c518, lr=0x0267fa1c)",
            "[+46.20s C0] [gx2/tex2d] frame=910 t2w=2 (vs:xs=2) hwm(cb0=0/2)",
        ])
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "syn_clean.log"
            lp.write_text(log_text, encoding="utf-8")
            rep = twin.analyze_log(lp, calibration_path=CAL_PATH)

        self.assertEqual(rep["platform"], "cemu")
        self.assertTrue(rep["twin_gates_ok"], f"Expected all gates PASS, failed: {rep['failed_gates']}")
        self.assertTrue(rep["telemetry"]["has_twin_telemetry"])
        self.assertEqual(rep["telemetry"]["twin_window_count"], 1)
        self.assertEqual(rep["telemetry"]["mem_samples_count"], 1)
        self.assertEqual(rep["telemetry"]["events"]["mailbox_events"], 1)
        self.assertEqual(rep["telemetry"]["events"]["cpost_events"], 1)
        self.assertEqual(rep["telemetry"]["events"]["t2w_max"], 2)

        # Verify [ACNH/C1W] parsed cleanly
        mf = rep["buckets"]["MainField"]
        self.assertAlmostEqual(mf["c1_active_ms"]["median"], 22.0, places=2)
        self.assertAlmostEqual(mf["kwait_ms"]["median"], 3.0, places=2)
        self.assertAlmostEqual(mf["c1_wall_ms"]["median"], 25.0, places=2)
        self.assertAlmostEqual(mf["rnd_smp_ms"]["median"], 2.6, places=2)

        # Verify [cpuprof] parsed cleanly (10% cold < 15% ref -> 0 cold penalty)
        cp = rep["telemetry"]["cpuprof"]
        self.assertIsNotNone(cp)
        self.assertAlmostEqual(cp["hot_rpl_pct"], 80.0, places=1)
        self.assertAlmostEqual(cp["cold_rpl_pct"], 10.0, places=1)
        self.assertAlmostEqual(cp["rpx_pct"], 7.0, places=1)
        self.assertAlmostEqual(cp["rt_rpl_pct"], 3.0, places=1)
        self.assertEqual(rep["prediction"]["penalties"]["cold_rpl_penalty_ms"], 0.0)

        # Verify honest interval ordering: low_c1 < mid_c1 < high_c1 and fps_low < fps_mid < fps_high
        pred = rep["prediction"]
        self.assertLess(pred["predicted_mainfield_c1_ms_low"], pred["predicted_mainfield_c1_ms_mid"])
        self.assertLess(pred["predicted_mainfield_c1_ms_mid"], pred["predicted_mainfield_c1_ms_high"])
        self.assertLess(pred["predicted_mainfield_fps_low"], pred["predicted_mainfield_fps_mid"])
        self.assertLess(pred["predicted_mainfield_fps_mid"], pred["predicted_mainfield_fps_high"])
        self.assertGreater(pred["calibration_uncertainty_fps"], 0.5)
        self.assertIsNotNone(pred["predicted_ctitle_fps_range"])

    def test_standalone_c1_line_and_all_six_penalty_terms(self) -> None:
        # Standalone single-line [ACNH/C1] format (no [ACNH/5S]) + storms in [ACNH/TWIN] + high cold cpuprof
        log_text = "\n".join([
            "[+10.00s C0] [ACNH/C1] f=900 fps=30.0 ft=33.3 draws=820 c1_active=24.0 amc=10.0 mdl=3.5 rdr=5.0 oth=5.3 ui=0.2 amc_c0=2.0 amc_c2=2.5 rnd_c0=0.2 rnd_c2=0.1 gap=1.2",
            "[+10.01s C0] [ACNH/TWIN] f=900 win=300 trims=280 trim_ms=95.0 dcf=2000 dcf_kb=150000 dcs=500 dcs_kb=60000 fifo_w=300 fifo_max_us=4000 tbl_ev=0 vbo_ev=3 tex_ev=2 uib_n=0 uib_ms=0 sim_io_ms=0.0 sim_gpu_ms=0.0 timing=0",
            "[+10.02s C0] [cpuprof/mod] acnh_hot_0.rpl:20.0% acnh_main_0.rpl:35.0% acnh_main_1.rpl:35.0% acnh.rpx:8.0% acnh_rt.rpl:2.0%",
        ])
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "syn_penalties.log"
            lp.write_text(log_text, encoding="utf-8")

            # Also test barrier credit vs barrier penalty via synthetic binary_audit
            clean_barriers_audit = {
                "hot_fn_count": 3200,
                "hot_text_bytes": 3_200_000,
                "barriers": {"lwsync": 1000, "hwsync": 120, "isync": 1100},
                "tb32_found": True,
                "tb32_insn_count": 2,
                "tb32_insns": ["mftb r3", "blr"],
            }
            bloated_barriers_audit = {
                "hot_fn_count": 3200,
                "hot_text_bytes": 3_200_000,
                "barriers": {"lwsync": 3500, "hwsync": 400, "isync": 2200},
                "tb32_found": True,
                "tb32_insn_count": 2,
                "tb32_insns": ["mftb r3", "blr"],
            }
            rep_clean_b = twin.analyze_log(lp, binary_audit=clean_barriers_audit, calibration_path=CAL_PATH)
            rep_bloat_b = twin.analyze_log(lp, binary_audit=bloated_barriers_audit, calibration_path=CAL_PATH)

        pen = rep_clean_b["prediction"]["penalties"]
        self.assertGreater(pen["cold_rpl_penalty_ms"], 4.5)      # 70% cold_rpl share in cpuprof
        self.assertLess(pen["barrier_delta_ms"], -1.5)           # cutting ~2,176 weighted barriers gives credit!
        self.assertGreater(rep_bloat_b["prediction"]["penalties"]["barrier_delta_ms"], 1.0)
        self.assertGreater(pen["cmdbuf_thrash_ms"], 5.0)         # trims=280
        self.assertGreater(pen["dcflush_penalty_ms"], 1.5)       # dcf_kb=150000 (500 KiB/f)
        self.assertGreater(pen["fifo_stall_penalty_ms"], 1.0)    # fifo_w=300, fifo_max_us=4000
        self.assertGreater(pen["smp_starvation_penalty_ms"], 0.6) # rnd_c0+rnd_c2=0.3ms with rdr=5.0ms
        self.assertAlmostEqual(rep_clean_b["buckets"]["MainField"]["gap_ms"]["median"], 1.2, places=2)


class TestStaticBinaryGates(unittest.TestCase):
    """Test static Espresso binary gates (synthetic dicts, synthetic ELF32, and live build artifacts)."""

    def test_hot_rpl_coverage_gate_550_fails_3200_passes(self) -> None:
        bad = {
            "hot_fn_count": 550,
            "hot_list_total": 4140,
            "hot_coverage_pct": 13.29,
            "hot_text_bytes": 1_200_000,
            "barriers": {"lwsync": 1500, "hwsync": 200, "isync": 1400},
            "tb32_found": True,
            "tb32_insn_count": 2,
            "tb32_insns": ["mftb r3", "blr"],
        }
        good = dict(bad, hot_fn_count=3200, hot_coverage_pct=77.29, hot_text_bytes=3_400_000)

        g_bad = twin.evaluate_static_gates(bad)
        g_good = twin.evaluate_static_gates(good)
        self.assertFalse(g_bad["TWIN_HOT_RPL_COVERAGE"]["passed"])
        self.assertTrue(g_good["TWIN_HOT_RPL_COVERAGE"]["passed"])

    def test_hot_rpl_text_budget_gate(self) -> None:
        over = {
            "hot_fn_count": 3200,
            "hot_text_bytes": 3_800_000,  # > 3.5 MiB (3,670,016)
            "barriers": {"lwsync": 1500, "hwsync": 200, "isync": 1400},
            "tb32_found": True,
            "tb32_insn_count": 2,
        }
        ok = dict(over, hot_text_bytes=3_670_016)
        self.assertFalse(twin.evaluate_static_gates(over)["TWIN_HOT_RPL_TEXT_BUDGET"]["passed"])
        self.assertTrue(twin.evaluate_static_gates(ok)["TWIN_HOT_RPL_TEXT_BUDGET"]["passed"])

    def test_barrier_budget_gate_flags_w7_2344_303_1850(self) -> None:
        w7_barriers = {
            "hot_fn_count": 3200,
            "hot_text_bytes": 3_400_000,
            "barriers": {"lwsync": 2344, "hwsync": 303, "isync": 1850},
            "tb32_found": True,
            "tb32_insn_count": 2,
        }
        clean_barriers = dict(w7_barriers, barriers={"lwsync": 1850, "hwsync": 270, "isync": 2100})
        self.assertFalse(twin.evaluate_static_gates(w7_barriers)["TWIN_BARRIER_BUDGET"]["passed"])
        self.assertTrue(twin.evaluate_static_gates(clean_barriers)["TWIN_BARRIER_BUDGET"]["passed"])

    def test_tb32_inline_gate(self) -> None:
        ok = {
            "hot_fn_count": 3200,
            "hot_text_bytes": 3_400_000,
            "barriers": {"lwsync": 1000, "hwsync": 100, "isync": 1000},
            "tb32_found": True,
            "tb32_insn_count": 2,
            "tb32_insns": ["mftb r3", "blr"],
        }
        too_big = dict(ok, tb32_insn_count=5, tb32_insns=["stwu r1,-16(r1)", "mftb r3", "addi r1,r1,16", "nop", "blr"])
        missing = dict(ok, tb32_found=False, tb32_insn_count=0, tb32_insns=[])
        self.assertTrue(twin.evaluate_static_gates(ok)["TWIN_TB32_INLINE"]["passed"])
        self.assertFalse(twin.evaluate_static_gates(too_big)["TWIN_TB32_INLINE"]["passed"])
        self.assertFalse(twin.evaluate_static_gates(missing)["TWIN_TB32_INLINE"]["passed"])

    def test_synthetic_elf32_rpl_end_to_end_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            code_dir = root / "title" / "code"
            code_dir.mkdir(parents=True)
            elf_p = root / "acnh.elf"
            hot_rpl = code_dir / "acnh_hot_0.rpl"
            cold_rpl = code_dir / "acnh_main_0.rpl"
            hot_list = root / "hot_functions.txt"
            cos_xml = code_dir / "cos.xml"

            # Build acnh.elf with 3 lwsync, 1 hwsync, 2 isync, 1 dcbst, and 2-insn acnh_read_tb32
            # PPC32 encodings: lwsync=0x7c2004ac, sync/hwsync=0x7c0004ac, isync=0x4c00012c,
            # dcbst r0,r3=0x7c00186c, mftb r3=0x7c6c42e6, blr=0x4e800020
            insns = [
                0x7C6C42E6, 0x4E800020,  # acnh_read_tb32 (2 insns)
                0x7C2004AC, 0x7C2004AC, 0x7C2004AC,  # 3x lwsync
                0x7C0004AC,  # 1x hwsync
                0x4C00012C, 0x4C00012C,  # 2x isync
                0x7C00186C,  # 1x dcbst
            ]
            # Put acnh_read_tb32 at offset 0 (2 insns) and other_fn at offset 8
            _build_synthetic_elf32(
                elf_p,
                text_bytes=len(insns) * 4,
                fn_names=["acnh_read_tb32", "other_fn"],
                ppc_insns=insns,
                fn_offsets=[0, 8],
            )

            # Build acnh_hot_0.rpl with 2100 fn_* symbols (PASS) and 1.0 MiB .text
            fn_names = [f"fn_{i:08x}" for i in range(0x01000000, 0x01000000 + 2100)]
            _build_synthetic_elf32(hot_rpl, text_bytes=1_048_576, fn_names=fn_names)
            _build_synthetic_elf32(cold_rpl, text_bytes=2_097_152, fn_names=["fn_02000000"])
            hot_list.write_text("\n".join(fn_names + [f"fn_{i:08x}" for i in range(0x01005000, 0x01005000 + 900)]), encoding="utf-8")
            cos_xml.write_text('<app><max_codesize type="hexBinary" length="4">09700000</max_codesize></app>', encoding="utf-8")

            aud = twin.audit_binary(elf_p, title_code_dir=code_dir, hot_list_path=hot_list)
            self.assertEqual(aud["barriers"]["lwsync"], 3)
            self.assertEqual(aud["barriers"]["hwsync"], 1)
            self.assertEqual(aud["barriers"]["isync"], 2)
            self.assertEqual(aud["barriers"]["dcbst"], 1)
            self.assertEqual(aud["hot_fn_count"], 2100)
            self.assertEqual(aud["hot_list_total"], 3000)
            self.assertAlmostEqual(aud["hot_coverage_pct"], 70.0, places=2)
            self.assertEqual(aud["cold_rpl_count"], 1)
            self.assertEqual(aud["cold_rpl_text_bytes"], 2_097_152)
            self.assertEqual(aud["cos_max_codesize"], 0x09700000)
            self.assertTrue(aud["tb32_found"])
            self.assertEqual(aud["tb32_insn_count"], 2)
            self.assertTrue(aud["static_gates_ok"], f"Unexpected gate failure: {aud['gates']}")

    def test_live_repo_binary_audit(self) -> None:
        elf_p = REPO_ROOT / "build" / "acnh.elf"
        code_dir = REPO_ROOT / "build" / "title" / "code"
        if not elf_p.is_file() or not (code_dir / "acnh_hot_0.rpl").is_file():
            self.skipTest("build/acnh.elf or build/title/code/acnh_hot_0.rpl not present")
        aud = twin.audit_binary(elf_p, title_code_dir=code_dir)
        self.assertGreater(aud["elf_text_bytes"], 1_000_000)
        self.assertTrue(aud["tb32_found"])
        self.assertLessEqual(aud["tb32_insn_count"], 2)
        self.assertTrue(aud["gates"]["TWIN_TB32_INLINE"]["passed"])
        self.assertGreaterEqual(aud["hot_fn_count"], 2000)
        self.assertTrue(aud["gates"]["TWIN_HOT_RPL_COVERAGE"]["passed"])
        self.assertTrue(aud["gates"]["TWIN_HOT_RPL_TEXT_BUDGET"]["passed"])
        self.assertEqual(aud["cos_max_codesize"], 0x09700000)
        self.assertGreaterEqual(aud["cold_rpl_count"], 1)


class TestRuntimeHardwareTwinGates(unittest.TestCase):
    """Focused unit tests for every Runtime Hardware-Twin gate."""

    def _run_log(self, lines: list[str], baseline: dict | None = None) -> dict:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "test.log"
            lp.write_text("\n".join(lines), encoding="utf-8")
            return twin.analyze_log(lp, baseline=baseline, calibration_path=CAL_PATH)

    def test_render_smp_gate_fails_at_0_5ms_passes_at_2_4ms(self) -> None:
        base = [
            "[+1.00s C1] [stage] RequestChangeStage TargetStage='cMainFieldPlayerHouse' (phase=TITLE_SCREEN)",
            "[+10.00s C0] [ACNH/5S] f=900 fps=30.0 draws=850 passes=22 cpu_work_ms=14.0 cpu_wait_ms=19.0 rep_ms=2.0 gpu_ms=3.5 c1_active_ms=24.0",
        ]
        rep_fail = self._run_log(base + [
            "[+10.00s C0] [ACNH/C1] f=900 amc=10.0 mdl=3.5 rdr=6.0 shd=0.0 ui=0.2 sub=0.0 oth=4.3 | smp amc_c0=2.0/100 amc_c2=2.0/100 rnd_c0=0.3/10 rnd_c2=0.2/10 shd_c2=0.0/0",
        ])
        rep_pass = self._run_log(base + [
            "[+10.00s C0] [ACNH/C1] f=900 amc=10.0 mdl=3.5 rdr=6.0 shd=0.0 ui=0.2 sub=0.0 oth=4.3 | smp amc_c0=2.0/100 amc_c2=2.0/100 rnd_c0=1.1/100 rnd_c2=1.3/100 shd_c2=0.0/0",
        ])
        self.assertFalse(rep_fail["gates"]["TWIN_RENDER_SMP_ACTIVE"]["passed"])
        self.assertAlmostEqual(rep_fail["gates"]["TWIN_RENDER_SMP_ACTIVE"]["value"], 0.5, places=2)
        self.assertTrue(rep_pass["gates"]["TWIN_RENDER_SMP_ACTIVE"]["passed"])
        self.assertAlmostEqual(rep_pass["gates"]["TWIN_RENDER_SMP_ACTIVE"]["value"], 2.4, places=2)

    def test_cmdbuf_no_thrash_gate_280_fails_2_passes(self) -> None:
        base = [
            "[+10.00s C0] [ACNH/5S] f=900 fps=30.0 draws=850 passes=22 cpu_work_ms=14.0 cpu_wait_ms=19.0 rep_ms=2.0 gpu_ms=3.5 c1_active_ms=24.0",
        ]
        rep_fail = self._run_log(base + [
            "[+10.01s C0] [ACNH/TWIN] f=900 win=300 trims=280 trim_ms=80.0 dcf=0 dcf_kb=0 dcs=0 dcs_kb=0 fifo_w=0 fifo_max_us=0 tbl_ev=0 vbo_ev=0 tex_ev=0 uib_n=0 uib_ms=0 sim_io_ms=0.0 sim_gpu_ms=0.0 timing=0",
        ])
        rep_pass = self._run_log(base + [
            "[+10.01s C0] [ACNH/TWIN] f=900 win=300 trims=2 trim_ms=0.5 dcf=0 dcf_kb=0 dcs=0 dcs_kb=0 fifo_w=0 fifo_max_us=0 tbl_ev=0 vbo_ev=0 tex_ev=0 uib_n=0 uib_ms=0 sim_io_ms=0.0 sim_gpu_ms=0.0 timing=0",
        ])
        self.assertFalse(rep_fail["gates"]["TWIN_CMDBUF_NO_THRASH"]["passed"])
        self.assertEqual(rep_fail["gates"]["TWIN_CMDBUF_NO_THRASH"]["value"], 280.0)
        self.assertTrue(rep_pass["gates"]["TWIN_CMDBUF_NO_THRASH"]["passed"])

    def test_rom_tables_resident_gate_and_movie_drain_exemption(self) -> None:
        base = [
            "[+10.00s C0] [ACNH/5S] f=900 fps=30.0 draws=850 passes=22 cpu_work_ms=14.0 cpu_wait_ms=19.0 rep_ms=2.0 gpu_ms=3.5 c1_active_ms=24.0",
        ]
        rep_fail = self._run_log(base + [
            "[+10.01s C0] [ACNH/TWIN] f=900 win=300 trims=0 trim_ms=0.0 dcf=0 dcf_kb=0 dcs=0 dcs_kb=0 fifo_w=0 fifo_max_us=0 tbl_ev=1 vbo_ev=0 tex_ev=0 uib_n=0 uib_ms=0 sim_io_ms=0.0 sim_gpu_ms=0.0 timing=0",
        ])
        rep_movie_ok = self._run_log(base + [
            "[+10.00s C0] [movie] drain starting (movie_drain=1)",
            "[+11.00s C0] [ACNH/TWIN] f=900 win=300 trims=0 trim_ms=0.0 dcf=0 dcf_kb=0 dcs=0 dcs_kb=0 fifo_w=0 fifo_max_us=0 tbl_ev=1 vbo_ev=0 tex_ev=0 uib_n=0 uib_ms=0 sim_io_ms=0.0 sim_gpu_ms=0.0 timing=0",
        ])
        rep_legacy_fail = self._run_log(base + [
            "[+12.00s C0] [fs] evicted resident RomFS tables (4869 KiB, MEM2 free=13 MiB, movie_free=7 MiB, 3d=1)",
        ])
        self.assertFalse(rep_fail["gates"]["TWIN_ROM_TABLES_RESIDENT"]["passed"])
        self.assertTrue(rep_movie_ok["gates"]["TWIN_ROM_TABLES_RESIDENT"]["passed"])
        self.assertFalse(rep_legacy_fail["gates"]["TWIN_ROM_TABLES_RESIDENT"]["passed"])

    def test_upload_incomplete_and_gameplay_oom_gates(self) -> None:
        base = [
            "[+10.00s C0] [ACNH/5S] f=900 fps=30.0 draws=850 passes=22 cpu_work_ms=14.0 cpu_wait_ms=19.0 rep_ms=2.0 gpu_ms=3.5 c1_active_ms=24.0",
            "[+11.00s C2] [heap] tryAlloc OOM-NULL heap='enl::SDKLibraryUse' req=6291456 align=4096 lr=0x026d63bc",
            "[+11.01s C2] [heap] tryAlloc OOM-NULL heap='NetworkUse' req=6291456 align=4 lr=0x026da9a4",
            "[+11.02s C2] [heap] tryAlloc OOM-NULL heap='NetSystemMgr' req=1248008 align=8 lr=0x01b6ed1c",
            "[+11.03s C2] [heap] tryAlloc OOM-NULL heap='MoviePlayer' req=251658240 align=4096 lr=0x01234567",
        ]
        rep_benign = self._run_log(base)
        self.assertTrue(rep_benign["gates"]["TWIN_NO_GAMEPLAY_OOM"]["passed"])
        self.assertTrue(rep_benign["gates"]["TWIN_NO_UPLOAD_INCOMPLETE"]["passed"])
        self.assertEqual(rep_benign["telemetry"]["events"]["oom_null_benign"], 4)

        rep_bad = self._run_log(base + [
            "[+12.00s C0] [gx2/tex] upload incomplete for 500x500 fmt=0x25 mips=1 layers=1 — will retry",
            "[+12.01s C0] [heap] OOM-NULL #1 'Layout/Post.Nin_NX_NVN' (316 KiB, parent='AresMemoryMgrLayout')",
        ])
        self.assertFalse(rep_bad["gates"]["TWIN_NO_UPLOAD_INCOMPLETE"]["passed"])
        self.assertFalse(rep_bad["gates"]["TWIN_NO_GAMEPLAY_OOM"]["passed"])

    def test_c1_active_regression_gate_with_and_without_baseline(self) -> None:
        log_25 = ["[+10.00s C0] [ACNH/5S] f=900 fps=30.0 draws=850 passes=22 cpu_work_ms=14.0 cpu_wait_ms=19.0 rep_ms=2.0 gpu_ms=3.5 c1_active_ms=25.0"]
        log_25_4 = ["[+10.00s C0] [ACNH/5S] f=900 fps=30.0 draws=850 passes=22 cpu_work_ms=14.0 cpu_wait_ms=19.0 rep_ms=2.0 gpu_ms=3.5 c1_active_ms=25.4"]
        log_25_7 = ["[+10.00s C0] [ACNH/5S] f=900 fps=30.0 draws=850 passes=22 cpu_work_ms=14.0 cpu_wait_ms=19.0 rep_ms=2.0 gpu_ms=3.5 c1_active_ms=25.7"]
        log_31 = ["[+10.00s C0] [ACNH/5S] f=900 fps=28.0 draws=850 passes=22 cpu_work_ms=20.0 cpu_wait_ms=15.0 rep_ms=2.0 gpu_ms=3.5 c1_active_ms=31.0"]

        self.assertTrue(self._run_log(log_25, baseline=None)["gates"]["TWIN_C1_ACTIVE_REGRESSION"]["passed"])
        self.assertFalse(self._run_log(log_31, baseline=None)["gates"]["TWIN_C1_ACTIVE_REGRESSION"]["passed"])
        self.assertTrue(self._run_log(log_25_4, baseline={"mainfield_c1_active_ms": 25.0})["gates"]["TWIN_C1_ACTIVE_REGRESSION"]["passed"])
        self.assertFalse(self._run_log(log_25_7, baseline={"mainfield_c1_active_ms": 25.0})["gates"]["TWIN_C1_ACTIVE_REGRESSION"]["passed"])


class TestCLISubcommandsAndAnalyzeCemuRun(unittest.TestCase):
    """End-to-end checks for analyze_cemu_run() and CLI subcommands."""

    def test_analyze_cemu_run_and_cli_json(self) -> None:
        w7_log = DIAG_DIR / "wave_w7_island_tour_cert_clean" / "acnh_wiiu.log"
        w6_log = DIAG_DIR / "wave_w6_final_tour_cert" / "acnh_wiiu.log"
        rep = twin.analyze_cemu_run(
            log_path=w7_log,
            elf_path=None,
            baseline_path=w6_log,
            calibration_path=CAL_PATH,
        )
        self.assertFalse(rep["twin_gates_ok"])
        self.assertIn("TWIN_C1_ACTIVE_REGRESSION", rep["failed_gates"])

        # CLI analyze-log --json --strict must exit 1 on W.7 regressions
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOLS_DIR / "wiiu_hardware_twin.py"),
                "analyze-log",
                str(w7_log),
                "--baseline",
                str(w6_log),
                "--json",
                "--strict",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 1)
        payload = json.loads(proc.stdout)
        self.assertFalse(payload["twin_gates_ok"])

        # CLI calibrate --json to temp file must exit 0
        with tempfile.TemporaryDirectory() as td:
            out_cal = Path(td) / "cal.json"
            proc_cal = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "wiiu_hardware_twin.py"),
                    "calibrate",
                    "--out",
                    str(out_cal),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            cal_json = json.loads(proc_cal.stdout)
            self.assertLessEqual(cal_json["residuals"]["max_abs_err_fps"], 1.5)
            self.assertTrue(out_cal.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
