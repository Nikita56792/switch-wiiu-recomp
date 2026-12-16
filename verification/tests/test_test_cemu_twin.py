#!/usr/bin/env python3
"""Unit tests for Wii U Hardware-Twin integration in tools/packaging/test_cemu.py.

Runs completely without launching Cemu or building acnh.rpx.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGING_DIR = REPO_ROOT / "tools" / "packaging"
if str(PACKAGING_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGING_DIR))

import test_cemu  # noqa: E402


class TestCliParsing(unittest.TestCase):
    def test_defaults_preserve_backwards_compatibility(self) -> None:
        ap = test_cemu.build_arg_parser()
        args = ap.parse_args(["--output", "/tmp/out"])
        self.assertEqual(args.output, Path("/tmp/out"))
        self.assertFalse(args.retail_844m_frag)
        self.assertIsNone(args.real_wiiu_policy)
        self.assertFalse(args.wiiu_timing_twin)
        self.assertEqual(args.twin_io_mbps, 16)
        self.assertEqual(args.twin_io_seek_us, 1500)
        self.assertEqual(args.twin_gpu_retire_us, 17000)
        self.assertIsNone(args.wiiu_twin_telemetry)
        self.assertFalse(args.wiiu_twin_gate)
        self.assertIsNone(args.twin_baseline)
        self.assertIsNone(args.twin_elf)
        # Existing defaults unchanged
        self.assertTrue(args.fail_on_oom)
        self.assertTrue(args.assert_invariants)
        self.assertEqual(args.marker, "[ACNH]")
        self.assertEqual(args.cmdbuf_max_kib, test_cemu.CMDBUF_MAX_KIB_LIMIT)

    def test_overrides_and_boolean_optional_flags(self) -> None:
        ap = test_cemu.build_arg_parser()
        args = ap.parse_args(
            [
                "--output",
                "/tmp/out",
                "--real-wiiu-policy",
                "--wiiu-timing-twin",
                "--twin-io-mbps",
                "12",
                "--twin-io-seek-us",
                "2200",
                "--twin-gpu-retire-us",
                "21000",
                "--no-wiiu-twin-telemetry",
                "--wiiu-twin-gate",
                "--twin-baseline",
                "/tmp/prev_result.json",
                "--twin-elf",
                "/tmp/custom_acnh.elf",
            ]
        )
        self.assertTrue(args.real_wiiu_policy)
        self.assertTrue(args.wiiu_timing_twin)
        self.assertEqual(args.twin_io_mbps, 12)
        self.assertEqual(args.twin_io_seek_us, 2200)
        self.assertEqual(args.twin_gpu_retire_us, 21000)
        self.assertFalse(args.wiiu_twin_telemetry)
        self.assertTrue(args.wiiu_twin_gate)
        self.assertEqual(args.twin_baseline, "/tmp/prev_result.json")
        self.assertEqual(args.twin_elf, "/tmp/custom_acnh.elf")

        args_opt_in = ap.parse_args(["--output", "/tmp/out", "--wiiu-twin-telemetry"])
        self.assertTrue(args_opt_in.wiiu_twin_telemetry)


class TestBuildAcnhMemCfgText(unittest.TestCase):
    def test_plain_run_returns_none(self) -> None:
        self.assertIsNone(test_cemu.build_acnh_mem_cfg_text())
        self.assertIsNone(
            test_cemu.build_acnh_mem_cfg_text(
                retail_844m_frag=False,
                real_wiiu_policy=False,
                wiiu_timing_twin=False,
                wiiu_twin_telemetry=None,
            )
        )

    def test_real_wiiu_policy_enables_telemetry_without_timing_sleeps(self) -> None:
        cfg = test_cemu.build_acnh_mem_cfg_text(real_wiiu_policy=True)
        self.assertIsNotNone(cfg)
        lines = cfg.splitlines()
        self.assertEqual(lines[0], test_cemu.REAL_WIIU_POLICY_CFG_HEADER)
        self.assertIn("real_wiiu_policy=1", lines)
        self.assertIn("wiiu_twin_telemetry=1", lines)
        self.assertNotIn("wiiu_twin_io_mbps=16", lines)
        self.assertFalse(any(ln.startswith("wiiu_twin_io_mbps=") for ln in lines))
        self.assertFalse(any(ln.startswith("wiiu_twin_io_seek_us=") for ln in lines))
        self.assertFalse(any(ln.startswith("wiiu_twin_gpu_retire_us=") for ln in lines))

    def test_real_wiiu_policy_plus_wiiu_timing_twin(self) -> None:
        cfg = test_cemu.build_acnh_mem_cfg_text(
            real_wiiu_policy=True,
            wiiu_timing_twin=True,
        )
        self.assertIsNotNone(cfg)
        lines = cfg.splitlines()
        self.assertEqual(
            lines,
            [
                test_cemu.REAL_WIIU_POLICY_CFG_HEADER,
                "real_wiiu_policy=1",
                "wiiu_twin_telemetry=1",
                "wiiu_twin_io_mbps=16",
                "wiiu_twin_io_seek_us=1500",
                "wiiu_twin_gpu_retire_us=17000",
            ],
        )

    def test_real_wiiu_policy_no_wiiu_twin_telemetry(self) -> None:
        cfg = test_cemu.build_acnh_mem_cfg_text(
            real_wiiu_policy=True,
            wiiu_twin_telemetry=False,
        )
        self.assertIsNotNone(cfg)
        lines = cfg.splitlines()
        self.assertEqual(
            lines,
            [
                test_cemu.REAL_WIIU_POLICY_CFG_HEADER,
                "real_wiiu_policy=1",
            ],
        )
        self.assertNotIn("wiiu_twin_telemetry=1", lines)

    def test_wiiu_timing_twin_without_real_wiiu_policy(self) -> None:
        cfg = test_cemu.build_acnh_mem_cfg_text(
            real_wiiu_policy=False,
            wiiu_timing_twin=True,
            twin_io_mbps=10,
            twin_io_seek_us=2500,
            twin_gpu_retire_us=19000,
        )
        self.assertIsNotNone(cfg)
        lines = cfg.splitlines()
        self.assertEqual(
            lines,
            [
                test_cemu.WIIU_TWIN_CFG_HEADER,
                "wiiu_twin_telemetry=1",
                "wiiu_twin_io_mbps=10",
                "wiiu_twin_io_seek_us=2500",
                "wiiu_twin_gpu_retire_us=19000",
            ],
        )
        self.assertFalse(any(ln.startswith("real_wiiu_policy=") for ln in lines))

    def test_wiiu_twin_telemetry_standalone_and_retail_frag(self) -> None:
        cfg_telem = test_cemu.build_acnh_mem_cfg_text(wiiu_twin_telemetry=True)
        self.assertEqual(
            cfg_telem,
            f"{test_cemu.WIIU_TWIN_CFG_HEADER}\nwiiu_twin_telemetry=1\n",
        )

        cfg_frag = test_cemu.build_acnh_mem_cfg_text(retail_844m_frag=True, real_wiiu_policy=True)
        self.assertIn("arena_mb=760\n", cfg_frag)
        self.assertIn("real_wiiu_policy=1\n", cfg_frag)
        self.assertIn("wiiu_twin_telemetry=1\n", cfg_frag)

        cfg_frag_no_pol = test_cemu.build_acnh_mem_cfg_text(retail_844m_frag=True, real_wiiu_policy=False)
        self.assertIn("real_wiiu_policy=0\n", cfg_frag_no_pol)
        self.assertNotIn("wiiu_twin_telemetry=1", cfg_frag_no_pol)

        # Backwards-compatible wrapper still works
        self.assertEqual(
            test_cemu.build_mem_cfg_text(False, True),
            test_cemu.build_acnh_mem_cfg_text(retail_844m_frag=False, real_wiiu_policy=True),
        )


class TestManagedIsolatedMemCfg(unittest.TestCase):
    def test_writes_and_cleans_up_generated_cfg_preserving_out_copy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sd_cfg = root / "sdcard" / "acnh_mem.cfg"
            out_dir = root / "out"
            out_dir.mkdir()
            cfg_text = test_cemu.build_acnh_mem_cfg_text(wiiu_timing_twin=True)
            assert cfg_text is not None

            with test_cemu.managed_isolated_mem_cfg(sd_cfg, out_dir, cfg_text):
                self.assertTrue(sd_cfg.is_file())
                self.assertEqual(sd_cfg.read_text(encoding="utf-8"), cfg_text)
                self.assertEqual((out_dir / "acnh_mem.cfg").read_text(encoding="utf-8"), cfg_text)

            # Isolated sdcard cleaned up after run; output artifact copy preserved
            self.assertFalse(sd_cfg.exists())
            self.assertEqual((out_dir / "acnh_mem.cfg").read_text(encoding="utf-8"), cfg_text)

    def test_cleans_up_stale_generated_cfg_on_plain_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sd_cfg = root / "sdcard" / "acnh_mem.cfg"
            sd_cfg.parent.mkdir(parents=True)
            out_dir = root / "out"
            out_dir.mkdir()
            sd_cfg.write_text(f"{test_cemu.WIIU_TWIN_CFG_HEADER}\nwiiu_twin_telemetry=1\n", encoding="utf-8")

            with test_cemu.managed_isolated_mem_cfg(sd_cfg, out_dir, None):
                self.assertFalse(sd_cfg.exists())

    def test_preserves_user_override_on_plain_and_twin_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sd_cfg = root / "sdcard" / "acnh_mem.cfg"
            sd_cfg.parent.mkdir(parents=True)
            out_dir = root / "out"
            out_dir.mkdir()
            user_content = "# user custom override\nshadow_small_cull=0\n"
            sd_cfg.write_text(user_content, encoding="utf-8")

            # Plain run must leave user override untouched
            with test_cemu.managed_isolated_mem_cfg(sd_cfg, out_dir, None):
                self.assertEqual(sd_cfg.read_text(encoding="utf-8"), user_content)
            self.assertEqual(sd_cfg.read_text(encoding="utf-8"), user_content)

            # Twin run temporarily applies generated config, then restores user override
            twin_cfg = test_cemu.build_acnh_mem_cfg_text(wiiu_timing_twin=True)
            with test_cemu.managed_isolated_mem_cfg(sd_cfg, out_dir, twin_cfg):
                self.assertEqual(sd_cfg.read_text(encoding="utf-8"), twin_cfg)
            self.assertEqual(sd_cfg.read_text(encoding="utf-8"), user_content)


class TestDiscoverTwinElfPath(unittest.TestCase):
    def test_autodiscovers_build_acnh_elf_from_title_code_rpx(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            build_dir = Path(td) / "build"
            code_dir = build_dir / "title" / "code"
            code_dir.mkdir(parents=True)
            rpx = code_dir / "acnh.rpx"
            rpx.write_bytes(b"RPX")
            elf = build_dir / "acnh.elf"
            elf.write_bytes(b"\x7fELF")

            discovered = test_cemu.discover_twin_elf_path(rpx, None)
            self.assertEqual(discovered, elf.resolve())

    def test_returns_none_when_elf_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            code_dir = Path(td) / "build" / "title" / "code"
            code_dir.mkdir(parents=True)
            rpx = code_dir / "acnh.rpx"
            rpx.write_bytes(b"RPX")

            self.assertIsNone(test_cemu.discover_twin_elf_path(rpx, None))
            self.assertIsNone(test_cemu.discover_twin_elf_path(None, None))

    def test_explicit_twin_elf_overrides_autodiscovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            build_dir = Path(td) / "build"
            code_dir = build_dir / "title" / "code"
            code_dir.mkdir(parents=True)
            rpx = code_dir / "acnh.rpx"
            rpx.write_bytes(b"RPX")
            (build_dir / "acnh.elf").write_bytes(b"\x7fELF")
            explicit = Path(td) / "custom.elf"

            resolved = test_cemu.discover_twin_elf_path(rpx, str(explicit))
            self.assertEqual(resolved, explicit)


class TestEvaluateHardwareTwin(unittest.TestCase):
    def test_graceful_fallback_when_module_not_present(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            err = ModuleNotFoundError("No module named 'wiiu_hardware_twin'", name="wiiu_hardware_twin")
            with mock.patch.object(test_cemu, "_load_wiiu_hardware_twin", side_effect=err):
                report, summary, text, twin_ok = test_cemu.evaluate_wiiu_hardware_twin(
                    out_dir=out_dir,
                    log_path=None,
                    elf_path=None,
                    title_code_dir=None,
                    enforce_gate=True,
                )
            self.assertFalse(report["available"])
            self.assertIn("error", report)
            self.assertFalse(summary["available"])
            self.assertIsNone(text)
            self.assertTrue(twin_ok)
            saved = json.loads((out_dir / "wiiu_twin_report.json").read_text(encoding="utf-8"))
            self.assertFalse(saved["available"])

    def test_internal_import_error_is_not_swallowed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            err = ModuleNotFoundError("No module named 'missing_dep'", name="missing_dep")
            with mock.patch.object(test_cemu, "_load_wiiu_hardware_twin", side_effect=err):
                with self.assertRaises(ModuleNotFoundError):
                    test_cemu.evaluate_wiiu_hardware_twin(
                        out_dir=Path(td),
                        log_path=None,
                        elf_path=None,
                        title_code_dir=None,
                    )

    def test_summarize_and_gate_enforcement_with_mock_module(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            calls: list[dict] = []

            fake_mod = types.SimpleNamespace()

            def _mock_analyze(log_path=None, elf_path=None, title_code_dir=None, baseline_path=None):
                calls.append(
                    {
                        "log_path": log_path,
                        "elf_path": elf_path,
                        "title_code_dir": title_code_dir,
                        "baseline_path": baseline_path,
                    }
                )
                return {
                    "prediction": {
                        "mainfield_fps_min": 24.2,
                        "mainfield_fps_max": 28.1,
                        "c1_active_ms": 13.45,
                    },
                    "static_audit": {
                        "hot_functions": 18,
                        "barriers": 4,
                        "huge_symbol_dump": [{"name": f"fn_{i}"} for i in range(200)],
                    },
                    "runtime": {
                        "twin_telemetry": {
                            "cmdbuf_trims": 2,
                            "dcflush_kb": 6400,
                            "fifo_waits": 9,
                            "rom_tbl_evicts": 0,
                            "vbo_evicts": 3,
                        },
                        "raw_samples": [1, 2, 3, 4],
                    },
                    "gates": [
                        {"name": "TWIN_MAINFIELD_FPS", "passed": True},
                        {"name": "TWIN_DCFLUSH_KB", "passed": False},
                        {"name": "TWIN_CMDBUF_TRIMS", "passed": False},
                    ],
                    "twin_gates_ok": False,
                }

            fake_mod.analyze_cemu_run = _mock_analyze
            fake_mod.format_summary = lambda r: "[TWIN SUMMARY] MainField 24.2-28.1 FPS | gates=FAIL"

            # Advisory mode (enforce_gate=False)
            report, summary, text, twin_ok = test_cemu.evaluate_wiiu_hardware_twin(
                out_dir=out_dir,
                log_path=out_dir / "acnh_wiiu.log",
                elf_path=out_dir / "acnh.elf",
                title_code_dir=out_dir / "title" / "code",
                baseline_path="/tmp/base.json",
                enforce_gate=False,
                twin_module=fake_mod,
            )
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["baseline_path"], "/tmp/base.json")
            self.assertTrue(twin_ok)
            self.assertFalse(summary["twin_gates_ok"])
            self.assertEqual(summary["predicted_mainfield_fps_range"], [24.2, 28.1])
            self.assertEqual(summary["c1_active_ms"], 13.45)
            self.assertEqual(summary["static_counts"], {"hot_functions": 18, "barriers": 4})
            self.assertNotIn("huge_symbol_dump", summary["static_counts"])
            self.assertEqual(
                summary["runtime_invisible_penalties"],
                {
                    "cmdbuf_trims": 2,
                    "dcflush_kb": 6400,
                    "fifo_waits": 9,
                    "rom_tbl_evicts": 0,
                    "vbo_evicts": 3,
                },
            )
            self.assertEqual(summary["failed_gates"], ["TWIN_DCFLUSH_KB", "TWIN_CMDBUF_TRIMS"])
            self.assertEqual(text, "[TWIN SUMMARY] MainField 24.2-28.1 FPS | gates=FAIL")
            self.assertTrue((out_dir / "wiiu_twin_report.json").is_file())

            # Enforced mode (enforce_gate=True) -> twin_ok is False
            _, summary_enf, _, twin_ok_enf = test_cemu.evaluate_wiiu_hardware_twin(
                out_dir=out_dir,
                log_path=out_dir / "acnh_wiiu.log",
                elf_path=out_dir / "acnh.elf",
                title_code_dir=out_dir / "title" / "code",
                enforce_gate=True,
                twin_module=fake_mod,
            )
            self.assertFalse(twin_ok_enf)
            self.assertFalse(summary_enf["twin_gates_ok"])
            self.assertEqual(summary_enf["failed_gates"], ["TWIN_DCFLUSH_KB", "TWIN_CMDBUF_TRIMS"])


class TestMainEndToEndMockedCemu(unittest.TestCase):
    def _run_mocked_main(
        self,
        extra_args: list[str],
        twin_report: dict,
        *,
        preexisting_user_mem_cfg: str | None = None,
    ) -> tuple[int, str, Path, dict, list[dict], str | None]:
        """Run test_cemu.main() end-to-end with a mocked Cemu process and mocked wiiu_hardware_twin."""
        td_ctx = tempfile.TemporaryDirectory()
        self.addCleanup(td_ctx.cleanup)
        root = Path(td_ctx.name)

        # Fake build/title/code/acnh.rpx + build/acnh.elf
        build_dir = root / "build"
        code_dir = build_dir / "title" / "code"
        code_dir.mkdir(parents=True)
        rpx = code_dir / "acnh.rpx"
        rpx.write_bytes(b"RPX")
        elf = build_dir / "acnh.elf"
        elf.write_bytes(b"\x7fELF")

        # Fake Cemu.app and portable data dir
        cemu_app = root / "Cemu.app"
        cemu_bin = cemu_app / "Contents" / "MacOS" / "Cemu"
        cemu_bin.parent.mkdir(parents=True)
        cemu_bin.write_text("#!/bin/sh\n", encoding="utf-8")
        portable = root / "portable"
        sd_dir = portable / "sdcard"
        sd_dir.mkdir(parents=True)
        (portable / "settings.xml").write_text(test_cemu.DEFAULT_SETTINGS_XML, encoding="utf-8")
        if preexisting_user_mem_cfg is not None:
            (sd_dir / "acnh_mem.cfg").write_text(preexisting_user_mem_cfg, encoding="utf-8")

        out_dir = root / "out"
        observed_mem_cfg_during_run: list[str | None] = []
        twin_calls: list[dict] = []

        class _FakeProc:
            pid = 42424
            returncode = None

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = 0

            def kill(self):
                self.returncode = -9

            def wait(self, timeout=None):
                if self.returncode is None:
                    self.returncode = 0
                return self.returncode

        def _fake_popen(cmd, stdout=None, stderr=None):
            # Capture sdcard/acnh_mem.cfg state at the moment Cemu launches
            cfg_p = sd_dir / "acnh_mem.cfg"
            observed_mem_cfg_during_run.append(cfg_p.read_text(encoding="utf-8") if cfg_p.is_file() else None)
            # Emit a minimal valid acnh_wiiu.log + Cemu log.txt with marker
            (portable / "log.txt").write_text("[00:00:01.000] [OSConsole] [+1.00s C1] [ACNH] boot ok\n", encoding="utf-8")
            (sd_dir / "acnh_wiiu.log").write_text(
                "[+1.00s C1] [ACNH] boot ok\n"
                "[+2.00s C1] [ACNH/5S] f=60 fps=30.0 draws=100 passes=20 cpu_work_ms=10.0 cpu_wait_ms=1.0 rep_ms=2.0 gpu_ms=8.0 drs=100% mem1_free=2000K mem2_free=200M c1_active_ms=11.5\n",
                encoding="utf-8",
            )
            return _FakeProc()

        fake_twin_mod = types.SimpleNamespace(
            analyze_cemu_run=lambda log_path=None, elf_path=None, title_code_dir=None, baseline_path=None: (
                twin_calls.append(
                    {
                        "log_path": log_path,
                        "elf_path": elf_path,
                        "title_code_dir": title_code_dir,
                        "baseline_path": baseline_path,
                    }
                )
                or twin_report
            ),
            format_summary=lambda rep: f"=== WIIU HARDWARE-TWIN SUMMARY (ok={rep.get('twin_gates_ok')}) ===",
        )

        argv = [
            "--rpx",
            str(rpx),
            "--output",
            str(out_dir),
            "--cemu-app",
            str(cemu_app),
            "--cemu-data",
            str(portable),
            "--no-snapshot",
            "--no-screenshots",
            "--hold-after-marker",
            "0.0",
            "--timeout",
            "5.0",
            *extra_args,
        ]

        stdout_buf = io.StringIO()
        exit_code = 0
        with (
            mock.patch.object(test_cemu, "_is_cemu_running_for_binary", return_value=False),
            mock.patch.object(test_cemu.subprocess, "Popen", side_effect=_fake_popen),
            mock.patch.dict(sys.modules, {"wiiu_hardware_twin": fake_twin_mod}),
            contextlib.redirect_stdout(stdout_buf),
        ):
            try:
                test_cemu.main(argv)
            except SystemExit as exc:
                exit_code = int(exc.code) if isinstance(exc.code, int) else 1

        # Verify build/title was never polluted with acnh_mem.cfg
        self.assertFalse((build_dir / "title" / "acnh_mem.cfg").exists())
        self.assertFalse((code_dir / "acnh_mem.cfg").exists())
        if preexisting_user_mem_cfg is not None:
            self.assertEqual((sd_dir / "acnh_mem.cfg").read_text(encoding="utf-8"), preexisting_user_mem_cfg)

        result = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
        return exit_code, stdout_buf.getvalue(), out_dir, result, twin_calls, observed_mem_cfg_during_run[0]

    def test_dry_run_includes_twin_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            code_dir = root / "build" / "title" / "code"
            code_dir.mkdir(parents=True)
            rpx = code_dir / "acnh.rpx"
            rpx.write_bytes(b"RPX")
            elf = root / "build" / "acnh.elf"
            elf.write_bytes(b"\x7fELF")
            out_dir = root / "out"

            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                test_cemu.main(
                    [
                        "--rpx",
                        str(rpx),
                        "--output",
                        str(out_dir),
                        "--dry-run",
                        "--no-screenshots",
                        "--real-wiiu-policy",
                        "--wiiu-timing-twin",
                        "--wiiu-twin-gate",
                        "--twin-baseline",
                        "/tmp/base.json",
                    ]
                )
            dry = json.loads((out_dir / "dry_run.json").read_text(encoding="utf-8"))
            self.assertTrue(dry["wiiu_timing_twin"])
            self.assertTrue(dry["wiiu_twin_telemetry"])
            self.assertTrue(dry["wiiu_twin_gate"])
            self.assertEqual(dry["twin_io_mbps"], 16)
            self.assertEqual(dry["twin_io_seek_us"], 1500)
            self.assertEqual(dry["twin_gpu_retire_us"], 17000)
            self.assertEqual(dry["twin_baseline"], "/tmp/base.json")
            self.assertEqual(dry["twin_elf"], str(elf.resolve()))

    def test_gate_disabled_allows_advisory_failure_and_writes_artifacts(self) -> None:
        failing_report = {
            "predicted_mainfield_fps_range": [22.0, 25.5],
            "c1_active_ms": 15.8,
            "static_counts": {"hot_functions": 12, "barriers": 2},
            "runtime_invisible_penalties": {"cmdbuf_trims": 4, "dcflush_kb": 8192},
            "twin_gates_ok": False,
            "failed_gates": ["TWIN_MAINFIELD_FPS", "TWIN_DCFLUSH_KB"],
        }
        rc, out_txt, out_dir, result, twin_calls, active_cfg = self._run_mocked_main(
            [
                "--real-wiiu-policy",
                "--wiiu-timing-twin",
                "--twin-baseline",
                "/tmp/baseline.json",
            ],
            failing_report,
            preexisting_user_mem_cfg="# user file\ncustom_key=1\n",
        )
        self.assertEqual(rc, 0)
        self.assertTrue(result["passed"])
        self.assertIn("=== WIIU HARDWARE-TWIN SUMMARY (ok=False) ===", out_txt)
        self.assertNotIn("TWIN GATE FAIL:", out_txt)

        # Verify isolated acnh_mem.cfg content used during Cemu run
        self.assertIsNotNone(active_cfg)
        self.assertIn("real_wiiu_policy=1\n", active_cfg)
        self.assertIn("wiiu_twin_telemetry=1\n", active_cfg)
        self.assertIn("wiiu_twin_io_mbps=16\n", active_cfg)
        self.assertIn("wiiu_twin_io_seek_us=1500\n", active_cfg)
        self.assertIn("wiiu_twin_gpu_retire_us=17000\n", active_cfg)

        # Verify analyze_cemu_run arguments
        self.assertEqual(len(twin_calls), 1)
        self.assertEqual(twin_calls[0]["log_path"], (out_dir / "acnh_wiiu.log").resolve())
        self.assertTrue(str(twin_calls[0]["elf_path"]).endswith("build/acnh.elf"))
        self.assertTrue(str(twin_calls[0]["title_code_dir"]).endswith("title/code"))
        self.assertEqual(twin_calls[0]["baseline_path"], "/tmp/baseline.json")

        # Verify saved wiiu_twin_report.json & compact summary in result.json
        saved_report = json.loads((out_dir / "wiiu_twin_report.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_report, failing_report)
        self.assertEqual(result["wiiu_twin"]["predicted_mainfield_fps_range"], [22.0, 25.5])
        self.assertEqual(result["wiiu_twin"]["c1_active_ms"], 15.8)
        self.assertEqual(result["wiiu_twin"]["static_counts"], {"hot_functions": 12, "barriers": 2})
        self.assertEqual(result["wiiu_twin"]["runtime_invisible_penalties"], {"cmdbuf_trims": 4, "dcflush_kb": 8192})
        self.assertFalse(result["wiiu_twin"]["twin_gates_ok"])
        self.assertEqual(result["wiiu_twin"]["failed_gates"], ["TWIN_MAINFIELD_FPS", "TWIN_DCFLUSH_KB"])

    def test_gate_enabled_exits_nonzero_when_twin_gates_fail(self) -> None:
        failing_report = {
            "predicted_mainfield_fps_range": [21.0, 24.0],
            "c1_active_ms": 17.2,
            "static_counts": {"hot_functions": 20, "barriers": 6},
            "runtime_invisible_penalties": {"cmdbuf_trims": 5, "vbo_evicts": 12},
            "twin_gates_ok": False,
            "failed_gates": ["TWIN_C1_ACTIVE_MS", "TWIN_VBO_EVICTS"],
        }
        rc, out_txt, _out_dir, result, _calls, _cfg = self._run_mocked_main(
            ["--real-wiiu-policy", "--wiiu-twin-gate"],
            failing_report,
        )
        self.assertEqual(rc, 1)
        self.assertFalse(result["passed"])
        self.assertIn("=== WIIU HARDWARE-TWIN SUMMARY (ok=False) ===", out_txt)
        self.assertIn("TWIN GATE FAIL: TWIN_C1_ACTIVE_MS", out_txt)
        self.assertIn("TWIN GATE FAIL: TWIN_VBO_EVICTS", out_txt)

    def test_gate_enabled_passes_when_twin_gates_ok(self) -> None:
        passing_report = {
            "predicted_mainfield_fps_range": [27.5, 30.0],
            "c1_active_ms": 11.2,
            "static_counts": {"hot_functions": 8, "barriers": 1},
            "runtime_invisible_penalties": {"cmdbuf_trims": 0, "dcflush_kb": 1024, "fifo_waits": 0},
            "twin_gates_ok": True,
            "failed_gates": [],
        }
        rc, out_txt, _out_dir, result, _calls, active_cfg = self._run_mocked_main(
            ["--wiiu-timing-twin", "--wiiu-twin-gate"],
            passing_report,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(result["passed"])
        self.assertTrue(result["wiiu_twin"]["twin_gates_ok"])
        self.assertEqual(result["wiiu_twin"]["failed_gates"], [])
        self.assertIn("=== WIIU HARDWARE-TWIN SUMMARY (ok=True) ===", out_txt)
        # Standalone --wiiu-timing-twin writes twin keys cleanly without real_wiiu_policy=1
        self.assertIsNotNone(active_cfg)
        self.assertTrue(active_cfg.startswith(test_cemu.WIIU_TWIN_CFG_HEADER))
        self.assertIn("wiiu_twin_telemetry=1\n", active_cfg)
        self.assertIn("wiiu_twin_io_mbps=16\n", active_cfg)
        self.assertNotIn("real_wiiu_policy=", active_cfg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
