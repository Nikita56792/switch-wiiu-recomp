#!/usr/bin/env python3
"""Stage 3 TSan / ASan / UBSan Multi-Threaded Concurrency Verification Suite.

Compiles and executes all 5 host SMP & retail-MEM2 sanitizer test harnesses in
acnh-wiiu/tools/san/ across two sanitizer passes:
  - Pass 1: ThreadSanitizer (-fsanitize=thread)
  - Pass 2: AddressSanitizer + UndefinedBehaviorSanitizer (-fsanitize=address,undefined)

Prints a crisp 10-row summary table with wall-clock timings and exits 0 iff 10/10 PASS.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent
SAN_DIR = TOOLS_DIR / "san"
WUT_MOCK_DIR = SAN_DIR / "wut_mock"
RUNTIME_INC = PROJECT_ROOT / "runtime" / "include"
RUNTIME_NVN = PROJECT_ROOT / "runtime" / "nvn"

TESTS: list[tuple[str, list[str], list[str]]] = [
    (
        "test_gx2_fifo_desc_uaf.c",
        [f"-I{WUT_MOCK_DIR}", f"-I{RUNTIME_INC}", f"-I{RUNTIME_NVN}"],
        ["-lpthread", "-lm"],
    ),
    (
        "test_ares_expheap_lifecycle.c",
        [f"-I{WUT_MOCK_DIR}"],
        ["-lpthread"],
    ),
    (
        "test_kernel_primitives.c",
        [f"-I{WUT_MOCK_DIR}"],
        ["-lpthread"],
    ),
    (
        "test_t22_fanout_lock_smp.c",
        [f"-I{WUT_MOCK_DIR}"],
        ["-lpthread"],
    ),
    (
        "test_gx2_mem2_frag_reclaim.c",
        [f"-I{WUT_MOCK_DIR}"],
        ["-lpthread"],
    ),
]

PASSES: list[tuple[str, list[str], dict[str, str]]] = [
    (
        "TSan",
        [
            "-std=c11",
            "-O1",
            "-g",
            "-fno-omit-frame-pointer",
            "-fsanitize=thread",
            "-Wall",
            "-Wextra",
            "-Werror",
        ],
        {
            "TSAN_OPTIONS": "halt_on_error=1:second_deadlock_stack=1:detect_deadlocks=1",
        },
    ),
    (
        "ASan+UBSan",
        [
            "-std=c11",
            "-O1",
            "-g",
            "-fno-omit-frame-pointer",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-Wall",
            "-Wextra",
            "-Werror",
        ],
        {
            "ASAN_OPTIONS": "abort_on_error=1:detect_stack_use_after_return=1",
            "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
        },
    ),
]


def run_one(
    tmp_dir: Path,
    pass_name: str,
    cflags: list[str],
    extra_env: dict[str, str],
    test_file: str,
    inc_flags: list[str],
    ld_flags: list[str],
) -> tuple[str, str, str, float, float, str]:
    src = SAN_DIR / test_file
    stem = src.stem
    tag = pass_name.lower().replace("+", "_")
    exe = tmp_dir / f"{stem}_{tag}"

    t_c0 = time.perf_counter()
    cmd = ["clang", *cflags, *inc_flags, str(src), "-o", str(exe), *ld_flags]
    comp = subprocess.run(cmd, capture_output=True, text=True)
    compile_s = time.perf_counter() - t_c0
    if comp.returncode != 0:
        detail = (comp.stderr or comp.stdout).strip()
        return (pass_name, stem, "COMPILE_FAIL", compile_s, 0.0, detail)

    env = os.environ.copy()
    env.update(extra_env)

    t_r0 = time.perf_counter()
    try:
        proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30.0)
    except subprocess.TimeoutExpired as exc:
        run_s = time.perf_counter() - t_r0
        return (pass_name, stem, "TIMEOUT", compile_s, run_s, str(exc))
    run_s = time.perf_counter() - t_r0

    if proc.returncode == 0:
        summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "ok"
        return (pass_name, stem, "PASS", compile_s, run_s, summary)

    err_text = (proc.stderr or proc.stdout).strip()
    return (pass_name, stem, f"FAIL(rc={proc.returncode})", compile_s, run_s, err_text)


def main() -> int:
    suite_t0 = time.perf_counter()
    results: list[tuple[str, str, str, float, float, str]] = []

    with tempfile.TemporaryDirectory(prefix="acnh_smp_san_") as tmp:
        tmp_dir = Path(tmp)
        for pass_name, cflags, extra_env in PASSES:
            for test_file, inc_flags, ld_flags in TESTS:
                res = run_one(tmp_dir, pass_name, cflags, extra_env, test_file, inc_flags, ld_flags)
                results.append(res)

    total_s = time.perf_counter() - suite_t0

    print("ACNH Wii U Stage-3 SMP Sanitizer Verification Suite")
    print("=" * 86)
    print(f"{'Pass':<12} {'Test':<32} {'Status':<10} {'Build':>8} {'Run':>8} {'Total':>8}")
    print("-" * 86)
    passed = 0
    for pass_name, stem, status, compile_s, run_s, _ in results:
        if status == "PASS":
            passed += 1
        print(
            f"{pass_name:<12} {stem:<32} {status:<10} "
            f"{compile_s:>7.2f}s {run_s:>7.2f}s {compile_s + run_s:>7.2f}s"
        )
    print("-" * 86)
    print(f"Summary: {passed}/{len(results)} PASS in {total_s:.2f}s")

    failed = [r for r in results if r[2] != "PASS"]
    if failed:
        print("\nFailure details:", file=sys.stderr)
        for pass_name, stem, status, _, _, detail in failed:
            print(f"\n--- [{pass_name}] {stem}: {status} ---\n{detail}", file=sys.stderr)
        return 1

    print("\nDetails:")
    for pass_name, stem, _, _, _, detail in results:
        print(f"  [{pass_name:<10}] {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
