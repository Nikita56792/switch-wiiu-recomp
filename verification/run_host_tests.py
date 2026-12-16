#!/usr/bin/env python3
"""Parallel host unit test runner for acnh-wiiu/tools/test_*.py.

Discovers all test_*.py suites in acnh-wiiu/tools/, classifies pure host C/Python
unit tests vs Unicorn AArch64 differential tests via transitive AST import
inspection, and runs the selected suites in parallel across CPU cores.

Usage:
    python3 acnh-wiiu/tools/run_host_tests.py
    python3 acnh-wiiu/tools/run_host_tests.py --all
    python3 acnh-wiiu/tools/run_host_tests.py --filter ubo --jobs 4
    python3 acnh-wiiu/tools/run_host_tests.py --json /tmp/host_tests.json
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent


def _direct_imports(path: Path) -> set[str]:
    """Return top-level module names imported anywhere inside *path*."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError):
        return set()
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".", 1)[0])
    return mods


def requires_unicorn(
    path: Path,
    tools_dir: Path = TOOLS_DIR,
    _memo: dict[Path, bool] | None = None,
    _visiting: set[Path] | None = None,
) -> bool:
    """Return True if *path* directly or transitively imports `unicorn`."""
    if _memo is None:
        _memo = {}
    if _visiting is None:
        _visiting = set()
    resolved = path.resolve()
    if resolved in _memo:
        return _memo[resolved]
    if resolved in _visiting:
        return False
    _visiting.add(resolved)
    result = False
    mods = _direct_imports(resolved)
    if "unicorn" in mods:
        result = True
    else:
        for mod in mods:
            sibling = tools_dir / f"{mod}.py"
            if sibling.is_file() and requires_unicorn(sibling, tools_dir, _memo, _visiting):
                result = True
                break
    _visiting.discard(resolved)
    _memo[resolved] = result
    return result


def unicorn_available() -> bool:
    """Return True if the `unicorn` Python package is importable."""
    return importlib.util.find_spec("unicorn") is not None


def discover_suites(tools_dir: Path = TOOLS_DIR) -> tuple[list[Path], list[Path]]:
    """Return (host_suites, unicorn_suites) sorted by filename."""
    memo: dict[Path, bool] = {}
    host: list[Path] = []
    uni: list[Path] = []
    for path in sorted(tools_dir.glob("test_*.py")):
        if requires_unicorn(path, tools_dir, memo):
            uni.append(path)
        else:
            host.append(path)
    return host, uni


def _run_one_suite(task: tuple[str, str, str, float]) -> dict[str, Any]:
    """Execute a single test suite in a child Python process."""
    path_str, category, cwd_str, timeout_s = task
    path = Path(path_str)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(path)],
            cwd=cwd_str,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        duration_ms = (time.perf_counter() - t0) * 1000.0
        status = "PASS" if proc.returncode == 0 else "FAIL"
        return {
            "name": path.name,
            "path": str(path),
            "category": category,
            "status": status,
            "duration_ms": round(duration_ms, 2),
            "returncode": proc.returncode,
            "reason": "" if status == "PASS" else f"exit code {proc.returncode}",
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except subprocess.TimeoutExpired as exc:
        duration_ms = (time.perf_counter() - t0) * 1000.0
        stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {
            "name": path.name,
            "path": str(path),
            "category": category,
            "status": "FAIL",
            "duration_ms": round(duration_ms, 2),
            "returncode": -1,
            "reason": f"timeout after {timeout_s:g}s",
            "stdout": stdout,
            "stderr": stderr,
        }


def _default_jobs() -> int:
    return min(16, os.cpu_count() or 1)


def _format_table(results: list[dict[str, Any]]) -> str:
    name_w = max((len(r["name"]) for r in results), default=5)
    name_w = max(name_w, len("Suite"))
    header = f"{'Suite':<{name_w}}  {'Status':<6}  {'Time (ms)':>10}"
    rule = f"{'-' * name_w}  {'-' * 6}  {'-' * 10}"
    lines = [header, rule]
    for r in results:
        time_str = f"{r['duration_ms']:10.1f}" if r["status"] != "SKIP" else f"{'-':>10}"
        note = f"  ({r['reason']})" if r["status"] == "SKIP" and r.get("reason") else ""
        lines.append(f"{r['name']:<{name_w}}  {r['status']:<6}  {time_str}{note}")
    lines.append(rule)
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run acnh-wiiu host unit tests in parallel across CPU cores.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Also include Unicorn AArch64 differential suites (SKIP if unicorn is not importable).",
    )
    parser.add_argument(
        "--fail-on-skip",
        action="store_true",
        help="Exit non-zero if any selected suite is skipped (e.g. Unicorn unavailable under --all).",
    )
    parser.add_argument(
        "--filter",
        dest="filter_substr",
        metavar="SUBSTR",
        default=None,
        help="Only select suites whose filename contains SUBSTR (case-insensitive).",
    )
    parser.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=_default_jobs(),
        metavar="N",
        help=f"Max parallel worker processes (default: min(16, cpu_count) = {_default_jobs()}).",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        metavar="PATH",
        default=None,
        help="Write detailed JSON results to PATH.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        metavar="SEC",
        help="Per-suite timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Also print stdout/stderr for passing suites.",
    )
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be >= 1")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    host_suites, unicorn_suites = discover_suites(TOOLS_DIR)
    has_unicorn = unicorn_available()

    filt = args.filter_substr.lower() if args.filter_substr else None

    def matches(p: Path) -> bool:
        return filt is None or filt in p.name.lower()

    selected_host = [p for p in host_suites if matches(p)]
    selected_uni = [p for p in unicorn_suites if matches(p)]

    to_run: list[tuple[str, str, str, float]] = [
        (str(p), "host", str(PROJECT_ROOT), args.timeout) for p in selected_host
    ]
    skipped: list[dict[str, Any]] = []
    excluded_unicorn_count = 0

    if args.all:
        if has_unicorn:
            to_run.extend(
                (str(p), "unicorn", str(PROJECT_ROOT), args.timeout) for p in selected_uni
            )
        else:
            for p in selected_uni:
                skipped.append(
                    {
                        "name": p.name,
                        "path": str(p),
                        "category": "unicorn",
                        "status": "SKIP",
                        "duration_ms": 0.0,
                        "returncode": None,
                        "reason": "unicorn not importable",
                        "stdout": "",
                        "stderr": "",
                    }
                )
    else:
        excluded_unicorn_count = len(selected_uni)

    if not to_run and not skipped:
        msg = f"No test suites matched --filter {args.filter_substr!r}"
        if excluded_unicorn_count:
            msg += f" ({excluded_unicorn_count} Unicorn suite(s) excluded; pass --all)"
        print(msg, file=sys.stderr)
        return 2

    wall_t0 = time.perf_counter()
    executed: list[dict[str, Any]] = []
    if to_run:
        workers = min(args.jobs, len(to_run))
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            executed = list(pool.map(_run_one_suite, to_run))
    else:
        workers = 0
    wall_ms = (time.perf_counter() - wall_t0) * 1000.0

    results = sorted(executed + skipped, key=lambda r: r["name"])
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    skip_n = sum(1 for r in results if r["status"] == "SKIP")
    executed_n = passed + failed

    print(_format_table(results))
    excl_note = (
        f" (+{excluded_unicorn_count} Unicorn excluded; pass --all)"
        if excluded_unicorn_count
        else ""
    )
    print(
        f"Total: {passed} PASS, {failed} FAIL, {skip_n} SKIP{excl_note} | "
        f"wall {wall_ms:.1f} ms | jobs={workers}"
    )

    for r in results:
        if r["status"] == "FAIL" or (args.verbose and r["status"] == "PASS"):
            print(f"\n--- {r['status']}: {r['name']} ({r['reason'] or 'ok'}) ---")
            if r["stdout"].strip():
                print(r["stdout"].rstrip())
            if r["stderr"].strip():
                print(r["stderr"].rstrip(), file=sys.stderr)

    if args.json_path:
        out_path = Path(args.json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "wall_ms": round(wall_ms, 2),
            "jobs": workers,
            "unicorn_available": has_unicorn,
            "all_mode": args.all,
            "fail_on_skip": args.fail_on_skip,
            "filter": args.filter_substr,
            "summary": {
                "executed": executed_n,
                "passed": passed,
                "failed": failed,
                "skipped": skip_n,
                "unicorn_excluded": excluded_unicorn_count,
            },
            "suites": results,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.fail_on_skip and skip_n > 0:
        print(
            f"ERROR: --fail-on-skip set and {skip_n} suite(s) were skipped "
            f"(unicorn_available={has_unicorn}; run with .venv/bin/python).",
            file=sys.stderr,
        )
        return 1

    return 0 if (failed == 0 and (executed_n > 0 or skip_n > 0)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
