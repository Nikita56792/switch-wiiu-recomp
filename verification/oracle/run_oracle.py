#!/usr/bin/env python3
"""Stage 3 Shadow HLE Differential Oracle & World-State Probe Runner.

Builds `acnh-wiiu/build/acnh_oracle` via `Makefile.oracle` if missing or stale,
executes `--fuzz-all --iters 2000 --world-probes --json`, and verifies:
  1. Zero mismatches across all 6 differential subsystems (20 cases)
  2. Throughput > 100,000 calls/sec
  3. Valid structured JSON from all 6 World-State Probes
     (fldunit, bfs, pbc, eventflow, save, audio)
  4. Exit code 0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional


ACNH_ROOT = Path(__file__).resolve().parents[2]
ORACLE_BIN = ACNH_ROOT / "build" / "acnh_oracle"
MAKEFILE_ORACLE = ACNH_ROOT / "Makefile.oracle"
def collect_watched_sources() -> tuple[Path, ...]:
    """Glob all runtime/**/*.[ch] sources plus Makefile.oracle for staleness checks."""
    runtime_dir = ACNH_ROOT / "runtime"
    sources: list[Path] = []
    if runtime_dir.is_dir():
        sources.extend(sorted(runtime_dir.rglob("*.c")))
        sources.extend(sorted(runtime_dir.rglob("*.h")))
    sources.append(MAKEFILE_ORACLE)
    return tuple(sources)


WATCHED_SOURCES = collect_watched_sources()
EXPECTED_PROBES = ("fldunit", "bfs", "pbc", "eventflow", "save", "audio")


def needs_build(force: bool) -> bool:
    if force or not ORACLE_BIN.is_file():
        return True
    bin_mtime = ORACLE_BIN.stat().st_mtime
    for src in collect_watched_sources():
        if src.is_file() and src.stat().st_mtime > bin_mtime:
            return True
    return False


def build_oracle(force: bool = False) -> float:
    t0 = time.monotonic()
    cmd = ["make", "-f", str(MAKEFILE_ORACLE)]
    if force:
        cmd.insert(1, "-B")
    res = subprocess.run(cmd, cwd=str(ACNH_ROOT), capture_output=True, text=True)
    dt = time.monotonic() - t0
    if res.returncode != 0:
        sys.stderr.write(res.stdout)
        sys.stderr.write(res.stderr)
        raise RuntimeError(f"Makefile.oracle build failed (rc={res.returncode})")
    print(f"[run_oracle] built {ORACLE_BIN.relative_to(ACNH_ROOT)} in {dt:.2f}s")
    return dt


def extract_json_block(text: str, begin_marker: str, end_marker: str) -> Optional[Dict[str, Any]]:
    i0 = text.find(begin_marker)
    if i0 < 0:
        return None
    i0 += len(begin_marker)
    i1 = text.find(end_marker, i0)
    if i1 < 0:
        return None
    return json.loads(text[i0:i1].strip())


def main() -> int:
    ap = argparse.ArgumentParser(description="Build and run ACNH Stage 3 Shadow HLE Differential Oracle.")
    ap.add_argument("--iters", type=int, default=2000, help="Iterations per differential case (default: 2000)")
    ap.add_argument("--bfs-iters", type=int, default=0, help="Override BFS grid count (0 = auto)")
    ap.add_argument("--seed", type=str, default=None, help="PRNG seed (hex or decimal)")
    ap.add_argument("--content-root", type=str, default=None, help="Path to content/ directory")
    ap.add_argument("--min-calls-per-sec", type=float, default=100000.0, help="Minimum throughput check")
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild via Makefile.oracle")
    ap.add_argument("--verbose", action="store_true", help="Print full acnh_oracle stdout")
    args = ap.parse_args()

    if needs_build(args.rebuild):
        try:
            build_oracle(force=args.rebuild)
        except RuntimeError as exc:
            print(f"[run_oracle] ERROR: {exc}", file=sys.stderr)
            return 2

    cmd = [
        str(ORACLE_BIN),
        "--fuzz-all",
        "--iters", str(args.iters),
        "--world-probes",
        "--json",
    ]
    if args.bfs_iters > 0:
        cmd.extend(["--bfs-iters", str(args.bfs_iters)])
    if args.seed is not None:
        cmd.extend(["--seed", args.seed])
    if args.content_root is not None:
        cmd.append(args.content_root)

    t0 = time.monotonic()
    res = subprocess.run(cmd, cwd=str(ACNH_ROOT), capture_output=True, text=True)
    wall_s = time.monotonic() - t0

    if args.verbose or res.returncode != 0:
        sys.stdout.write(res.stdout)
    if res.stderr:
        sys.stderr.write(res.stderr)

    if res.returncode != 0:
        print(f"[run_oracle] FAIL: acnh_oracle exited with code {res.returncode}", file=sys.stderr)
        return res.returncode

    fuzz_json = extract_json_block(res.stdout, "=== ORACLE_JSON_BEGIN ===", "=== ORACLE_JSON_END ===")
    probes_json = extract_json_block(res.stdout, "=== ORACLE_PROBES_JSON_BEGIN ===", "=== ORACLE_PROBES_JSON_END ===")
    if fuzz_json is None:
        print("[run_oracle] FAIL: missing ORACLE_JSON block in output", file=sys.stderr)
        return 1
    if probes_json is None:
        print("[run_oracle] FAIL: missing ORACLE_PROBES_JSON block in output", file=sys.stderr)
        return 1

    total_cases = int(fuzz_json["total_cases"])
    total_calls = int(fuzz_json["total_calls"])
    total_mismatches = int(fuzz_json["total_mismatches"])
    calls_per_sec = float(fuzz_json["calls_per_sec"])
    override_count = int(fuzz_json["override_count"])

    print(
        f"[run_oracle] overrides={override_count} cases={total_cases} "
        f"total_calls={total_calls:,} mismatches={total_mismatches} "
        f"throughput={calls_per_sec:,.0f} calls/sec (wall={wall_s:.3f}s)"
    )
    for case in fuzz_json.get("cases", []):
        c_rate = (case["iters"] * 2.0 / case["elapsed_sec"]) if case["elapsed_sec"] > 0 else 0.0
        fb = " [ref-oracle]" if case.get("ref_fallback") else ""
        print(
            f"  {case['suite']:<10} {case['name']:<40} va={case['va']} "
            f"iters={case['iters']:<5} mism={case['mismatches']} "
            f"ulp={case['max_ulp']} rate={c_rate:>10,.0f}/s{fb}"
        )

    probes = probes_json.get("probes", {})
    missing_probes = [p for p in EXPECTED_PROBES if p not in probes]
    if missing_probes:
        print(f"[run_oracle] FAIL: missing world-state probes: {missing_probes}", file=sys.stderr)
        return 1
    print(f"[run_oracle] world-state probes OK ({len(probes)}/6): {', '.join(EXPECTED_PROBES)}")

    if total_mismatches != 0:
        print(f"[run_oracle] FAIL: {total_mismatches} differential mismatch(es) detected!", file=sys.stderr)
        return 1

    if calls_per_sec < args.min_calls_per_sec:
        print(
            f"[run_oracle] FAIL: throughput {calls_per_sec:,.0f} calls/sec < "
            f"minimum {args.min_calls_per_sec:,.0f} calls/sec",
            file=sys.stderr,
        )
        return 1

    print("[run_oracle] PASS: 0 mismatches, throughput & all 6 world-state probes verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
