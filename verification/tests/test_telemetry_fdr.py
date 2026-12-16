#!/usr/bin/env python3
"""Unit & Binary-Contract Test Suite for Stage 4 Packet 4A (acnh_telemetry.c).

Tests:
  1. Host C11 compilation with -Wall -Wextra -Werror
  2. Lock-free multi-threaded concurrent FDR writes (4 threads x 2,000 = 8,000 entries,
     wrapping the 2048-entry ring ~4x) with zero corruption and strictly ordered tail dump
  3. Atomic anomaly counters & acnh_telemetry_log_deltas() (silent on 0 delta)
  4. 4-Clock snapshots (acnh_clock_tick, acnh_clock_set, acnh_clock_snapshot, no-op set)
  5. ACNH_STRICT_DEV dual-mode toggle:
     - off -> acnh_anomaly_report(..., abort_in_strict=true) returns cleanly
     - on (ACNH_STRICT_DEV=1 env & programmatic) -> exits via SIGABRT with FDR tail
  6. Wii U Espresso PPC32 cross-compile (powerpc-eabi-gcc -DESPRESSO -D__WIIU__) +
     objdump/readelf verification: 0 BAD_LWARX, 0 LWARX_ADDI_R0, 0 forbidden insns,
     0 FMA, 0 R_PPC_TLS/.tdata/.tbss
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TELEM_C = ROOT / "runtime" / "core" / "acnh_telemetry.c"
INC_DIR = ROOT / "runtime" / "include"

HARNESS_C = r'''
#include "acnh_telemetry.h"
#include "wiiu_platform.h"

#include <assert.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ── Minimal POSIX mock of wiiu_platform functions needed by acnh_telemetry.c ─
static pthread_mutex_t g_cap_mtx = PTHREAD_MUTEX_INITIALIZER;
static char            g_cap_lines[256][512];
static int             g_cap_count = 0;
static int             g_cap_echo  = 0;

static void cap_reset(void) {
    pthread_mutex_lock(&g_cap_mtx);
    g_cap_count = 0;
    pthread_mutex_unlock(&g_cap_mtx);
}

void wiiu_log(const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    pthread_mutex_lock(&g_cap_mtx);
    if (g_cap_count < 256) {
        size_t len = (size_t)n < sizeof(g_cap_lines[0]) - 1u ? (size_t)n : sizeof(g_cap_lines[0]) - 1u;
        memcpy(g_cap_lines[g_cap_count], buf, len);
        g_cap_lines[g_cap_count][len] = '\0';
        g_cap_count++;
    }
    if (g_cap_echo) {
        fputs(buf, stderr);
    }
    pthread_mutex_unlock(&g_cap_mtx);
}

void wiiu_log_flush_sync(void) {
    fflush(stderr);
}

uint64_t wiiu_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

void wiiu_sleep_ns(uint64_t ns) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(ns / 1000000000ull);
    ts.tv_nsec = (long)(ns % 1000000000ull);
    nanosleep(&ts, NULL);
}

int wiiu_current_core(void) {
    return 1;
}

// ── Test 1: Multi-threaded concurrent FDR ring stress (4 threads x 2000) ─────
typedef struct WorkerArg {
    uint32_t tid;
    uint32_t count;
} WorkerArg;

static const AcnhFdrKind k_worker_kinds[4] = {
    FDR_GPU_FALLBACK_TEX,
    FDR_GPU_VBO_MISS,
    FDR_FS_READ_RETRY,
    FDR_AUDIO_NAN_SANITIZED,
};

static void *fdr_worker(void *arg) {
    WorkerArg *w = (WorkerArg *)arg;
    AcnhFdrKind kind = k_worker_kinds[w->tid & 3u];
    for (uint32_t i = 0; i < w->count; i++) {
        uint32_t site = (w->tid << 24) | i;
        uint32_t arg0 = i;
        uint64_t arg1 = ((uint64_t)w->tid << 32) | (uint64_t)(i ^ 0xA5A5u);
        acnh_fdr_record(kind, FDR_SEV_WARN, site, arg0, arg1);
    }
    return NULL;
}

static void test_fdr_multithreaded(void) {
    acnh_telemetry_init();
    // Idempotency check
    uint32_t after_init = acnh_fdr_total_written();
    assert(after_init == 1u);
    acnh_telemetry_init();
    assert(acnh_fdr_total_written() == 1u);

    pthread_t th[4];
    WorkerArg args[4];
    for (uint32_t t = 0; t < 4u; t++) {
        args[t].tid   = t;
        args[t].count = 2000u;
        int rc = pthread_create(&th[t], NULL, fdr_worker, &args[t]);
        assert(rc == 0);
    }
    for (uint32_t t = 0; t < 4u; t++) {
        pthread_join(th[t], NULL);
    }

    uint32_t total = acnh_fdr_total_written();
    assert(total == 1u + 4u * 2000u);

    cap_reset();
    acnh_fdr_dump_tail(64);

    // Header line + 64 chronological entry lines
    assert(g_cap_count == 65);
    assert(strstr(g_cap_lines[0], "[FDR] dump tail=64 total=8001") != NULL);

    uint32_t expect_seq = total - 64u + 1u;
    for (int i = 1; i <= 64; i++) {
        unsigned seq = 0, core = 0, site = 0, a0 = 0;
        unsigned long long sec = 0, ms = 0, a1 = 0;
        char sev[16] = {0};
        char kind_str[64] = {0};
        int parsed = sscanf(g_cap_lines[i],
                            "[FDR] #%u +%llu.%llus C%u %15s %63s site=0x%x a0=0x%x a1=0x%llx",
                            &seq, &sec, &ms, &core, sev, kind_str, &site, &a0, &a1);
        assert(parsed == 9);
        assert(seq == expect_seq);
        assert(core == 1u);
        assert(strcmp(sev, "WARN") == 0);

        uint32_t tid = site >> 24;
        uint32_t iter = site & 0x00FFFFFFu;
        assert(tid < 4u);
        assert(iter < 2000u);
        assert(a0 == iter);
        uint64_t expected_a1 = ((uint64_t)tid << 32) | (uint64_t)(iter ^ 0xA5A5u);
        assert((uint64_t)a1 == expected_a1);
        assert(strcmp(kind_str, acnh_fdr_kind_name(k_worker_kinds[tid])) == 0);

        expect_seq++;
    }
    printf("[PASS] test_fdr_multithreaded (8000 concurrent writes, 64 tail entries verified)\n");
}

// ── Test 2: Anomaly counters & log_deltas ────────────────────────────────────
static void test_anomalies_and_deltas(void) {
    cap_reset();
    assert(acnh_telemetry_log_deltas("[ACNH/ANOM]") == 0u);
    assert(g_cap_count == 0);

    acnh_telemetry_set_gpu_safe_level(GPU_SAFE_L2_SERIAL_SUBMIT);
    acnh_telemetry_set_mem_pressure(MEM_PRESSURE_ORANGE);
    assert(acnh_telemetry_get_gpu_safe_level() == GPU_SAFE_L2_SERIAL_SUBMIT);
    assert(acnh_telemetry_get_mem_pressure() == MEM_PRESSURE_ORANGE);

    acnh_anom_add(ANOM_GPU_FALLBACK_TEX, 3u);
    acnh_anom_add(ANOM_MEM_RECLAIM_BYTES_KB, 512u);
    acnh_anomaly_report(FDR_FS_READ_RETRY, FDR_SEV_WARN, ANOM_FS_READ_RETRY,
                        0x1234u, 7u, 0xBEEFull, false);

    assert(acnh_anom_get(ANOM_GPU_FALLBACK_TEX) == 3u);
    assert(acnh_anom_get(ANOM_MEM_RECLAIM_BYTES_KB) == 512u);
    assert(acnh_anom_get(ANOM_FS_READ_RETRY) == 1u);

    cap_reset();
    uint32_t d1 = acnh_telemetry_log_deltas("[ACNH/ANOM]");
    assert(d1 == 3u + 512u + 1u);
    assert(g_cap_count == 1);
    assert(strstr(g_cap_lines[0], "[ACNH/ANOM]") != NULL);
    assert(strstr(g_cap_lines[0], "gpu_safe=2") != NULL);
    assert(strstr(g_cap_lines[0], "mem_tier=2") != NULL);
    assert(strstr(g_cap_lines[0], "gpu_fb_tex=+3") != NULL);
    assert(strstr(g_cap_lines[0], "mem_recl_kb=+512") != NULL);
    assert(strstr(g_cap_lines[0], "fs_retry=+1") != NULL);

    // Second call with no changes must return 0 and stay silent
    cap_reset();
    uint32_t d2 = acnh_telemetry_log_deltas("[ACNH/ANOM]");
    assert(d2 == 0u);
    assert(g_cap_count == 0);
    printf("[PASS] test_anomalies_and_deltas (delta=%u, silent on 0)\n", d1);
}

// ── Test 3: 4-Clock Heartbeats & Snapshots ───────────────────────────────────
static void test_four_clocks(void) {
    for (int i = 0; i < 7; i++) acnh_clock_tick(ACNH_CLK_RENDER);
    for (int i = 0; i < 3; i++) acnh_clock_tick(ACNH_CLK_MAIN);
    for (int i = 0; i < 2; i++) acnh_clock_tick(ACNH_CLK_PROGRESS);
    acnh_clock_set(ACNH_CLK_GPU_RETIRE, 12345ull);

    AcnhClockSnapshot snap;
    memset(&snap, 0, sizeof(snap));
    acnh_clock_snapshot(&snap);

    assert(snap.count[ACNH_CLK_RENDER]     == 7ull);
    assert(snap.count[ACNH_CLK_MAIN]       == 3ull);
    assert(snap.count[ACNH_CLK_PROGRESS]   == 2ull);
    assert(snap.count[ACNH_CLK_GPU_RETIRE] == 12345ull);
    for (int i = 0; i < ACNH_CLK_COUNT; i++) {
        assert(snap.last_ns[i] > 0ull);
        assert(snap.now_ns >= snap.last_ns[i]);
        assert(acnh_clock_get((AcnhClockId)i) == snap.count[i]);
        assert(acnh_clock_last_ns((AcnhClockId)i) == snap.last_ns[i]);
    }

    // Setting same value must NOT advance last_ns
    uint64_t prev_retire_ns = snap.last_ns[ACNH_CLK_GPU_RETIRE];
    wiiu_sleep_ns(2000000ull); // 2 ms
    acnh_clock_set(ACNH_CLK_GPU_RETIRE, 12345ull);
    assert(acnh_clock_last_ns(ACNH_CLK_GPU_RETIRE) == prev_retire_ns);

    // Advancing value MUST update count and last_ns
    acnh_clock_set(ACNH_CLK_GPU_RETIRE, 12346ull);
    assert(acnh_clock_get(ACNH_CLK_GPU_RETIRE) == 12346ull);
    assert(acnh_clock_last_ns(ACNH_CLK_GPU_RETIRE) > prev_retire_ns);

    printf("[PASS] test_four_clocks (counts=7,3,2,12346, no-op set preserved last_ns)\n");
}

// ── Test 4: ACNH_STRICT_DEV off vs on ────────────────────────────────────────
static void test_strict_dev_off(void) {
    assert(!acnh_strict_dev_enabled());
    acnh_strict_dev_set(true);
    assert(acnh_strict_dev_enabled());
    acnh_strict_dev_set(false);
    assert(!acnh_strict_dev_enabled());

    uint32_t before = acnh_anom_get(ANOM_GPU_FAULT);
    acnh_anomaly_report(FDR_GPU_FAULT, FDR_SEV_ERROR, ANOM_GPU_FAULT,
                        0xCAFEu, 1u, 0x42ull, true);
    assert(acnh_anom_get(ANOM_GPU_FAULT) == before + 1u);
    assert(acnh_anom_get(ANOM_STRICT_DEV_TRIPS) == 0u);
    printf("[PASS] test_strict_dev_off (abort_in_strict returned cleanly)\n");
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--strict-abort-env") == 0) {
        g_cap_echo = 1;
        acnh_telemetry_init();
        assert(acnh_strict_dev_enabled());
        acnh_anomaly_report(FDR_GPU_LATTE_STRICT_ERR, FDR_SEV_ERROR, ANOM_GPU_FAULT,
                            0xDEADu, 9u, 0x1337ull, true);
        // Must never reach here
        return 42;
    }
    if (argc > 1 && strcmp(argv[1], "--strict-abort-set") == 0) {
        g_cap_echo = 1;
        acnh_telemetry_init();
        assert(!acnh_strict_dev_enabled());
        acnh_strict_dev_set(true);
        acnh_anomaly_report(FDR_MEM_OOM_CRITICAL, FDR_SEV_FATAL, ANOM_MEM_OOM_CRITICAL,
                            0xBAD0u, 2u, 0x9999ull, true);
        return 42;
    }

    test_fdr_multithreaded();
    test_anomalies_and_deltas();
    test_four_clocks();
    test_strict_dev_off();
    return 0;
}
'''


def find_ppc_tool(name: str) -> str:
    dkp = os.environ.get("DEVKITPRO", "/opt/devkitpro")
    dkppc = os.environ.get("DEVKITPPC", f"{dkp}/devkitPPC")
    cand = Path(dkppc) / "bin" / name
    if cand.is_file() and os.access(cand, os.X_OK):
        return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required devkitPPC tool '{name}' not found")


def run_host_tests(tmpdir: Path) -> None:
    cc = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("No host C compiler (clang/cc/gcc) found")

    harness_c = tmpdir / "harness.c"
    harness_c.write_text(HARNESS_C, encoding="utf-8")
    bin_path = tmpdir / "test_telemetry_fdr"

    cmd = [
        cc,
        "-std=c11",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        f"-I{INC_DIR}",
        str(TELEM_C),
        str(harness_c),
        "-o",
        str(bin_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stdout)
        sys.stderr.write(res.stderr)
        raise RuntimeError(f"Host compile failed ({' '.join(cmd)})")
    print("[PASS] Host C11 compile (-Wall -Wextra -Werror)")

    # 1..4: Run normal tests with ACNH_STRICT_DEV unset
    env_off = dict(os.environ)
    env_off.pop("ACNH_STRICT_DEV", None)
    r_norm = subprocess.run([str(bin_path)], env=env_off, capture_output=True, text=True)
    if r_norm.returncode != 0:
        sys.stderr.write(r_norm.stdout)
        sys.stderr.write(r_norm.stderr)
        raise RuntimeError(f"Host tests failed (rc={r_norm.returncode})")
    print(r_norm.stdout.strip())

    # 5a: Subprocess with ACNH_STRICT_DEV=1 env var must exit via SIGABRT
    env_on = dict(os.environ)
    env_on["ACNH_STRICT_DEV"] = "1"
    r_env = subprocess.run([str(bin_path), "--strict-abort-env"], env=env_on, capture_output=True, text=True)
    if r_env.returncode != -signal.SIGABRT:
        raise RuntimeError(
            f"Expected SIGABRT (-{signal.SIGABRT}) with ACNH_STRICT_DEV=1, got rc={r_env.returncode}\n"
            f"stderr:\n{r_env.stderr}"
        )
    if "[STRICT_DEV] TRIP" not in r_env.stderr or "[FDR] #" not in r_env.stderr:
        raise RuntimeError(f"Missing [STRICT_DEV] TRIP or [FDR] tail in abort stderr:\n{r_env.stderr}")
    print("[PASS] test_strict_dev_on (ACNH_STRICT_DEV=1 -> SIGABRT + FDR tail)")

    # 5b: Subprocess with programmatic acnh_strict_dev_set(true) must exit via SIGABRT
    r_set = subprocess.run([str(bin_path), "--strict-abort-set"], env=env_off, capture_output=True, text=True)
    if r_set.returncode != -signal.SIGABRT:
        raise RuntimeError(
            f"Expected SIGABRT (-{signal.SIGABRT}) with acnh_strict_dev_set(true), got rc={r_set.returncode}\n"
            f"stderr:\n{r_set.stderr}"
        )
    if "MEM_OOM_CRITICAL" not in r_set.stderr or "STRICT_DEV_TRIP" not in r_set.stderr:
        raise RuntimeError(f"Missing expected FDR entries in programmatic strict abort:\n{r_set.stderr}")
    print("[PASS] test_strict_dev_programmatic (acnh_strict_dev_set(true) -> SIGABRT + FDR tail)")


def run_ppc_binary_contract_check(tmpdir: Path) -> None:
    ppc_gcc = find_ppc_tool("powerpc-eabi-gcc")
    ppc_objdump = find_ppc_tool("powerpc-eabi-objdump")
    ppc_readelf = find_ppc_tool("powerpc-eabi-readelf")

    dkp = os.environ.get("DEVKITPRO", "/opt/devkitpro")
    wut_inc = f"{dkp}/wut/include"
    obj_path = tmpdir / "acnh_telemetry.o"

    cmd = [
        ppc_gcc,
        "-DESPRESSO",
        "-D__WIIU__",
        "-mcpu=750",
        "-meabi",
        "-mhard-float",
        "-Wa,-m750cl",
        "-O2",
        "-ffp-contract=off",
        "-ffunction-sections",
        "-fdata-sections",
        "-fno-exceptions",
        "-fno-jump-tables",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-fno-if-conversion",
        "-fno-if-conversion2",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{INC_DIR}",
        f"-I{wut_inc}",
        "-c",
        str(TELEM_C),
        "-o",
        str(obj_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stdout)
        sys.stderr.write(res.stderr)
        raise RuntimeError(f"PPC32 compile failed ({' '.join(cmd)})")

    disasm = subprocess.run([ppc_objdump, "-d", str(obj_path)], capture_output=True, text=True, check=True).stdout

    bad_lwarx = []
    addi_r0 = []
    forbidden = []
    fma_insns = []
    max_frame = (0, "")

    fma_set = {"fmadd", "fmsub", "fnmadd", "fnmsub", "fmadds", "fmsubs", "fnmadds", "fnmsubs"}
    forb_set = {"eieio", "dcbt", "dcbtst", "dcbi"}
    re_fn = re.compile(r"^[0-9a-fA-F]+ <([^>]+)>:")
    re_addi_r0 = re.compile(r"^r0\s*,\s*r0\s*,")
    re_li_r0 = re.compile(r"^r0\s*,")
    re_stwu = re.compile(r"^r1\s*,\s*-(\d+)\(r1\)$")

    cur_fn = "<unknown>"
    recent_lwarx_r0 = None
    lwarx_count = 0

    for line in disasm.splitlines():
        m_fn = re_fn.match(line)
        if m_fn:
            cur_fn = m_fn.group(1)
            recent_lwarx_r0 = None
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        ins = parts[2].strip()
        if not ins:
            continue
        toks = ins.split(None, 1)
        mnem = toks[0]
        ops = toks[1] if len(toks) > 1 else ""

        if mnem in ("lwarx", "stwcx."):
            if mnem == "lwarx":
                lwarx_count += 1
            args = [a.strip() for a in ops.split(",")]
            if len(args) >= 2 and args[1] != "0":
                bad_lwarx.append((cur_fn, line.strip()))
            if mnem == "lwarx" and args and args[0] == "r0":
                recent_lwarx_r0 = (4, cur_fn, line.strip())
                continue

        if mnem == "addi" and re_addi_r0.match(ops):
            addi_r0.append((cur_fn, line.strip()))
        if recent_lwarx_r0 is not None:
            rem, lfn, lline = recent_lwarx_r0
            if (mnem == "addi" and re_addi_r0.match(ops)) or (mnem == "li" and re_li_r0.match(ops)):
                addi_r0.append((lfn, f"{lline} -> {line.strip()}"))
            rem -= 1
            recent_lwarx_r0 = (rem, lfn, lline) if rem > 0 else None

        if mnem in forb_set:
            forbidden.append((cur_fn, line.strip()))
        if mnem in fma_set:
            fma_insns.append((cur_fn, line.strip()))
        if mnem == "stwu":
            m_st = re_stwu.match(ops)
            if m_st:
                sz = int(m_st.group(1))
                if sz > max_frame[0]:
                    max_frame = (sz, cur_fn)

    rel_out = subprocess.run([ppc_readelf, "-W", "-r", "-S", str(obj_path)], capture_output=True, text=True, check=True).stdout
    tls_hits = []
    re_tls = re.compile(r"\bR_PPC_(?:[A-Z0-9_]*(?:TLS|DTPMOD|DTPREL|TPREL)[A-Z0-9_]*)\b")
    for line in rel_out.splitlines():
        if re_tls.search(line):
            tls_hits.append(line.strip())
        m_sec = re.match(r"^\s*\[\s*\d+\]\s+(\.tdata|\.tbss)\s+\S+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\b", line)
        if m_sec and int(m_sec.group(2), 16) > 0:
            tls_hits.append(line.strip())

    errors = []
    if bad_lwarx:
        errors.append(f"BAD_LWARX ({len(bad_lwarx)}): {bad_lwarx[:3]}")
    if addi_r0:
        errors.append(f"LWARX_ADDI_R0 ({len(addi_r0)}): {addi_r0[:3]}")
    if forbidden:
        errors.append(f"FORBIDDEN_INSNS ({len(forbidden)}): {forbidden[:3]}")
    if fma_insns:
        errors.append(f"FMA_INSNS ({len(fma_insns)}): {fma_insns[:3]}")
    if tls_hits:
        errors.append(f"R_PPC_TLS ({len(tls_hits)}): {tls_hits[:3]}")
    if lwarx_count == 0:
        errors.append("Expected at least 1 lwarx instruction in PPC32 acnh_telemetry.o")
    if max_frame[0] > 1024:
        errors.append(f"Unexpectedly large stack frame: {max_frame[1]} ({max_frame[0]} B)")

    if errors:
        raise RuntimeError("PPC32 binary contract FAILED:\n  " + "\n  ".join(errors))

    print(
        f"[PASS] PPC32 Espresso binary contract: lwarx={lwarx_count} BAD_LWARX=0 "
        f"LWARX_ADDI_R0=0 FORBIDDEN=0 FMA=0 R_PPC_TLS=0 max_frame={max_frame[0]}B ({max_frame[1]})"
    )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="acnh_telem_test_") as td:
        tmpdir = Path(td)
        run_host_tests(tmpdir)
        run_ppc_binary_contract_check(tmpdir)
    print("ALL TELEMETRY FDR TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
