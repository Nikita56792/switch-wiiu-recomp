#!/usr/bin/env python3
"""Host contract & behavioral verification for NVN command-buffer overflow cap.

Verifies:
  1. Dedicated wiiu_mem2_cmdbuf_* arena in runtime/nvn/cmdbuf.c,
     runtime/include/wiiu_platform.h, and runtime/core/wiiu_platform.c.
  2. Compact CmdRec / CmdHdr emission contracts in runtime/nvn/nvn.h & cmdbuf.c
     (variable-length 8..32B hot records instead of monolithic 80B CmdRec).
  3. chunk_size overlap reaping in cmdbuf_trim_overflow_impl() (reaping dead
     ring-wrapped nodes inside [new_origin, new_origin + chunk_size) while
     preserving linearly sub-allocated static display lists).
  4. Steady-state overflow soft cap <= 6 MiB, validated both statically and via
     a compiled C11 ring-wrap stress simulation over 500 frames.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CMDBUF_C = ROOT / "runtime/nvn/cmdbuf.c"
NVN_H = ROOT / "runtime/nvn/nvn.h"
PLAT_H = ROOT / "runtime/include/wiiu_platform.h"
PLAT_C = ROOT / "runtime/core/wiiu_platform.c"

MAX_STEADY_CAP_BYTES = 6 * 1024 * 1024


def extract_function_body(src: str, signature_regex: str, label: str) -> str:
    m = re.search(signature_regex, src, re.M)
    assert m is not None, f"Missing expected function {label}"
    brace = src.find("{", m.end() - 1)
    assert brace != -1, f"Missing opening brace for {label}"
    depth = 0
    in_str = False
    esc = False
    i = brace
    n = len(src)
    while i < n:
        ch = src[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return src[m.start() : i + 1]
        i += 1
    raise AssertionError(f"Unclosed brace in {label}")


def check_cmdbuf_arena_contracts() -> None:
    cmd_src = CMDBUF_C.read_text(encoding="utf-8", errors="replace")
    plat_h = PLAT_H.read_text(encoding="utf-8", errors="replace")
    plat_c = PLAT_C.read_text(encoding="utf-8", errors="replace")

    for sym in (
        "wiiu_mem2_cmdbuf_init",
        "wiiu_mem2_cmdbuf_alloc",
        "wiiu_mem2_cmdbuf_free",
        "wiiu_mem2_cmdbuf_owns",
    ):
        assert sym in plat_h, f"wiiu_platform.h must declare {sym}"
        assert sym in plat_c, f"wiiu_platform.c must implement {sym}"

    assert "wiiu_mem2_cmdbuf_alloc(" in cmd_src, (
        "cmdbuf.c must allocate overflow segments from dedicated wiiu_mem2_cmdbuf_alloc()"
    )
    assert "wiiu_mem2_cmdbuf_owns(" in cmd_src, (
        "cmdbuf.c must check wiiu_mem2_cmdbuf_owns() on segment free/resize paths"
    )
    assert "wiiu_mem2_cmdbuf_free(" in cmd_src, (
        "cmdbuf.c must free cmdbuf-arena segments via wiiu_mem2_cmdbuf_free()"
    )


def check_compact_cmdrec_contracts() -> None:
    nvn_h = NVN_H.read_text(encoding="utf-8", errors="replace")
    cmd_src = CMDBUF_C.read_text(encoding="utf-8", errors="replace")

    # Compact variable-length header & record structs in nvn.h
    assert "typedef struct CmdHdr" in nvn_h, "nvn.h must define compact 8-byte CmdHdr"
    assert "typedef struct CmdRec1" in nvn_h, "nvn.h must define compact 16-byte CmdRec1"
    assert "typedef struct CmdBindRec" in nvn_h, "nvn.h must define compact CmdBindRec"
    assert "typedef struct CmdDrawElemRec" in nvn_h, "nvn.h must define compact CmdDrawElemRec"

    # cmdbuf.c must emit compact records using REC_SIZE_H / compact structs (< 80B)
    assert "REC_SIZE_H(" in cmd_src or "sizeof(CmdRec1)" in cmd_src or "sizeof(CmdHdr)" in cmd_src, (
        "cmdbuf.c must emit compact variable-length command records (REC_SIZE_H / CmdHdr / CmdRec1)"
    )
    assert re.search(r"#define\s+JUMP_RESERVE\s+\(sizeof\(CmdRec1\)", cmd_src), (
        "JUMP_RESERVE in cmdbuf.c should use compact CmdRec1 (16B) rather than full 80B CmdRec"
    )


def check_chunk_size_overlap_and_cap_contracts() -> None:
    cmd_src = CMDBUF_C.read_text(encoding="utf-8", errors="replace")

    trim_body = extract_function_body(
        cmd_src,
        r"\bcmdbuf_trim_overflow_impl\s*\(",
        "cmdbuf_trim_overflow_impl",
    )
    trim_code = re.sub(r"//.*", "", trim_body)
    # Soundness contract: overlap scan MUST use hi_used clamped by chunk_size, NEVER unsound hi_chunk!
    assert "hi_used" in trim_code, (
        "cmdbuf_trim_overflow_impl must compute hi_used from actually written used_bytes"
    )
    assert "hi_chunk" not in trim_code, (
        "cmdbuf_trim_overflow_impl must NOT use unsound hi_chunk (reaps live sub-allocated sibling DLs!)"
    )
    assert "->chunk_size" in trim_body, (
        "cmdbuf_trim_overflow_impl must clamp oi_used against Overflow::chunk_size"
    )
    assert re.search(r"alloc_seq\s*>\s*\w+->alloc_seq", trim_body), (
        "cmdbuf_trim_overflow_impl must order newer vs older overlapping nodes via alloc_seq"
    )

    # Check soft_cap_bytes <= 6 MiB
    m_cap = re.search(
        r"soft_cap_bytes\s*=\s*\(\s*(\d+)u?\s*\*\s*1024u?\s*\*\s*1024u?\s*\)",
        trim_body,
    )
    assert m_cap is not None, "cmdbuf_trim_overflow_impl must define soft_cap_bytes in MiB"
    soft_cap_mib = int(m_cap.group(1))
    assert 1 <= soft_cap_mib <= 6, f"soft_cap_bytes={soft_cap_mib} MiB exceeds <= 6 MiB ceiling"

    # Check nvn_cmdbuf_trim_overflow target <= 6 MiB
    pub_trim = extract_function_body(
        cmd_src,
        r"\bvoid\s+nvn_cmdbuf_trim_overflow\s*\(",
        "nvn_cmdbuf_trim_overflow",
    )
    for m_t in re.finditer(r"(\d+)u?\s*\*\s*1024u?\s*\*\s*1024u?", pub_trim):
        target_mib = int(m_t.group(1))
        assert target_mib <= 6, (
            f"nvn_cmdbuf_trim_overflow target {target_mib} MiB exceeds 6 MiB ceiling"
        )


def run_c_behavioral_verification() -> None:
    """Compile and run a C11 test verifying compact struct sizes, chunk_size reaping, and <=6 MiB cap."""
    nvn_h = NVN_H.read_text(encoding="utf-8", errors="replace")
    # Extract compact CmdHdr..CmdDrawElemRec definitions directly from production nvn.h
    start = nvn_h.index("typedef struct CmdHdr {")
    end = nvn_h.index("typedef struct CmdRtRec {")
    compact_defs = nvn_h[start:end]

    c_code = f"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

{compact_defs}

_Static_assert(sizeof(CmdHdr) == 8, "CmdHdr must be 8 bytes");
_Static_assert(sizeof(CmdRec1) == 16, "CmdRec1 must be 16 bytes");
_Static_assert(sizeof(CmdRec2) == 24, "CmdRec2 must be 24 bytes");
_Static_assert(sizeof(CmdBindRec) == 16, "CmdBindRec must be 16 bytes");
_Static_assert(sizeof(CmdDrawArraysRec) == 24, "CmdDrawArraysRec must be 24 bytes");
_Static_assert(sizeof(CmdDrawElemRec) == 32, "CmdDrawElemRec must be 32 bytes");

#define MAX_NODES 2048u
#define CAP_BYTES (6u * 1024u * 1024u)

typedef struct SimNode {{
    uint64_t pool_base;
    uint64_t origin;
    uint32_t used_bytes;
    uint32_t chunk_size;
    uint32_t seg_bytes;
    uint64_t alloc_seq;
    uint64_t last_used_frame;
    uint64_t busy_seq;
    uint64_t overwritten_seq;
    bool     overwritten;
    bool     alive;
}} SimNode;

static SimNode s_nodes[MAX_NODES];
static uint32_t s_total_bytes = 0u;
static uint32_t s_peak_bytes  = 0u;
static uint64_t s_alloc_seq   = 0u;

static int cmp_origin(const void *a, const void *b) {{
    const SimNode *na = *(const SimNode * const *)a;
    const SimNode *nb = *(const SimNode * const *)b;
    if (na->origin < nb->origin) return -1;
    if (na->origin > nb->origin) return  1;
    return 0;
}}

static SimNode *alloc_or_reuse(uint64_t pool_base, uint64_t origin, uint32_t chunk_size,
                               uint32_t used_bytes, uint32_t seg_bytes, uint64_t frame, uint64_t sub_seq) {{
    for (uint32_t i = 0u; i < MAX_NODES; i++) {{
        if (s_nodes[i].alive && s_nodes[i].origin == origin) {{
            s_nodes[i].alloc_seq       = ++s_alloc_seq;
            s_nodes[i].chunk_size      = chunk_size;
            s_nodes[i].used_bytes      = used_bytes;
            s_nodes[i].last_used_frame = frame;
            s_nodes[i].busy_seq        = sub_seq;
            s_nodes[i].overwritten     = false;
            return &s_nodes[i];
        }}
    }}
    for (uint32_t i = 0u; i < MAX_NODES; i++) {{
        if (!s_nodes[i].alive) {{
            s_nodes[i] = (SimNode){{
                .pool_base       = pool_base,
                .origin          = origin,
                .used_bytes      = used_bytes,
                .chunk_size      = chunk_size,
                .seg_bytes       = seg_bytes,
                .alloc_seq       = ++s_alloc_seq,
                .last_used_frame = frame,
                .busy_seq        = sub_seq,
                .overwritten_seq = 0ull,
                .overwritten     = false,
                .alive           = true,
            }};
            s_total_bytes += seg_bytes;
            if (s_total_bytes > s_peak_bytes) s_peak_bytes = s_total_bytes;
            return &s_nodes[i];
        }}
    }}
    assert(0 && "node table exhausted");
    return NULL;
}}

static uint32_t trim_overlap(uint64_t cur_done_seq, uint64_t cur_frame) {{
    SimNode *arr[MAX_NODES];
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < MAX_NODES; i++) {{
        if (s_nodes[i].alive) arr[n++] = &s_nodes[i];
    }}
    qsort(arr, n, sizeof(arr[0]), cmp_origin);

    // Exact sound cmdbuf.c hi_used overlap rule (clamped to chunk_size):
    for (uint32_t i = 0u; i < n; i++) {{
        SimNode *oi      = arr[i];
        uint32_t oi_used = oi->used_bytes;
        if (oi_used == 0u) continue;
        if (oi->chunk_size > 0u && oi_used > oi->chunk_size) oi_used = oi->chunk_size;
        uint64_t hi_used = oi->origin + (uint64_t)oi_used;
        for (uint32_t j = i + 1u; j < n; j++) {{
            SimNode *oj = arr[j];
            if (oj->origin >= hi_used) break;
            if (oi->pool_base != oj->pool_base) continue;
            SimNode *older = NULL;
            if (oi->alloc_seq > oj->alloc_seq) {{
                older = oj;
            }} else if (oj->alloc_seq > oi->alloc_seq) {{
                older = oi;
            }}
            if (older && !older->overwritten) {{
                older->overwritten     = true;
                older->overwritten_seq = older->busy_seq;
            }}
        }}
    }}

    uint32_t reaped = 0u;
    uint64_t grace = (s_total_bytes > (3u * 1024u * 1024u)) ? 2u : 4u;
    for (uint32_t i = 0u; i < MAX_NODES; i++) {{
        SimNode *o = &s_nodes[i];
        if (!o->alive) continue;
        if (o->overwritten && o->overwritten_seq <= cur_done_seq &&
            o->busy_seq <= cur_done_seq && cur_frame > o->last_used_frame + grace) {{
            s_total_bytes -= o->seg_bytes;
            o->alive = false;
            reaped++;
        }}
    }}
    return reaped;
}}

int main(void) {{
    // 1. Seed 4 linearly sub-allocated static baked display lists in pool 0x20000000:
    //    Old node at +0x0000 has chunk_size=64K but used_bytes=4K; newer static lists sit at +0x2000, +0x4000, +0x6000.
    //    Because newer->alloc_seq > older->alloc_seq AND newer->origin >= older->origin + older->used_bytes,
    //    NONE of the static baked display lists may be falsely marked overwritten!
    SimNode *st0 = alloc_or_reuse(0x20000000ull, 0x20000000ull, 65536u, 4096u, 8192u, 1ull, 1ull);
    SimNode *st1 = alloc_or_reuse(0x20000000ull, 0x20002000ull, 57344u, 4096u, 8192u, 1ull, 1ull);
    SimNode *st2 = alloc_or_reuse(0x20000000ull, 0x20004000ull, 49152u, 4096u, 8192u, 1ull, 1ull);
    SimNode *st3 = alloc_or_reuse(0x20000000ull, 0x20006000ull, 40960u, 4096u, 8192u, 1ull, 1ull);
    // Re-record st0 with generous chunk_size=64K but used_bytes=4K (bumps alloc_seq > st1..st3):
    // MUST NOT mark st1..st3 overwritten!
    st0 = alloc_or_reuse(0x20000000ull, 0x20000000ull, 65536u, 4096u, 8192u, 5ull, 5ull);
    (void)trim_overlap(10ull, 20ull);
    assert(st0->alive && !st0->overwritten);
    assert(st1->alive && !st1->overwritten);
    assert(st2->alive && !st2->overwritten);
    assert(st3->alive && !st3->overwritten);

    // 2. Simulate 500 frames of wrapping 1 MiB dynamic command ring in pool 0x30000000
    //    where each recording advances contiguously by used_bytes (matching nn::gfx ring).
    const uint64_t ring_base = 0x30000000ull;
    const uint32_t ring_size = 1u * 1024u * 1024u;
    uint32_t cursor = 0u;
    uint32_t total_reaped = 0u;
    for (uint64_t frame = 10ull; frame < 510ull; frame++) {{
        for (uint32_t c = 0u; c < 8u; c++) {{
            uint32_t used = 32768u + ((uint32_t)(frame * 131u + c * 977u) & 0x3FFFu);
            uint32_t grant = 65536u;
            if (cursor + grant > ring_size) {{
                cursor = (uint32_t)(((frame * 1024u) & 0x3FFFu));
            }}
            alloc_or_reuse(ring_base, ring_base + cursor, grant, used, 16384u, frame, frame);
            cursor += used;
        }}
        total_reaped += trim_overlap(frame - 2ull, frame);
        assert(s_total_bytes <= CAP_BYTES);
    }}

    // Static baked display lists MUST still be alive after 500 frames!
    assert(st0->alive && st1->alive && st2->alive && st3->alive);
    assert(total_reaped > 3000u);
    assert(s_peak_bytes <= CAP_BYTES);
    printf("PASS c_sim: peak=%u KiB <= 6144 KiB, end=%u KiB, reaped=%u, static_preserved=4/4\\n",
           s_peak_bytes >> 10, s_total_bytes >> 10, total_reaped);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="acnh-cmdbuf-cap-") as tmp:
        c_path = Path(tmp) / "test_cap.c"
        exe_path = Path(tmp) / "test_cap"
        c_path.write_text(c_code, encoding="utf-8")
        subprocess.run(
            ["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(exe_path)],
            check=True,
        )
        subprocess.run([str(exe_path)], check=True)


def main() -> int:
    check_cmdbuf_arena_contracts()
    check_compact_cmdrec_contracts()
    check_chunk_size_overlap_and_cap_contracts()
    run_c_behavioral_verification()
    print(
        "PASS test_cmdbuf_overflow_cap: wiiu_mem2_cmdbuf_* arena, compact CmdHdr/CmdRec1/CmdDrawElemRec, "
        "chunk_size overlap reaping, and <=6 MiB steady-state cap verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
