#!/usr/bin/env python3
"""ACNH Wii U — Executable Memory Budget Verifier & C11 Header Generator.

Reads acnh-wiiu/specs/memory_budget.toml, verifies all algebraic memory
invariants, generates acnh-wiiu/runtime/include/generated/memory_budget_gen.h,
and in --verify mode checks both header freshness and zero drift against
runtime/core/loader.c, runtime/core/main_wiiu.c, and runtime/include/rt.h.

Usage:
    python3 acnh-wiiu/tools/gen_memory_budget.py
    python3 acnh-wiiu/tools/gen_memory_budget.py --verify
"""

from __future__ import annotations

import argparse
import ast
import operator
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

KIB = 1024
MIB = 1024 * 1024

PARTITION_ORDER = ("cSys", "cGfx", "cRes", "cSnd", "cScene", "cOthers")
UI_CHILD_ORDER = (
    "AresMemoryMgrLayoutHeap",
    "AresMemoryMgrSwkbHeap",
    "AresMemoryMgrSwkbFormHeap",
    "AresMemoryMgrFontHeap",
    "UISwkbHeap",
    "UIStaticHeap",
)
EXPECTED_LANG_CODES = frozenset(
    {
        "ja",
        "en-US",
        "en-GB",
        "ru",
        "ko",
        "zh-Hans",
        "zh-Hant",
        "es",
        "es-419",
        "it",
        "nl",
        "fr",
        "fr-CA",
        "de",
    }
)

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitOr: operator.or_,
    ast.BitAnd: operator.and_,
}
_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def eval_c_int_expr(expr: str, macros: dict[str, int] | None = None) -> int:
    """Safely evaluate a C integer constant expression (e.g. '(67ull << 20) + (512ull << 10)')."""
    cleaned = re.sub(r"//.*", "", expr).strip()
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.S).strip()
    # Strip C casts like (uint64_t), (size_t), (unsigned long long)
    cleaned = re.sub(r"\(\s*(?:unsigned\s+long\s+long|uint64_t|uint32_t|size_t)\s*\)", "", cleaned)
    # Strip C integer literal suffixes (u, ul, ull, U, UL, ULL) on hex or decimal numbers
    cleaned = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", cleaned)
    node = ast.parse(cleaned, mode="eval").body

    def _eval(n: ast.AST) -> int:
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return int(n.value)
        if isinstance(n, ast.Name) and macros is not None and n.id in macros:
            return int(macros[n.id])
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BINOPS:
            return _SAFE_BINOPS[type(n.op)](_eval(n.left), _eval(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_UNARYOPS:
            return _SAFE_UNARYOPS[type(n.op)](_eval(n.operand))
        raise ValueError(f"Unsupported C integer expression: {expr!r} -> {cleaned!r}")

    return _eval(node)


def parse_generated_macros(header_text: str) -> dict[str, int]:
    """Extract numeric #define ACNH_MEM_* constants from memory_budget_gen.h."""
    macros: dict[str, int] = {}
    for m in re.finditer(r"^\s*#define\s+(ACNH_MEM_[A-Z0-9_]+)\s+([^\n]+)$", header_text, flags=re.M):
        name, raw_val = m.group(1), m.group(2).strip()
        if not raw_val or raw_val.startswith("__attribute__"):
            continue
        try:
            macros[name] = eval_c_int_expr(raw_val, macros=macros)
        except Exception:
            pass
    return macros


def fmt_mib(val: int) -> str:
    return f"{val / MIB:.2f} MiB"


def fmt_kib(val: int) -> str:
    return f"{val / KIB:.0f} KiB" if val % KIB == 0 else f"{val} B"


def c_ident_lang(code: str) -> str:
    return code.upper().replace("-", "_")


# ============================================================================
# 1. Algebraic Invariant Validation
# ============================================================================
def validate_spec(spec: dict[str, Any]) -> list[str]:
    """Validate all algebraic invariants in memory_budget.toml. Returns list of errors."""
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    check(spec.get("schema_version") == 1, f"Unsupported schema_version: {spec.get('schema_version')}")

    hw = spec["hardware"]
    arena = spec["arena"]
    pfx = arena["prefix_layout"]
    root = spec["root_overhead"]
    parts = spec["partitions"]
    rpools = spec["resource_pools"]
    ui = spec["ui_heap"]
    msg = spec["msg_heap"]
    sub = spec["subheaps"]
    gfx = spec["gfx"]
    uheap = spec["unit_heaps"]
    langs = spec["languages"]

    # --- Hardware & MEM2 fit ---
    check(
        arena["retail_guest_size"] + hw["mem2_non_arena_min"] <= hw["mem2_free_pre_arena_floor"],
        f"Retail arena + MEM2 min reserve ({fmt_mib(arena['retail_guest_size'] + hw['mem2_non_arena_min'])}) "
        f"exceeds pre-arena MEM2 floor ({fmt_mib(hw['mem2_free_pre_arena_floor'])})",
    )
    check(
        hw["mem2_free_pre_arena_floor"] <= hw["mem2_total_bytes"],
        "mem2_free_pre_arena_floor must be <= mem2_total_bytes",
    )
    check(
        hw["mem2_non_arena_min"] <= hw["mem2_non_arena_ideal"],
        "mem2_non_arena_min must be <= mem2_non_arena_ideal",
    )

    # --- Arena layout ---
    check(
        arena["heap_base"] - arena["guest_lo"] == arena["fixed_prefix_bytes"],
        "heap_base - guest_lo must equal fixed_prefix_bytes",
    )
    check(
        arena["guest_hi_cemu"] - arena["guest_lo"] == arena["cemu_guest_size"],
        "guest_hi_cemu - guest_lo must equal cemu_guest_size",
    )
    check(
        arena["fixed_prefix_bytes"] + arena["vpool_bytes"] + arena["retail_heap_max"]
        == arena["retail_guest_size"],
        "fixed_prefix + vpool + retail_heap_max must equal retail_guest_size",
    )
    check(
        arena["fixed_prefix_bytes"] + arena["vpool_bytes"] + arena["cemu_heap_max"]
        == arena["cemu_guest_size"],
        "fixed_prefix + vpool + cemu_heap_max must equal cemu_guest_size",
    )
    check(
        arena["retail_heap_max"] < arena["retail_threshold"] <= arena["cemu_heap_max"],
        "Must satisfy retail_heap_max < retail_threshold <= cemu_heap_max",
    )
    check(
        arena["retail_guest_size"] % arena["arena_align_bytes"] == 0,
        "retail_guest_size must be aligned to arena_align_bytes",
    )
    # Prefix subregions non-overlapping inside [guest_lo, heap_base)
    check(arena["guest_lo"] < pfx["hle_base"], "hle_base must be above guest_lo")
    check(pfx["hle_base"] + pfx["hle_size"] <= pfx["tls_base"], "HLE overlaps TLS")
    check(pfx["tls_base"] + pfx["tls_size"] <= pfx["hle_heap_base"], "TLS overlaps HLE_HEAP")
    check(pfx["hle_heap_base"] + pfx["hle_heap_size"] <= pfx["alias_base"], "HLE_HEAP overlaps ALIAS")
    check(pfx["alias_base"] + pfx["alias_size"] <= pfx["sdk_base"], "ALIAS overlaps SDK")
    check(pfx["sdk_base"] < pfx["stack_base"], "SDK_BASE must precede STACK_BASE")
    check(pfx["stack_base"] + pfx["stack_size"] == arena["heap_base"], "STACK must end at HEAP_BASE")

    # --- Root overhead & PBC cache ---
    root_retail = root["sys_mgr_reserve_retail"] + root["malloc_arena_retail"]
    root_cemu = root["sys_mgr_reserve_cemu"] + root["malloc_arena_cemu"]
    check(root_retail == 8 * MIB, f"Retail root overhead must be 8 MiB, got {fmt_mib(root_retail)}")
    check(root_cemu == 8 * MIB, f"Cemu root overhead must be 8 MiB, got {fmt_mib(root_cemu)}")
    check(
        root["pbc_cache_slots"] * root["pbc_cache_slot_bytes"] == root["pbc_cache_total_bytes"],
        "pbc_cache_slots * pbc_cache_slot_bytes != pbc_cache_total_bytes",
    )
    check(
        root["pbc_cache_total_bytes"] % 4096 == 0,
        "pbc_cache_total_bytes must be 4 KiB page-aligned",
    )
    check(
        root["malloc_arena_retail"] - root["pbc_cache_total_bytes"] >= root["malloc_usable_floor"],
        f"malloc_arena_retail - pbc_cache ({fmt_kib(root['malloc_arena_retail'] - root['pbc_cache_total_bytes'])}) "
        f"< malloc_usable_floor ({fmt_kib(root['malloc_usable_floor'])})",
    )
    check(
        root["malloc_arena_cemu"] - root["pbc_cache_total_bytes"] >= root["malloc_usable_floor"],
        "malloc_arena_cemu - pbc_cache < malloc_usable_floor",
    )

    # --- Top-6 partitions ---
    sum_retail = sum(parts["retail"][k] for k in PARTITION_ORDER)
    sum_cemu = sum(parts["cemu"][k] for k in PARTITION_ORDER)
    check(
        sum_retail == parts["expected_retail_total"],
        f"sum(partitions.retail)={fmt_mib(sum_retail)}, expected {fmt_mib(parts['expected_retail_total'])}",
    )
    check(
        sum_cemu == 778 * MIB == parts["expected_cemu_total"],
        f"sum(partitions.cemu)={fmt_mib(sum_cemu)}, expected 778.00 MiB",
    )
    check(
        sum_retail == arena["retail_heap_max"] - root_retail,
        "sum(partitions.retail) must equal retail_heap_max - root_overhead_retail",
    )
    check(
        sum_cemu == arena["cemu_heap_max"] - root_cemu,
        "sum(partitions.cemu) must equal cemu_heap_max - root_overhead_cemu",
    )
    check(
        parts["retail"]["cOthers"] == parts["cothers_ideal_retail"] >= parts["cothers_floor_retail"],
        "Retail cOthers must equal cothers_ideal_retail and be >= cothers_floor_retail",
    )
    check(
        parts["cemu"]["cOthers"] >= parts["cothers_floor_cemu"],
        "Cemu cOthers must be >= cothers_floor_cemu",
    )
    check(
        rpools["patch_offset"] == parts["patch_offset"] + 48,
        "resource_pools.patch_offset must be partitions.patch_offset + 48",
    )

    # --- UIHeap & UIStageHeap ---
    ui_sum_retail = sum(ui["children"]["retail"][k] for k in UI_CHILD_ORDER)
    ui_sum_cemu = sum(ui["children"]["cemu"][k] for k in UI_CHILD_ORDER)
    ui_stage_retail = ui["retail_bytes"] - ui_sum_retail
    ui_stage_cemu = ui["cemu_bytes"] - ui_sum_cemu
    check(
        ui_stage_retail >= ui["ui_stage_min_bytes"],
        f"Retail UIStageHeap ({fmt_mib(ui_stage_retail)}) < {fmt_mib(ui['ui_stage_min_bytes'])}",
    )
    check(
        ui_stage_retail == 14 * MIB + 512 * KIB,
        f"Retail UIStageHeap expected exact 14.50 MiB, got {fmt_mib(ui_stage_retail)}",
    )
    check(
        ui_stage_cemu >= ui["ui_stage_min_bytes"],
        f"Cemu UIStageHeap ({fmt_mib(ui_stage_cemu)}) < {fmt_mib(ui['ui_stage_min_bytes'])}",
    )
    check(
        ui["swkb_children"]["LytAllocator_retail"] + ui["swkb_children"]["iWnn_retail"]
        < ui["children"]["retail"]["UISwkbHeap"],
        "LytAllocator + iWnn must fit inside UISwkbHeap (retail)",
    )

    # --- Sub-heap nesting invariants ---
    check(
        sub["for_xlink_asset_retail"] < parts["retail"]["cSnd"],
        "ForXLinkAsset (retail) must fit strictly inside cSnd (retail)",
    )
    check(
        sub["for_xlink_asset_cemu"] < parts["cemu"]["cSnd"],
        "ForXLinkAsset (cemu) must fit strictly inside cSnd (cemu)",
    )
    check(
        parts["retail"]["cSnd"] - sub["for_xlink_asset_retail"] >= 4 * MIB,
        f"Retail cSnd - ForXLinkAsset ({fmt_mib(parts['retail']['cSnd'] - sub['for_xlink_asset_retail'])}) "
        "< 4.00 MiB SoundResource headroom floor",
    )
    check(
        parts["cemu"]["cSnd"] - sub["for_xlink_asset_cemu"] >= 4 * MIB,
        f"Cemu cSnd - ForXLinkAsset ({fmt_mib(parts['cemu']['cSnd'] - sub['for_xlink_asset_cemu'])}) "
        "< 4.00 MiB SoundResource headroom floor",
    )
    check(
        sub["xlink_objects_retail"] < sub["game_xlink_system_retail"],
        "XLink::Objects (retail) must fit inside Game::XLink::System (retail)",
    )
    check(
        sub["xlink_objects_cemu"] < sub["game_xlink_system_cemu"],
        "XLink::Objects (cemu) must fit inside Game::XLink::System (cemu)",
    )
    check(
        sub["res_mgr_static_retail"] + sub["charactor_animation_arena_bytes"] < parts["retail"]["cRes"],
        "ResMgr_Static + CharactorAnimation arena must fit inside cRes (retail)",
    )
    check(
        sub["charactor_animation_archive_bytes"] < sub["charactor_animation_arena_bytes"],
        "CharactorAnimation archive must fit inside its 12 MiB tail arena",
    )
    check(
        sub["static_field_heap_retail"] + sub["non_static_field_heap_retail"] <= sub["field_heap_retail"],
        "StaticFieldHeap + NonStaticFieldHeap must fit inside FieldHeap (retail)",
    )
    check(
        sub["for_bgm_static_retail"] < sub["game_sound_system_retail"],
        "ForBgmStatic must fit inside Game::Sound::System (retail)",
    )
    check(
        sub["for_bgm_static_cemu"] < sub["game_sound_system_cemu"],
        "ForBgmStatic must fit inside Game::Sound::System (cemu)",
    )
    check(
        gfx["agl_work_retail_bytes"] + gfx["dyn_tex_pool0_retail_bytes"] + gfx["dyn_tex_pool1_bytes"]
        < parts["retail"]["cGfx"],
        "agl::Work + DynTex pool0 + pool1 must fit inside cGfx (retail)",
    )
    check(
        uheap["main_block_bytes"] * uheap["main_max_blocks"]
        + uheap["small_block_bytes"] * uheap["small_max_blocks"]
        + uheap["large_block_bytes"] * uheap["large_max_blocks"]
        < parts["retail"]["cScene"],
        "Clamped UnitHeaps must fit inside cScene (retail)",
    )

    # --- All 14 languages ---
    check(len(langs) == 14, f"Expected 14 languages, got {len(langs)}")
    seen_codes: set[str] = set()
    seen_regions: set[str] = set()
    res_plus_msg_values: set[int] = set()

    for entry in langs:
        code = entry["code"]
        region = entry["region"]
        extra_kib = entry["msg_extra_kib"]
        extra_bytes = extra_kib * KIB

        check(code not in seen_codes, f"Duplicate language code: {code}")
        check(region not in seen_regions, f"Duplicate region code: {region}")
        seen_codes.add(code)
        seen_regions.add(region)

        check(
            extra_kib in (0, 768, 1536),
            f"Language {code} ({region}) has unexpected msg_extra_kib={extra_kib}",
        )

        res_unit_retail = rpools["res_unit_mgr_base_retail"] - extra_bytes
        msg_heap_retail = msg["base_retail_bytes"] + extra_bytes
        msg_heap_cemu = msg["base_cemu_bytes"] + extra_bytes
        text_res = msg["text_res_base_bytes"] + extra_bytes

        res_plus_msg = res_unit_retail + msg_heap_retail
        res_plus_msg_values.add(res_plus_msg)
        check(
            res_plus_msg == msg["res_plus_msg_retail_const"],
            f"Language {code}: ResUnitMgr + MsgHeap = {fmt_kib(res_plus_msg)} "
            f"!= const {fmt_kib(msg['res_plus_msg_retail_const'])}",
        )
        check(
            res_unit_retail >= rpools["res_unit_mgr_min_retail"],
            f"Language {code}: ResUnitMgr ({fmt_mib(res_unit_retail)}) < floor",
        )

        min_req_retail = (
            text_res
            + msg["msg_voice_retail_bytes"]
            + msg["msg_voice_res_retail_bytes"]
            + msg["headroom_min_bytes"]
        )
        check(
            msg_heap_retail >= min_req_retail,
            f"Language {code}: retail MsgHeap ({fmt_kib(msg_heap_retail)}) < "
            f"TextRes + MsgVoice + MsgHeapVoiceRes + 1280 KiB ({fmt_kib(min_req_retail)})",
        )

        min_req_cemu = (
            text_res
            + msg["msg_voice_cemu_bytes"]
            + msg["msg_voice_res_cemu_bytes"]
            + msg["headroom_min_bytes"]
        )
        check(
            msg_heap_cemu >= min_req_cemu,
            f"Language {code}: cemu MsgHeap ({fmt_kib(msg_heap_cemu)}) < "
            f"TextRes + MsgVoice + MsgHeapVoiceRes + 1280 KiB ({fmt_kib(min_req_cemu)})",
        )

    check(
        seen_codes == EXPECTED_LANG_CODES,
        f"Language code set mismatch: missing={sorted(EXPECTED_LANG_CODES - seen_codes)}, "
        f"extra={sorted(seen_codes - EXPECTED_LANG_CODES)}",
    )
    check(
        len(res_plus_msg_values) == 1,
        f"ResUnitMgr(L) + MsgHeap(L) is NOT constant across languages: {res_plus_msg_values}",
    )

    return errors


# ============================================================================
# 2. C11 Header Generation
# ============================================================================
def render_header(spec: dict[str, Any]) -> str:
    hw = spec["hardware"]
    arena = spec["arena"]
    pfx = arena["prefix_layout"]
    root = spec["root_overhead"]
    parts = spec["partitions"]
    rpools = spec["resource_pools"]
    ui = spec["ui_heap"]
    msg = spec["msg_heap"]
    sub = spec["subheaps"]
    gfx = spec["gfx"]
    uheap = spec["unit_heaps"]
    langs = spec["languages"]

    def u64(v: int) -> str:
        return f"{v}ULL"

    def hx64(v: int) -> str:
        return f"0x{v:08X}ULL"

    extra_1536 = [l["code"] for l in langs if l["msg_extra_kib"] == 1536]
    extra_768 = [l["code"] for l in langs if l["msg_extra_kib"] == 768]

    def cond_chain(codes: list[str]) -> str:
        return " || ".join(f'strcmp(dlang, "{c}") == 0' for c in codes)

    lines: list[str] = [
        "// ============================================================================",
        "// AUTO-GENERATED FILE — DO NOT EDIT DIRECTLY",
        "// Source:    acnh-wiiu/specs/memory_budget.toml",
        "// Generator: acnh-wiiu/tools/gen_memory_budget.py",
        "// Verify:    python3 acnh-wiiu/tools/gen_memory_budget.py --verify",
        "// ============================================================================",
        "#ifndef ACNH_MEMORY_BUDGET_GEN_H",
        "#define ACNH_MEMORY_BUDGET_GEN_H",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <string.h>",
        "",
        "// ---- Hardware Bounds ----",
        f"#define ACNH_MEM_HW_MEM1_BYTES                 {u64(hw['mem1_bytes'])}",
        f"#define ACNH_MEM_HW_MEM2_TOTAL_BYTES           {u64(hw['mem2_total_bytes'])}",
        f"#define ACNH_MEM_HW_MEM2_PRE_ARENA_FLOOR       {u64(hw['mem2_free_pre_arena_floor'])}",
        f"#define ACNH_MEM_HW_MEM2_NON_ARENA_IDEAL       {u64(hw['mem2_non_arena_ideal'])}",
        f"#define ACNH_MEM_HW_MEM2_NON_ARENA_MIN         {u64(hw['mem2_non_arena_min'])}",
        "",
        "// ---- Compact 32-bit Guest Arena Layout ----",
        f"#define ACNH_MEM_ARENA_GUEST_LO                {hx64(arena['guest_lo'])}",
        f"#define ACNH_MEM_ARENA_GUEST_HI_CEMU           {hx64(arena['guest_hi_cemu'])}",
        f"#define ACNH_MEM_ARENA_HEAP_BASE               {hx64(arena['heap_base'])}",
        f"#define ACNH_MEM_ARENA_FIXED_PREFIX_BYTES      {u64(arena['fixed_prefix_bytes'])}",
        f"#define ACNH_MEM_ARENA_VPOOL_BYTES             {u64(arena['vpool_bytes'])}",
        f"#define ACNH_MEM_ARENA_RETAIL_GUEST_SIZE       {u64(arena['retail_guest_size'])}",
        f"#define ACNH_MEM_ARENA_RETAIL_HEAP_MAX         {u64(arena['retail_heap_max'])}",
        f"#define ACNH_MEM_ARENA_CEMU_GUEST_SIZE         {u64(arena['cemu_guest_size'])}",
        f"#define ACNH_MEM_ARENA_CEMU_HEAP_MAX           {u64(arena['cemu_heap_max'])}",
        f"#define ACNH_MEM_ARENA_RETAIL_THRESHOLD        {u64(arena['retail_threshold'])}",
        f"#define ACNH_MEM_ARENA_MIN_HEAP_BYTES          {u64(arena['min_arena_heap_bytes'])}",
        f"#define ACNH_MEM_ARENA_ALIGN_BYTES             {u64(arena['arena_align_bytes'])}",
        "",
        f"#define ACNH_MEM_PREFIX_MAIN_BASE              {hx64(pfx['main_base'])}",
        f"#define ACNH_MEM_PREFIX_HLE_BASE               {hx64(pfx['hle_base'])}",
        f"#define ACNH_MEM_PREFIX_HLE_SIZE               {hx64(pfx['hle_size'])}",
        f"#define ACNH_MEM_PREFIX_TLS_BASE               {hx64(pfx['tls_base'])}",
        f"#define ACNH_MEM_PREFIX_TLS_SIZE               {hx64(pfx['tls_size'])}",
        f"#define ACNH_MEM_PREFIX_HLE_HEAP_BASE          {hx64(pfx['hle_heap_base'])}",
        f"#define ACNH_MEM_PREFIX_HLE_HEAP_SIZE          {hx64(pfx['hle_heap_size'])}",
        f"#define ACNH_MEM_PREFIX_ALIAS_BASE             {hx64(pfx['alias_base'])}",
        f"#define ACNH_MEM_PREFIX_ALIAS_SIZE             {hx64(pfx['alias_size'])}",
        f"#define ACNH_MEM_PREFIX_SDK_BASE               {hx64(pfx['sdk_base'])}",
        f"#define ACNH_MEM_PREFIX_STACK_BASE             {hx64(pfx['stack_base'])}",
        f"#define ACNH_MEM_PREFIX_STACK_SIZE             {hx64(pfx['stack_size'])}",
        "",
        "// ---- Root Overhead & FldOut*_pbc Cache ----",
        f"#define ACNH_MEM_SYS_MGR_RESERVE_RETAIL        {u64(root['sys_mgr_reserve_retail'])}",
        f"#define ACNH_MEM_SYS_MGR_RESERVE_CEMU          {u64(root['sys_mgr_reserve_cemu'])}",
        f"#define ACNH_MEM_MALLOC_ARENA_RETAIL           {u64(root['malloc_arena_retail'])}",
        f"#define ACNH_MEM_MALLOC_ARENA_CEMU             {u64(root['malloc_arena_cemu'])}",
        f"#define ACNH_MEM_ROOT_OVERHEAD_RETAIL          (ACNH_MEM_SYS_MGR_RESERVE_RETAIL + ACNH_MEM_MALLOC_ARENA_RETAIL)",
        f"#define ACNH_MEM_ROOT_OVERHEAD_CEMU            (ACNH_MEM_SYS_MGR_RESERVE_CEMU + ACNH_MEM_MALLOC_ARENA_CEMU)",
        f"#define ACNH_MEM_PBC_CACHE_SLOTS               {root['pbc_cache_slots']}U",
        f"#define ACNH_MEM_PBC_CACHE_SLOT_BYTES          {root['pbc_cache_slot_bytes']}U",
        f"#define ACNH_MEM_PBC_CACHE_TOTAL_BYTES         {u64(root['pbc_cache_total_bytes'])}",
        f"#define ACNH_MEM_MALLOC_USABLE_FLOOR           {u64(root['malloc_usable_floor'])}",
        "",
        "// ---- Top-6 sead Partitions ----",
        f"#define ACNH_MEM_PARTITIONS_PATCH_OFF          {hx64(parts['patch_offset'])}",
        f"#define ACNH_MEM_PARTITIONS_RETAIL_TOTAL       {u64(parts['expected_retail_total'])}",
        f"#define ACNH_MEM_PARTITIONS_CEMU_TOTAL         {u64(parts['expected_cemu_total'])}",
        f"#define ACNH_MEM_COTHERS_IDEAL_RETAIL          {u64(parts['cothers_ideal_retail'])}",
        f"#define ACNH_MEM_COTHERS_FLOOR_RETAIL          {u64(parts['cothers_floor_retail'])}",
        f"#define ACNH_MEM_COTHERS_FLOOR_CEMU            {u64(parts['cothers_floor_cemu'])}",
        "",
        "// Vanilla v1.0.0 expected table values",
    ]
    for name in PARTITION_ORDER:
        lines.append(
            f"#define ACNH_MEM_VANILLA_{name.upper():<7s}               {hx64(parts['vanilla_v100'][name])}"
        )

    lines.append("")
    lines.append("// Retail (760 MiB arena -> 708 MiB heap_max -> 700.00 MiB total)")
    for name in PARTITION_ORDER:
        lines.append(
            f"#define ACNH_MEM_RETAIL_{name.upper():<7s}                {u64(parts['retail'][name])}"
        )

    lines.append("")
    lines.append("// Cemu / 2 GiB devkit (838 MiB arena -> 786 MiB heap_max -> 778.00 MiB total)")
    for name in PARTITION_ORDER:
        lines.append(
            f"#define ACNH_MEM_CEMU_{name.upper():<7s}                  {u64(parts['cemu'][name])}"
        )

    lines += [
        "",
        "// ---- ResUnitMgr / StaticResUnitMgr / UIIconResMgr Table ----",
        f"#define ACNH_MEM_RES_POOLS_PATCH_OFF           {hx64(rpools['patch_offset'])}",
        f"#define ACNH_MEM_VANILLA_RES_UNIT_MGR          {hx64(rpools['vanilla_res_unit_mgr'])}",
        f"#define ACNH_MEM_VANILLA_STATIC_RES_UNIT_MGR   {hx64(rpools['vanilla_static_res_unit_mgr'])}",
        f"#define ACNH_MEM_VANILLA_UI_ICON_RES_MGR       {hx64(rpools['vanilla_ui_icon_res_mgr'])}",
        f"#define ACNH_MEM_RES_UNIT_MGR_BASE_RETAIL      {u64(rpools['res_unit_mgr_base_retail'])}",
        f"#define ACNH_MEM_STATIC_RES_UNIT_MGR_RETAIL    {u64(rpools['static_res_unit_mgr_retail'])}",
        f"#define ACNH_MEM_UI_ICON_RES_MGR_RETAIL        {u64(rpools['ui_icon_res_mgr_retail'])}",
        f"#define ACNH_MEM_RES_UNIT_MGR_MIN_RETAIL       {u64(rpools['res_unit_mgr_min_retail'])}",
        f"#define ACNH_MEM_STATIC_RES_UNIT_MGR_MIN_RET   {u64(rpools['static_res_unit_mgr_min_retail'])}",
        f"#define ACNH_MEM_UI_ICON_RES_MGR_MIN_RETAIL    {u64(rpools['ui_icon_res_mgr_min_retail'])}",
        f"#define ACNH_MEM_RES_UNIT_MGR_CEMU             {u64(rpools['res_unit_mgr_cemu'])}",
        f"#define ACNH_MEM_STATIC_RES_UNIT_MGR_CEMU      {u64(rpools['static_res_unit_mgr_cemu'])}",
        f"#define ACNH_MEM_UI_ICON_RES_MGR_CEMU          {u64(rpools['ui_icon_res_mgr_cemu'])}",
        "",
        "// ---- UIHeap & Children -> UIStageHeap (14.50 MiB exact) ----",
        f"#define ACNH_MEM_UI_HEAP_RETAIL                {u64(ui['retail_bytes'])}",
        f"#define ACNH_MEM_UI_HEAP_CEMU                  {u64(ui['cemu_bytes'])}",
        f"#define ACNH_MEM_UI_STAGE_MIN_BYTES            {u64(ui['ui_stage_min_bytes'])}",
        f"#define ACNH_MEM_UI_LAYOUT_RETAIL              {u64(ui['children']['retail']['AresMemoryMgrLayoutHeap'])}",
        f"#define ACNH_MEM_UI_SWKB_RETAIL                {u64(ui['children']['retail']['AresMemoryMgrSwkbHeap'])}",
        f"#define ACNH_MEM_UI_SWKB_FORM_RETAIL           {u64(ui['children']['retail']['AresMemoryMgrSwkbFormHeap'])}",
        f"#define ACNH_MEM_UI_FONT_RETAIL                {u64(ui['children']['retail']['AresMemoryMgrFontHeap'])}",
        f"#define ACNH_MEM_UI_UISWKB_RETAIL              {u64(ui['children']['retail']['UISwkbHeap'])}",
        f"#define ACNH_MEM_UI_STATIC_RETAIL              {u64(ui['children']['retail']['UIStaticHeap'])}",
        f"#define ACNH_MEM_UI_LAYOUT_CEMU                {u64(ui['children']['cemu']['AresMemoryMgrLayoutHeap'])}",
        f"#define ACNH_MEM_UI_SWKB_CEMU                  {u64(ui['children']['cemu']['AresMemoryMgrSwkbHeap'])}",
        f"#define ACNH_MEM_UI_SWKB_FORM_CEMU             {u64(ui['children']['cemu']['AresMemoryMgrSwkbFormHeap'])}",
        f"#define ACNH_MEM_UI_FONT_CEMU                  {u64(ui['children']['cemu']['AresMemoryMgrFontHeap'])}",
        f"#define ACNH_MEM_UI_UISWKB_CEMU                {u64(ui['children']['cemu']['UISwkbHeap'])}",
        f"#define ACNH_MEM_UI_STATIC_CEMU                {u64(ui['children']['cemu']['UIStaticHeap'])}",
        f"#define ACNH_MEM_UI_LYT_ALLOCATOR_RETAIL       {u64(ui['swkb_children']['LytAllocator_retail'])}",
        f"#define ACNH_MEM_UI_LYT_ALLOCATOR_CEMU         {u64(ui['swkb_children']['LytAllocator_cemu'])}",
        f"#define ACNH_MEM_UI_IWNN_RETAIL                {u64(ui['swkb_children']['iWnn_retail'])}",
        f"#define ACNH_MEM_UI_IWNN_CEMU                  {u64(ui['swkb_children']['iWnn_cemu'])}",
        "",
        "// ---- MsgHeap & MsgHeapTextRes ----",
        f"#define ACNH_MEM_MSG_HEAP_BASE_RETAIL          {u64(msg['base_retail_bytes'])}",
        f"#define ACNH_MEM_MSG_HEAP_BASE_CEMU            {u64(msg['base_cemu_bytes'])}",
        f"#define ACNH_MEM_MSG_TEXT_RES_BASE             {u64(msg['text_res_base_bytes'])}",
        f"#define ACNH_MEM_MSG_VOICE_RETAIL              {u64(msg['msg_voice_retail_bytes'])}",
        f"#define ACNH_MEM_MSG_VOICE_CEMU                {u64(msg['msg_voice_cemu_bytes'])}",
        f"#define ACNH_MEM_MSG_VOICE_RES_RETAIL          {u64(msg['msg_voice_res_retail_bytes'])}",
        f"#define ACNH_MEM_MSG_VOICE_RES_CEMU            {u64(msg['msg_voice_res_cemu_bytes'])}",
        f"#define ACNH_MEM_MSG_HEADROOM_MIN              {u64(msg['headroom_min_bytes'])}",
        f"#define ACNH_MEM_RES_PLUS_MSG_RETAIL_CONST     {u64(msg['res_plus_msg_retail_const'])}",
        "",
        "// ---- Critical Sub-Heaps ----",
        f"#define ACNH_MEM_APP_STATIC_RESERVE_RETAIL     {u64(sub['app_static_reserve_retail'])}",
        f"#define ACNH_MEM_APP_STATIC_RESERVE_CEMU       {u64(sub['app_static_reserve_cemu'])}",
        f"#define ACNH_MEM_APP_STATIC_FALLBACK           {u64(sub['app_static_fallback_bytes'])}",
        f"#define ACNH_MEM_FOR_XLINK_ASSET_RETAIL        {u64(sub['for_xlink_asset_retail'])}",
        f"#define ACNH_MEM_FOR_XLINK_ASSET_CEMU          {u64(sub['for_xlink_asset_cemu'])}",
        f"#define ACNH_MEM_GAME_XLINK_SYS_RETAIL         {u64(sub['game_xlink_system_retail'])}",
        f"#define ACNH_MEM_GAME_XLINK_SYS_CEMU           {u64(sub['game_xlink_system_cemu'])}",
        f"#define ACNH_MEM_XLINK_OBJECTS_RETAIL          {u64(sub['xlink_objects_retail'])}",
        f"#define ACNH_MEM_XLINK_OBJECTS_CEMU            {u64(sub['xlink_objects_cemu'])}",
        f"#define ACNH_MEM_RES_MGR_STATIC_RETAIL         {u64(sub['res_mgr_static_retail'])}",
        f"#define ACNH_MEM_RES_MGR_STATIC_CEMU           {u64(sub['res_mgr_static_cemu'])}",
        f"#define ACNH_MEM_CHAR_ANIM_ARENA_BYTES         {u64(sub['charactor_animation_arena_bytes'])}",
        f"#define ACNH_MEM_CHAR_ANIM_ARCHIVE_BYTES       {u64(sub['charactor_animation_archive_bytes'])}",
        f"#define ACNH_MEM_SAVE_HEAP_RETAIL              {u64(sub['save_heap_retail'])}",
        f"#define ACNH_MEM_SAVE_HEAP_CEMU                {u64(sub['save_heap_cemu'])}",
        f"#define ACNH_MEM_FIELD_HEAP_RETAIL             {u64(sub['field_heap_retail'])}",
        f"#define ACNH_MEM_FIELD_HEAP_CEMU               {u64(sub['field_heap_cemu'])}",
        f"#define ACNH_MEM_STATIC_FIELD_HEAP_RETAIL      {u64(sub['static_field_heap_retail'])}",
        f"#define ACNH_MEM_NON_STATIC_FIELD_HEAP_RETAIL  {u64(sub['non_static_field_heap_retail'])}",
        f"#define ACNH_MEM_GAME_SOUND_SYS_RETAIL         {u64(sub['game_sound_system_retail'])}",
        f"#define ACNH_MEM_GAME_SOUND_SYS_CEMU           {u64(sub['game_sound_system_cemu'])}",
        f"#define ACNH_MEM_FOR_BGM_STATIC_RETAIL         {u64(sub['for_bgm_static_retail'])}",
        f"#define ACNH_MEM_FOR_BGM_STATIC_CEMU           {u64(sub['for_bgm_static_cemu'])}",
        "",
        "// ---- Graphics & UnitHeap Caps ----",
        f"#define ACNH_MEM_GFX_DISP_MAX_W                {gfx['disp_max_width']}U",
        f"#define ACNH_MEM_GFX_DISP_MAX_H                {gfx['disp_max_height']}U",
        f"#define ACNH_MEM_GFX_AGL_WORK_RETAIL           {u64(gfx['agl_work_retail_bytes'])}",
        f"#define ACNH_MEM_GFX_AGL_WORK_CEMU             {u64(gfx['agl_work_cemu_bytes'])}",
        f"#define ACNH_MEM_GFX_DYN_TEX_POOL0_RETAIL      {u64(gfx['dyn_tex_pool0_retail_bytes'])}",
        f"#define ACNH_MEM_GFX_DYN_TEX_POOL0_CEMU        {u64(gfx['dyn_tex_pool0_cemu_bytes'])}",
        f"#define ACNH_MEM_GFX_DYN_TEX_POOL1             {u64(gfx['dyn_tex_pool1_bytes'])}",
        f"#define ACNH_MEM_UHEAP_MAIN_BLOCK_BYTES        {hx64(uheap['main_block_bytes'])}",
        f"#define ACNH_MEM_UHEAP_MAIN_MAX_BLOCKS         {uheap['main_max_blocks']}U",
        f"#define ACNH_MEM_UHEAP_SMALL_BLOCK_BYTES       {hx64(uheap['small_block_bytes'])}",
        f"#define ACNH_MEM_UHEAP_SMALL_MAX_BLOCKS        {uheap['small_max_blocks']}U",
        f"#define ACNH_MEM_UHEAP_LARGE_BLOCK_BYTES       {hx64(uheap['large_block_bytes'])}",
        f"#define ACNH_MEM_UHEAP_LARGE_MAX_BLOCKS        {uheap['large_max_blocks']}U",
        "",
        "// ---- 14-Language Message Scaling ----",
        f"#define ACNH_MEM_LANG_COUNT                    {len(langs)}U",
    ]
    for entry in langs:
        ident = c_ident_lang(entry["code"])
        extra_bytes = entry["msg_extra_kib"] * KIB
        lines.append(
            f"#define ACNH_MEM_LANG_EXTRA_{ident:<8s}           {u64(extra_bytes)} /* {entry['region']} */"
        )

    lines += [
        "",
        "// ============================================================================",
        "// Compile-Time Algebraic Invariants (C11 _Static_assert)",
        "// ============================================================================",
        "_Static_assert(",
        "    ACNH_MEM_ARENA_RETAIL_GUEST_SIZE + ACNH_MEM_HW_MEM2_NON_ARENA_MIN <= ACNH_MEM_HW_MEM2_PRE_ARENA_FLOOR,",
        '    "Retail guest arena + MEM2 min non-arena reserve exceeds pre-arena MEM2 floor");',
        "_Static_assert(",
        "    ACNH_MEM_ARENA_FIXED_PREFIX_BYTES + ACNH_MEM_ARENA_VPOOL_BYTES + ACNH_MEM_ARENA_RETAIL_HEAP_MAX",
        "        == ACNH_MEM_ARENA_RETAIL_GUEST_SIZE,",
        '    "Retail arena geometry mismatch");',
        "_Static_assert(",
        "    ACNH_MEM_ARENA_FIXED_PREFIX_BYTES + ACNH_MEM_ARENA_VPOOL_BYTES + ACNH_MEM_ARENA_CEMU_HEAP_MAX",
        "        == ACNH_MEM_ARENA_CEMU_GUEST_SIZE,",
        '    "Cemu arena geometry mismatch");',
        "_Static_assert(",
        "    ACNH_MEM_ARENA_RETAIL_HEAP_MAX < ACNH_MEM_ARENA_RETAIL_THRESHOLD &&",
        "        ACNH_MEM_ARENA_RETAIL_THRESHOLD <= ACNH_MEM_ARENA_CEMU_HEAP_MAX,",
        '    "Retail threshold must sit strictly between retail and Cemu heap ceilings");',
        "_Static_assert(",
        "    (ACNH_MEM_RETAIL_CSYS + ACNH_MEM_RETAIL_CGFX + ACNH_MEM_RETAIL_CRES +",
        "     ACNH_MEM_RETAIL_CSND + ACNH_MEM_RETAIL_CSCENE + ACNH_MEM_RETAIL_COTHERS)",
        "        == ACNH_MEM_PARTITIONS_RETAIL_TOTAL,",
        '    "Retail Top-6 partition sum must equal expected_retail_total (700.00 MiB)");',
        "_Static_assert(",
        "    ACNH_MEM_PARTITIONS_RETAIL_TOTAL == (ACNH_MEM_ARENA_RETAIL_HEAP_MAX - ACNH_MEM_ROOT_OVERHEAD_RETAIL),",
        '    "Retail Top-6 sum must equal retail_heap_max - root_overhead");',
        "_Static_assert(",
        "    (ACNH_MEM_CEMU_CSYS + ACNH_MEM_CEMU_CGFX + ACNH_MEM_CEMU_CRES +",
        "     ACNH_MEM_CEMU_CSND + ACNH_MEM_CEMU_CSCENE + ACNH_MEM_CEMU_COTHERS)",
        "        == ACNH_MEM_PARTITIONS_CEMU_TOTAL,",
        '    "Cemu Top-6 partition sum must equal 778.00 MiB");',
        "_Static_assert(",
        "    ACNH_MEM_PARTITIONS_CEMU_TOTAL == (ACNH_MEM_ARENA_CEMU_HEAP_MAX - ACNH_MEM_ROOT_OVERHEAD_CEMU),",
        '    "Cemu Top-6 sum must equal cemu_heap_max - root_overhead");',
        "_Static_assert(",
        "    ((uint64_t)ACNH_MEM_PBC_CACHE_SLOTS * (uint64_t)ACNH_MEM_PBC_CACHE_SLOT_BYTES)",
        "        == ACNH_MEM_PBC_CACHE_TOTAL_BYTES,",
        '    "PBC cache size must equal slots * slot_bytes");',
        "_Static_assert(",
        "    (ACNH_MEM_PBC_CACHE_TOTAL_BYTES & 0xFFFULL) == 0ULL,",
        '    "PBC cache reserve must be 4 KiB page-aligned");',
        "_Static_assert(",
        "    ACNH_MEM_MALLOC_ARENA_RETAIL - ACNH_MEM_PBC_CACHE_TOTAL_BYTES >= ACNH_MEM_MALLOC_USABLE_FLOOR,",
        '    "Retail malloc_arena minus PBC cache must leave >= 512 KiB usable");',
        "_Static_assert(",
        "    ACNH_MEM_UI_HEAP_RETAIL -",
        "        (ACNH_MEM_UI_LAYOUT_RETAIL + ACNH_MEM_UI_SWKB_RETAIL + ACNH_MEM_UI_SWKB_FORM_RETAIL +",
        "         ACNH_MEM_UI_FONT_RETAIL + ACNH_MEM_UI_UISWKB_RETAIL + ACNH_MEM_UI_STATIC_RETAIL)",
        "        >= ACNH_MEM_UI_STAGE_MIN_BYTES,",
        '    "Retail UIHeap minus children must leave >= 14.50 MiB UIStageHeap");',
        "_Static_assert(",
        "    ACNH_MEM_UI_HEAP_CEMU -",
        "        (ACNH_MEM_UI_LAYOUT_CEMU + ACNH_MEM_UI_SWKB_CEMU + ACNH_MEM_UI_SWKB_FORM_CEMU +",
        "         ACNH_MEM_UI_FONT_CEMU + ACNH_MEM_UI_UISWKB_CEMU + ACNH_MEM_UI_STATIC_CEMU)",
        "        >= ACNH_MEM_UI_STAGE_MIN_BYTES,",
        '    "Cemu UIHeap minus children must leave >= 14.50 MiB UIStageHeap");',
        "_Static_assert(",
        "    ACNH_MEM_FOR_XLINK_ASSET_RETAIL < ACNH_MEM_RETAIL_CSND &&",
        "        ACNH_MEM_FOR_XLINK_ASSET_CEMU < ACNH_MEM_CEMU_CSND,",
        '    "ForXLinkAsset must fit strictly inside cSnd");',
        "_Static_assert(",
        "    (ACNH_MEM_RETAIL_CSND - ACNH_MEM_FOR_XLINK_ASSET_RETAIL) >= (4ULL << 20) &&",
        "        (ACNH_MEM_CEMU_CSND - ACNH_MEM_FOR_XLINK_ASSET_CEMU) >= (4ULL << 20),",
        '    "cSnd minus ForXLinkAsset must leave >= 4.00 MiB SoundResource headroom");',
        "_Static_assert(",
        "    ACNH_MEM_XLINK_OBJECTS_RETAIL < ACNH_MEM_GAME_XLINK_SYS_RETAIL &&",
        "        ACNH_MEM_XLINK_OBJECTS_CEMU < ACNH_MEM_GAME_XLINK_SYS_CEMU,",
        '    "XLink::Objects must fit inside Game::XLink::System");',
        "_Static_assert(",
        "    ACNH_MEM_RES_MGR_STATIC_RETAIL + ACNH_MEM_CHAR_ANIM_ARENA_BYTES < ACNH_MEM_RETAIL_CRES,",
        '    "ResMgr_Static + CharactorAnimation arena must fit inside cRes");',
        "_Static_assert(",
        "    ACNH_MEM_STATIC_FIELD_HEAP_RETAIL + ACNH_MEM_NON_STATIC_FIELD_HEAP_RETAIL <= ACNH_MEM_FIELD_HEAP_RETAIL,",
        '    "FieldHeap children must fit inside FieldHeap (retail)");',
        "_Static_assert(",
        "    ACNH_MEM_FOR_BGM_STATIC_RETAIL < ACNH_MEM_GAME_SOUND_SYS_RETAIL &&",
        "        ACNH_MEM_FOR_BGM_STATIC_CEMU < ACNH_MEM_GAME_SOUND_SYS_CEMU,",
        '    "ForBgmStatic must fit inside Game::Sound::System");',
    ]

    # Per-language compile-time _Static_assert proofs for all 14 languages
    for entry in langs:
        ident = c_ident_lang(entry["code"])
        code = entry["code"]
        lines += [
            "_Static_assert(",
            f"    (ACNH_MEM_RES_UNIT_MGR_BASE_RETAIL - ACNH_MEM_LANG_EXTRA_{ident}) +",
            f"        (ACNH_MEM_MSG_HEAP_BASE_RETAIL + ACNH_MEM_LANG_EXTRA_{ident})",
            "        == ACNH_MEM_RES_PLUS_MSG_RETAIL_CONST,",
            f'    "Language {code}: ResUnitMgr + MsgHeap must be language-invariant");',
            "_Static_assert(",
            f"    (ACNH_MEM_MSG_HEAP_BASE_RETAIL + ACNH_MEM_LANG_EXTRA_{ident}) >=",
            f"        (ACNH_MEM_MSG_TEXT_RES_BASE + ACNH_MEM_LANG_EXTRA_{ident}) +",
            "        ACNH_MEM_MSG_VOICE_RETAIL + ACNH_MEM_MSG_VOICE_RES_RETAIL + ACNH_MEM_MSG_HEADROOM_MIN,",
            f'    "Language {code}: Retail MsgHeap headroom below 1280 KiB floor");',
        ]

    lines += [
        "",
        "// ============================================================================",
        "// Inline Language Budget Helpers (Generated from [[languages]])",
        "// ============================================================================",
        "#if defined(__GNUC__) || defined(__clang__)",
        "#define ACNH_MEM_MAYBE_UNUSED __attribute__((unused))",
        "#else",
        "#define ACNH_MEM_MAYBE_UNUSED",
        "#endif",
        "",
        "static inline ACNH_MEM_MAYBE_UNUSED uint64_t acnh_lang_extra_bytes(const char *dlang) {",
        "    if (!dlang) {",
        "        return 0ULL;",
        "    }",
        f"    if ({cond_chain(extra_1536)}) {{",
        f"        return {1536 * KIB}ULL;",
        "    }",
        f"    if ({cond_chain(extra_768)}) {{",
        f"        return {768 * KIB}ULL;",
        "    }",
        "    return 0ULL;",
        "}",
        "",
        "static inline ACNH_MEM_MAYBE_UNUSED uint64_t acnh_res_unit_mgr_retail_bytes(const char *dlang) {",
        "    return ACNH_MEM_RES_UNIT_MGR_BASE_RETAIL - acnh_lang_extra_bytes(dlang);",
        "}",
        "",
        "static inline ACNH_MEM_MAYBE_UNUSED uint64_t acnh_msg_heap_retail_bytes(const char *dlang) {",
        "    return ACNH_MEM_MSG_HEAP_BASE_RETAIL + acnh_lang_extra_bytes(dlang);",
        "}",
        "",
        "static inline ACNH_MEM_MAYBE_UNUSED uint64_t acnh_msg_heap_cemu_bytes(const char *dlang) {",
        "    return ACNH_MEM_MSG_HEAP_BASE_CEMU + acnh_lang_extra_bytes(dlang);",
        "}",
        "",
        "static inline ACNH_MEM_MAYBE_UNUSED uint64_t acnh_msg_heap_text_res_bytes(const char *dlang) {",
        "    return ACNH_MEM_MSG_TEXT_RES_BASE + acnh_lang_extra_bytes(dlang);",
        "}",
        "",
        "#endif // ACNH_MEMORY_BUDGET_GEN_H",
        "",
    ]
    return "\n".join(lines)


# ============================================================================
# 3. Cross-Check Against Production C Sources (--verify)
# ============================================================================
def cross_check_sources(spec: dict[str, Any], root_dir: Path) -> list[str]:
    """Cross-check specs/memory_budget.toml against rt.h, main_wiiu.c, and loader.c."""
    errors: list[str] = []

    rt_h = (root_dir / "runtime/include/rt.h").read_text(encoding="utf-8")
    main_c = (root_dir / "runtime/core/main_wiiu.c").read_text(encoding="utf-8")
    loader_c = (root_dir / "runtime/core/loader.c").read_text(encoding="utf-8")
    gen_h_path = root_dir / "runtime/include/generated/memory_budget_gen.h"
    header_macros = parse_generated_macros(gen_h_path.read_text(encoding="utf-8")) if gen_h_path.is_file() else {}

    def expect_expr(text: str, pattern: str, expected: int, label: str, group: int = 1) -> None:
        m = re.search(pattern, text, flags=re.S)
        if not m:
            errors.append(f"[drift] {label}: pattern not found in source")
            return
        raw = m.group(group).strip()
        try:
            got = eval_c_int_expr(raw, macros=header_macros)
        except Exception as exc:
            errors.append(f"[drift] {label}: failed to evaluate {raw!r}: {exc}")
            return
        if got != expected:
            errors.append(
                f"[drift] {label}: source={got} ({raw!r}) != spec={expected}"
            )

    def expect_ternary(
        text: str,
        pattern: str,
        expected_retail: int,
        expected_cemu: int,
        label: str,
    ) -> None:
        m = re.search(pattern, text, flags=re.S)
        if not m:
            errors.append(f"[drift] {label}: ternary pattern not found in source")
            return
        r_raw, c_raw = m.group(1).strip(), m.group(2).strip()
        try:
            r_got = eval_c_int_expr(r_raw, macros=header_macros)
            c_got = eval_c_int_expr(c_raw, macros=header_macros)
        except Exception as exc:
            errors.append(f"[drift] {label}: failed to evaluate ({r_raw!r}, {c_raw!r}): {exc}")
            return
        if r_got != expected_retail:
            errors.append(f"[drift] {label} (retail): source={r_got} ({r_raw!r}) != spec={expected_retail}")
        if c_got != expected_cemu:
            errors.append(f"[drift] {label} (cemu): source={c_got} ({c_raw!r}) != spec={expected_cemu}")

    hw = spec["hardware"]
    arena = spec["arena"]
    pfx = arena["prefix_layout"]
    root = spec["root_overhead"]
    parts = spec["partitions"]
    rpools = spec["resource_pools"]
    ui = spec["ui_heap"]
    msg = spec["msg_heap"]
    sub = spec["subheaps"]
    gfx = spec["gfx"]
    uheap = spec["unit_heaps"]
    langs = spec["languages"]

    # --- rt.h ---
    rt_macros = {
        "GUEST_LO": arena["guest_lo"],
        "GUEST_HI": arena["guest_hi_cemu"],
        "MAIN_BASE": pfx["main_base"],
        "HLE_BASE": pfx["hle_base"],
        "HLE_SIZE": pfx["hle_size"],
        "TLS_BASE": pfx["tls_base"],
        "TLS_SIZE": pfx["tls_size"],
        "HLE_HEAP": pfx["hle_heap_base"],
        "HLE_HEAP_SIZE": pfx["hle_heap_size"],
        "ALIAS_BASE": pfx["alias_base"],
        "ALIAS_SIZE": pfx["alias_size"],
        "SDK_BASE": pfx["sdk_base"],
        "STACK_BASE": pfx["stack_base"],
        "STACK_SIZE": pfx["stack_size"],
        "HEAP_BASE": arena["heap_base"],
        "HEAP_MAX": arena["cemu_heap_max"],
        "VPOOL_SIZE": arena["vpool_bytes"],
        "ACNH_V100_HEAP_BUDGET_OFF": parts["patch_offset"],
    }
    for macro, exp in rt_macros.items():
        expect_expr(
            rt_h,
            rf"#define\s+{re.escape(macro)}\s+([^\n/]+)",
            exp,
            f"rt.h:{macro}",
        )

    # --- main_wiiu.c ---
    expect_expr(
        main_c,
        r"const\s+size_t\s+min_arena\s*=\s*fixed_prefix\s*\+\s*([^;]+);",
        arena["min_arena_heap_bytes"],
        "main_wiiu.c:min_arena_heap",
    )
    expect_expr(
        main_c,
        r"const\s+size_t\s+ideal_min_arena\s*=\s*fixed_prefix\s*\+\s*\(size_t\)VPOOL_SIZE\s*\+\s*([^;]+);",
        arena["retail_heap_max"],
        "main_wiiu.c:ideal_min_arena_heap",
    )
    expect_expr(
        main_c,
        r"const\s+size_t\s+MEM2_NON_ARENA_RESERVE\s*=\s*([^;]+);",
        hw["mem2_non_arena_ideal"],
        "main_wiiu.c:MEM2_NON_ARENA_RESERVE",
    )
    expect_expr(
        main_c,
        r"const\s+size_t\s+MEM2_NON_ARENA_RESERVE_MIN\s*=\s*([^;]+);",
        hw["mem2_non_arena_min"],
        "main_wiiu.c:MEM2_NON_ARENA_RESERVE_MIN",
    )

    # --- loader.c: retail mode threshold & Top-6 partitions ---
    expect_expr(
        loader_c,
        r"is_retail_mem_mode\(void\)\s*\{\s*return\s+g_heap_max\s*<\s*([^;]+);",
        arena["retail_threshold"],
        "loader.c:is_retail_mem_mode",
    )

    m_v100 = re.search(r"expected_v100\[6\]\s*=\s*\{([^}]+)\};", loader_c, flags=re.S)
    if not m_v100:
        errors.append("[drift] loader.c:expected_v100[6] not found")
    else:
        vals = [eval_c_int_expr(x) for x in re.findall(r"0x[0-9a-fA-F]+ull", m_v100.group(1))]
        if len(vals) != 6:
            errors.append(f"[drift] loader.c:expected_v100 expected 6 entries, got {len(vals)}")
        else:
            for idx, name in enumerate(PARTITION_ORDER):
                exp = parts["vanilla_v100"][name]
                if vals[idx] != exp:
                    errors.append(f"[drift] loader.c:expected_v100[{name}]={vals[idx]:#x} != spec={exp:#x}")

    expect_ternary(
        loader_c,
        r"const\s+uint64_t\s+root_overhead\s*=\s*retail\s*\?\s*([^:]+)\s*:\s*([^;]+);",
        root["sys_mgr_reserve_retail"] + root["malloc_arena_retail"],
        root["sys_mgr_reserve_cemu"] + root["malloc_arena_cemu"],
        "loader.c:root_overhead",
    )

    m_part_block = re.search(
        r"uint64_t\s+budgets\[6\];\s*if\s*\(retail\)\s*\{(.*?)\}\s*else\s*\{(.*?)\}\s*apply_mem_cfg_overrides",
        loader_c,
        flags=re.S,
    )
    if not m_part_block:
        errors.append("[drift] loader.c:budgets[6] retail/cemu block not found")
    else:
        retail_blk, cemu_blk = m_part_block.group(1), m_part_block.group(2)
        for idx in range(5):
            name = PARTITION_ORDER[idx]
            expect_expr(
                retail_blk,
                rf"budgets\[{idx}\]\s*=\s*([^;]+);",
                parts["retail"][name],
                f"loader.c:retail.budgets[{name}]",
            )
        expect_expr(
            retail_blk,
            r"budgets\[5\]\s*=\s*\(max_total\s*>\s*fixed5\)\s*\?\s*\(max_total\s*-\s*fixed5\)\s*:\s*([^;]+);",
            parts["retail"]["cOthers"],
            "loader.c:retail.budgets[cOthers_fallback]",
        )
        for idx, name in enumerate(PARTITION_ORDER):
            expect_expr(
                cemu_blk,
                rf"budgets\[{idx}\]\s*=\s*([^;]+);",
                parts["cemu"][name],
                f"loader.c:cemu.budgets[{name}]",
            )

    expect_ternary(
        loader_c,
        r"const\s+uint64_t\s+cothers_floor\s*=\s*retail\s*\?\s*([^:]+)\s*:\s*([^;]+);",
        parts["cothers_floor_retail"],
        parts["cothers_floor_cemu"],
        "loader.c:cothers_floor",
    )

    # --- loader.c: ResUnitMgr / StaticResUnitMgr / UIIconResMgr ---
    expect_expr(
        loader_c,
        r"g_ld64\(res_tbl\s*\+\s*0\)\s*==\s*([^&\s]+)",
        rpools["vanilla_res_unit_mgr"],
        "loader.c:vanilla_res_unit_mgr",
    )
    expect_expr(
        loader_c,
        r"g_ld64\(res_tbl\s*\+\s*8\)\s*==\s*([^&\s]+)",
        rpools["vanilla_static_res_unit_mgr"],
        "loader.c:vanilla_static_res_unit_mgr",
    )
    expect_expr(
        loader_c,
        r"g_ld64\(res_tbl\s*\+\s*16\)\s*==\s*([^)\s]+)",
        rpools["vanilla_ui_icon_res_mgr"],
        "loader.c:vanilla_ui_icon_res_mgr",
    )
    expect_expr(
        loader_c,
        r"uint64_t\s+res_unit_sz\s*=\s*([^;]+)-\s*lang_extra;",
        rpools["res_unit_mgr_base_retail"],
        "loader.c:res_unit_sz_base_retail",
    )
    expect_expr(
        loader_c,
        r"uint64_t\s+static_res_unit_sz\s*=\s*([^;]+);",
        rpools["static_res_unit_mgr_retail"],
        "loader.c:static_res_unit_sz_retail",
    )
    expect_expr(
        loader_c,
        r"uint64_t\s+ui_icon_sz\s*=\s*([^;]+);",
        rpools["ui_icon_res_mgr_retail"],
        "loader.c:ui_icon_sz_retail",
    )
    expect_expr(
        loader_c,
        r"const\s+uint64_t\s+ideal_cothers\s*=\s*([^;]+);",
        parts["cothers_ideal_retail"],
        "loader.c:ideal_cothers",
    )
    expect_expr(loader_c, r"uint64_t\s+r_min\s*=\s*([^;]+);", rpools["res_unit_mgr_min_retail"], "loader.c:r_min")
    expect_expr(
        loader_c, r"uint64_t\s+s_min\s*=\s*([^;]+);", rpools["static_res_unit_mgr_min_retail"], "loader.c:s_min"
    )
    expect_expr(
        loader_c, r"uint64_t\s+u_min\s*=\s*([^;]+);", rpools["ui_icon_res_mgr_min_retail"], "loader.c:u_min"
    )
    m_res_cemu = re.search(
        r"g_st64\(res_tbl\s*\+\s*16,\s*ui_icon_sz\);.*?\}\s*else\s*\{(.*?)\}",
        loader_c,
        flags=re.S,
    )
    if not m_res_cemu:
        errors.append("[drift] loader.c:res_tbl cemu else block not found")
    else:
        res_cemu_blk = m_res_cemu.group(1)
        expect_expr(
            res_cemu_blk,
            r"g_st64\(res_tbl\s*\+\s*0,\s*([^;]+)\);",
            rpools["res_unit_mgr_cemu"],
            "loader.c:res_unit_mgr_cemu",
        )
        expect_expr(
            res_cemu_blk,
            r"g_st64\(res_tbl\s*\+\s*8,\s*([^;]+)\);",
            rpools["static_res_unit_mgr_cemu"],
            "loader.c:static_res_unit_mgr_cemu",
        )
        expect_expr(
            res_cemu_blk,
            r"g_st64\(res_tbl\s*\+\s*16,\s*([^;]+)\);",
            rpools["ui_icon_res_mgr_cemu"],
            "loader.c:ui_icon_res_mgr_cemu",
        )

    # --- loader.c: PBC cache & compact malloc arena ---
    expect_expr(loader_c, r"#define\s+PBC_CACHE_SLOTS\s+([^\n/]+)", root["pbc_cache_slots"], "loader.c:PBC_CACHE_SLOTS")
    expect_expr(
        loader_c,
        r"#define\s+PBC_CACHE_SLOT_BYTES\s+([^\n/]+)",
        root["pbc_cache_slot_bytes"],
        "loader.c:PBC_CACHE_SLOT_BYTES",
    )
    expect_ternary(
        loader_c,
        r"const\s+uint64_t\s+malloc_sz\s*=\s*is_retail_mem_mode\(\)\s*\?\s*([^:]+)\s*:\s*([^;]+);",
        root["malloc_arena_retail"],
        root["malloc_arena_cemu"],
        "loader.c:malloc_sz",
    )
    expect_expr(
        loader_c,
        r"malloc_sz\s*>\s*pbc_reserve\s*\+\s*\(([^)]+)\)",
        root["malloc_usable_floor"],
        "loader.c:malloc_usable_floor",
    )

    # --- loader.c: hardcoded getter hooks ---
    expect_ternary(
        loader_c,
        r"hook_app_static_heap_size.*?const\s+uint64_t\s+reserve\s*=\s*is_retail_mem_mode\(\)\s*\?\s*([^:]+)\s*:\s*([^;]+);",
        sub["app_static_reserve_retail"],
        sub["app_static_reserve_cemu"],
        "loader.c:hook_app_static_heap_size.reserve",
    )
    expect_expr(
        loader_c,
        r"hook_app_static_heap_size.*?\(g_patched_cothers_bytes\s*-\s*reserve\)\s*:\s*([^;]+);",
        sub["app_static_fallback_bytes"],
        "loader.c:hook_app_static_heap_size.fallback",
    )
    expect_ternary(
        loader_c,
        r"hook_ui_heap_size\(Cpu \*c\)\s*\{\s*if\s*\(is_retail_mem_mode\(\)\)\s*\{[^}]*c->x\[0\]\s*=\s*([^;]+);[^}]*\}\s*else\s*\{[^}]*c->x\[0\]\s*=\s*([^;]+);",
        ui["retail_bytes"],
        ui["cemu_bytes"],
        "loader.c:hook_ui_heap_size",
    )
    expect_ternary(
        loader_c,
        r"hook_save_heap_size\(Cpu \*c\)\s*\{\s*if\s*\(is_retail_mem_mode\(\)\)\s*\{[^}]*c->x\[0\]\s*=\s*([^;]+);[^}]*\}\s*else\s*\{[^}]*c->x\[0\]\s*=\s*([^;]+);",
        sub["save_heap_retail"],
        sub["save_heap_cemu"],
        "loader.c:hook_save_heap_size",
    )
    expect_expr(
        loader_c,
        r"hook_res_mgr_static_size\(Cpu \*c\)\s*\{\s*c->x\[0\]\s*=\s*([^;]+);",
        sub["res_mgr_static_retail"],
        "loader.c:hook_res_mgr_static_size",
    )

    # --- loader.c: hook_exp_heap_try_create caps ---
    ternary_heaps = [
        ("AresMemoryMgrLayoutHeap", ui["children"]["retail"]["AresMemoryMgrLayoutHeap"], ui["children"]["cemu"]["AresMemoryMgrLayoutHeap"]),
        ("AresMemoryMgrSwkbHeap", ui["children"]["retail"]["AresMemoryMgrSwkbHeap"], ui["children"]["cemu"]["AresMemoryMgrSwkbHeap"]),
        ("AresMemoryMgrSwkbFormHeap", ui["children"]["retail"]["AresMemoryMgrSwkbFormHeap"], ui["children"]["cemu"]["AresMemoryMgrSwkbFormHeap"]),
        ("UISwkbHeap", ui["children"]["retail"]["UISwkbHeap"], ui["children"]["cemu"]["UISwkbHeap"]),
        ("FieldHeap", sub["field_heap_retail"], sub["field_heap_cemu"]),
        ("Game::XLink::System", sub["game_xlink_system_retail"], sub["game_xlink_system_cemu"]),
        ("XLink::Objects", sub["xlink_objects_retail"], sub["xlink_objects_cemu"]),
        ("Game::Sound::System", sub["game_sound_system_retail"], sub["game_sound_system_cemu"]),
        ("ForBgmStatic", sub["for_bgm_static_retail"], sub["for_bgm_static_cemu"]),
        ("MsgVoice", msg["msg_voice_retail_bytes"], msg["msg_voice_cemu_bytes"]),
        ("ForXLinkAsset", sub["for_xlink_asset_retail"], sub["for_xlink_asset_cemu"]),
    ]
    for hname, exp_r, exp_c in ternary_heaps:
        expect_ternary(
            loader_c,
            rf'strcmp\(nm,\s*"{re.escape(hname)}"\)\s*==\s*0\)\s*\{{[^}}]*?uint64_t\s+tgt\s*=\s*retail\s*\?\s*([^:]+)\s*:\s*([^;]+);',
            exp_r,
            exp_c,
            f"loader.c:exp_heap:{hname}",
        )

    single_heaps = [
        ("UIStaticHeap", ui["children"]["retail"]["UIStaticHeap"]),
        ("AresMemoryMgrFontHeap", ui["children"]["retail"]["AresMemoryMgrFontHeap"]),
        ("ResMgr_Static", sub["res_mgr_static_retail"]),
        ("StaticFieldHeap", sub["static_field_heap_retail"]),
        ("NonStaticFieldHeap", sub["non_static_field_heap_retail"]),
        ("MsgHeapVoiceRes", msg["msg_voice_res_retail_bytes"]),
    ]
    for hname, exp_val in single_heaps:
        expect_expr(
            loader_c,
            rf'strcmp\(nm,\s*"{re.escape(hname)}"\)\s*==\s*0[^}}]*?req\s*=\s*([^;]+);',
            exp_val,
            f"loader.c:exp_heap:{hname}",
        )

    expect_expr(
        loader_c,
        r'strcmp\(nm,\s*"LytAllocator"\)\s*==\s*0\)\s*\{[^}]*?uint64_t\s+tgt\s*=\s*([^;]+);',
        ui["swkb_children"]["LytAllocator_retail"],
        "loader.c:exp_heap:LytAllocator",
    )
    expect_expr(
        loader_c,
        r'strcmp\(nm,\s*"iWnn"\)\s*==\s*0\)\s*\{[^}]*?uint64_t\s+tgt\s*=\s*([^;]+);',
        ui["swkb_children"]["iWnn_retail"],
        "loader.c:exp_heap:iWnn",
    )

    # MsgHeap & MsgHeapTextRes bases
    m_msg_blk = re.search(
        r'strcmp\(nm,\s*"MsgHeap"\)\s*==\s*0\)\s*\{(.*?)else\s+if\s*\(strcmp\(nm,\s*"MsgHeapTextRes"\)\s*==\s*0\)\s*\{(.*?)if\s*\(acnh_bot_enabled',
        loader_c,
        flags=re.S,
    )
    if not m_msg_blk:
        errors.append("[drift] loader.c:MsgHeap/MsgHeapTextRes block not found")
    else:
        expect_ternary(
            m_msg_blk.group(1),
            r"uint64_t\s+tgt\s*=\s*\(retail\s*\?\s*([^:]+)\s*:\s*([^\n]+?)\)\s*\+\s*lang_extra;",
            msg["base_retail_bytes"],
            msg["base_cemu_bytes"],
            "loader.c:exp_heap:MsgHeap.base",
        )
        expect_expr(
            m_msg_blk.group(2),
            r"uint64_t\s+tgt\s*=\s*([^\n;]+)\+\s*lang_extra;",
            msg["text_res_base_bytes"],
            "loader.c:exp_heap:MsgHeapTextRes.base",
        )

    # Verify all 3 language-extra decision sites in loader.c match [[languages]]
    spec_1536 = {l["code"] for l in langs if l["msg_extra_kib"] == 1536}
    spec_768 = {l["code"] for l in langs if l["msg_extra_kib"] == 768}
    lang_blocks = re.findall(
        r"if\s*\(dlang\s*&&\s*\(([^\n]+)\)\)\s*\{\s*lang_extra\s*=\s*([^;]+);\s*(?://[^\n]*)?\s*\}\s*else\s*if\s*\(dlang\s*&&\s*\(([^\n]+)\)\)\s*\{\s*lang_extra\s*=\s*([^;]+);",
        loader_c,
    )
    if len(lang_blocks) != 3:
        errors.append(f"[drift] loader.c: expected 3 lang_extra sites, found {len(lang_blocks)}")
    else:
        for idx, (c1, v1, c2, v2) in enumerate(lang_blocks, 1):
            codes1 = set(re.findall(r'"([^"]+)"', c1))
            codes2 = set(re.findall(r'"([^"]+)"', c2))
            val1 = eval_c_int_expr(v1)
            val2 = eval_c_int_expr(v2)
            if codes1 != spec_1536 or val1 != 1536 * KIB:
                errors.append(f"[drift] loader.c:lang_extra site #{idx} (1536 KiB): {codes1} / {val1}")
            if codes2 != spec_768 or val2 != 768 * KIB:
                errors.append(f"[drift] loader.c:lang_extra site #{idx} (768 KiB): {codes2} / {val2}")

    # CharactorAnimation 12 MiB tail arena (both lazy and eager sites)
    char_anim_matches = re.findall(
        r"c->x\[0\]\s*=\s*(0x[0-9a-fA-F]+ull);\s*(?://[^\n]*CharactorAnimation[^\n]*)?\s*c->x\[1\]\s*=\s*nm_ss;\s*c->x\[2\]\s*=\s*(?:g_res_mgr_comp_weak|comp_weak);",
        loader_c,
    )
    if len(char_anim_matches) < 2:
        errors.append(
            f"[drift] loader.c: expected 2 CharactorAnimation tail arena reserve sites, found {len(char_anim_matches)}"
        )
    else:
        for idx, raw in enumerate(char_anim_matches, 1):
            got = eval_c_int_expr(raw)
            if got != sub["charactor_animation_arena_bytes"]:
                errors.append(
                    f"[drift] loader.c:CharactorAnimation site #{idx}: {got} != {sub['charactor_animation_arena_bytes']}"
                )

    # Graphics caps (configureGsysCreateArg)
    expect_ternary(
        loader_c,
        r"uint64_t\s+work_cap\s*=\s*retail\s*\?\s*([^:]+)\s*:\s*([^;]+);",
        gfx["agl_work_retail_bytes"],
        gfx["agl_work_cemu_bytes"],
        "loader.c:gsys.work_cap",
    )
    expect_ternary(
        loader_c,
        r"uint64_t\s+p0_cap\s*=\s*retail\s*\?\s*([^:]+)\s*:\s*([^;]+);",
        gfx["dyn_tex_pool0_retail_bytes"],
        gfx["dyn_tex_pool0_cemu_bytes"],
        "loader.c:gsys.p0_cap",
    )
    expect_expr(
        loader_c,
        r"if\s*\(p1\s*>\s*\(([^)]+)\)\)\s*g_st64\(arg\s*\+\s*0xb0ull",
        gfx["dyn_tex_pool1_bytes"],
        "loader.c:gsys.p1_cap",
    )

    # UnitHeap clamps (Main / Small / Large)
    expect_expr(
        loader_c,
        r'strcmp\(nm,\s*"Main"\)\s*==\s*0\s*&&\s*block_size\s*==\s*([^&\s]+)',
        uheap["main_block_bytes"],
        "loader.c:UnitHeap.Main.block_size",
    )
    expect_expr(
        loader_c,
        r'strcmp\(nm,\s*"Main"\)\s*==\s*0[^}]+block_num\s*=\s*([^;]+);',
        uheap["main_max_blocks"],
        "loader.c:UnitHeap.Main.max_blocks",
    )
    expect_expr(
        loader_c,
        r'strcmp\(nm,\s*"Small"\)\s*==\s*0\s*&&\s*block_size\s*==\s*([^&\s]+)',
        uheap["small_block_bytes"],
        "loader.c:UnitHeap.Small.block_size",
    )
    expect_expr(
        loader_c,
        r'strcmp\(nm,\s*"Small"\)\s*==\s*0[^}]+block_num\s*=\s*([^;]+);',
        uheap["small_max_blocks"],
        "loader.c:UnitHeap.Small.max_blocks",
    )
    expect_expr(
        loader_c,
        r'strcmp\(nm,\s*"Large"\)\s*==\s*0\s*&&\s*block_size\s*==\s*([^&\s]+)',
        uheap["large_block_bytes"],
        "loader.c:UnitHeap.Large.block_size",
    )
    expect_expr(
        loader_c,
        r'strcmp\(nm,\s*"Large"\)\s*==\s*0[^}]+block_num\s*=\s*([^;]+);',
        uheap["large_max_blocks"],
        "loader.c:UnitHeap.Large.max_blocks",
    )

    return errors


# ============================================================================
# 4. CLI Entrypoint
# ============================================================================
def main(argv: list[str] | None = None) -> int:
    root_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Validate memory_budget.toml and generate/verify memory_budget_gen.h."
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=root_dir / "specs/memory_budget.toml",
        help="Path to memory_budget.toml",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=root_dir / "runtime/include/generated/memory_budget_gen.h",
        help="Output path for generated C11 header",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write generated header (default when --verify is omitted)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify invariants, generated header freshness, and zero drift vs C sources",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress OK status output")
    args = parser.parse_args(argv)

    if not args.spec.is_file():
        print(f"ERROR: spec not found: {args.spec}", file=sys.stderr)
        return 1

    with args.spec.open("rb") as f:
        spec = tomllib.load(f)

    inv_errors = validate_spec(spec)
    if inv_errors:
        print(f"ERROR: {len(inv_errors)} algebraic invariant violation(s) in {args.spec}:", file=sys.stderr)
        for err in inv_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    rendered = render_header(spec)

    if args.verify:
        verify_errors: list[str] = []
        if not args.out.is_file():
            verify_errors.append(f"Generated header missing: {args.out}")
        else:
            existing = args.out.read_text(encoding="utf-8")
            if existing != rendered:
                verify_errors.append(
                    f"Generated header is out of date: {args.out} (re-run gen_memory_budget.py)"
                )

        verify_errors.extend(cross_check_sources(spec, root_dir))
        if verify_errors:
            print(f"VERIFY FAILED ({len(verify_errors)} error(s)):", file=sys.stderr)
            for err in verify_errors:
                print(f"  - {err}", file=sys.stderr)
            return 1

        if not args.quiet:
            print(
                f"OK: {args.spec.name} passed all algebraic invariants (14 languages, "
                f"700.00 MiB retail / 778.00 MiB Cemu), {args.out.name} is up-to-date, "
                f"and 0 drift vs rt.h / main_wiiu.c / loader.c."
            )
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    if not args.quiet:
        print(
            f"Generated {args.out} ({len(rendered)} bytes) — all algebraic invariants verified "
            f"(14 languages, 700.00 MiB retail / 778.00 MiB Cemu)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
