#!/usr/bin/env python3
"""Stage 1 Tier-0 HLE Registry & NO_DIRECT_CALL Contract Audit (<0.5s).

Scans all `hle_override(...)`, `rt_register_hook(...)`, `hle_register(...)`,
`k_math_syms`, and `game_hot_hle*` static tables across `acnh-wiiu/runtime/`,
then cross-checks every active main/sdk numeric override PC against
`NO_DIRECT_CALL` (and every hook PC against `HOOKS`) in
`acnh-wiiu/tools/recomp/gen.py`.

Exit codes:
  0  Zero unguarded override PCs missing from NO_DIRECT_CALL / HOOKS
  1  One or more active override/hook PCs missing from gen.py
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


RE_DEFINE_HEX = re.compile(
    r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\s+\(?\s*(0x[0-9a-fA-F]+)[uUlL]*\s*\)?",
    re.M,
)
RE_HEX_LIT = re.compile(r"^0x([0-9a-fA-F]+)[uUlL]*$")
RE_HLE_OVERRIDE = re.compile(
    r"\bhle_override\s*\(\s*([^,\n]+?)\s*,\s*([^,\n]+?)\s*,\s*([^)\n]+?)\s*\)"
)
RE_RT_HOOK = re.compile(
    r"\brt_register_hook\s*\(\s*([^,\n]+?)\s*,\s*([^)\n]+?)\s*\)"
)
RE_HLE_REGISTER = re.compile(
    r"\bhle_register\s*\(\s*([^,\n]+?)\s*,\s*([^)\n]+?)\s*\)"
)
RE_TABLE_ENTRY = re.compile(
    r"\{\s*(0x[0-9a-fA-F]+)[uUlL]*\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*\"([^\"]*)\"\s*\}"
)
RE_COLD_BYPASS_ADDR = re.compile(r"out\.setdefault\(\s*(0x[0-9a-fA-F]+)\s*,")


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def filter_production_code(src: str) -> str:
    """Suppress `#ifdef GAME_HOT_HLE_STANDALONE` and `#if 0` blocks while preserving line numbers."""
    out: List[str] = []
    stack: List[List[object]] = []  # [kind, active]
    for line in src.splitlines(True):
        s = line.strip()
        if re.match(r"^#\s*ifdef\s+GAME_HOT_HLE_STANDALONE\b", s) or re.match(
            r"^#\s*if\s+defined\s*\(\s*GAME_HOT_HLE_STANDALONE\s*\)", s
        ):
            stack.append(["standalone_ifdef", False])
            out.append("\n")
            continue
        if re.match(r"^#\s*ifndef\s+GAME_HOT_HLE_STANDALONE\b", s) or re.match(
            r"^#\s*if\s+!\s*defined\s*\(\s*GAME_HOT_HLE_STANDALONE\s*\)", s
        ):
            stack.append(["standalone_ifndef", True])
            out.append("\n")
            continue
        if re.match(r"^#\s*if\s+0\b", s):
            stack.append(["if0", False])
            out.append("\n")
            continue
        if re.match(r"^#\s*if", s):
            stack.append(["normal", True])
            out.append(line)
            continue
        if re.match(r"^#\s*else\b", s):
            if stack and stack[-1][0] in ("standalone_ifdef", "standalone_ifndef", "if0"):
                stack[-1][1] = not bool(stack[-1][1])
            out.append(line)
            continue
        if re.match(r"^#\s*elif\b", s):
            if stack and stack[-1][0] in ("standalone_ifdef", "standalone_ifndef", "if0"):
                stack[-1][1] = True
            out.append(line)
            continue
        if re.match(r"^#\s*endif\b", s):
            if stack:
                stack.pop()
            out.append(line)
            continue

        if all(bool(item[1]) for item in stack):
            out.append(line)
        else:
            out.append("\n")
    return "".join(out)


def load_gen_sets(gen_path: Path) -> Tuple[Set[int], Set[int], Set[int], Set[int]]:
    """Load NO_DIRECT_CALL, HOOKS, GAME_HOT_HLE_ADDRS, and inline cold_bypass PCs from gen.py."""
    src = gen_path.read_text(encoding="utf-8")
    cold_bypass_inline = {int(m.group(1), 16) for m in RE_COLD_BYPASS_ADDR.finditer(src)}

    # Fast path: only AST-parse the prefix of gen.py containing the top-level set constants
    # (gen.py is ~8000 lines; parsing only up to PATCHES takes ~5ms instead of ~180ms).
    cut_marker = "\nPATCHES = "
    cut_idx = src.find(cut_marker)
    parse_src = src[:cut_idx] if cut_idx != -1 else src
    try:
        tree = ast.parse(parse_src, filename=str(gen_path))
    except SyntaxError:
        tree = ast.parse(src, filename=str(gen_path))

    env: Dict[str, Set[int]] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            name = node.targets[0].id
            if name in ("GAME_HOT_HLE_ADDRS", "NO_DIRECT_CALL", "HOOKS"):
                val = eval(compile(ast.Expression(node.value), str(gen_path), "eval"), {}, env)
                env[name] = set(val)
    if not {"GAME_HOT_HLE_ADDRS", "NO_DIRECT_CALL", "HOOKS"}.issubset(env):
        tree = ast.parse(src, filename=str(gen_path))
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                name = node.targets[0].id
                if name in ("GAME_HOT_HLE_ADDRS", "NO_DIRECT_CALL", "HOOKS"):
                    val = eval(compile(ast.Expression(node.value), str(gen_path), "eval"), {}, env)
                    env[name] = set(val)

    return (
        env["NO_DIRECT_CALL"],
        env["HOOKS"],
        env["GAME_HOT_HLE_ADDRS"],
        cold_bypass_inline,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 1 Tier-0 HLE Registry & NO_DIRECT_CALL Contract Audit"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
        help="Path to acnh-wiiu directory",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print full multi-layer override chains",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    root: Path = args.root.resolve()
    runtime_dir = root / "runtime"
    gen_path = root / "tools/recomp/gen.py"

    no_direct_call, gen_hooks, game_hot_addrs, cold_bypass_inline = load_gen_sets(gen_path)

    all_files = sorted(
        list(runtime_dir.rglob("*.c"))
        + list(runtime_dir.rglob("*.h"))
        + list(runtime_dir.rglob("*.inc"))
    )

    # Pass 1: read each file once, collect hex #define macros and standalone guard counts
    macros: Dict[str, int] = {}
    ifndef_standalone_count = 0
    ifdef_standalone_count = 0
    file_texts: List[Tuple[Path, str, str]] = []
    for path in all_files:
        raw = path.read_text(encoding="utf-8", errors="replace")
        rel = str(path.relative_to(runtime_dir))
        if "GAME_HOT_HLE_STANDALONE" in raw:
            ifndef_standalone_count += len(
                re.findall(r"^\s*#\s*ifndef\s+GAME_HOT_HLE_STANDALONE\b", raw, re.M)
            )
            ifdef_standalone_count += len(
                re.findall(r"^\s*#\s*ifdef\s+GAME_HOT_HLE_STANDALONE\b", raw, re.M)
            )
        if "#define" in raw or "# define" in raw:
            for m in RE_DEFINE_HEX.finditer(raw):
                macros[m.group(1)] = int(m.group(2), 16)
        # Only retain files that contain any relevant registration construct
        if (
            "hle_override" in raw
            or "rt_register_hook" in raw
            or "hle_register" in raw
            or "GameHotHleEntry" in raw
            or "k_math_syms" in raw
        ):
            file_texts.append((path, rel, raw))

    # Pass 2: collect all overrides, hooks, hle_register calls, and k_math_syms
    override_records: List[Tuple[Optional[int], str, str, str, str, int, str]] = []
    hook_records: List[Tuple[Optional[int], str, str, str, int]] = []
    hle_reg_records: List[Tuple[str, str, str, int]] = []
    k_math_syms: List[str] = []

    for path, rel, raw in file_texts:
        txt = filter_production_code(strip_comments(raw))

        # k_math_syms table in loader.c
        if rel == "core/loader.c":
            m_math = re.search(r"k_math_syms\s*\[\s*\]\s*=\s*\{(.*?)\};", txt, re.S)
            if m_math:
                k_math_syms = re.findall(r'"([^"]+)"', m_math.group(1))

        # Direct & macro hle_override(...)
        for m in RE_HLE_OVERRIDE.finditer(txt):
            arg0 = m.group(1).strip()
            arg1 = m.group(2).strip()
            arg2 = m.group(3).strip().strip('"')
            # Skip function declaration/definition and generic table-loop wrappers
            if (
                arg0.startswith("uint64_t")
                or "tbl[i]" in arg0
                or "entries[i]" in arg0
                or "_table[i]" in arg0
            ):
                continue
            line_no = txt[:m.start()].count("\n") + 1
            pc: Optional[int] = None
            kind = "dynamic_sym"
            m_hex = RE_HEX_LIT.match(arg0)
            if m_hex:
                pc = int(m_hex.group(1), 16)
                kind = "direct_hex"
            elif arg0 in macros:
                pc = macros[arg0]
                kind = "direct_macro"
            override_records.append((pc, arg0, arg1, arg2, rel, line_no, kind))

        # Static GameHotHleEntry tables in game_hot_hle*.c
        if path.suffix == ".c" and "GameHotHleEntry" in txt:
            for m in RE_TABLE_ENTRY.finditer(txt):
                pc = int(m.group(1), 16)
                line_no = txt[:m.start()].count("\n") + 1
                override_records.append(
                    (pc, m.group(1), m.group(2), m.group(3), rel, line_no, "static_table")
                )

        # rt_register_hook(...)
        for m in RE_RT_HOOK.finditer(txt):
            arg0 = m.group(1).strip()
            arg1 = m.group(2).strip()
            if arg0.startswith("uint64_t"):
                continue
            line_no = txt[:m.start()].count("\n") + 1
            pc = None
            m_hex = RE_HEX_LIT.match(arg0)
            if m_hex:
                pc = int(m_hex.group(1), 16)
            elif arg0 in macros:
                pc = macros[arg0]
            hook_records.append((pc, arg0, arg1, rel, line_no))

        # hle_register(...)
        for m in RE_HLE_REGISTER.finditer(txt):
            arg0 = m.group(1).strip()
            arg1 = m.group(2).strip()
            if arg0.startswith("const char") or arg0 == "name":
                continue
            line_no = txt[:m.start()].count("\n") + 1
            hle_reg_records.append((arg0.strip('"'), arg1, rel, line_no))

    # Group numeric overrides by PC
    by_pc: Dict[int, List[Tuple[str, str, str, int, str]]] = defaultdict(list)
    dynamic_overrides: List[Tuple[str, str, str, str, int]] = []
    for pc, arg0, fn, name, rel, line_no, kind in override_records:
        if pc is not None:
            by_pc[pc].append((fn, name, rel, line_no, kind))
        else:
            dynamic_overrides.append((arg0, fn, name, rel, line_no))

    # Separate main (< 0x05000000) vs sdk (>= 0x05000000)
    unique_pcs = sorted(by_pc.keys())
    main_pcs = [pc for pc in unique_pcs if 0x01000000 <= pc < 0x05000000]
    sdk_pcs = [pc for pc in unique_pcs if 0x05000000 <= pc < 0x06000000]

    # Check NO_DIRECT_CALL coverage
    missing_from_ndc: List[int] = []
    inlined_exceptions: List[int] = []
    for pc in unique_pcs:
        if not (0x01000000 <= pc < 0x06000000):
            continue
        if pc not in no_direct_call:
            # Allow PCs explicitly inlined by gen.py cold_bypass ONLY if registered solely via static_table
            # (never allow a direct_hex/direct_macro hle_override() to be missing from NO_DIRECT_CALL!)
            kinds = {rec[4] for rec in by_pc[pc]}
            if pc in cold_bypass_inline and kinds == {"static_table"}:
                inlined_exceptions.append(pc)
            else:
                missing_from_ndc.append(pc)

    # Check HOOKS coverage
    missing_hooks = [
        (pc, fn, rel, ln)
        for pc, _, fn, rel, ln in hook_records
        if pc is not None and pc not in gen_hooks
    ]

    # Multi-layer override chains (PCs registered >= 2 times across runtime/)
    multilayer = {pc: recs for pc, recs in sorted(by_pc.items()) if len(recs) >= 2}

    direct_hex_cnt = sum(1 for r in override_records if r[6] == "direct_hex")
    direct_macro_cnt = sum(1 for r in override_records if r[6] == "direct_macro")
    table_cnt = sum(1 for r in override_records if r[6] == "static_table")
    elapsed = time.monotonic() - t0

    print(f"=== audit_registry ({elapsed:.3f}s) ===")
    print(
        f"  gen.py sets:         NO_DIRECT_CALL={len(no_direct_call)}, "
        f"HOOKS={len(gen_hooks)}, GAME_HOT_HLE_ADDRS={len(game_hot_addrs)}"
    )
    print(
        f"  hle_override calls:  {len(override_records)} total "
        f"(direct_hex={direct_hex_cnt}, direct_macro={direct_macro_cnt}, "
        f"static_table={table_cnt}, dynamic_sym={len(dynamic_overrides)})"
    )
    print(
        f"  Unique override PCs: {len(unique_pcs)} "
        f"(main={len(main_pcs)}, sdk={len(sdk_pcs)})"
    )
    print(
        f"  Other registrations: rt_register_hook={len(hook_records)}, "
        f"hle_register={len(hle_reg_records)}, k_math_syms={len(k_math_syms)}"
    )
    print(
        f"  Multi-layer chains:  {len(multilayer)} PCs overridden >=2x "
        f"(max depth={max((len(v) for v in multilayer.values()), default=0)})"
    )
    print(
        f"  Standalone guards:   #ifndef GAME_HOT_HLE_STANDALONE={ifndef_standalone_count} "
        f"(#ifdef={ifdef_standalone_count})"
    )
    if inlined_exceptions:
        exc_str = ", ".join(f"0x{pc:08x}" for pc in inlined_exceptions)
        print(f"  Intentional inline:  {len(inlined_exceptions)} cold_bypass PC(s) ({exc_str})")

    if args.verbose and multilayer:
        print("  Multi-layer override chains:")
        for pc, recs in multilayer.items():
            chain = " -> ".join(f"{fn} ({rel}:{ln})" for fn, _, rel, ln, _ in recs)
            print(f"    0x{pc:08x} [{len(recs)}x]: {chain}")

    failed = False
    if missing_from_ndc:
        failed = True
        print(f"  [FAIL] {len(missing_from_ndc)} active main/sdk hle_override PC(s) MISSING from gen.py NO_DIRECT_CALL:")
        for pc in missing_from_ndc:
            for fn, name, rel, ln, kind in by_pc[pc]:
                print(f"    0x{pc:08x}  {rel}:{ln}  [{kind}]  {fn}  ({name})")
    else:
        print("  [PASS] 0 active main/sdk hle_override PCs missing from gen.py NO_DIRECT_CALL")

    if missing_hooks:
        failed = True
        print(f"  [FAIL] {len(missing_hooks)} rt_register_hook PC(s) MISSING from gen.py HOOKS:")
        for pc, fn, rel, ln in missing_hooks:
            print(f"    0x{pc:08x}  {rel}:{ln}  {fn}")
    else:
        print(f"  [PASS] All {len(hook_records)} rt_register_hook PCs present in gen.py HOOKS")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
