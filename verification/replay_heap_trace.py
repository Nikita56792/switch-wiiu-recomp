#!/usr/bin/env python3
"""Offline 14-Language x 4-Aroma-Tier Heap-Trace Replay Simulator for ACNH Wii U.

Compiles & caches tools/sim/heap_replay.c -> build/sim/heap_replay and sweeps:
  - All 14 ACNH languages (ja, en-US, en-GB, ru, ko, zh-Hans, zh-Hant,
    es, es-419, it, nl, fr, fr-CA, de) using exact Message/*_<region>.sarc.zs
    sizes from romfs_index.bin when available.
  - 4 Aroma MEM2 scenarios (cOthers = 312M, 308M, 304M, 300M) applying the
    exact loader.c:660-698 lang_extra + shortfall cascade.
  = 56 scenarios per input trace/log in <0.5s via single-process batch replay.

Input modes:
  1) --trace <acnh_heap_trace.bin>   Replay captured HTRC v1 binary heap traces
  2) --from-log <acnh_wiiu.log>      Extract real [wm] watermarks, ExpHeap::tryCreate,
                                     ResUnit spill, and ActorAlloc spill events from logs
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MEMORY_BUDGET_TOML = PROJECT_ROOT / "specs" / "memory_budget.toml"
SIM_SRC = PROJECT_ROOT / "tools" / "sim" / "heap_replay.c"
SIM_BIN = PROJECT_ROOT / "build" / "sim" / "heap_replay"

# Binary protocol matching tools/sim/heap_replay.c
HEAP_TRACE_MAGIC = 0x48545243  # "HTRC"
HEAP_TRACE_VER = 1
HDR_STRUCT = struct.Struct("<IIII")
EV_STRUCT = struct.Struct("<BBHIQQQ48s")

OP_HEAP_CREATE = 1
OP_ALLOC = 2
OP_FREE = 3
OP_ADJUST = 4
OP_HEAP_DESTROY = 5
OP_STAGE = 6
OP_EVICT = 7
OP_RESET_HEAP = 8

EV_FLAG_WEAK_EVICTABLE = 1 << 0
EV_FLAG_ARES_LRU = 1 << 1
EV_FLAG_ARES_UNUSED = 1 << 2
EV_FLAG_ALLOW_SPILL = 1 << 3
EV_FLAG_ACTOR_SPILL = 1 << 4
EV_FLAG_EAGER_CHARANIM = 1 << 5

STAGE_FLAG_SCENE_BOUNDARY = 1 << 0
STAGE_FLAG_SNAPSHOT = 1 << 1

SEAD_EXPHEAP_OVERHEAD = 0x128  # 0x108 ExpHeap header + 0x20 MemBlock header


def _parse_toml_fallback(text: str) -> Dict[str, Any]:
    """Minimal TOML subset parser for specs/memory_budget.toml when tomllib is unavailable."""
    root: Dict[str, Any] = {}
    cur: Dict[str, Any] = root
    for raw in text.splitlines():
        line = re.sub(r"#.*$", "", raw).strip()
        if not line:
            continue
        if line.startswith("[[") and line.endswith("]]"):
            key = line[2:-2].strip()
            lst = root.setdefault(key, [])
            item: Dict[str, Any] = {}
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


def load_memory_budget_spec(toml_path: Path = MEMORY_BUDGET_TOML) -> Dict[str, Any]:
    """Load and validate specs/memory_budget.toml as the single source of truth."""
    if not toml_path.is_file():
        raise FileNotFoundError(f"Missing memory budget specification: {toml_path}")
    text = toml_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text) if tomllib is not None else _parse_toml_fallback(text)
    part_ret = spec["partitions"]["retail"]
    expected_total = int(spec["partitions"]["expected_retail_total"])
    actual_total = sum(int(part_ret[k]) for k in ("cSys", "cGfx", "cRes", "cSnd", "cScene", "cOthers"))
    if actual_total != expected_total:
        raise ValueError(
            f"specs/memory_budget.toml retail partitions sum ({actual_total}) != "
            f"expected_retail_total ({expected_total})"
        )
    return spec


BUDGET_SPEC: Dict[str, Any] = load_memory_budget_spec()

# All 14 ACNH languages synced directly from specs/memory_budget.toml [[languages]]
LANGUAGES: List[Tuple[str, str, int]] = [
    (str(item["code"]), str(item["region"]), int(item["msg_extra_kib"]) << 10)
    for item in BUDGET_SPEC["languages"]
]

LANG_MAP: Dict[str, Tuple[str, int]] = {lang: (reg, extra) for lang, reg, extra in LANGUAGES}
_IDEAL_COTHERS_MIB: int = int(BUDGET_SPEC["partitions"]["cothers_ideal_retail"]) >> 20
AROMA_TIERS_MIB: List[int] = [_IDEAL_COTHERS_MIB - d for d in (0, 4, 8, 12)]

# Exact fallback Message/*_<region>.sarc.zs sizes (bytes) measured from retail v1.0.0 romfs_index.bin,
# used only if romfs_index.bin is absent on disk.
FALLBACK_MSG_FILES: Dict[str, List[Tuple[str, int]]] = {
    "JPja": [("Dialog_JPja.sarc.zs", 64684), ("LayoutMsg_JPja.sarc.zs", 60844), ("Mail_JPja.sarc.zs", 454725), ("String_JPja.sarc.zs", 737835), ("System_JPja.sarc.zs", 139487), ("TalkFtr_JPja.sarc.zs", 8732), ("TalkNNpc_JPja.sarc.zs", 8902373), ("TalkObj_JPja.sarc.zs", 73356), ("TalkSNpc_JPja.sarc.zs", 1385978), ("TalkSys_JPja.sarc.zs", 171887), ("Tutorials_JPja.sarc.zs", 100444)],
    "USen": [("Dialog_USen.sarc.zs", 64636), ("LayoutMsg_USen.sarc.zs", 62108), ("Mail_USen.sarc.zs", 704539), ("String_USen.sarc.zs", 901758), ("System_USen.sarc.zs", 138351), ("TalkFtr_USen.sarc.zs", 9052), ("TalkNNpc_USen.sarc.zs", 9665927), ("TalkObj_USen.sarc.zs", 74156), ("TalkSNpc_USen.sarc.zs", 1471853), ("TalkSys_USen.sarc.zs", 190479), ("Tutorials_USen.sarc.zs", 104412)],
    "EUen": [("Dialog_EUen.sarc.zs", 64636), ("LayoutMsg_EUen.sarc.zs", 62108), ("Mail_EUen.sarc.zs", 704539), ("String_EUen.sarc.zs", 901758), ("System_EUen.sarc.zs", 138351), ("TalkFtr_EUen.sarc.zs", 9052), ("TalkNNpc_EUen.sarc.zs", 9665927), ("TalkObj_EUen.sarc.zs", 74156), ("TalkSNpc_EUen.sarc.zs", 1471597), ("TalkSys_EUen.sarc.zs", 190223), ("Tutorials_EUen.sarc.zs", 104412)],
    "EUru": [("Dialog_EUru.sarc.zs", 64156), ("LayoutMsg_EUru.sarc.zs", 62076), ("Mail_EUru.sarc.zs", 646792), ("String_EUru.sarc.zs", 1142436), ("System_EUru.sarc.zs", 158831), ("TalkFtr_EUru.sarc.zs", 9084), ("TalkNNpc_EUru.sarc.zs", 9380865), ("TalkObj_EUru.sarc.zs", 69932), ("TalkSNpc_EUru.sarc.zs", 1357754), ("TalkSys_EUru.sarc.zs", 176607), ("Tutorials_EUru.sarc.zs", 97036)],
    "KRko": [("Dialog_KRko.sarc.zs", 41308), ("LayoutMsg_KRko.sarc.zs", 51804), ("Mail_KRko.sarc.zs", 427909), ("String_KRko.sarc.zs", 669563), ("System_KRko.sarc.zs", 99276), ("TalkFtr_KRko.sarc.zs", 6924), ("TalkNNpc_KRko.sarc.zs", 6826344), ("TalkObj_KRko.sarc.zs", 46364), ("TalkSNpc_KRko.sarc.zs", 914830), ("TalkSys_KRko.sarc.zs", 109932), ("Tutorials_KRko.sarc.zs", 67244)],
    "CNzh": [("Dialog_CNzh.sarc.zs", 33612), ("LayoutMsg_CNzh.sarc.zs", 48188), ("Mail_CNzh.sarc.zs", 358978), ("String_CNzh.sarc.zs", 629608), ("System_CNzh.sarc.zs", 91788), ("TalkFtr_CNzh.sarc.zs", 6140), ("TalkNNpc_CNzh.sarc.zs", 6137174), ("TalkObj_CNzh.sarc.zs", 38444), ("TalkSNpc_CNzh.sarc.zs", 774955), ("TalkSys_CNzh.sarc.zs", 93356), ("Tutorials_CNzh.sarc.zs", 56540)],
    "TWzh": [("Dialog_TWzh.sarc.zs", 34380), ("LayoutMsg_TWzh.sarc.zs", 48444), ("Mail_TWzh.sarc.zs", 372018), ("String_TWzh.sarc.zs", 635752), ("System_TWzh.sarc.zs", 91292), ("TalkFtr_TWzh.sarc.zs", 6140), ("TalkNNpc_TWzh.sarc.zs", 6217945), ("TalkObj_TWzh.sarc.zs", 37996), ("TalkSNpc_TWzh.sarc.zs", 797390), ("TalkSys_TWzh.sarc.zs", 94236), ("Tutorials_TWzh.sarc.zs", 57628)],
    "EUes": [("Dialog_EUes.sarc.zs", 66732), ("LayoutMsg_EUes.sarc.zs", 64124), ("Mail_EUes.sarc.zs", 689115), ("String_EUes.sarc.zs", 944289), ("System_EUes.sarc.zs", 161263), ("TalkFtr_EUes.sarc.zs", 9292), ("TalkNNpc_EUes.sarc.zs", 10397193), ("TalkObj_EUes.sarc.zs", 73820), ("TalkSNpc_EUes.sarc.zs", 1457837), ("TalkSys_EUes.sarc.zs", 193263), ("Tutorials_EUes.sarc.zs", 99148)],
    "USes": [("Dialog_USes.sarc.zs", 66732), ("LayoutMsg_USes.sarc.zs", 62844), ("Mail_USes.sarc.zs", 664219), ("String_USes.sarc.zs", 945825), ("System_USes.sarc.zs", 161055), ("TalkFtr_USes.sarc.zs", 9820), ("TalkNNpc_USes.sarc.zs", 10101187), ("TalkObj_USes.sarc.zs", 73868), ("TalkSNpc_USes.sarc.zs", 1455293), ("TalkSys_USes.sarc.zs", 185647), ("Tutorials_USes.sarc.zs", 100044)],
    "EUit": [("Dialog_EUit.sarc.zs", 68748), ("LayoutMsg_EUit.sarc.zs", 63916), ("Mail_EUit.sarc.zs", 723883), ("String_EUit.sarc.zs", 956913), ("System_EUit.sarc.zs", 164191), ("TalkFtr_EUit.sarc.zs", 9260), ("TalkNNpc_EUit.sarc.zs", 10267750), ("TalkObj_EUit.sarc.zs", 76476), ("TalkSNpc_EUit.sarc.zs", 1493517), ("TalkSys_EUit.sarc.zs", 197711), ("Tutorials_EUit.sarc.zs", 109916)],
    "EUnl": [("Dialog_EUnl.sarc.zs", 66460), ("LayoutMsg_EUnl.sarc.zs", 63372), ("Mail_EUnl.sarc.zs", 709195), ("String_EUnl.sarc.zs", 920801), ("System_EUnl.sarc.zs", 158815), ("TalkFtr_EUnl.sarc.zs", 9596), ("TalkNNpc_EUnl.sarc.zs", 10208803), ("TalkObj_EUnl.sarc.zs", 74844), ("TalkSNpc_EUnl.sarc.zs", 1489709), ("TalkSys_EUnl.sarc.zs", 198223), ("Tutorials_EUnl.sarc.zs", 107164)],
    "EUfr": [("Dialog_EUfr.sarc.zs", 70540), ("LayoutMsg_EUfr.sarc.zs", 64988), ("Mail_EUfr.sarc.zs", 729371), ("String_EUfr.sarc.zs", 943201), ("System_EUfr.sarc.zs", 165583), ("TalkFtr_EUfr.sarc.zs", 10556), ("TalkNNpc_EUfr.sarc.zs", 10786866), ("TalkObj_EUfr.sarc.zs", 80156), ("TalkSNpc_EUfr.sarc.zs", 1595424), ("TalkSys_EUfr.sarc.zs", 214287), ("Tutorials_EUfr.sarc.zs", 114460)],
    "USfr": [("Dialog_USfr.sarc.zs", 70540), ("LayoutMsg_USfr.sarc.zs", 64476), ("Mail_USfr.sarc.zs", 720923), ("String_USfr.sarc.zs", 940641), ("System_USfr.sarc.zs", 165327), ("TalkFtr_USfr.sarc.zs", 10540), ("TalkNNpc_USfr.sarc.zs", 10679839), ("TalkObj_USfr.sarc.zs", 79564), ("TalkSNpc_USfr.sarc.zs", 1584096), ("TalkSys_USfr.sarc.zs", 212607), ("Tutorials_USfr.sarc.zs", 113244)],
    "EUde": [("Dialog_EUde.sarc.zs", 65436), ("LayoutMsg_EUde.sarc.zs", 64428), ("Mail_EUde.sarc.zs", 710891), ("String_EUde.sarc.zs", 986097), ("System_EUde.sarc.zs", 162943), ("TalkFtr_EUde.sarc.zs", 10140), ("TalkNNpc_EUde.sarc.zs", 10770978), ("TalkObj_EUde.sarc.zs", 76668), ("TalkSNpc_EUde.sarc.zs", 1599488), ("TalkSys_EUde.sarc.zs", 202479), ("Tutorials_EUde.sarc.zs", 110924)],
}

# Safety floors in KiB (mirrors heap_replay.c safety_floor_kib)
SAFETY_FLOORS_KIB: Dict[str, int] = {
    "AppStaticHeap":   128,
    "MsgARes":         256,
    "ResMgr_CompWeak": 256,
    "UIStageHeap":     256,
    "ForXLinkAsset":    64,
    "XLink::Objects":   32,
    "CharAnimArena":    64,
}

# Wave W5.1 resource spill polarity & tail-fallback reserves (mirrors runtime/core/loader.c)
CW_AMBIENT_RESERVE_BYTES             = 2048 << 10   # 2.00 MiB vs ambient Insect/FishShadow
CW_UI_ICON_RESERVE_BYTES             = 1536 << 10   # 1.50 MiB vs UIIconResMgr icon floods
CW_XLINK_RESERVE_BYTES               = 0            # 0 B: critical .bars always spill to CompWeak
XLINK_TAIL_MIN_FREE_BYTES            = 3584 << 10   # 3.50 MiB Step 4b ResUnitMgr -> ForXLinkAsset floor
UI_STAGE_ICON_MIN_FREE_BYTES         = 2304 << 10   # 2.25 MiB Step 2.5 & 4e UIIconResMgr -> UIStageHeap floor
STATIC_TAIL_MIN_FREE_BYTES           = 256 << 10    # 256 KiB Step 4c StaticResUnitMgr floor
LAYOUT_TAIL_MIN_FREE_BYTES           = 256 << 10    # 256 KiB Step 4d AresMemoryMgrLayout floor
SWKB_TAIL_MIN_FREE_BYTES             = 256 << 10    # 256 KiB Step 4d-bis AresMemoryMgrSwkb floor
SOUND_RESOURCE_MIN_FREE_BYTES        = 512 << 10    # 512 KiB Step 4f ForXLinkAsset -> SoundResource floor
BARS_STATIC_LAST_RESORT_MAX_BYTES    = 640 << 10    # 640 KiB Step 4f last-resort .bars -> StaticResUnitMgr cap
BARS_STATIC_LAST_RESORT_MIN_FREE_B   = 512 << 10    # 512 KiB Step 4f last-resort .bars -> StaticResUnitMgr floor


# ----------------------------------------------------------------------------
# Build & Cache C Simulator
# ----------------------------------------------------------------------------

def ensure_simulator_built(force_rebuild: bool = False) -> Tuple[Path, bool]:
    """Auto-build tools/sim/heap_replay.c -> build/sim/heap_replay if missing or stale."""
    if not SIM_SRC.exists():
        raise FileNotFoundError(f"Missing simulator source: {SIM_SRC}")
    need_build = force_rebuild or not SIM_BIN.exists()
    if not need_build:
        need_build = SIM_SRC.stat().st_mtime > SIM_BIN.stat().st_mtime
    if need_build:
        SIM_BIN.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            str(SIM_SRC), "-o", str(SIM_BIN),
        ]
        subprocess.run(cmd, check=True)
        return SIM_BIN, True
    return SIM_BIN, False


# ----------------------------------------------------------------------------
# RomFS Index Reader (WRFX v1 / v2 -> exact Message/*_<region>.sarc.zs sizes)
# ----------------------------------------------------------------------------

def find_romfs_index(explicit: Optional[Path] = None) -> Optional[Path]:
    if explicit is not None:
        return explicit if explicit.exists() else None
    candidates = [
        PROJECT_ROOT / "build" / "title" / "content" / "romfs_index.bin",
        PROJECT_ROOT / "build" / "romfs_pak" / "romfs_index.bin",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def load_message_sizes(index_path: Optional[Path]) -> Tuple[Dict[str, List[Tuple[str, int]]], str]:
    """Read exact Message/*_<region>.sarc.zs sizes from WRFX romfs_index.bin (or fallback)."""
    if index_path is None or not index_path.exists():
        return FALLBACK_MSG_FILES, "embedded-fallback"
    try:
        with open(index_path, "rb") as f:
            wrfx_hdr = f.read(48)
            if len(wrfx_hdr) < 48 or wrfx_hdr[:4] != b"WRFX":
                return FALLBACK_MSG_FILES, "embedded-fallback (bad magic)"
            _magic, _ver, _nfiles, _tables_off, tables_sz, _tot, _extra, _pad = struct.unpack(">4sIIQQQIQ", wrfx_hdr)
            rom_hdr = f.read(0x200)
            (_hsz, dhash_o, _dhash_s, dmeta_o, dmeta_s,
             _fhash_o, _fhash_s, fmeta_o, fmeta_s, _data_o) = struct.unpack_from("<10Q", rom_hdr, 0)
            base_off = 48 + 0x200
            f.seek(base_off + (dmeta_o - dhash_o))
            dmeta = f.read(dmeta_s)
            f.seek(base_off + (fmeta_o - dhash_o))
            fmeta = f.read(fmeta_s)

        ROMFS_EMPTY = 0xFFFFFFFF
        # Root dir is at offset 0; walk its immediate child dirs to locate "Message"
        _, _, cdir, _, _, _ = struct.unpack_from("<6I", dmeta, 0)
        msg_cfile = ROMFS_EMPTY
        cur = cdir
        while cur != ROMFS_EMPTY:
            _, sib, _, cfile, _, nlen = struct.unpack_from("<6I", dmeta, cur)
            dname = dmeta[cur + 0x18 : cur + 0x18 + nlen].decode("utf-8", "replace")
            if dname == "Message":
                msg_cfile = cfile
                break
            cur = sib

        if msg_cfile == ROMFS_EMPTY:
            return FALLBACK_MSG_FILES, "embedded-fallback (no Message dir)"

        by_region: Dict[str, List[Tuple[str, int]]] = {}
        fo = msg_cfile
        while fo != ROMFS_EMPTY:
            _, fsib, _, fsz, _, fnlen = struct.unpack_from("<IIQQII", fmeta, fo)
            fname = fmeta[fo + 0x20 : fo + 0x20 + fnlen].decode("utf-8", "replace")
            if fname.endswith(".sarc.zs") and "_" in fname:
                region = fname.rsplit("_", 1)[1].split(".", 1)[0]
                by_region.setdefault(region, []).append((fname, fsz))
            fo = fsib

        if len(by_region) >= 14:
            return by_region, str(index_path)
    except Exception:
        pass
    return FALLBACK_MSG_FILES, "embedded-fallback"


# ----------------------------------------------------------------------------
# Exact Retail Budget Formula (mirrors loader.c:660-706, 2122-2156, 2698-2726)
# ----------------------------------------------------------------------------

def compute_retail_budgets(lang: str, cothers_mib: int) -> Dict[str, int]:
    """Compute exact retail Wii U heap byte budgets for (lang, cOthers_MiB) from specs/memory_budget.toml."""
    _region, lang_extra = LANG_MAP[lang]
    part = BUDGET_SPEC["partitions"]
    part_ret = part["retail"]
    rp = BUDGET_SPEC["resource_pools"]
    uh = BUDGET_SPEC["ui_heap"]
    mh = BUDGET_SPEC["msg_heap"]
    sub = BUDGET_SPEC["subheaps"]

    cothers = cothers_mib << 20
    app_static = cothers - int(sub["app_static_reserve_retail"])  # loader.c:2124

    res_unit = int(rp["res_unit_mgr_base_retail"]) - lang_extra   # loader.c:671
    static_res = int(rp["static_res_unit_mgr_retail"])            # loader.c:672
    ui_icon = int(rp["ui_icon_res_mgr_retail"])                   # loader.c:673

    # Exact shortfall cascade (loader.c:677-698)
    ideal_cothers = int(part["cothers_ideal_retail"])
    if cothers < ideal_cothers:
        sf = ideal_cothers - cothers
        r_min = int(rp["res_unit_mgr_min_retail"])
        r_cut = max(0, res_unit - r_min)
        if r_cut > sf:
            r_cut = sf
        res_unit -= r_cut
        sf -= r_cut
        if sf > 0:
            s_min = int(rp["static_res_unit_mgr_min_retail"])
            s_cut = max(0, static_res - s_min)
            if s_cut > sf:
                s_cut = sf
            static_res -= s_cut
            sf -= s_cut
        if sf > 0:
            u_min = int(rp["ui_icon_res_mgr_min_retail"])
            u_cut = max(0, ui_icon - u_min)
            if u_cut > sf:
                u_cut = sf
            ui_icon -= u_cut

    msg_heap = int(mh["base_retail_bytes"]) + lang_extra          # loader.c:2706
    msg_text = int(mh["text_res_base_bytes"]) + lang_extra        # loader.c:2720
    ui_heap = int(uh["retail_bytes"])                             # loader.c:2135
    for_xlink = int(sub["for_xlink_asset_retail"])                # loader.c:2692
    sound_resource = max(0, int(part_ret["cSnd"]) - for_xlink)    # 4.00 MiB SoundResource headroom inside cSnd
    # Exact retail child usable sizes derived from specs/memory_budget.toml partitions
    # minus fixed sead/parent ExpHeap overhead (191 KiB in cRes, 518 KiB in cScene).
    comp_weak = max(0, int(part_ret["cRes"]) - int(sub["res_mgr_static_retail"]) - (191 << 10))
    scene = max(0, int(part_ret["cScene"]) - (518 << 10))
    xlink_obj = int(sub["xlink_objects_retail"])                  # loader.c:2441

    return {
        "cOthers": cothers,
        "AppStaticHeap": app_static,
        "ResUnitMgr": res_unit,
        "StaticResUnitMgr": static_res,
        "UIIconResMgr": ui_icon,
        "UIHeap": ui_heap,
        "MsgHeap": msg_heap,
        "MsgHeapTextRes": msg_text,
        "ForXLinkAsset": for_xlink,
        "SoundResource": sound_resource,
        "ResMgr_CompWeak": comp_weak,
        "Scene": scene,
        "XLink::Objects": xlink_obj,
        "lang_extra": lang_extra,
    }


# ----------------------------------------------------------------------------
# Log Extraction (--from-log)
# ----------------------------------------------------------------------------

RE_LANG = re.compile(r"\[lang\].*desired=([A-Za-z0-9-]+)")
RE_STAGE = re.compile(r"TargetStage='([^']+)'")
RE_WM_HDR = re.compile(r"===\s*\[heap-watermark\]")
RE_WM_ROW = re.compile(
    r"\[wm\]\s+(\S+)\s+@0x([0-9a-fA-F]+)\s+total=\s*(\d+)K\s+used=\s*(\d+)K\s+free=\s*(\d+)K\s+maxAlloc=\s*(\d+)K"
)
RE_TRY_CREATE = re.compile(
    r"ExpHeap::tryCreate\('([^']+)',\s*([0-9.]+)\s*MiB,\s*parent=0x([0-9a-fA-F]+),\s*lr=0x([0-9a-fA-F]+)\)"
)
RE_RES_SPILL = re.compile(
    r"ResUnit spill #\d+\s+'([^']+)'\s+\((\d+)K,\s*total=([0-9.]+)M"
)
RE_ACTOR_SPILL = re.compile(
    r"ActorAlloc spill #\d+\s+\(active=(\d+)\s+freed=(\d+)\s+total=([0-9.]+)M\s*->\s*(\S+)\)"
)
RE_COMPWEAK_NOVICTIM = re.compile(r"CompWeak no-victim")
RE_COMPWEAK_VICTIM = re.compile(r"CompWeak victim-evict")
RE_SCENE_CREATED = re.compile(r"\[bot-scene\] Scene #(\d+) created")


@dataclass
class HeapWM:
    total_kib: int
    used_kib: int
    free_kib: int
    maxalloc_kib: int


@dataclass
class StageSnapshot:
    index: int
    stage: str
    new_scene: bool
    compweak_exhausted_weak: bool = False
    heaps: Dict[str, HeapWM] = field(default_factory=dict)
    creates_by_parent: Dict[str, List[Tuple[str, int]]] = field(default_factory=dict)
    res_spills: List[Tuple[str, int]] = field(default_factory=list)
    actor_spill_uistage_mib: float = 0.0
    actor_spill_scene_mib: float = 0.0


@dataclass
class ParsedLog:
    path: Path
    label: str
    baseline_lang: str
    snapshots: List[StageSnapshot]
    total_creates: int
    total_res_spills: int
    total_actor_spills: int


def parse_acnh_log(log_path: Path) -> ParsedLog:
    """Single-pass extraction of [wm], ExpHeap::tryCreate, ResUnit spill, ActorAlloc spill."""
    baseline_lang = "ru"
    cur_stage = "BOOT"
    scene_dirty = False
    addr_to_name: Dict[str, str] = {}

    pending_creates: List[Tuple[str, int, str]] = []  # (name, bytes, parent_hex)
    pending_spills: List[Tuple[str, int]] = []        # (name, bytes)
    pending_actor_uistage_mib = 0.0
    pending_actor_scene_mib = 0.0
    pending_cw_novictim = False

    snapshots: List[StageSnapshot] = []
    cur_wm: Optional[StageSnapshot] = None

    total_creates = 0
    total_res_spills = 0
    total_actor_spills = 0

    with open(log_path, "r", errors="replace") as f:
        for line in f:
            if "[wm] " in line:
                m = RE_WM_ROW.search(line)
                if m and cur_wm is not None:
                    nm = m.group(1)
                    addr = m.group(2).lower()
                    tot = int(m.group(3))
                    used = int(m.group(4))
                    free = int(m.group(5))
                    maxa = int(m.group(6))
                    if nm == "ResMgr_CompWeak" and tot == 12288:
                        nm = "CharAnimArena"
                    addr_to_name[addr] = nm
                    cur_wm.heaps[nm] = HeapWM(tot, used, free, maxa)
                continue

            if "[heap-watermark]" in line and RE_WM_HDR.search(line):
                cur_wm = StageSnapshot(
                    index=len(snapshots),
                    stage=cur_stage,
                    new_scene=scene_dirty,
                    compweak_exhausted_weak=pending_cw_novictim,
                    res_spills=pending_spills,
                    actor_spill_uistage_mib=pending_actor_uistage_mib,
                    actor_spill_scene_mib=pending_actor_scene_mib,
                )
                # Resolve creates against known addresses later too
                for cnm, cbytes, phex in pending_creates:
                    cur_wm.creates_by_parent.setdefault(phex, []).append((cnm, cbytes))
                snapshots.append(cur_wm)
                pending_creates = []
                pending_spills = []
                pending_actor_uistage_mib = 0.0
                pending_actor_scene_mib = 0.0
                pending_cw_novictim = False
                scene_dirty = False
                continue

            if "[lang]" in line:
                m = RE_LANG.search(line)
                if m and m.group(1) in LANG_MAP:
                    baseline_lang = m.group(1)
            elif "TargetStage=" in line:
                m = RE_STAGE.search(line)
                if m:
                    cur_stage = m.group(1)
            elif "[bot-scene]" in line and RE_SCENE_CREATED.search(line):
                scene_dirty = True
            elif "ExpHeap::tryCreate(" in line:
                m = RE_TRY_CREATE.search(line)
                if m:
                    total_creates += 1
                    sz_bytes = int(round(float(m.group(2)) * 1048576.0))
                    pending_creates.append((m.group(1), sz_bytes, m.group(3).lower()))
            elif "ResUnit spill #" in line:
                m = RE_RES_SPILL.search(line)
                if m:
                    total_res_spills += 1
                    pending_spills.append((m.group(1), int(m.group(2)) << 10))
            elif "ActorAlloc spill #" in line:
                m = RE_ACTOR_SPILL.search(line)
                if m:
                    total_actor_spills += 1
                    mb = float(m.group(3))
                    dst = m.group(4)
                    if dst == "UIStageHeap":
                        pending_actor_uistage_mib = max(pending_actor_uistage_mib, mb)
                    else:
                        pending_actor_scene_mib = max(pending_actor_scene_mib, mb)
            elif "CompWeak no-victim" in line or "CompWeak victim-evict" in line:
                pending_cw_novictim = True

    # Resolve parent hex addresses in creates_by_parent -> heap names
    for snap in snapshots:
        resolved: Dict[str, List[Tuple[str, int]]] = {}
        for phex, items in snap.creates_by_parent.items():
            pnm = addr_to_name.get(phex, phex)
            resolved.setdefault(pnm, []).extend(items)
        snap.creates_by_parent = resolved

    label = log_path.parent.name if log_path.name == "acnh_wiiu.log" else log_path.stem
    return ParsedLog(
        path=log_path,
        label=label,
        baseline_lang=baseline_lang,
        snapshots=snapshots,
        total_creates=total_creates,
        total_res_spills=total_res_spills,
        total_actor_spills=total_actor_spills,
    )


# ----------------------------------------------------------------------------
# Event Stream Builder (Log -> HTRC Binary Stream for a Scenario)
# ----------------------------------------------------------------------------

def pack_name(s: str) -> bytes:
    b = s.encode("utf-8", "replace")[:47]
    return b + b"\x00" * (48 - len(b))


def pack_event(op: int, obj_id: int = 0, parent_id: int = 0, size: int = 0,
               align: int = 8, dir_: int = 0, flags: int = 0, name: str = "") -> bytes:
    return EV_STRUCT.pack(op, dir_, flags, align, obj_id, parent_id, size, pack_name(name))


def emit_pool_demand(out: List[bytes], next_id: List[int], heap_id: int,
                     target_bytes: int, logged_items: List[Tuple[str, int]],
                     chunk_bytes: int, flags: int, default_name: str,
                     skip_names: Optional[set] = None) -> None:
    """Emit realistic allocations summing to target_bytes (using real logged sizes + chunks)."""
    if target_bytes <= 0:
        return
    rem = target_bytes
    seen_budget = 0
    for nm, sz in logged_items:
        if skip_names and nm in skip_names:
            continue
        if sz < 4096 or sz > rem:
            continue
        # Reserve 0x20 MemBlock overhead per block so total consumed matches target_bytes
        payload = max(8, sz - 0x20)
        if payload + 0x20 > rem:
            continue
        oid = next_id[0]
        next_id[0] += 1
        out.append(pack_event(OP_ALLOC, oid, heap_id, payload, 8, 0, flags, nm))
        rem -= (payload + 0x20)
        seen_budget += (payload + 0x20)
        if rem < 4096:
            break

    while rem >= 0x40:
        step = min(chunk_bytes, rem)
        payload = max(8, step - 0x20)
        if payload + 0x20 > rem:
            payload = max(8, rem - 0x20)
        oid = next_id[0]
        next_id[0] += 1
        out.append(pack_event(OP_ALLOC, oid, heap_id, payload, 8, 0, flags, default_name))
        rem -= (payload + 0x20)


def build_scenario_stream_from_log(
    parsed: ParsedLog,
    lang: str,
    cothers_mib: int,
    msg_sizes: Dict[str, List[Tuple[str, int]]],
) -> bytes:
    """Synthesize a faithful HTRC v1 binary event stream for (parsed_log, lang, cothers_mib)."""
    budgets = compute_retail_budgets(lang, cothers_mib)
    base_budgets = compute_retail_budgets(parsed.baseline_lang, AROMA_TIERS_MIB[0])
    region, _lang_extra = LANG_MAP[lang]

    # Calibrate static AppStaticHeap & MsgHeap overheads from the first watermark
    first_wm = parsed.snapshots[0] if parsed.snapshots else None

    # Fixed heap IDs
    ID_COTHERS = 1
    ID_APP_STATIC = 2
    ID_UI_HEAP = 3
    ID_UI_STAGE = 4
    ID_MSG_HEAP = 5
    ID_MSG_TEXT = 6
    ID_MSG_ARES = 7
    ID_RES_UNIT = 8
    ID_STATIC_RES = 9
    ID_UI_ICON = 10
    ID_COMP_WEAK = 11
    ID_FOR_XLINK = 12
    ID_SCENE = 13
    ID_XLINK_OBJ = 14

    ev: List[bytes] = []
    next_id = [1000]

    def alloc_id() -> int:
        v = next_id[0]
        next_id[0] += 1
        return v

    # 1. Create root containers & retail heap hierarchy
    cothers_sz = budgets["cOthers"]
    app_static_sz = budgets["AppStaticHeap"]
    comp_weak_sz = (first_wm.heaps["ResMgr_CompWeak"].total_kib << 10) if (first_wm and "ResMgr_CompWeak" in first_wm.heaps) else budgets["ResMgr_CompWeak"]
    for_xlink_sz = (first_wm.heaps["ForXLinkAsset"].total_kib << 10) if (first_wm and "ForXLinkAsset" in first_wm.heaps) else budgets["ForXLinkAsset"]
    scene_sz = (first_wm.heaps["Scene"].total_kib << 10) if (first_wm and "Scene" in first_wm.heaps) else budgets["Scene"]
    xlink_obj_sz = (first_wm.heaps["XLink::Objects"].total_kib << 10) if (first_wm and "XLink::Objects" in first_wm.heaps) else budgets["XLink::Objects"]

    ev.append(pack_event(OP_HEAP_CREATE, ID_COTHERS, 0, cothers_sz + 0x2000, 8, 0, 0, "cOthers"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_APP_STATIC, ID_COTHERS, app_static_sz, 8, 0, 0, "AppStaticHeap"))

    # Fixed non-variable AppStaticHeap children (Save 55.5M + Effect 32.37M + Shader 21.75M + Sound 16.5M + ...)
    if first_wm and "AppStaticHeap" in first_wm.heaps:
        base_app_used = first_wm.heaps["AppStaticHeap"].used_kib << 10
    else:
        base_app_used = 319135 << 10
    base_5_pools = (
        base_budgets["UIHeap"]
        + base_budgets["MsgHeap"]
        + base_budgets["ResUnitMgr"]
        + base_budgets["StaticResUnitMgr"]
        + base_budgets["UIIconResMgr"]
    )
    # Subtract 5 child MemBlock headers (5*0x20) + this fixed block header (0x20) + AppStaticHeap ExpHeap hdr (0x108)
    fixed_appstatic = max(0, base_app_used - base_5_pools - 6 * 0x20 - 0x108)
    ev.append(pack_event(OP_ALLOC, alloc_id(), ID_APP_STATIC, fixed_appstatic, 8, 0, 0, "AppStaticFixed"))

    # Create the 5 managed children inside AppStaticHeap
    ev.append(pack_event(OP_HEAP_CREATE, ID_UI_HEAP, ID_APP_STATIC, budgets["UIHeap"], 8, 0, 0, "UIHeap"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_MSG_HEAP, ID_APP_STATIC, budgets["MsgHeap"], 8, 0, 0, "MsgHeap"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_RES_UNIT, ID_APP_STATIC, budgets["ResUnitMgr"], 8, 0, 0, "ResUnitMgr"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_STATIC_RES, ID_APP_STATIC, budgets["StaticResUnitMgr"], 8, 0, 0, "StaticResUnitMgr"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_UI_ICON, ID_APP_STATIC, budgets["UIIconResMgr"], 8, 0, 0, "UIIconResMgr"))

    # Inside UIHeap: static UI children (51.75 MiB) + auto-max UIStageHeap (14.50 MiB = 14847 KiB)
    uistage_target = 14847 << 10
    for snap in parsed.snapshots:
        if "UIStageHeap" in snap.heaps:
            uistage_target = snap.heaps["UIStageHeap"].total_kib << 10
            break
    ui_static_bytes = max(0, budgets["UIHeap"] - uistage_target - 0x108 - 2 * 0x20)
    ev.append(pack_event(OP_ALLOC, alloc_id(), ID_UI_HEAP, ui_static_bytes, 8, 0, 0, "UIStaticSubHeaps"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_UI_STAGE, ID_UI_HEAP, 0, 8, 0, 0, "UIStageHeap"))

    # Inside MsgHeap: MsgHeapSys + MsgHeapVoiceRes + overhead (leaves exact ~11 KiB free) + MsgHeapTextRes -> MsgARes
    if first_wm and "MsgHeap" in first_wm.heaps and "MsgHeapTextRes" in first_wm.heaps:
        msg_non_text = (first_wm.heaps["MsgHeap"].used_kib - first_wm.heaps["MsgHeapTextRes"].total_kib) << 10
    else:
        msg_non_text = (15860 - 13696) << 10
    msg_non_text = max(0, msg_non_text - 0x108 - 2 * 0x20)
    ev.append(pack_event(OP_ALLOC, alloc_id(), ID_MSG_HEAP, msg_non_text, 8, 0, 0, "MsgHeapSys+Voice"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_MSG_TEXT, ID_MSG_HEAP, budgets["MsgHeapTextRes"], 8, 0, 0, "MsgHeapTextRes"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_MSG_ARES, ID_MSG_TEXT, 0, 8, 0, 0, "MsgARes"))

    # Load exact 11 Message/*_<region>.sarc files for this language into MsgARes!
    lang_msg_files = msg_sizes.get(region, FALLBACK_MSG_FILES[region])
    for fname, fsz in lang_msg_files:
        # Each SARC file lives in its own ares sub-ExpHeap (+0x108 ExpHeap header inside the allocation)
        ev.append(pack_event(OP_ALLOC, alloc_id(), ID_MSG_ARES, fsz + 0x108, 8, 0, 0, f"Message/{fname}"))

    # Create independent retail heaps (cRes/ResMgr_CompWeak, cSnd/ForXLinkAsset, cScene/Scene, XLink::Objects)
    ev.append(pack_event(OP_HEAP_CREATE, ID_COMP_WEAK, 0, comp_weak_sz, 8, 0, EV_FLAG_EAGER_CHARANIM, "ResMgr_CompWeak"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_FOR_XLINK, 0, for_xlink_sz, 8, 0, 0, "ForXLinkAsset"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_SCENE, 0, scene_sz, 8, 0, 0, "Scene"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_XLINK_OBJ, 0, xlink_obj_sz, 8, 0, 0, "XLink::Objects"))

    # 2. Replay each observed [wm] stage snapshot in chronological order
    skip_char_anim = {"Model/CharactorAnimation.Nin_NX_NVN"}
    for snap in parsed.snapshots:
        st_flags = STAGE_FLAG_SCENE_BOUNDARY if snap.new_scene else 0
        ev.append(pack_event(OP_STAGE, 0, 0, 0, 8, 0, st_flags, snap.stage))

        # Reset dynamic per-stage pools to cleanly materialize this watermark's exact live demand
        for hid in (ID_SCENE, ID_UI_STAGE, ID_XLINK_OBJ, ID_RES_UNIT, ID_STATIC_RES,
                    ID_UI_ICON, ID_FOR_XLINK, ID_COMP_WEAK):
            ev.append(pack_event(OP_RESET_HEAP, hid, 0, 0, 8, 0, 0, ""))

        h_static = snap.heaps.get("StaticResUnitMgr")
        h_res = snap.heaps.get("ResUnitMgr")
        h_icon = snap.heaps.get("UIIconResMgr")
        h_xlink_a = snap.heaps.get("ForXLinkAsset")
        h_cw = snap.heaps.get("ResMgr_CompWeak")
        h_ca = snap.heaps.get("CharAnimArena")
        h_scene = snap.heaps.get("Scene")
        h_uistage = snap.heaps.get("UIStageHeap")
        h_xlo = snap.heaps.get("XLink::Objects")

        # 2a. Evictable weak caches in ResMgr_CompWeak (only on stages where weak cache wasn't exhausted)
        cw_extra_kib = max(0, (h_cw.used_kib - 12288)) if h_cw else 0
        cw_live_spill_kib = cw_extra_kib
        if not snap.compweak_exhausted_weak and cw_extra_kib > 0 and snap.index <= 2:
            # Early stages (BOOT / cDeparture) still hold weak Shader/Effect/Sound cache in CompWeak
            weak_kib = min(cw_extra_kib, 4096)
            cw_live_spill_kib = cw_extra_kib - weak_kib
            emit_pool_demand(
                ev, next_id, ID_COMP_WEAK, weak_kib << 10, [],
                512 << 10, EV_FLAG_WEAK_EVICTABLE, "Effect/WeakCache.ptcl",
            )

        # 2b. StaticResUnitMgr live models (fits at 312M; overflows into CompWeak at 300M!)
        if h_static and h_static.used_kib > 0:
            emit_pool_demand(
                ev, next_id, ID_STATIC_RES, h_static.used_kib << 10,
                snap.creates_by_parent.get("StaticResUnitMgr", []),
                384 << 10, EV_FLAG_ALLOW_SPILL | EV_FLAG_ARES_LRU,
                "Model/StaticResChunk.Nin_NX_NVN", skip_names=skip_char_anim,
            )

        # 2c. CharactorAnimation (11.89 MiB -> spills cleanly into reserved 12 MiB CharAnimArena tail!)
        if h_ca and h_ca.used_kib > 0:
            ev.append(pack_event(
                OP_ALLOC, alloc_id(), ID_STATIC_RES, (h_ca.used_kib << 10) - 0x20, 8, 0,
                EV_FLAG_ALLOW_SPILL, "Model/CharactorAnimation.Nin_NX_NVN",
            ))

        # 2d. ResUnitMgr live models (fits at 312M/EN/RU/CJK; overflows by lang_extra + Aroma shortfall!)
        if h_res and h_res.used_kib > 0:
            emit_pool_demand(
                ev, next_id, ID_RES_UNIT, h_res.used_kib << 10,
                snap.creates_by_parent.get("ResUnitMgr", []),
                256 << 10, EV_FLAG_ALLOW_SPILL | EV_FLAG_ARES_LRU,
                "Model/ResUnitChunk.Nin_NX_NVN", skip_names=skip_char_anim,
            )

        # 2e. ForXLinkAsset live .bars banks (before ResUnit spills so tail fallback sees real free space!)
        if h_xlink_a and h_xlink_a.used_kib > 0:
            emit_pool_demand(
                ev, next_id, ID_FOR_XLINK, h_xlink_a.used_kib << 10,
                snap.creates_by_parent.get("ForXLinkAsset", []),
                512 << 10, EV_FLAG_ALLOW_SPILL | EV_FLAG_ARES_LRU,
                "Sound/Resource/BankChunk.bars",
            )

        # 2f. UIIconResMgr live icons
        if h_icon and h_icon.used_kib > 0:
            emit_pool_demand(
                ev, next_id, ID_UI_ICON, h_icon.used_kib << 10,
                [], 64 << 10, EV_FLAG_ALLOW_SPILL | EV_FLAG_ARES_LRU,
                "Model/Layout_IconChunk.Nin_NX_NVN",
            )

        # 2g. Baseline spilled models/assets already resident in ResMgr_CompWeak
        # Route through ResUnitMgr with EV_FLAG_ALLOW_SPILL so they obey the exact retail spill cascade
        # (and naturally share CompWeak with any additional lang_extra / Aroma shortfall spills!).
        if cw_live_spill_kib > 0:
            spill_items = [
                (nm, sz) for nm, sz in snap.res_spills
                if nm != "Model/CharactorAnimation.Nin_NX_NVN"
            ]
            # Place directly into CompWeak for baseline spilled models that overflowed Static/ResUnit
            # (or via ResUnitMgr when ResUnitMgr is already full; routing via CompWeak avoids double-packing
            # into ResUnitMgr's 500K fragmented tail holes that couldn't hold them in real life!).
            emit_pool_demand(
                ev, next_id, ID_COMP_WEAK, cw_live_spill_kib << 10,
                spill_items, 256 << 10, EV_FLAG_ALLOW_SPILL,
                "Model/SpilledModel.Nin_NX_NVN", skip_names=skip_char_anim,
            )

        # 2h. Scene + ActorAlloc spill -> UIStageHeap
        if h_scene and h_scene.used_kib > 0:
            # Cap direct Scene fill to actual Scene usable capacity; overflow spills into UIStageHeap
            scene_usable = max(0, scene_sz - 0x108 - 0x40)
            direct_scene = min(h_scene.used_kib << 10, scene_usable)
            emit_pool_demand(
                ev, next_id, ID_SCENE, direct_scene,
                [], 1024 << 10, EV_FLAG_ACTOR_SPILL, "SceneChunk",
            )

        if h_uistage and h_uistage.used_kib > 0:
            uistage_demand = h_uistage.used_kib << 10
            if h_scene and h_scene.free_kib == 0 and snap.actor_spill_uistage_mib > 0.0:
                # Route actor spill portion through Scene so C simulator exercises Scene->UIStageHeap spill!
                spill_bytes = min(uistage_demand, int(snap.actor_spill_uistage_mib * 1048576.0))
                native_ui = uistage_demand - spill_bytes
                if native_ui > 0:
                    emit_pool_demand(ev, next_id, ID_UI_STAGE, native_ui, [], 256 << 10, 0, "StageUI")
                if spill_bytes > 0:
                    emit_pool_demand(ev, next_id, ID_SCENE, spill_bytes, [], 256 << 10, EV_FLAG_ACTOR_SPILL, "ActorSpill")
            else:
                emit_pool_demand(ev, next_id, ID_UI_STAGE, uistage_demand, [], 256 << 10, 0, "StageUI")

        # 2i. XLink::Objects live demand (24 KiB burst-capped chunks)
        if h_xlo and h_xlo.used_kib > 0:
            emit_pool_demand(
                ev, next_id, ID_XLINK_OBJ, h_xlo.used_kib << 10,
                [], 24 << 10, 0, "FieldOutsideObject",
            )

        # Record watermark snapshot for this stage
        ev.append(pack_event(OP_STAGE, 0, 0, 0, 8, 0, STAGE_FLAG_SNAPSHOT, snap.stage))

    hdr = HDR_STRUCT.pack(HEAP_TRACE_MAGIC, HEAP_TRACE_VER, 0, len(ev))
    return hdr + b"".join(ev)


# ----------------------------------------------------------------------------
# Binary Trace Perturbation (--trace <acnh_heap_trace.bin>)
# ----------------------------------------------------------------------------

def load_binary_trace(trace_path: Path) -> Tuple[int, List[Tuple]]:
    raw = trace_path.read_bytes()
    if len(raw) < HDR_STRUCT.size:
        raise ValueError(f"Trace too small: {trace_path}")
    magic, ver, flags, count = HDR_STRUCT.unpack_from(raw, 0)
    if magic != HEAP_TRACE_MAGIC or ver != HEAP_TRACE_VER:
        raise ValueError(f"Invalid HTRC header in {trace_path}: magic=0x{magic:08x} ver={ver}")
    events: List[Tuple] = []
    off = HDR_STRUCT.size
    n = count if count > 0 else (len(raw) - off) // EV_STRUCT.size
    for _ in range(n):
        if off + EV_STRUCT.size > len(raw):
            break
        events.append(EV_STRUCT.unpack_from(raw, off))
        off += EV_STRUCT.size
    return flags, events


def perturb_binary_trace(
    base_events: List[Tuple],
    lang: str,
    cothers_mib: int,
    msg_sizes: Dict[str, List[Tuple[str, int]]],
) -> bytes:
    """Apply exact (lang, cOthers) budgets and Message/* sizes to an HTRC binary trace."""
    budgets = compute_retail_budgets(lang, cothers_mib)
    region, _ = LANG_MAP[lang]
    reg_files = {fn.split("_", 1)[0]: sz for fn, sz in msg_sizes.get(region, FALLBACK_MSG_FILES[region])}

    out: List[bytes] = []
    for op, dir_, flags, align, oid, pid, size, raw_nm in base_events:
        nm = raw_nm.split(b"\x00", 1)[0].decode("utf-8", "replace")
        new_sz = size
        if op == OP_HEAP_CREATE and nm in budgets:
            if nm == "cOthers":
                new_sz = budgets["cOthers"] + 0x2000
            else:
                new_sz = budgets[nm]
        elif op == OP_ALLOC and nm.startswith("Message/") and "_" in nm:
            prefix = nm[len("Message/"):].split("_", 1)[0]
            if prefix in reg_files:
                new_sz = reg_files[prefix] + 0x108
        out.append(EV_STRUCT.pack(op, dir_, flags, align, oid, pid, new_sz, raw_nm))

    hdr = HDR_STRUCT.pack(HEAP_TRACE_MAGIC, HEAP_TRACE_VER, 0, len(out))
    return hdr + b"".join(out)


# ----------------------------------------------------------------------------
# Batch Execution & Matrix Formatting
# ----------------------------------------------------------------------------

def run_batch(sim_bin: Path, streams: List[bytes]) -> List[dict]:
    """Run all scenario streams through a single heap_replay --batch invocation."""
    payload = b"".join(streams)
    proc = subprocess.run(
        [str(sim_bin), "--batch"],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return json.loads(proc.stdout.decode("utf-8"))


def format_cell(res: dict) -> str:
    """Compact cell showing CompWeak headroom (or OOM count) + status badge."""
    ooms = res["oom_count"]
    heaps = res.get("heaps", {})
    cw = heaps.get("ResMgr_CompWeak", {})
    cw_free = cw.get("min_free_kib", res["min_free_kib"])
    if ooms > 0:
        return f"FAIL OOM({ooms:2d})"
    # Check if any monitored heap violates its safety floor
    worst_warn = None
    for hname, floor_k in SAFETY_FLOORS_KIB.items():
        if hname in heaps and heaps[hname]["min_free_kib"] < floor_k:
            if worst_warn is None or heaps[hname]["min_free_kib"] < worst_warn[1]:
                worst_warn = (hname, heaps[hname]["min_free_kib"])
    if worst_warn is not None:
        return f"WARN {cw_free:4d}K*"
    return f"PASS {cw_free:4d}K "


def print_stage_matrix(label: str, subtitle: str, matrix: Dict[Tuple[str, int], dict]) -> Tuple[int, int, int]:
    """Print crisp 14-language x 4-Aroma-tier headroom matrix and return (pass, warn, fail) counts."""
    print(f"\n=== {label} ({subtitle}) ===")
    t0, t1, t2, t3 = AROMA_TIERS_MIB[0], AROMA_TIERS_MIB[1], AROMA_TIERS_MIB[2], AROMA_TIERS_MIB[3]
    hdr = (
        f"{'Lang':<8} {'Reg':<5} {'+Lang':>6} | "
        f"{'MsgARes':>8} {'AppStat':>8} | "
        f"{f'{t0}M (ideal)':<13} {f'{t1}M (-4M)':<13} {f'{t2}M (-8M)':<13} {f'{t3}M (-12M)':<13}"
    )
    print(hdr)
    print("-" * len(hdr))

    n_pass = n_warn = n_fail = 0
    for lang, reg, extra in LANGUAGES:
        r312 = matrix[(lang, t0)]
        h312 = r312.get("heaps", {})
        msg_free = h312.get("MsgARes", {}).get("min_free_kib", 0)
        app_free = h312.get("AppStaticHeap", {}).get("min_free_kib", 0)
        cells = []
        for tier in AROMA_TIERS_MIB:
            res = matrix[(lang, tier)]
            cell = format_cell(res)
            cells.append(cell)
            if cell.startswith("FAIL"):
                n_fail += 1
            elif cell.startswith("WARN"):
                n_warn += 1
            else:
                n_pass += 1
        print(
            f"{lang:<8} {reg:<5} {extra >> 10:>5d}K | "
            f"{msg_free:>7d}K {app_free:>7d}K | "
            f"{cells[0]:<13} {cells[1]:<13} {cells[2]:<13} {cells[3]:<13}"
        )

    # Worst-case per-heap headroom summary across 312M baseline vs 312M FR/DE vs 308M
    print("-" * len(hdr))
    print(f"Summary ({label}): {n_pass}/56 PASS, {n_warn}/56 WARN (<floor), {n_fail}/56 FAIL (OOM)")

    # Print critical heap breakdown for representative stress corners
    corners = [
        (f"ru@{t0}M (EN/RU/CJK)", ("ru", t0)),
        (f"es@{t0}M (+768K)",     ("es", t0)),
        (f"fr@{t0}M (+1536K)",    ("fr", t0)),
        (f"en-US@{t1}M (-4M)",    ("en-US", t1)),
        (f"fr@{t3}M (-12M)",      ("fr", t3)),
    ]
    print("  Corner heap min_free / min_maxAlloc (KiB):")
    for cname, key in corners:
        r = matrix[key]
        h = r.get("heaps", {})
        parts = []
        for hn, tag in [
            ("AppStaticHeap", "App"),
            ("MsgARes", "Msg"),
            ("ResMgr_CompWeak", "CompW"),
            ("CharAnimArena", "ChAnim"),
            ("UIStageHeap", "UIStg"),
            ("ForXLinkAsset", "XLinkA"),
            ("XLink::Objects", "XLinkO"),
        ]:
            if hn in h:
                parts.append(f"{tag}={h[hn]['min_free_kib']}/{h[hn]['min_maxalloc_kib']}K")
        print(f"    {cname:<20} oom={r['oom_count']:<3d} sp={r['spills']:<4d} ev={r['evicts']:<3d} | " + " ".join(parts))

    return n_pass, n_warn, n_fail


# ----------------------------------------------------------------------------
# Wave W5.1 DIY Icon + Audio .bars Zero-OOM Stress Verification
# ----------------------------------------------------------------------------

class _PoolSim:
    """Minimal exact sead::ExpHeap accounting (+0x128 overhead per sub-heap) for policy checks."""

    def __init__(self, name: str, capacity_bytes: int, initial_used_bytes: int = 0) -> None:
        self.name = name
        self.capacity = capacity_bytes
        self.used = initial_used_bytes
        self.min_free = self.free
        self.blocks: Dict[int, int] = {}

    @property
    def free(self) -> int:
        return max(0, self.capacity - self.used)

    def try_alloc(self, bid: int, req_bytes: int, reserve_bytes: int = 0) -> bool:
        cost = ((req_bytes + SEAD_EXPHEAP_OVERHEAD + 7) & ~7)
        if self.free < reserve_bytes + cost:
            return False
        self.used += cost
        self.blocks[bid] = cost
        if self.free < self.min_free:
            self.min_free = self.free
        return True

    def free_block(self, bid: int) -> bool:
        cost = self.blocks.pop(bid, None)
        if cost is None:
            return False
        self.used = max(0, self.used - cost)
        return True


def _run_w51_policy_sim(use_w51_policy: bool) -> Dict[str, Any]:
    """Simulate tight late-island DIY icon flood (200x 53 KiB) + repeated .bars loads."""
    # Adversarial late-island retail state reproducing the Real Wii U audio-silencing crash:
    #   - UIIconResMgr = 512 KiB (retail)
    #   - UIStageHeap = 14.50 MiB total, 2.00 MiB occupied by StageUI -> 12.50 MiB free
    #   - ResMgr_CompWeak = tight 2.00 MiB free (below old 3.00 MiB k_cw_xlink_reserve!)
    #   - ForXLinkAsset = 30.25 MiB total, packed to only 64 KiB free
    #   - SoundResource = 4.37 MiB (4474 KiB) permanently free inside cSnd
    #   - StaticResUnitMgr = 1.00 MiB free, Layout = 512 KiB free, Swkb = 1.00 MiB free
    pools = {
        "UIIconResMgr":        _PoolSim("UIIconResMgr",        512 << 10, 0),
        "UIStageHeap":         _PoolSim("UIStageHeap",         14848 << 10, 2048 << 10),
        "ResMgr_CompWeak":     _PoolSim("ResMgr_CompWeak",     58944 << 10, (58944 - 2048) << 10),
        "ForXLinkAsset":       _PoolSim("ForXLinkAsset",       30976 << 10, (30976 - 64) << 10),
        "SoundResource":       _PoolSim("SoundResource",       4474 << 10, 0),
        "StaticResUnitMgr":    _PoolSim("StaticResUnitMgr",    32512 << 10, (32512 - 1024) << 10),
        "AresMemoryMgrLayout": _PoolSim("AresMemoryMgrLayout", 2304 << 10, (2304 - 512) << 10),
        "AresMemoryMgrSwkb":   _PoolSim("AresMemoryMgrSwkb",   3072 << 10, (3072 - 1024) << 10),
    }

    # Pre-W5.1 vs W5.1 reserve polarity
    cw_xlink_res = CW_XLINK_RESERVE_BYTES if use_w51_policy else (3072 << 10)
    cw_icon_res = CW_UI_ICON_RESERVE_BYTES if use_w51_policy else 0

    next_bid = 1
    icon_live: List[Tuple[int, str]] = []
    bars_live: List[Tuple[int, str]] = []
    placements: Dict[str, int] = {}
    icon_ooms = 0
    bars_ooms = 0

    def alloc_icon(req: int) -> bool:
        nonlocal next_bid, icon_ooms
        bid = next_bid
        next_bid += 1
        # Primary: UIIconResMgr
        if pools["UIIconResMgr"].try_alloc(bid, req):
            icon_live.append((bid, "UIIconResMgr"))
            placements["icon->UIIconResMgr"] = placements.get("icon->UIIconResMgr", 0) + 1
            return True
        if use_w51_policy:
            # Step 2.5: UIStageHeap tail first (>= 2.25 MiB reserve)
            if pools["UIStageHeap"].try_alloc(bid, req, UI_STAGE_ICON_MIN_FREE_BYTES):
                icon_live.append((bid, "UIStageHeap"))
                placements["icon->UIStageHeap"] = placements.get("icon->UIStageHeap", 0) + 1
                return True
        # Step 3: ResMgr_CompWeak (respecting cw_icon_res)
        if pools["ResMgr_CompWeak"].try_alloc(bid, req, cw_icon_res):
            icon_live.append((bid, "ResMgr_CompWeak"))
            placements["icon->ResMgr_CompWeak"] = placements.get("icon->ResMgr_CompWeak", 0) + 1
            return True
        if use_w51_policy:
            # Step 4c/4d/4d-bis/4e fallbacks
            for pname, floor_b, max_b in (
                ("StaticResUnitMgr", STATIC_TAIL_MIN_FREE_BYTES, 1024 << 10),
                ("AresMemoryMgrLayout", LAYOUT_TAIL_MIN_FREE_BYTES, 1024 << 10),
                ("AresMemoryMgrSwkb", SWKB_TAIL_MIN_FREE_BYTES, 640 << 10),
                ("UIStageHeap", UI_STAGE_ICON_MIN_FREE_BYTES, 1024 << 10),
            ):
                if req <= max_b and pools[pname].try_alloc(bid, req, floor_b):
                    icon_live.append((bid, pname))
                    placements[f"icon->{pname}"] = placements.get(f"icon->{pname}", 0) + 1
                    return True
        icon_ooms += 1
        return False

    def alloc_bars(name: str, req: int) -> bool:
        nonlocal next_bid, bars_ooms
        bid = next_bid
        next_bid += 1
        if pools["ForXLinkAsset"].try_alloc(bid, req):
            bars_live.append((bid, "ForXLinkAsset"))
            placements["bars->ForXLinkAsset"] = placements.get("bars->ForXLinkAsset", 0) + 1
            return True
        # Step 3: ResMgr_CompWeak (respecting cw_xlink_res)
        if req <= (3328 << 10) and pools["ResMgr_CompWeak"].try_alloc(bid, req, cw_xlink_res):
            bars_live.append((bid, "ResMgr_CompWeak"))
            placements["bars->ResMgr_CompWeak"] = placements.get("bars->ResMgr_CompWeak", 0) + 1
            return True
        if use_w51_policy:
            # Step 4f: SoundResource tail (>= 512 KiB reserve)
            if pools["SoundResource"].try_alloc(bid, req, SOUND_RESOURCE_MIN_FREE_BYTES):
                bars_live.append((bid, "SoundResource"))
                placements["bars->SoundResource"] = placements.get("bars->SoundResource", 0) + 1
                return True
            # Step 4f last resort: small .bars <= 640 KiB -> StaticResUnitMgr tail (>= 512 KiB reserve)
            if req <= BARS_STATIC_LAST_RESORT_MAX_BYTES and pools["StaticResUnitMgr"].try_alloc(
                bid, req, BARS_STATIC_LAST_RESORT_MIN_FREE_B
            ):
                bars_live.append((bid, "StaticResUnitMgr"))
                placements["bars->StaticResUnitMgr"] = placements.get("bars->StaticResUnitMgr", 0) + 1
                return True
        bars_ooms += 1
        return False

    def free_bars_batch() -> int:
        freed = 0
        while bars_live:
            bid, host = bars_live.pop()
            # Verifies hle_exp_heap_is_include_wrap recognizes host for ForXLinkAsset
            if pools[host].free_block(bid):
                freed += 1
        return freed

    # Phase 1: 200x 53 KiB DIY recipe / catalog UIIconResMgr icon flood (all 200 live simultaneously!)
    for _ in range(200):
        alloc_icon(53 << 10)
    cw_free_after_icons_kib = pools["ResMgr_CompWeak"].free >> 10
    uistage_free_after_icons_kib = pools["UIStageHeap"].free >> 10

    # Phase 2: Repeated audio .bars loads (Npc 551K, TreeActor 361K, BbsBirdDay 95K) while all 200 icons are live!
    # First burst pins 5 concurrent waves (5 * 1007 KiB = ~5.0 MiB) to exercise BOTH CompWeak AND SoundResource
    # AND StaticResUnitMgr tail fallback; then 10 unload/reload cycles verify zero-leak reclamation!
    bars_seq = [
        ("Sound/Resource/Npc.bars", 551 << 10),
        ("Sound/Resource/TreeActor.bars", 361 << 10),
        ("Sound/Resource/BbsBirdDay.bars", 95 << 10),
    ]
    for _wave in range(5):
        for bnm, bsz in bars_seq:
            alloc_bars(bnm, bsz)
    free_bars_batch()

    for _cycle in range(10):
        for bnm, bsz in bars_seq:
            alloc_bars(bnm, bsz)
        free_bars_batch()

    # Phase 3: cPost / UIStageHeap destroy pre-drain reclaims 100% of icons cleanly
    for bid, host in icon_live:
        pools[host].free_block(bid)
    icon_live.clear()
    leaked_bytes = sum(len(p.blocks) for p in pools.values())

    return {
        "policy": "w5.1" if use_w51_policy else "pre-w5.1",
        "icon_ooms": icon_ooms,
        "bars_ooms": bars_ooms,
        "total_ooms": icon_ooms + bars_ooms,
        "cw_free_after_icons_kib": cw_free_after_icons_kib,
        "uistage_free_after_icons_kib": uistage_free_after_icons_kib,
        "min_free_kib": {nm: p.min_free >> 10 for nm, p in pools.items()},
        "placements": placements,
        "leaked_blocks": leaked_bytes,
    }


def _build_c_sim_diy_and_bars_stream(lang: str, cothers_mib: int,
                                     msg_sizes: Dict[str, List[Tuple[str, int]]]) -> bytes:
    """Build an HTRC v1 stream with 200x 53K UIIconResMgr + repeated Npc/TreeActor/BbsBirdDay .bars."""
    budgets = compute_retail_budgets(lang, cothers_mib)
    region, _ = LANG_MAP[lang]

    ID_COTHERS = 1
    ID_APP_STATIC = 2
    ID_UI_HEAP = 3
    ID_UI_STAGE = 4
    ID_MSG_HEAP = 5
    ID_MSG_TEXT = 6
    ID_MSG_ARES = 7
    ID_RES_UNIT = 8
    ID_STATIC_RES = 9
    ID_UI_ICON = 10
    ID_COMP_WEAK = 11
    ID_FOR_XLINK = 12
    ID_SCENE = 13
    ID_XLINK_OBJ = 14

    ev: List[bytes] = []
    nid = [10000]

    def alloc_id() -> int:
        v = nid[0]
        nid[0] += 1
        return v

    ev.append(pack_event(OP_HEAP_CREATE, ID_COTHERS, 0, budgets["cOthers"] + 0x2000, 8, 0, 0, "cOthers"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_APP_STATIC, ID_COTHERS, budgets["AppStaticHeap"], 8, 0, 0, "AppStaticHeap"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_UI_HEAP, ID_APP_STATIC, budgets["UIHeap"], 8, 0, 0, "UIHeap"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_MSG_HEAP, ID_APP_STATIC, budgets["MsgHeap"], 8, 0, 0, "MsgHeap"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_RES_UNIT, ID_APP_STATIC, budgets["ResUnitMgr"], 8, 0, 0, "ResUnitMgr"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_STATIC_RES, ID_APP_STATIC, budgets["StaticResUnitMgr"], 8, 0, 0, "StaticResUnitMgr"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_UI_ICON, ID_APP_STATIC, budgets["UIIconResMgr"], 8, 0, 0, "UIIconResMgr"))
    ev.append(pack_event(OP_ALLOC, alloc_id(), ID_UI_HEAP, budgets["UIHeap"] - (14848 << 10) - 0x200, 8, 0, 0, "UIStaticSubHeaps"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_UI_STAGE, ID_UI_HEAP, 0, 8, 0, 0, "UIStageHeap"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_MSG_TEXT, ID_MSG_HEAP, budgets["MsgHeapTextRes"], 8, 0, 0, "MsgHeapTextRes"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_MSG_ARES, ID_MSG_TEXT, 0, 8, 0, 0, "MsgARes"))
    for fname, fsz in msg_sizes.get(region, FALLBACK_MSG_FILES[region]):
        ev.append(pack_event(OP_ALLOC, alloc_id(), ID_MSG_ARES, fsz + 0x108, 8, 0, 0, f"Message/{fname}"))

    ev.append(pack_event(OP_HEAP_CREATE, ID_COMP_WEAK, 0, budgets["ResMgr_CompWeak"], 8, 0, EV_FLAG_EAGER_CHARANIM, "ResMgr_CompWeak"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_FOR_XLINK, 0, budgets["ForXLinkAsset"], 8, 0, 0, "ForXLinkAsset"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_SCENE, 0, budgets["Scene"], 8, 0, 0, "Scene"))
    ev.append(pack_event(OP_HEAP_CREATE, ID_XLINK_OBJ, 0, budgets["XLink::Objects"], 8, 0, 0, "XLink::Objects"))
    ev.append(pack_event(OP_STAGE, 0, 0, 0, 8, 0, 0, "IdrTanukichi00_DIY_Bars"))

    # Fill ForXLinkAsset to ~98% with resident banks so subsequent Npc/TreeActor/BbsBirdDay must spill
    for _ in range(59):
        ev.append(pack_event(OP_ALLOC, alloc_id(), ID_FOR_XLINK, 512 << 10, 8, 0, EV_FLAG_ALLOW_SPILL, "Sound/Resource/Resident.bars"))

    # 200x 53 KiB UIIconResMgr icons (DIY recipe menu flood)
    for i in range(200):
        ev.append(pack_event(
            OP_ALLOC, alloc_id(), ID_UI_ICON, 53 << 10, 8, 1,
            EV_FLAG_ALLOW_SPILL | EV_FLAG_ARES_LRU,
            f"Model/MenuIcon_{i:03d}.Nin_NX_NVN",
        ))

    # Repeated Npc.bars (551K) / TreeActor.bars (361K) / BbsBirdDay.bars (95K) loads
    for rep in range(10):
        ids = []
        for bnm, bsz in (
            ("Sound/Resource/Npc.bars", 551 << 10),
            ("Sound/Resource/TreeActor.bars", 361 << 10),
            ("Sound/Resource/BbsBirdDay.bars", 95 << 10),
        ):
            oid = alloc_id()
            ids.append(oid)
            ev.append(pack_event(
                OP_ALLOC, oid, ID_FOR_XLINK, bsz, 8, 1,
                EV_FLAG_ALLOW_SPILL | EV_FLAG_ARES_LRU, bnm,
            ))
        if rep < 9:
            for oid in ids:
                ev.append(pack_event(OP_FREE, oid, 0, 0, 8, 0, 0, ""))

    ev.append(pack_event(OP_STAGE, 0, 0, 0, 8, 0, STAGE_FLAG_SNAPSHOT, "IdrTanukichi00_DIY_Bars"))
    hdr = HDR_STRUCT.pack(HEAP_TRACE_MAGIC, HEAP_TRACE_VER, 0, len(ev))
    return hdr + b"".join(ev)


def _verify_loader_w51_source_contracts() -> List[str]:
    """Verify runtime/core/loader.c retains all Wave W5.1 reserve/fallback/pressure contracts."""
    loader_path = PROJECT_ROOT / "runtime" / "core" / "loader.c"
    if not loader_path.is_file():
        return [f"Missing {loader_path}"]
    src = loader_path.read_text(encoding="utf-8")
    checks = [
        ("k_cw_ui_icon_reserve = (1536ull << 10)", "CompWeak 1.5 MiB UIIconResMgr reserve"),
        ("is_xlink_asset ? 0ull", "CompWeak cw_need=0 for ForXLinkAsset .bars"),
        ("xlink_min_free = (3584ull << 10)", "Step 4b ForXLinkAsset 3.5 MiB headroom"),
        ("UIIconResMgr tail spill", "Step 2.5 UIIconResMgr -> UIStageHeap tail first"),
        ("ForXLinkAsset tail fallback", "Step 4f ForXLinkAsset -> SoundResource tail fallback"),
        ("ForXLinkAsset last-resort tail fallback", "Step 4f small .bars -> StaticResUnitMgr fallback"),
        ("heap_contains_ptr(g_sound_resource_heap, ptr)", "isInclude recognizes SoundResource for ForXLinkAsset"),
        ("kernel_notify_ui_loading()", "UI loading hint on top-level UI heap create"),
        ("prev_tier < (uint32_t)MEM_PRESSURE_RED", "250 ms pressure throttle preserved for ORANGE"),
        ("wiiu_mem2_movie_free_bytes() >= (4u << 20)", "ORANGE zstd/szs cache reclaim guard"),
        ("acnh_bot_on_actor_heap(nm, c->x[0])", "bot_mode=3 indoor workbench/ATM/LostBox hook"),
    ]
    return [f"Missing loader.c W5.1 contract: {desc} ({needle!r})" for needle, desc in checks if needle not in src]


def run_stress_diy_and_bars(sim_bin: Path, msg_sizes: Dict[str, List[Tuple[str, int]]]) -> Tuple[bool, Dict[str, Any]]:
    """Run Wave W5.1 DIY 200x 53K icon + repeated Npc/TreeActor/BbsBirdDay .bars zero-OOM stress suite."""
    w51 = _run_w51_policy_sim(use_w51_policy=True)
    old = _run_w51_policy_sim(use_w51_policy=False)

    # Also verify end-to-end C simulator on representative retail corners
    corners = [("en-US", AROMA_TIERS_MIB[0]), ("fr", AROMA_TIERS_MIB[0]), ("fr", AROMA_TIERS_MIB[-1])]
    streams = [_build_c_sim_diy_and_bars_stream(lg, tier, msg_sizes) for lg, tier in corners]
    c_results = run_batch(sim_bin, streams)
    c_corner_summary = {
        f"{lg}@{tier}M": {
            "oom_count": r["oom_count"],
            "spills": r["spills"],
            "compweak_min_free_kib": r["heaps"].get("ResMgr_CompWeak", {}).get("min_free_kib", 0),
        }
        for (lg, tier), r in zip(corners, c_results)
    }
    c_ooms = sum(r["oom_count"] for r in c_results)
    contract_errs = _verify_loader_w51_source_contracts()

    failures: List[str] = []
    if w51["total_ooms"] != 0:
        failures.append(f"W5.1 policy suffered OOMs: icon={w51['icon_ooms']} bars={w51['bars_ooms']}")
    if w51["cw_free_after_icons_kib"] < (CW_UI_ICON_RESERVE_BYTES >> 10):
        failures.append(
            f"UIIconResMgr breached 1536 KiB CompWeak reserve: free={w51['cw_free_after_icons_kib']}K"
        )
    if w51["min_free_kib"]["UIStageHeap"] < (UI_STAGE_ICON_MIN_FREE_BYTES >> 10):
        failures.append(
            f"UIStageHeap breached 2304 KiB floor: min_free={w51['min_free_kib']['UIStageHeap']}K"
        )
    if w51["min_free_kib"]["SoundResource"] < (SOUND_RESOURCE_MIN_FREE_BYTES >> 10):
        failures.append(
            f"SoundResource breached 512 KiB floor: min_free={w51['min_free_kib']['SoundResource']}K"
        )
    if w51["placements"].get("icon->UIStageHeap", 0) == 0:
        failures.append("Expected UIIconResMgr overflow to route to UIStageHeap tail first")
    if w51["placements"].get("bars->SoundResource", 0) == 0:
        failures.append("Expected pinned .bars burst to exercise Step 4f SoundResource tail fallback")
    if w51["leaked_blocks"] != 0:
        failures.append(f"Leaked {w51['leaked_blocks']} blocks after UI/bars unload")
    if old["bars_ooms"] == 0:
        failures.append("Regression mutation check failed: pre-W5.1 policy did not reproduce .bars OOMs")
    if c_ooms != 0:
        failures.append(f"C heap_replay DIY+bars stress had {c_ooms} OOM(s)")
    failures.extend(contract_errs)

    report = {
        "pass": len(failures) == 0,
        "w51_policy": w51,
        "pre_w51_regression": {
            "icon_ooms": old["icon_ooms"],
            "bars_ooms": old["bars_ooms"],
            "cw_free_after_icons_kib": old["cw_free_after_icons_kib"],
        },
        "c_sim_corners": c_corner_summary,
        "failures": failures,
    }
    return len(failures) == 0, report


def main() -> int:
    ap = argparse.ArgumentParser(description="ACNH Wii U 14-Language x 4-Aroma Heap-Trace Replay Simulator")
    ap.add_argument("--from-log", dest="logs", action="append", default=[],
                    help="Extract real [wm]/tryCreate/spill events from acnh_wiiu.log (repeatable)")
    ap.add_argument("--trace", dest="traces", action="append", default=[],
                    help="Replay HTRC v1 binary acnh_heap_trace.bin file (repeatable)")
    ap.add_argument("--stress-diy-and-bars", action="store_true",
                    help="Run Wave W5.1 200x 53 KiB UIIconResMgr + repeated Npc/TreeActor/BbsBirdDay .bars zero-OOM stress check")
    ap.add_argument("--romfs-index", type=Path, default=None,
                    help="Path to romfs_index.bin for exact 14-language Message/* sizes")
    ap.add_argument("--export-trace", type=Path, default=None,
                    help="Export baseline extracted HTRC v1 binary trace (from first --from-log) to path")
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild of tools/sim/heap_replay.c")
    ap.add_argument("--json", dest="json_out", action="store_true", help="Emit full JSON results")
    ap.add_argument("--fail-min-tier", type=int, default=308,
                    help="Fail (exit 1) if any Aroma tier >= this MiB OOMs (default: 308 = real Wii U + heavy Aroma -4M)")
    args = ap.parse_args()

    if not args.logs and not args.traces and not args.stress_diy_and_bars:
        ap.error("Specify at least one --from-log, --trace, or --stress-diy-and-bars")

    t0 = time.perf_counter()
    sim_bin, rebuilt = ensure_simulator_built(force_rebuild=args.rebuild)
    t_build = time.perf_counter()

    idx_path = find_romfs_index(args.romfs_index)
    msg_sizes, msg_src = load_message_sizes(idx_path)
    t_romfs = time.perf_counter()

    stress_ok = True
    stress_report: Optional[Dict[str, Any]] = None
    if args.stress_diy_and_bars:
        stress_ok, stress_report = run_stress_diy_and_bars(sim_bin, msg_sizes)
        if not args.logs and not args.traces:
            if args.json_out:
                print(json.dumps(stress_report, indent=2))
            else:
                w = stress_report["w51_policy"]
                o = stress_report["pre_w51_regression"]
                print(
                    f"[stress-diy-and-bars] {'PASS' if stress_ok else 'FAIL'} | "
                    f"W5.1: 200x 53K icons + 15x (Npc 551K / TreeActor 361K / BbsBirdDay 95K) -> "
                    f"ooms={w['total_ooms']} (icon={w['icon_ooms']}, bars={w['bars_ooms']}), "
                    f"CompWeak_after_icons={w['cw_free_after_icons_kib']}K, "
                    f"UIStage_min={w['min_free_kib']['UIStageHeap']}K, "
                    f"SoundRes_min={w['min_free_kib']['SoundResource']}K, "
                    f"placements={w['placements']}"
                )
                print(
                    f"[stress-diy-and-bars] Regression check (pre-W5.1 polarity): "
                    f"icon_ooms={o['icon_ooms']}, bars_ooms={o['bars_ooms']}, "
                    f"CompWeak_after_icons={o['cw_free_after_icons_kib']}K (reproduced!)"
                )
                print(f"[stress-diy-and-bars] C heap_replay corners: {stress_report['c_sim_corners']}")
                for err in stress_report["failures"]:
                    print(f"  FAIL: {err}")
            return 0 if stress_ok else 1

    # Collect all inputs & build all 56 streams per input in one batch
    jobs: List[Tuple[str, str, str, int]] = []  # (stage_label, subtitle, lang, tier)
    streams: List[bytes] = []
    stage_meta: List[Tuple[str, str]] = []

    for log_str in args.logs:
        lp = Path(log_str)
        parsed = parse_acnh_log(lp)
        sub = (
            f"log={parsed.baseline_lang}, {len(parsed.snapshots)} wm snaps, "
            f"{parsed.total_creates} creates, {parsed.total_res_spills} res-spills, "
            f"{parsed.total_actor_spills} actor-spills"
        )
        stage_meta.append((parsed.label, sub))
        for lang, _reg, _extra in LANGUAGES:
            for tier in AROMA_TIERS_MIB:
                stream = build_scenario_stream_from_log(parsed, lang, tier, msg_sizes)
                if args.export_trace and lang == parsed.baseline_lang and tier == 312 and len(stage_meta) == 1:
                    args.export_trace.parent.mkdir(parents=True, exist_ok=True)
                    args.export_trace.write_bytes(stream)
                jobs.append((parsed.label, sub, lang, tier))
                streams.append(stream)

    for tr_str in args.traces:
        tp = Path(tr_str)
        _flags, base_events = load_binary_trace(tp)
        label = tp.stem
        sub = f"binary trace, {len(base_events)} events"
        stage_meta.append((label, sub))
        for lang, _reg, _extra in LANGUAGES:
            for tier in AROMA_TIERS_MIB:
                stream = perturb_binary_trace(base_events, lang, tier, msg_sizes)
                jobs.append((label, sub, lang, tier))
                streams.append(stream)

    t_prep = time.perf_counter()
    results = run_batch(sim_bin, streams)
    t_sim = time.perf_counter()

    # Organize results by stage_label -> (lang, tier) -> result
    by_stage: Dict[str, Dict[Tuple[str, int], dict]] = {}
    for (slabel, _sub, lang, tier), res in zip(jobs, results):
        by_stage.setdefault(slabel, {})[(lang, tier)] = res

    gated_fails = sum(
        1 for (_sl, _sub, _lang, tier), r in zip(jobs, results)
        if tier >= args.fail_min_tier and r["oom_count"] > 0
    )
    if args.json_out:
        tot_f_json = sum(1 for r in results if r["oom_count"] > 0)
        out_obj = {
            "elapsed_sec": round(t_sim - t0, 4),
            "msg_source": msg_src,
            "budget_spec": str(MEMORY_BUDGET_TOML),
            "scenarios_run": len(results),
            "fail_count": tot_f_json,
            "gated_fail_count": gated_fails,
            "fail_min_tier_mb": args.fail_min_tier,
            "stages": {
                slabel: {
                    f"{lang}@{tier}M": res
                    for (lang, tier), res in smat.items()
                }
                for slabel, smat in by_stage.items()
            },
        }
        if stress_report is not None:
            out_obj["stress_diy_and_bars"] = stress_report
        print(json.dumps(out_obj, indent=2))
        return 1 if (gated_fails > 0 or not stress_ok) else 0

    print(
        f"[heap-replay] {len(results)} scenarios ({len(stage_meta)} stage(s) x 14 langs x 4 Aroma tiers) "
        f"in {(t_sim - t0) * 1000:.1f}ms "
        f"(build={(t_build - t0) * 1000:.1f}ms{' [rebuilt]' if rebuilt else ' [cached]'}, "
        f"romfs={(t_romfs - t_build) * 1000:.1f}ms, "
        f"prep={(t_prep - t_romfs) * 1000:.1f}ms, "
        f"sim={(t_sim - t_prep) * 1000:.1f}ms)"
    )
    print(f"[heap-replay] Budget spec: {MEMORY_BUDGET_TOML}")
    print(f"[heap-replay] Message/* sizes: {msg_src}")
    print(
        "[heap-replay] Safety floors (KiB): "
        + ", ".join(f"{k}>={v}K" for k, v in SAFETY_FLOORS_KIB.items())
    )

    tot_p = tot_w = tot_f = 0
    for slabel, sub in stage_meta:
        p, w, f = print_stage_matrix(slabel, sub, by_stage[slabel])
        tot_p += p
        tot_w += w
        tot_f += f

    if stress_report is not None:
        w = stress_report["w51_policy"]
        o = stress_report["pre_w51_regression"]
        print(
            f"\n[stress-diy-and-bars] {'PASS' if stress_ok else 'FAIL'} | "
            f"ooms={w['total_ooms']} (icon={w['icon_ooms']}, bars={w['bars_ooms']}), "
            f"CompWeak_after_icons={w['cw_free_after_icons_kib']}K, "
            f"UIStage_min={w['min_free_kib']['UIStageHeap']}K, "
            f"SoundRes_min={w['min_free_kib']['SoundResource']}K, "
            f"pre-W5.1_bars_ooms={o['bars_ooms']}"
        )
        for err in stress_report["failures"]:
            print(f"  FAIL: {err}")

    print(
        f"\n[heap-replay] TOTAL: {tot_p}/{len(results)} PASS, "
        f"{tot_w}/{len(results)} WARN, {tot_f}/{len(results)} FAIL "
        f"(gated >={args.fail_min_tier}M fails={gated_fails}) "
        f"| wall={(time.perf_counter() - t0) * 1000:.1f}ms"
    )
    return 1 if (gated_fails > 0 or not stress_ok) else 0


if __name__ == "__main__":
    sys.exit(main())
