#!/usr/bin/env python3
"""Exercise production actor->component gates in their actual nested call order."""
import ctypes
import tempfile
from pathlib import Path

from test_acnh_perf_hooks import build_shared_lib, Cpu, wr32, wr64, wrf32


def run():
    with tempfile.TemporaryDirectory(prefix="acnh-nested-cadence-") as td:
        lib = build_shared_lib(Path(td))
        mem = (ctypes.c_uint8 * 0x200000)()
        ptr = ctypes.addressof(mem)
        c = Cpu()
        c.mem = ptr
        # Opposite actor/component residues reproduce permanently starved callbacks.
        actor, xf = 0x71000, 0x71400
        for target, depth, cadence, label in (
            (0x01033300, -40.0, 2, "visible far LocalWind (>35u, 15Hz)"),
            (0x01033300, -120.0, 2, "visible very-far LocalWind (15Hz)"),
            (0x0102FB80, 62.0, 2, "behind-camera <=65u Clock (15Hz)"),
            (0x0102FB80, 70.0, 4, "behind-camera >65u Clock (7.5Hz)"),
            (0x0102FB80, 150.0, 4, "behind-camera very-far Clock (7.5Hz)"),
        ):
            for offset in range(cadence):
                lib.mock_reset()
                lib.acnh_perf_init()
                lib.mock_enable_actor_stagger(True)
                lib.mock_enable_comp_vtable(True)
                comp = 0x70000 + offset * 0x40
                wr64(mem, comp + 0x48, actor)
                wr32(mem, actor + 0x150, 1)
                wr32(mem, actor + 0x15C, 9)
                wr64(mem, actor + 0x68, xf)
                wrf32(mem, xf + 0x280, depth)
                for f in range(1, 25):
                    lib.acnh_perf_on_frame_end(f, 450, 38_000_000)
                lib.acnh_perf_update_live_camera(
                    0, 0, 50, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, -50)
                # Age the nested path naturally, rather than invoking component gates
                # on frames whose actor never reached its component dispatch.
                for f in range(25, 40):
                    lib.acnh_perf_on_frame_end(f, 450, 38_000_000)
                    if not lib.acnh_perf_should_skip_actor_phase(ptr, actor, 2):
                        lib.acnh_perf_should_skip_component(ctypes.byref(c), comp, target, 2)
                actor_ticks = component_ticks = 0
                for f in range(40, 160):
                    lib.acnh_perf_on_frame_end(f, 450, 38_000_000)
                    if not lib.acnh_perf_should_skip_actor_phase(ptr, actor, 2):
                        actor_ticks += 1
                        if not lib.acnh_perf_should_skip_component(ctypes.byref(c), comp, target, 2):
                            component_ticks += 1
                assert actor_ticks == 120 // cadence
                assert component_ticks == actor_ticks, (
                    f"{label}, component residue {offset}: "
                    f"{component_ticks}/{actor_ticks} actor ticks reached component")
            print(f"PASS {label}: every component residue preserves all allowed actor ticks")

        # Verify wbb (0x0109be90) stays 1:1 lockstepped with wthr (0x01204b70) across 120 frames + gust refresh.
        lib.mock_reset()
        lib.acnh_perf_init()
        wthr_obj = 0x40000
        wr32(mem, wthr_obj + 0x651d8, 0x20260501)
        mem[wthr_obj + 0x651dc] = 14
        wrf32(mem, wthr_obj + 0x653cc, 3.0)
        for f in range(1, 25):
            lib.acnh_perf_on_frame_end(f, 900, 38_000_000)
        wthr_runs = wbb_runs = 0
        for f in range(25, 145):
            lib.acnh_perf_on_frame_end(f, 900, 38_000_000)
            if f == 80:
                wrf32(mem, wthr_obj + 0x653cc, 3.8)  # wind gust forces immediate wthr + wbb refresh
            w0 = lib.mock_get_weather_calls()
            b0 = lib.mock_get_wthr_bb_calls()
            c.x[0] = wthr_obj
            lib.acnh_perf_gate_weather_clear(ctypes.byref(c))
            c.x[0] = 0
            lib.acnh_perf_gate_weather_bb(ctypes.byref(c))
            w_ran = (lib.mock_get_weather_calls() > w0)
            b_ran = (lib.mock_get_wthr_bb_calls() > b0)
            assert w_ran == b_ran, f"wbb/wthr lockstep mismatch on f={f}: wthr={w_ran}, wbb={b_ran}"
            wthr_runs += int(w_ran)
            wbb_runs += int(b_ran)
        assert wthr_runs == wbb_runs and 20 <= wthr_runs <= 30, f"Unexpected 6Hz wthr/wbb count: {wthr_runs}/{wbb_runs}"
        print(f"PASS wthr->wbb lockstep (6Hz + gust refresh): exact 1:1 parity ({wbb_runs}/{wthr_runs} runs over 120f)")


if __name__ == "__main__":
    run()
