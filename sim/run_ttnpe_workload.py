#!/usr/bin/env python3
"""Synthetic tt-npe workloads for tt-hyrender's NoC Halo and frame I/O."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Optional

import tt_npe_pybind as npe

MAX_PACKET = 8192  # Wormhole/Blackhole burst-sized packet used by tt-npe examples.

PROFILES = {
    "SimMicro": {
        "grid": [4, 4], "core": [64, 64], "strip_h": 32, "device": "wormhole_b0",
        "rows": [1, 2, 3, 4], "cols": [1, 2, 3, 4],
        "dram": [(1, 0), (5, 0), (6, 0), (7, 0), (8, 0), (0, 5), (1, 5), (2, 5)],
        "clock_ghz": 1.5,
    },
    "WormholeN150": {
        "grid": [8, 8], "core": [160, 96], "strip_h": 32, "device": "wormhole_b0",
        # Valid worker coordinates in tt-npe's WormholeB0 model (row 6 is ETH and
        # col 5 is the central DRAM column, so the logical 8x8 grid spans them).
        "rows": [1, 2, 3, 4, 5, 7, 8, 9],
        "cols": [1, 2, 3, 4, 6, 7, 8, 9],
        "dram": [
            (1, 0), (5, 0), (6, 0), (7, 0), (8, 0), (1, 5), (2, 5), (3, 5),
            (4, 5), (5, 5), (6, 5), (7, 5), (8, 5), (0, 5), (1, 5), (2, 5),
        ],
        "clock_ghz": 1.5,
    },
    "BlackholeP150": {
        "grid": [12, 9], "core": [160, 128], "strip_h": 32, "device": "P150",
        # 108 active workers on the P150 model: 9 worker rows x 12 worker columns.
        "rows": [2, 3, 4, 5, 6, 7, 8, 9, 10],
        "cols": [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14],
        "dram": [
            (0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0),
            (8, 0), (9, 0), (10, 0), (11, 0), (2, 9), (4, 9), (6, 9), (8, 9),
            (10, 9), (11, 9), (3, 9), (5, 9), (7, 9), (9, 9), (0, 9), (1, 9),
        ],
        "clock_ghz": 1.5,
    },
}


def _coord(row: int, col: int) -> npe.Coord:
    return npe.Coord(0, row, col)


def _add_series(phase: npe.Phase, total_bytes: int, src: npe.Coord, dst: npe.Coord,
                start_cycle: int, noc_type: Any) -> None:
    full, remainder = divmod(total_bytes, MAX_PACKET)
    if full > 0:
        phase.addTransfer(npe.Transfer(MAX_PACKET, full, src, dst, 0, start_cycle, noc_type))
    if remainder > 0:
        phase.addTransfer(npe.Transfer(remainder, 1, src, dst, 0, start_cycle + 256, noc_type))


def build_halo_workload(cfg: dict[str, Any]):
    gx, gy = cfg["grid"]
    cw, _ = cfg["core"]
    strip_h = cfg["strip_h"]
    rows, cols = cfg["rows"], cfg["cols"]
    wl = npe.Workload()
    phase = npe.Phase()
    vertical_start = 512
    row_bytes = (cw + 2) * 64
    for cy in range(gy):
        for cx in range(gx):
            src = _coord(rows[cy], cols[cx])
            if cx + 1 < gx:
                dst = _coord(rows[cy], cols[cx + 1])
                phase.addTransfer(npe.Transfer(64, strip_h, src, dst, 0, 0, npe.NocType.NOC_1))
            if cx > 0:
                dst = _coord(rows[cy], cols[cx - 1])
                phase.addTransfer(npe.Transfer(64, strip_h, src, dst, 0, 0, npe.NocType.NOC_1))
            if cy > 0:
                dst = _coord(rows[cy - 1], cols[cx])
                _add_series(phase, row_bytes, src, dst, vertical_start, npe.NocType.NOC_0)
            if cy + 1 < gy:
                dst = _coord(rows[cy + 1], cols[cx])
                _add_series(phase, row_bytes, src, dst, vertical_start, npe.NocType.NOC_0)
    wl.addPhase(phase)
    return wl, {
        "kind": "one_strip_two_phase_halo",
        "strip_bytes_horizontal": 64,
        "strip_bytes_vertical": row_bytes,
        "vertical_phase_start_cycle": vertical_start,
    }


def build_io_workload(cfg: dict[str, Any]):
    gx, gy = cfg["grid"]
    cw, ch = cfg["core"]
    rows, cols = cfg["rows"], cfg["cols"]
    dram = cfg["dram"]
    wl = npe.Workload()
    phase = npe.Phase()
    shard_bytes = cw * ch * 32
    for cy in range(gy):
        for cx in range(gx):
            worker = _coord(rows[cy], cols[cx])
            dram_coord = _coord(*dram[(cy * gx + cx) % len(dram)])
            # Input read (DRAM -> worker) and RGB+hidden write (worker -> DRAM).
            _add_series(phase, shard_bytes, dram_coord, worker, 0, npe.NocType.NOC_0)
            _add_series(phase, shard_bytes, worker, dram_coord, 0, npe.NocType.NOC_1)
    wl.addPhase(phase)
    return wl, {
        "kind": "frame_dram_io",
        "shard_bytes_per_direction": shard_bytes,
        "shard_bytes_total": shard_bytes * 2 * gx * gy,
    }


def _run_once(workload, device_name: str, golden_end_cycle: int) -> tuple[Any, Any]:
    # Programmatically constructed workloads do not carry profiler golden
    # cycles.  tt-npe currently requires a golden-cycle span in workload; use
    # an upper bound on the first pass, then feed the measured estimated cycles
    # back on the second pass so utilization is normalized by the simulated span.
    workload.setGoldenResultCycles({0: (0, int(golden_end_cycle))})
    cfg = npe.Config()
    cfg.device_name = device_name
    cfg.congestion_model_name = "fast"
    cfg.cycles_per_timestep = 32
    cfg.set_verbosity_level(1)
    api = npe.InitAPI(cfg)
    if api is None:
        raise RuntimeError(f"tt-npe InitAPI failed for {device_name}")
    result = api.runNPE(workload)
    if not hasattr(result, "per_device_stats"):
        raise RuntimeError(f"tt-npe failed: {result}")
    stats = result.per_device_stats
    ds = stats[0] if isinstance(stats, dict) else stats[0]
    return result, ds


def _run(workload, device_name: str) -> dict[str, Any]:
    first_result, first_ds = _run_once(workload, device_name, 1_000_000_000)
    if int(first_ds.estimated_cycles) <= 0:
        raise RuntimeError(f"tt-npe returned zero cycles: {first_result}")
    # Re-run with the measured cycle span so utilization is normalized by the
    # simulated window. runNPE takes the workload by value; preprocessing does
    # not mutate the caller's workload.
    second_result, ds = _run_once(workload, device_name, int(first_ds.estimated_cycles))
    out: dict[str, Any] = {
        "completed": bool(ds.completed),
        "estimated_cycles": int(ds.estimated_cycles),
        "congestion_free_cycles": int(ds.estimated_cong_free_cycles),
        "wallclock_runtime_us": int(ds.wallclock_runtime_us),
        "overall_avg_link_demand_pct": float(ds.overall_avg_link_demand),
        "overall_max_link_demand_pct": float(ds.overall_max_link_demand),
        "overall_avg_link_util_pct": float(ds.overall_avg_link_util),
        "overall_max_link_util_pct": float(ds.overall_max_link_util),
        "overall_avg_niu_demand_pct": float(ds.overall_avg_niu_demand),
        "noc0_link_util_pct": float(ds.overall_avg_noc0_link_util),
        "noc1_link_util_pct": float(ds.overall_avg_noc1_link_util),
        "dram_bw_util_pct": float(ds.dram_bw_util),
        "dram_bw_util_sim_pct": float(ds.dram_bw_util_sim),
        "congestion_impact": float(ds.getCongestionImpact()),
    }
    return out


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="artifacts/perf/ttnpe_results.json")
    args = parser.parse_args(argv)

    results: dict[str, Any] = {"profiles": {}}
    for name, cfg in PROFILES.items():
        print(f"[tt-npe] building {name} ...", flush=True)
        halo_wl, halo_meta = build_halo_workload(cfg)
        halo = _run(halo_wl, cfg["device"])
        io_wl, io_meta = build_io_workload(cfg)
        io = _run(io_wl, cfg["device"])
        strips = cfg["core"][1] // cfg["strip_h"]
        halo_frame_cycles = halo["estimated_cycles"] * strips
        halo_frame_cong_free = halo["congestion_free_cycles"] * strips
        # Conservative serial composition; normal tt-metal double buffering can
        # overlap frame DRAM traffic with compute and later strips.
        estimated_cycles = halo_frame_cycles + io["estimated_cycles"]
        frame_budget_cycles = 1000.0 / 60.0 * cfg["clock_ghz"] * 1e6
        dram_budget_util = io["dram_bw_util_sim_pct"] * io["estimated_cycles"] / frame_budget_cycles
        noc_budget_util = max(halo["overall_avg_link_util_pct"], io["overall_avg_link_util_pct"]) * estimated_cycles / frame_budget_cycles
        result = {
            "device_name": cfg["device"],
            "clock_ghz": cfg["clock_ghz"],
            "grid": cfg["grid"],
            "core_shape": cfg["core"],
            "strip_h": cfg["strip_h"],
            "strips_per_frame": strips,
            "estimated_cycles": estimated_cycles,
            "congestion_free_cycles": halo_frame_cong_free + io["congestion_free_cycles"],
            "clock_ms": estimated_cycles / (cfg["clock_ghz"] * 1e6),
            "overall_avg_link_util_pct": max(
                halo["overall_avg_link_util_pct"], io["overall_avg_link_util_pct"]
            ),
            "overall_max_link_util_pct": max(
                halo["overall_max_link_util_pct"], io["overall_max_link_util_pct"]
            ),
            "noc0_link_util_pct": max(halo["noc0_link_util_pct"], io["noc0_link_util_pct"]),
            "noc1_link_util_pct": max(halo["noc1_link_util_pct"], io["noc1_link_util_pct"]),
            "dram_bw_util_pct": io["dram_bw_util_pct"],
            "dram_bw_util_sim_pct": io["dram_bw_util_sim_pct"],
            "halo_strip": {**halo, **halo_meta},
            "io_frame": {**io, **io_meta},
            "halo_frame_cycles": halo_frame_cycles,
            "budget_normalized_at_60fps": {
                "frame_budget_cycles": frame_budget_cycles,
                "dram_bw_util_pct": dram_budget_util,
                "noc_link_util_pct": noc_budget_util,
                "note": "utilization over a full 16.6 ms frame; the burst-window util above can exceed 100% and requires DMA/compute overlap or pacing",
            },
        }
        results["profiles"][name] = result
        print(
            f"[tt-npe] {name}: halo_strip_cycles={halo['estimated_cycles']} "
            f"io_cycles={io['estimated_cycles']} total_frame_cycles={estimated_cycles} "
            f"noc_util={result['overall_avg_link_util_pct']:.2f}% "
            f"noc0={result['noc0_link_util_pct']:.2f}% noc1={result['noc1_link_util_pct']:.2f}% "
            f"dram_util={io['dram_bw_util_pct']:.2f}%",
            flush=True,
        )
    out_path = args.out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
    print(f"[tt-npe] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
