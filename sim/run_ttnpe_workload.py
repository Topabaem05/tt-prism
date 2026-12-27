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
        phase.addTransfer(npe.Transfer(remainder, 1, src, dst, 0, start_cycle, noc_type))


def _add_cyclic_halo_frame_traffic(cfg: dict[str, Any]) -> dict[str, int]:
    gx, gy = cfg["grid"]
    cw, _ = cfg["core"]
    strip_h = cfg["strip_h"]
    strips = cfg["core"][1] // strip_h
    seeded_rows = sum(1 for cy in range(gy) if cy % strips != 0)
    horizontal_main = 2 * (gx - 1) * gy * (strip_h * strips + (strips - 1))
    horizontal_seed = 2 * (gx - 1) * seeded_rows
    vertical = 2 * gx * (gy - 1)
    messages = horizontal_main + horizontal_seed + vertical
    bytes_total = (
        (horizontal_main + horizontal_seed) * 64
        + vertical * (cw + 2) * 64
    )
    return {
        "seeded_rows": seeded_rows,
        "horizontal_main_messages": horizontal_main,
        "horizontal_seed_messages": horizontal_seed,
        "vertical_messages": vertical,
        "messages_per_frame": messages,
        "bytes_per_frame": bytes_total,
    }


def build_cyclic_seed_workload(cfg: dict[str, Any]):
    """One-row top-padding Halo exchange before step 0 for core rows with s0 > 0."""
    gx, gy = cfg["grid"]
    strips = cfg["core"][1] // cfg["strip_h"]
    rows, cols = cfg["rows"], cfg["cols"]
    wl = npe.Workload()
    phase = npe.Phase()
    transfers = 0
    for cy in range(gy):
        if cy % strips == 0:
            continue
        for cx in range(gx):
            src = _coord(rows[cy], cols[cx])
            if cx + 1 < gx:
                phase.addTransfer(npe.Transfer(
                    64, 1, src, _coord(rows[cy], cols[cx + 1]), 0, 0, npe.NocType.NOC_1))
                transfers += 1
            if cx > 0:
                phase.addTransfer(npe.Transfer(
                    64, 1, src, _coord(rows[cy], cols[cx - 1]), 0, 0, npe.NocType.NOC_1))
                transfers += 1
    if transfers == 0:
        return None, {"kind": "cyclic_top_row_seed", "transfers": 0}
    wl.addPhase(phase)
    return wl, {"kind": "cyclic_top_row_seed", "transfers": transfers}


def build_cyclic_halo_step_workloads(cfg: dict[str, Any], step: int):
    """One cyclic step: s = (step + core_gy) % S, split into serial phases.

    Internal bottom row H+1 is prefetched into the horizontal exchange for
    s < S-1; vertical core-boundary rows move only when s == 0 / s == S-1.
    The kernel waits for the horizontal phase before starting vertical, so the
    NPE models them as two separate serial workloads.
    """
    gx, gy = cfg["grid"]
    cw, _ = cfg["core"]
    strip_h = cfg["strip_h"]
    strips = cfg["core"][1] // strip_h
    rows, cols = cfg["rows"], cfg["cols"]
    horizontal_wl = npe.Workload()
    horizontal_phase = npe.Phase()
    vertical_wl = npe.Workload()
    vertical_phase = npe.Phase()
    row_bytes = (cw + 2) * 64
    horizontal_transfers = 0
    vertical_transfers = 0
    for cy in range(gy):
        strip = (step + cy) % strips
        horizontal_rows = strip_h + (1 if strip + 1 < strips else 0)
        for cx in range(gx):
            src = _coord(rows[cy], cols[cx])
            if cx + 1 < gx:
                dst = _coord(rows[cy], cols[cx + 1])
                horizontal_phase.addTransfer(npe.Transfer(
                    64, horizontal_rows, src, dst, 0, 0, npe.NocType.NOC_1))
                horizontal_transfers += 1
            if cx > 0:
                dst = _coord(rows[cy], cols[cx - 1])
                horizontal_phase.addTransfer(npe.Transfer(
                    64, horizontal_rows, src, dst, 0, 0, npe.NocType.NOC_1))
                horizontal_transfers += 1
            if cy > 0 and strip == 0:
                dst = _coord(rows[cy - 1], cols[cx])
                _add_series(vertical_phase, row_bytes, src, dst, 0, npe.NocType.NOC_0)
                vertical_transfers += 1
            if cy + 1 < gy and strip + 1 == strips:
                dst = _coord(rows[cy + 1], cols[cx])
                _add_series(vertical_phase, row_bytes, src, dst, 0, npe.NocType.NOC_0)
                vertical_transfers += 1
    horizontal_wl.addPhase(horizontal_phase)
    if vertical_transfers > 0:
        vertical_wl.addPhase(vertical_phase)
    horizontal_meta = {
        "kind": "cyclic_halo_step_horizontal",
        "step": step,
        "phase_pattern": "strip=(step+core_gy)%S",
        "strip_bytes_horizontal": 64,
        "phase_start_cycle": 0,
        "transfers": horizontal_transfers,
    }
    vertical_meta = {
        "kind": "cyclic_halo_step_vertical",
        "step": step,
        "phase_pattern": "strip=(step+core_gy)%S",
        "full_row_bytes": row_bytes,
        "phase_start_cycle": 0,
        "transfers": vertical_transfers,
    }
    vertical_result = (vertical_wl, vertical_meta) if vertical_transfers > 0 else None
    return (horizontal_wl, horizontal_meta), vertical_result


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
        strips = cfg["core"][1] // cfg["strip_h"]
        halo_traffic = _add_cyclic_halo_frame_traffic(cfg)
        halo_components = []
        halo_steps = []
        for step in range(strips):
            horizontal_spec, vertical_spec = build_cyclic_halo_step_workloads(cfg, step)
            horizontal_wl, horizontal_meta = horizontal_spec
            horizontal_result = {**_run(horizontal_wl, cfg["device"]), **horizontal_meta}
            halo_components.append(horizontal_result)
            vertical_result = None
            if vertical_spec is not None:
                vertical_wl, vertical_meta = vertical_spec
                vertical_result = {**_run(vertical_wl, cfg["device"]), **vertical_meta}
                halo_components.append(vertical_result)
            halo_steps.append({
                "step": step,
                "phase_pattern": "strip=(step+core_gy)%S",
                "estimated_cycles": horizontal_result["estimated_cycles"]
                + (vertical_result["estimated_cycles"] if vertical_result is not None else 0),
                "congestion_free_cycles": horizontal_result["congestion_free_cycles"]
                + (vertical_result["congestion_free_cycles"] if vertical_result is not None else 0),
                "horizontal": horizontal_result,
                "vertical": vertical_result,
            })
        halo_seed = None
        if halo_traffic["seeded_rows"] > 0:
            seed_wl, seed_meta = build_cyclic_seed_workload(cfg)
            halo_seed = {**_run(seed_wl, cfg["device"]), **seed_meta}
            halo_components.append(halo_seed)
        halo_peak_avg = max(c["overall_avg_link_util_pct"] for c in halo_components)
        io_wl, io_meta = build_io_workload(cfg)
        io = _run(io_wl, cfg["device"])
        io_result = {**io, **io_meta}
        # The verification kernel waits for horizontal before vertical and
        # inserts a global barrier after every cyclic step. Summing the NPE
        # phase estimates is therefore conservative for this probe schedule;
        # DRAM I/O is then added serially as well.
        halo_frame_cycles = sum(c["estimated_cycles"] for c in halo_components)
        halo_frame_cong_free = sum(c["congestion_free_cycles"] for c in halo_components)
        # Conservative serial composition; normal tt-metal double buffering can
        # overlap frame DRAM traffic with compute and later strips.
        estimated_cycles = halo_frame_cycles + io["estimated_cycles"]
        all_components = halo_components + [io_result]
        weighted_util_cycles = sum(
            c["overall_avg_link_util_pct"] * c["estimated_cycles"] for c in all_components
        )
        weighted_noc0_cycles = sum(
            c["noc0_link_util_pct"] * c["estimated_cycles"] for c in all_components
        )
        weighted_noc1_cycles = sum(
            c["noc1_link_util_pct"] * c["estimated_cycles"] for c in all_components
        )
        frame_avg_link_util = weighted_util_cycles / estimated_cycles
        frame_avg_noc0 = weighted_noc0_cycles / estimated_cycles
        frame_avg_noc1 = weighted_noc1_cycles / estimated_cycles
        peak_component_avg = max(c["overall_avg_link_util_pct"] for c in all_components)
        peak_link_util = max(c["overall_max_link_util_pct"] for c in all_components)
        frame_budget_cycles = 1000.0 / 60.0 * cfg["clock_ghz"] * 1e6
        dram_budget_util = io["dram_bw_util_sim_pct"] * io["estimated_cycles"] / frame_budget_cycles
        noc_budget_util = weighted_util_cycles / frame_budget_cycles
        result = {
            "device_name": cfg["device"],
            "clock_ghz": cfg["clock_ghz"],
            "grid": cfg["grid"],
            "core_shape": cfg["core"],
            "strip_h": cfg["strip_h"],
            "strips_per_frame": strips,
            "halo_schedule": "cyclic multi-strip: strip=(step+core_gy)%S",
            "halo_frame_traffic": halo_traffic,
            "estimated_cycles": estimated_cycles,
            "congestion_free_cycles": halo_frame_cong_free + io["congestion_free_cycles"],
            "clock_ms": estimated_cycles / (cfg["clock_ghz"] * 1e6),
            "overall_avg_link_util_pct": frame_avg_link_util,
            "overall_max_link_util_pct": peak_link_util,
            "noc0_link_util_pct": frame_avg_noc0,
            "noc1_link_util_pct": frame_avg_noc1,
            "peak_component_avg_link_util_pct": peak_component_avg,
            "halo_peak_component_link_util_pct": halo_peak_avg,
            "component_utilization_weighting":
                "sum(link_util_i * estimated_cycles_i) / total_estimated_cycles",
            "dram_bw_util_pct": io["dram_bw_util_pct"],
            "dram_bw_util_sim_pct": io["dram_bw_util_sim_pct"],
            "halo_seed": halo_seed,
            "halo_steps": halo_steps,
            "io_frame": io_result,
            "halo_frame_cycles": halo_frame_cycles,
            "budget_normalized_at_60fps": {
                "frame_budget_cycles": frame_budget_cycles,
                "dram_bw_util_pct": dram_budget_util,
                "noc_link_util_pct": noc_budget_util,
                "note": "cycle-weighted utilization over a full 16.6 ms frame; the peak burst-window util above can exceed 100% and requires DMA/compute overlap or pacing",
            },
        }
        results["profiles"][name] = result
        step_cycle_text = ",".join(str(c["estimated_cycles"]) for c in halo_steps)
        if halo_seed is not None:
            step_cycle_text += f",seed={halo_seed['estimated_cycles']}"
        print(
            f"[tt-npe] {name}: halo_frame_cycles={halo_frame_cycles} "
            f"components=[{step_cycle_text}] "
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
