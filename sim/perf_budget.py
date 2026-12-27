#!/usr/bin/env python3
"""Frame-time budget model for tt-hyrender (ttsim/npe evidence aware)."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any, Optional

FRAME_BUDGET_MS = 1000.0 / 60.0
STK_NATIVE_FPS = 114.728065  # SuperTuxKart 1.5 profile log, Apple M5 Pro, 1920x1200 OpenGL
STK_FRAME_MS = 1000.0 / STK_NATIVE_FPS
STK_NATIVE_WIDTH = 1920
STK_NATIVE_HEIGHT = 1200
STK_NATIVE_PIXELS = STK_NATIVE_WIDTH * STK_NATIVE_HEIGHT

PROFILES = {
    "SimMicro": {
        "grid": [4, 4], "core": [64, 64], "strip_h": 32,
        "io_gbs": 24.0, "host": "Apple M5 Pro / SDD G-buffer estimate",
    },
    "WormholeN150": {
        "grid": [8, 8], "core": [160, 96], "strip_h": 32,
        "io_gbs": 24.0, "host": "Apple M5 Pro / PCIe Gen4 assumption",
    },
    "BlackholeP150": {
        "grid": [12, 9], "core": [160, 128], "strip_h": 32,
        "io_gbs": 50.0, "host": "Apple M5 Pro / PCIe Gen5 assumption",
    },
}

# Reference model: projection 16x16 + 3x3 conv 8x16 + head 12x8.
COMPACT_MACS_PER_PX = 16 * 16 + 9 * 16 * 8 + 12 * 8
COMPACT_FLOPS_PER_PX = 2 * COMPACT_MACS_PER_PX
# What the functional TT-NN probe currently executes: 11 padded 32x32 matmuls.
PADDED_MACS_PER_PX = 11 * 32 * 32
# SDD target dense merged-conv budget, deliberately pessimistic: 0.5M MACs/px.
SDD_TARGET_MACS_PER_PX = 500_000


def _ms(flops: float, cores: int, per_core_tflops: float) -> float:
    return flops / (cores * per_core_tflops * 1e12) * 1000.0


def _profile_numbers(name: str, cfg: dict[str, Any], npe_map: dict[str, Any]) -> dict[str, Any]:
    gx, gy = cfg["grid"]
    cw, ch = cfg["core"]
    strip_h = cfg["strip_h"]
    cores = gx * gy
    pixels_core = cw * ch
    pixels_frame = pixels_core * cores
    strips_per_frame = ch // strip_h

    input_bytes = pixels_frame * 32
    rgb_bytes = pixels_frame * 16
    hidden_bytes = pixels_frame * 16
    total_frame_bytes = input_bytes + rgb_bytes + hidden_bytes

    compact_flops = pixels_frame * COMPACT_FLOPS_PER_PX
    padded_flops = pixels_frame * PADDED_MACS_PER_PX * 2
    sdd_flops = pixels_frame * SDD_TARGET_MACS_PER_PX * 2

    # Halo traffic of one complete frame under the cyclic multi-strip schedule
    # s = (step + cy) % S. Internal boundaries use L1 carry/prefetch (one extra
    # horizontal row for each s < S-1); shared core boundaries exchange their
    # two vertical full rows only once per frame per core row pair.
    seeded_rows = sum(1 for cy in range(gy) if cy % strips_per_frame != 0)
    horizontal_msgs_frame = 2 * (gx - 1) * gy * (
        strip_h * strips_per_frame + (strips_per_frame - 1)
    )
    seed_msgs_frame = 2 * (gx - 1) * seeded_rows
    vertical_msgs_frame = 2 * gx * (gy - 1)
    messages_frame = horizontal_msgs_frame + seed_msgs_frame + vertical_msgs_frame
    halo_bytes_frame = (
        (horizontal_msgs_frame + seed_msgs_frame) * 64
        + vertical_msgs_frame * (cw + 2) * 64
    )

    npe = npe_map.get(name, {})
    npe_budget = npe.get("budget_normalized_at_60fps", {})
    npe_cycles = npe.get("estimated_cycles")
    npe_clock_ghz = float(npe.get("clock_ghz", 1.5))
    npe_ms = None
    if npe_cycles is not None:
        # The NPE workload models one complete frame (all strips).
        npe_ms = float(npe_cycles) / (npe_clock_ghz * 1e6)

    io_ms = total_frame_bytes / (cfg["io_gbs"] * 1e9) * 1000.0
    compact_compute_ms = {
        "1TFLOPS_per_core": _ms(compact_flops, cores, 1.0),
        "8TFLOPS_per_core": _ms(compact_flops, cores, 8.0),
    }
    padded_compute_ms = {
        "1TFLOPS_per_core": _ms(padded_flops, cores, 1.0),
        "8TFLOPS_per_core": _ms(padded_flops, cores, 8.0),
    }
    sdd_compute_ms = {
        "1TFLOPS_per_core": _ms(sdd_flops, cores, 1.0),
        "8TFLOPS_per_core": _ms(sdd_flops, cores, 8.0),
    }

    npe_component = npe_ms if npe_ms is not None else 0.0
    host_low = 3.0                 # SDD 1080p compact G-buffer pass upper estimate
    host_stk = STK_FRAME_MS        # native STK 1.5 1920x1200 full-frame upper bound
    host_input_fraction = pixels_frame / STK_NATIVE_PIXELS
    host_stk_scaled = STK_FRAME_MS * host_input_fraction
    compute_for_budget = sdd_compute_ms["8TFLOPS_per_core"]
    serial_sdd_host_ms = host_low + io_ms + compute_for_budget + npe_component
    serial_stk_host_ms = host_stk + io_ms + compute_for_budget + npe_component
    serial_stk_scaled_ms = host_stk_scaled + io_ms + compute_for_budget + npe_component
    pipeline_stages_ms = {
        "host_igpu_stk_measured": host_stk,
        "pcie_dma": io_ms,
        "tensix_compute_plus_noc": compute_for_budget + npe_component,
    }
    pipeline_throughput_ms = max(pipeline_stages_ms.values())

    return {
        "profile": name,
        "cores": cores,
        "pixels_per_core": pixels_core,
        "pixels_per_frame": pixels_frame,
        "strips_per_frame": strips_per_frame,
        "frame_bytes": {
            "input_32B": input_bytes,
            "rgb_16B": rgb_bytes,
            "hidden_16B": hidden_bytes,
            "total": total_frame_bytes,
            "total_MiB": total_frame_bytes / 1048576.0,
            "at_60fps_GBps": total_frame_bytes * 60.0 / 1e9,
        },
        "compute": {
            "compact_model_macs_per_px": COMPACT_MACS_PER_PX,
            "padded_ttnn_macs_per_px": PADDED_MACS_PER_PX,
            "compact_total_GFLOPs": compact_flops / 1e9,
            "padded_total_GFLOPs": padded_flops / 1e9,
            "sdd_500k_params_total_GFLOPs": sdd_flops / 1e9,
            "compact_ms": compact_compute_ms,
            "padded_ms": padded_compute_ms,
            "sdd_budget_ms": sdd_compute_ms,
            "assumption": "effective per-core FPU 1 or 8 TFLOP/s; no real-silicon clock claim",
        },
        "halo": {
            "schedule": "cyclic multi-strip: strip=(step+core_gy)%S",
            "horizontal_messages_per_frame": horizontal_msgs_frame,
            "seed_messages_per_frame": seed_msgs_frame,
            "vertical_messages_per_frame": vertical_msgs_frame,
            "messages_per_frame": messages_frame,
            "bytes_per_frame": halo_bytes_frame,
            "at_60fps_MBps": halo_bytes_frame * 60.0 / 1e6,
        },
        "pcie_io": {
            "assumed_effective_GBps": cfg["io_gbs"],
            "frame_transfer_ms": io_ms,
        },
        "npe": {
            "available": npe_cycles is not None,
            "clock_ghz_assumption": npe_clock_ghz,
            "estimated_cycles": npe_cycles,
            "estimated_ms": npe_ms,
            "congestion_free_cycles": npe.get("congestion_free_cycles"),
            "overall_avg_link_util_pct": npe.get("overall_avg_link_util_pct"),
            "peak_component_avg_link_util_pct": npe.get("peak_component_avg_link_util_pct"),
            "halo_peak_component_link_util_pct": npe.get("halo_peak_component_link_util_pct"),
            "noc0_link_util_pct": npe.get("noc0_link_util_pct"),
            "noc1_link_util_pct": npe.get("noc1_link_util_pct"),
            "dram_bw_util_pct": npe.get("dram_bw_util_pct"),
            "dram_bw_util_at_60fps_pct": npe_budget.get("dram_bw_util_pct"),
            "noc_link_util_at_60fps_pct": npe_budget.get("noc_link_util_pct"),
            "budget_normalization_note": npe_budget.get("note"),
        },
        "budget": {
            "target_frame_ms": FRAME_BUDGET_MS,
            "host_igpu_sdd_ms": host_low,
            "host_stk_native_measured_ms": host_stk,
            "host_stk_native_resolution": [STK_NATIVE_WIDTH, STK_NATIVE_HEIGHT],
            "host_stk_reference_pixels": STK_NATIVE_PIXELS,
            "host_stk_input_pixels": pixels_frame,
            "host_stk_input_pixel_fraction": host_input_fraction,
            "host_stk_input_pixel_scaled_ms": host_stk_scaled,
            "host_stk_measurement_scope": "full RGB native frame at 1920x1200; profiles shade <=1920x1152 host G-Buffer input and TT upscales output",
            "stk_native_fps": STK_NATIVE_FPS,
            "serial_with_sdd_host_ms": serial_sdd_host_ms,
            "serial_with_stk_host_measured_ms": serial_stk_host_ms,
            "serial_with_stk_host_scaled_ms": serial_stk_scaled_ms,
            "serial_with_stk_host_margin_ms": FRAME_BUDGET_MS - serial_stk_host_ms,
            "pipeline_stages_ms": pipeline_stages_ms,
            "pipeline_throughput_ms": pipeline_throughput_ms,
            "pipeline_headroom_ms": FRAME_BUDGET_MS - pipeline_throughput_ms,
            "within_16_6ms_serial_stk_host": serial_stk_host_ms <= FRAME_BUDGET_MS,
            "within_16_6ms_pipeline": pipeline_throughput_ms <= FRAME_BUDGET_MS,
        },
    }


def run(npe_json: Optional[pathlib.Path], out_json: pathlib.Path, out_md: pathlib.Path) -> int:
    npe_map: dict[str, Any] = {}
    if npe_json is not None and npe_json.is_file():
        npe_map = json.loads(npe_json.read_text()).get("profiles", {})
    data = {
        "method": "NoC cycles from tt-npe cyclic Halo and I/O workloads; compute from explicit FLOP counts and numbered TFLOP/s assumptions; PCIe I/O from assumed effective GB/s per profile; host reference from STK 1.5 native 1920x1200 profile; link utilization is cycle-weighted",
        "warnings": [
            "ttsim wall time is not real-silicon FPS and is never used in this budget.",
            "Per-core FPU TFLOP/s values are labelled assumptions; replace with measured Tensix GEMM estimator data when available.",
            "The cyclic multi-strip schedule is validated by the bit-exact Python model and the 4x4 ttsim Halo probe; the production BRISC/TRISC frame pipeline is still not wired end-to-end.",
            "The STK host measurement is full RGB shading at 1920x1200; all profile host G-Buffer inputs are smaller in pixel count, so unscaled 8.716 ms is conservative for the host input pass. Pixel-scaled estimates are reported as an additional sensitivity, not a measured FPS claim.",
            "PCIe I/O milliseconds use assumed effective bandwidth (24 GB/s SimMicro/WormholeN150, 50 GB/s BlackholeP150), not measured PCIe bandwidth.",
        ],
        "profiles": {
            name: _profile_numbers(name, cfg, npe_map)
            for name, cfg in PROFILES.items()
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(data, indent=2))

    lines = [
        "# Frame-time budget evidence",
        "",
        "Target: 16.6 ms (60 FPS). Compute uses the SDD-dense 0.5M-parameter/px",
        "upper-bound MAC count at 8 TFLOP/s effective per-core FPU. NoC cycles come from the",
        "entries in `artifacts/perf/ttnpe_results.json`; NoC link utilization is weighted by",
        "each serialized component's estimated cycles. PCIe I/O time uses assumed effective",
        "bandwidth (24 GB/s SimMicro/WormholeN150, 50 GB/s BlackholeP150).",
        "",
        "| Profile | Core px | NoC ms | PCIe ms | Compute (0.5M, 8T) ms | DRAM burst % | DRAM @60fps % | Serial + SDD host | Serial + STK host | Pipeline max | Within 16.6 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    def _fmt_opt(value: Any, spec: str) -> str:
        return format(value, spec) if value is not None else "N/A"

    for name, p in data["profiles"].items():
        npe_ms = p["npe"]["estimated_ms"]
        lines.append(
            f"| {name} | {p['pixels_per_core']} | {_fmt_opt(npe_ms, '.3f')} | "
            f"{p['pcie_io']['frame_transfer_ms']:.3f} | "
            f"{p['compute']['sdd_budget_ms']['8TFLOPS_per_core']:.3f} | "
            f"{_fmt_opt(p['npe']['dram_bw_util_pct'], '.2f')} | "
            f"{_fmt_opt(p['npe']['dram_bw_util_at_60fps_pct'], '.2f')} | "
            f"{p['budget']['serial_with_sdd_host_ms']:.3f} | "
            f"{p['budget']['serial_with_stk_host_measured_ms']:.3f} | "
            f"{p['budget']['pipeline_throughput_ms']:.3f} | "
            f"{p['budget']['within_16_6ms_pipeline']} / ser={p['budget']['within_16_6ms_serial_stk_host']} |"
        )
    lines += [
        "",
        f"Host reference: SuperTuxKart 1.5 native profile on Apple M5 Pro,",
        f"1920x1200 OpenGL, {STK_NATIVE_FPS:.2f} FPS = {STK_FRAME_MS:.3f} ms/frame (unscaled host-input upper bound).",
        f"Host input pixel fractions vs 1920x1200: "
        + ", ".join(
            f"{name} {p['budget']['host_stk_input_pixel_fraction'] * 100.0:.2f}%"
            for name, p in data["profiles"].items()
        )
        + ". Unscaled 8.716 ms is conservative for the host input pass because all inputs are <= reference pixels;",
        "pixel-scaled serial sensitivities are stored in frame_budget.json (`serial_with_stk_host_scaled_ms`).",
        "",
        "`DRAM burst %` is normalized to tt-npe's own NOC-limited simulated span and may exceed 100%;",
        "it means burst I/O must be paced or overlapped with compute. `DRAM @60fps %` normalizes the",
        "same frame bytes across the full 16.6 ms budget and is the figure relevant to sustained FPS.",
        "",
    ]
    out_md.write_text("\n".join(lines))
    print(f"wrote {out_json} and {out_md}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npe-json", type=pathlib.Path, default=pathlib.Path("artifacts/perf/ttnpe_results.json"))
    parser.add_argument("--out-json", type=pathlib.Path, default=pathlib.Path("artifacts/perf/frame_budget.json"))
    parser.add_argument("--out-md", type=pathlib.Path, default=pathlib.Path("artifacts/perf/frame_budget.md"))
    args = parser.parse_args(argv)
    return run(args.npe_json, args.out_json, args.out_md)


if __name__ == "__main__":
    raise SystemExit(main())
