#!/usr/bin/env python3
"""P150 vs RTX 5070-class workload and roofline target model.

Uses official Blackhole P150 and GeForce RTX 5070 specifications plus the
existing tt-hyrender BlackholeP150 profile geometry and tt-npe Halo/I-O data.
This is a design/planning model, not a measured silicon FPS claim.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Optional


P150 = {
    "product": "Blackhole p150a",
    "tensix_cores": 120,
    "ai_clock_ghz": 1.35,
    "big_riscv_cores": 16,
    "sram_mb": 180,
    "memory_type": "GDDR6",
    "memory_gb": 32,
    "memory_bandwidth_gbs": 512,
    "blockfp8_tflops": 664,
    "pcie": "PCIe 5.0 x16",
    "tbp_w": 300,
}

RTX5070 = {
    "product": "GeForce RTX 5070",
    "architecture": "Blackwell GB205",
    "cuda_cores": 6144,
    "boost_clock_ghz": 2.51,
    "fp32_tflops": 30.9,
    "ai_tops": 988,
    "tensor_cores": 192,
    "ray_tracing_cores": 48,
    "rt_tflops": 93.6,
    "l1_kb": 6144,
    "l2_kb": 49152,
    "memory_type": "GDDR7",
    "memory_gb": 12,
    "memory_bandwidth_gbs": 672,
    "tbp_w": 250,
}

PROFILE = {
    "grid": [12, 9],
    "core_shape": [160, 128],
    "active_cores": 108,
    "input_resolution": [1920, 1152],
    "output_resolution": [3840, 2304],
    "display_crop": [3840, 2160],
    "strip_h": 32,
    "l1_cb_bytes_per_core": 1287936,
    "l1_context": "legacy cross-profile gate <=1,260 KiB/core inside P150 1,536 KiB/core L1",
}

FULL120_CANDIDATE = {
    "grid": [10, 12],
    "core_shape": [192, 96],
    "active_cores": 120,
    "input_resolution": [1920, 1152],
    "output_resolution": [3840, 2304],
    "strip_h": 32,
    "estimated_l1_cb_bytes_per_core": 1455872,
    "p150_l1_capacity_bytes": 1536 * 1024,
    "headroom_bytes": 1572864 - 1455872,
    "note": "124 KiB/core more CB footprint than 12x9 profile but fits P150 L1; exceeds conservative 1,260 KiB cross-profile gate and needs a P150-specific validation budget/update."
}

WORKLOADS = {
    "reference_compact_1504mac": 1504,
    "padded_ttnn_11264mac": 11264,
    "sdd_dense_500000mac": 500000,
}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path,
                        default=pathlib.Path("artifacts/research/p150_rtx5070_target.json"))
    parser.add_argument("--npe-json", type=pathlib.Path,
                        default=pathlib.Path("artifacts/perf/ttnpe_results.json"))
    args = parser.parse_args(argv)

    input_px = PROFILE["input_resolution"][0] * PROFILE["input_resolution"][1]
    output_px = PROFILE["output_resolution"][0] * PROFILE["output_resolution"][1]
    frame_bytes = input_px * 32 + input_px * 16 + input_px * 16
    # The P150 source measurement (SuperTuxKart 1920x1200) is scaled by pixels
    # as a sensitivity, while keeping the unscaled measurement as the bound.
    host_stk_ms = 1000.0 / 114.728065
    host_scaled_ms = host_stk_ms * input_px / (1920 * 1200)
    npe = json.loads(args.npe_json.read_text())["profiles"]["BlackholeP150"]
    npe_frame_cycles = npe["estimated_cycles"]
    npe_ms_at_1p35ghz = npe_frame_cycles / (P150["ai_clock_ghz"] * 1e6)
    npe_ms_at_1p5ghz = npe_frame_cycles / (1.5 * 1e6)
    pcie_bytes_per_s = 50e9  # conservative effective assumption from frame budget
    pcie_ms = frame_bytes / pcie_bytes_per_s * 1000.0
    pcie_raw_128gbs_ms = frame_bytes / 128e9 * 1000.0
    mem_ms = frame_bytes / (P150["memory_bandwidth_gbs"] * 1e9) * 1000.0
    peak_p150 = P150["blockfp8_tflops"] * 1e12
    peak_108 = peak_p150 * PROFILE["active_cores"] / P150["tensix_cores"]

    model_rows = {}
    for name, macs in WORKLOADS.items():
        flops = 2.0 * macs * input_px
        rows = {
            "macs_per_input_pixel": macs,
            "flops_per_frame": flops,
            "gflops_per_frame": flops / 1e9,
            "tflops_at_60fps": flops * 60.0 / 1e12,
            "p150_peak_time_ms": flops / peak_p150 * 1000.0,
            "p150_108core_peak_time_ms": flops / peak_108 * 1000.0,
            "utilization": {},
        }
        for util in (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 1.00):
            compute_ms = flops / (peak_p150 * util) * 1000.0
            serial_ms = host_stk_ms + pcie_ms + compute_ms + npe_ms_at_1p35ghz
            serial_scaled_host_ms = host_scaled_ms + pcie_ms + compute_ms + npe_ms_at_1p35ghz
            pipeline_ms = max(host_stk_ms, pcie_ms, compute_ms, npe_ms_at_1p35ghz)
            rows["utilization"][f"{int(util * 100)}pct"] = {
                "compute_stage_ms": compute_ms,
                "serial_stk_host_ms": serial_ms,
                "serial_scaled_host_ms": serial_scaled_host_ms,
                "pipeline_throughput_ms": pipeline_ms,
                "serial_within_16p6ms": serial_ms <= 1000.0 / 60.0,
                "pipeline_within_16p6ms": pipeline_ms <= 1000.0 / 60.0,
            }
        model_rows[name] = rows

    total_sram_mb = P150["sram_mb"]
    max_model_params_bfp8_gb = total_sram_mb / 1024.0
    report = {
        "method": "official specifications + profile workload roofline + existing tt-npe frame cycles; planning model, not measured P150 FPS",
        "p150": P150,
        "rtx5070": RTX5070,
        "profile": PROFILE,
        "profile_120_core_candidate": FULL120_CANDIDATE,
        "workload": {
            "input_pixels": input_px,
            "output_pixels": output_px,
            "frame_bytes": frame_bytes,
            "frame_bytes_mib": frame_bytes / 1048576.0,
            "frame_bytes_at_60fps_gbs": frame_bytes * 60.0 / 1e9,
            "host_reference_ms_1920x1200": host_stk_ms,
            "host_pixel_scaled_ms": host_scaled_ms,
            "pcie_conservative_50gbs_ms": pcie_ms,
            "pcie_theoretical_128gbs_ms": pcie_raw_128gbs_ms,
            "dram_512gbs_ms": mem_ms,
            "npe_frame_cycles": npe_frame_cycles,
            "npe_ms_at_p150_1p35ghz": npe_ms_at_1p35ghz,
            "npe_ms_at_1p5ghz": npe_ms_at_1p5ghz,
            "models": model_rows,
        },
        "design_targets": {
            "resolution": "3840x2304 full grid / 3840x2160 presentation crop at 60 fps",
            "frame_budget_ms": 1000.0 / 60.0,
            "dense_500k_compute_stage_target_ms": 4.5,
            "dense_500k_min_p150_util_for_4p5ms_pct": 100.0 * (2.0 * 500000 * input_px) / (peak_p150 * 0.0045),
            "min_serial_util_for_16p6ms_with_stk_host_pct": 100.0 * (2.0 * 500000 * input_px) / (peak_p150 * (1000.0 / 60.0 - host_stk_ms - pcie_ms - npe_ms_at_1p35ghz) / 1000.0),
            "gpu_vs_p150": {
                "P150_blockfp8_vs_RTX5070_fp8_dense_ratio": 664.0 / 246.9,
                "P150_memory_bw_vs_RTX5070_ratio": 512.0 / 672.0,
                "P150_memory_capacity_ratio": 32.0 / 12.0,
                "P150_sram_vs_RTX5070_l2_ratio": 180.0 / 48.0,
                "p150_max_onchip_bfp8_params_gb": max_model_params_bfp8_gb,
                "rtx5070_4k_raster_ballpark_fps": "41-78 fps in independent 4K game benchmarks (Cyberpunk/Starfield/Dragons Dogma/FFXIV); target 60 fps class",
            },
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")
    print(
        "dense 500k: peak {:.2f} ms/frame, 60% {:.2f} ms, 75% {:.2f} ms, 80% {:.2f} ms".format(
            model_rows["sdd_dense_500000mac"]["p150_peak_time_ms"],
            model_rows["sdd_dense_500000mac"]["utilization"]["60pct"]["compute_stage_ms"],
            model_rows["sdd_dense_500000mac"]["utilization"]["75pct"]["compute_stage_ms"],
            model_rows["sdd_dense_500000mac"]["utilization"]["80pct"]["compute_stage_ms"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
