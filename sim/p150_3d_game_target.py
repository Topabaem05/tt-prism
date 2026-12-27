#!/usr/bin/env python3
"""3D-game performance target model for P150 hybrid vs RTX 5070.

The P150 is an AI accelerator without raster/ROP hardware, so the 3D-game
architecture is hybrid: the host GPU/iGPU rasterizes a low-resolution G-Buffer
(plus motion/visibility auxiliary stream in the design contract), and P150
performs neural shading, 2x super-resolution and optional frame generation.

All P150 numbers are design projections from official specs plus measured host
reference frames, not measured P150 GPU FPS.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Optional


P150_SPEC = {
    "tensix_cores": 120,
    "blockfp8_tflops": 664,
    "sram_mb": 180,
    "memory_gb": 32,
    "memory_bandwidth_gbs": 512,
    "pcie": "PCIe 5.0 x16",
    "tbp_w": 300,
}

RTX5070 = {
    "fp32_tflops": 30.9,
    "ai_tops": 988,
    "memory_gb": 12,
    "memory_bandwidth_gbs": 672,
    "tbp_w": 250,
}

# Curated independent 4K results for the RTX 5070 (see docs sources).
RTX5070_4K_BENCHMARKS = {
    "cyberpunk_2077_rt": {
        "native_fps": 43,
        "dlss4_transformer_quality_fps": 71,
        "dlss4_transformer_balanced_fps": 84,
        "dlss4_transformer_performance_fps": 100,
        "dlss4_transformer_ultra_performance_fps": 147,
        "mfg_x2_fps": 84,
        "mfg_x3_fps": 121,
        "mfg_x4_fps": 154,
        "source": "TechPowerUp RTX 5070 FE review, DLSS 4 page",
    },
    "cod_black_ops_6_4k": {
        "native_fps": 65,
        "upscale_frame_gen_fps": 89,
        "source": "PCGamesN RTX 5070 review",
    },
    "f1_24_4k": {
        "native_fps": 53,
        "upscale_frame_gen_fps": 94,
        "source": "PCGamesN RTX 5070 review",
    },
    "indiana_jones_4k": {"native_fps": 64, "source": "PCGamesN RTX 5070 review"},
    "doom_eternal_4k": {"source": "PCGamesN reports very high native FPS; omitted from conservative target"},
}

SCENARIOS = {
    "native_4k_class": {
        "target_output_fps": 60.0,
        "rtx5070_ballpark": "41-78 fps native 4K across demanding titles",
        "p150_host_stage_fps": 114.728,
        "p150_shading_ms": 4.441,
        "frame_generation_count": 0,
    },
    "dlss_performance_4k_class": {
        "target_output_fps": 100.0,
        "rtx5070_reference": "Cyberpunk 2077 RT DLSS4 Transformer Performance = 100 FPS",
        "p150_host_stage_fps": 114.728,
        "p150_shading_ms": 4.441,
        "frame_generation_count": 0,
    },
    "mfg_x4_4k_class": {
        "target_output_fps": 154.0,
        "rtx5070_reference": "Cyberpunk 2077 RT Multi Frame Generation x4 = 154 FPS from 43 native",
        "host_stage_candidates_fps": [41.0, 60.0, 71.0, 89.0, 114.728],
        "p150_shading_ms": 4.441,
        "p150_frame_generation_ms_per_generated_frame": 3.0,
        "generated_frames_per_source": 3,
    },
}

FRAME_GEN_BUDGET_MS = 3.0
HOST_STAGE_FULL_RGB_REFERENCE_FPS = 114.728065  # STK native 1920x1200, Apple M5 Pro


def hybrid_schedule(host_fps: float, shade_ms: float, gen_ms: float, generated: int) -> dict:
    """Synchronous per-source-frame model: device time = shade + N*gen."""
    device_ms_per_source = shade_ms + generated * gen_ms
    host_period_ms = 1000.0 / host_fps
    source_fps = min(host_fps, 1000.0 / device_ms_per_source)
    output_frames_per_source = generated + 1
    output_fps = output_frames_per_source * source_fps
    return {
        "host_stage_fps": host_fps,
        "host_period_ms": host_period_ms,
        "p150_ms_per_source_frame": device_ms_per_source,
        "effective_source_fps": source_fps,
        "output_fps": output_fps,
        "device_limited": device_ms_per_source > host_period_ms,
        "device_output_fps_ceiling": output_frames_per_source * 1000.0 / device_ms_per_source,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path,
                        default=pathlib.Path("artifacts/research/p150_rtx5070_3d_game_target.json"))
    parser.add_argument("--target-json", type=pathlib.Path,
                        default=pathlib.Path("artifacts/research/p150_rtx5070_target.json"))
    args = parser.parse_args(argv)
    base = json.loads(args.target_json.read_text())
    input_px = base["workload"]["input_pixels"]
    output_px = base["workload"]["output_pixels"]
    frame_bytes_32b_input = base["workload"]["frame_bytes"]
    # Design-contract extension for 3D games: separate 16B/px motion/visibility/
    # UI-mask auxiliary stream, so input becomes 48B/px.
    frame_bytes_48b_input = input_px * 48 + input_px * 16 + input_px * 16
    pcie_50gbs_ms_48b = frame_bytes_48b_input / 50e9 * 1000.0
    pcie_128gbs_ms_48b = frame_bytes_48b_input / 128e9 * 1000.0
    dram_ms_48b = frame_bytes_48b_input / (512e9) * 1000.0

    x2 = hybrid_schedule(HOST_STAGE_FULL_RGB_REFERENCE_FPS, 4.441, 3.0, 1)
    x4_host_cases = {
        f"host_{host_fps:g}fps": hybrid_schedule(host_fps, 4.441, 3.0, 3)
        for host_fps in SCENARIOS["mfg_x4_4k_class"]["host_stage_candidates_fps"]
    }

    report = {
        "method": "official P150/RTX5070 specs + independent RTX5070 4K game benchmarks + P150 dense-model roofline; design projection, not measured silicon FPS",
        "boundary": "P150 has no display/raster/RT hardware; 3D-game execution is a hybrid pipeline with host GPU/iGPU G-Buffer generation. RTX comparison is for the complete neural-shading/upscaling target, not a claim about raster or ray-tracing replacement.",
        "p150_spec": P150_SPEC,
        "rtx5070_spec": RTX5070,
        "rtx5070_4k_benchmarks": RTX5070_4K_BENCHMARKS,
        "p150_hybrid_baseline": {
            "host_stage_reference_fps": HOST_STAGE_FULL_RGB_REFERENCE_FPS,
            "host_stage_reference": "SuperTuxKart 1.5 native 1920x1200 full RGB on Apple M5 Pro (conservative upper bound for low-res G-Buffer stage)",
            "p150_dense_shading_ms": 4.441,
            "p150_dense_output_fps_ceiling": 1000.0 / 4.441,
            "p150_frame_generation_budget_ms": FRAME_GEN_BUDGET_MS,
            "dense_macs_per_input_pixel": 500000,
        },
        "design_contract_extension_3d": {
            "current_input": "32B/px G-Buffer stick",
            "3d_game_proposed_input": "32B/px G-Buffer + 16B/px motion/visibility/UI-mask auxiliary stream = 48B/px",
            "motion_stream_fields": [
                "camera_motion_vector_fp16x2 (4B)",
                "object_motion_vector_fp16x2 (4B)",
                "linear_depth_and_occlusion_mask (4B)",
                "ui_reactive_disocclusion_mask (4B)",
            ],
            "frame_bytes_3d": frame_bytes_48b_input,
            "frame_bytes_3d_mib": frame_bytes_48b_input / 1048576.0,
            "at_60fps_gbs": frame_bytes_48b_input * 60.0 / 1e9,
            "pcie_50gbs_ms": pcie_50gbs_ms_48b,
            "pcie_128gbs_ms": pcie_128gbs_ms_48b,
            "dram_512gbs_ms": dram_ms_48b,
            "p150_full120_l1_repartition": {
                "c0_48b_double_strip_bytes": 589824,
                "c1_bytes": 8192,
                "c2_weights_bytes": 184320,
                "c8_halo_bytes": 422144,
                "c16_bytes": 65536,
                "c17_bytes": 65536,
                "c24_bytes": 98304,
                "c25_bytes": 98304,
                "total_cb_bytes": 1532160,
                "total_cb_kib": 1496.25,
                "p150_l1_capacity_bytes": 1572864,
                "headroom_bytes": 40704,
                "note": "Use the 120-core 10x12 192x96 tile, 48B input double-buffer and shrink c2 to 180 KiB; dense weights are sharded/L2/GDDR-resident.",
            },
        },
        "scenarios": {
            "native_4k_60": {
                "scenario": SCENARIOS["native_4k_class"],
                "p150_pipeline_fps_model": min(
                    HOST_STAGE_FULL_RGB_REFERENCE_FPS, 1000.0 / 4.441
                ),
                "conclusion": "Host stage is the bottleneck; with the measured 114.7 FPS reference, the 4K60 native-class target is met with headroom.",
            },
            "dlss_performance_100": {
                "scenario": SCENARIOS["dlss_performance_4k_class"],
                "p150_pipeline_fps_model": min(
                    HOST_STAGE_FULL_RGB_REFERENCE_FPS, 1000.0 / 4.441
                ),
                "conclusion": "Host stage target >=100 FPS and P150 shading <=4.441 ms; the measured host reference just clears 100 FPS, so G-Buffer-only host optimization and overlap are required to match RTX 5070 DLSS Quality/Performance class reliably.",
            },
            "mfg_x4_class": {
                "scenario": SCENARIOS["mfg_x4_4k_class"],
                "source_plus_one_generated": x2,
                "host_candidates": x4_host_cases,
                "target_154fps_condition": "host G-Buffer stage >=41 FPS with P150 shade 4.441 ms + 3 x 3.0 ms generated frames = 13.441 ms per source frame (74.4 effective source FPS ceiling, 297.6 output FPS ceiling)",
                "conclusion": "At a 41 FPS heavy-title host base, P150 can theoretically reach 164 FPS output; at 71+ FPS host base the device ceiling supports ~298 FPS. Real feasibility depends on a trained frame-generation network meeting the <=3.0 ms budget and acceptable latency/quality; measure on P150 silicon before claiming the MFG class.",
            },
        },
        "architecture_targets": {
            "native_4k_min_fps": 60.0,
            "dlss_performance_min_fps": 100.0,
            "mfg_x4_min_fps": 154.0,
            "host_stage_min_fps_for_100": 100.0,
            "host_stage_min_fps_for_154_mfg": 41.0,
            "p150_shading_stage_ms": 4.5,
            "p150_generation_stage_ms": FRAME_GEN_BUDGET_MS,
            "p150_l1_p150_specific_budget_kib": 1500.0,
            "target_cores": 120,
            "target_geometry": "10x12, core 192x96, input 1920x1152, output 3840x2304 / display 3840x2160",
            "required_measures": [
                "real engine G-Buffer dump with motion vectors, depth, occlusion/reactive/UI masks",
                "trained neural supersampling and frame generation networks within per-frame budgets",
                "host G-Buffer stage >=100 FPS on the selected host GPU/iGPU or fallback base resolution",
                "real P150 Tracy/tt_llk_perf utilization and latency measurement",
            ],
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")
    print(f"native 4K60 model fps: {min(HOST_STAGE_FULL_RGB_REFERENCE_FPS, 1000.0 / 4.441):.1f}")
    print(f"x4 at host 41fps: {x4_host_cases['host_41fps']['output_fps']:.1f} output fps; at 71fps: {x4_host_cases['host_71fps']['output_fps']:.1f} output fps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
