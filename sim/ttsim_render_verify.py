#!/usr/bin/env python3
"""Render a 32B/px G-Buffer frame sequence on real TT-NN/ttsim and compare to Golden.

The arithmetic path (projection GEMM with fused SiLU, one K=160 3x3 conv
matmul with fused SiLU, output-head GEMM, and host-side energy clamp) executes
through TT-NN on the simulator-backed Blackhole device. Host code only decodes
32B sticks, performs spatial edge replication into the K=160 patch tensor,
multiplies the light gate, and packs R11G11B10/PixelShuffle output.

Run inside the tt-hyrender-ttsim container (see scripts/run_ttsim.sh).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Optional

import numpy as np
import torch
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from golden_py import golden_ref as golden  # noqa: E402
from frame_sampling import selected_files  # noqa: E402


def _weight_matrix(weights: np.ndarray, kind: str, tap: int = 0) -> np.ndarray:
    """Build a padded [in=32, out=32] B matrix for ttnn.matmul(x, B)."""

    matrix = np.zeros((32, 32), dtype=np.float32)
    if kind == "proj":
        w_proj = weights[:256].reshape(16, 16)
        matrix[:16, :16] = w_proj.T
    elif kind == "conv":
        w_conv = weights[1024 : 1024 + 1152].reshape(8, 16, 9)
        matrix[:16, :8] = w_conv[:, :, tap].T
    elif kind == "head":
        w_out = weights[2 * 1024 + 128 : 2 * 1024 + 128 + 96].reshape(12, 8)
        matrix[:8, :12] = w_out.T
    else:
        raise ValueError(f"unknown weight kind: {kind}")
    return matrix


def _conv_stack_matrix(weights: np.ndarray) -> np.ndarray:
    """Stack nine 16->8 conv tap weights into one K=160 matmul matrix."""

    matrix = np.zeros((160, 32), dtype=np.float32)
    w_conv = weights[1024 : 1024 + 1152].reshape(8, 16, 9)
    for tap in range(9):
        matrix[tap * 16 : (tap + 1) * 16, :8] = w_conv[:, :, tap].T
    return matrix


def _to_device(ttnn, array: np.ndarray, device, dtype, memory_config=None):
    tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    kwargs = {"dtype": dtype, "layout": ttnn.TILE_LAYOUT, "device": device}
    if memory_config is not None:
        kwargs["memory_config"] = memory_config
    return ttnn.from_torch(tensor, **kwargs)


def _from_device(ttnn, tensor) -> np.ndarray:
    return ttnn.to_torch(tensor).float().cpu().numpy()


def _decode_input(x_np: np.ndarray, input_bytes: bytes, width: int, height: int):
    x = golden._decode_input(input_bytes, width, height)
    x_np[:, :16] = x.reshape(-1, 16)


def _gate(x: np.ndarray) -> np.ndarray:
    lx = x[..., 6]
    ly = x[..., 7]
    mag = np.sqrt(lx * lx + ly * ly)
    gate = np.clip(np.float32(1.5) * mag, np.float32(0.0), np.float32(1.0))
    return np.where((lx == 0.0) & (ly == 0.0), np.float32(0.0), gate).astype(np.float32)


def _prepare_weights(ttnn, device, packed_weights: bytes, dtype) -> dict[str, object]:
    """Decode BFP8 weights and upload each static matrix to the device once."""

    weights = golden.unpack_bfp8_b_tiles(packed_weights, golden.kReferenceModelTiles)
    l1 = ttnn.L1_MEMORY_CONFIG
    return {
        "proj": _to_device(ttnn, _weight_matrix(weights, "proj"), device, dtype, l1),
        "conv_stack": _to_device(ttnn, _conv_stack_matrix(weights), device, dtype, l1),
        "head": _to_device(ttnn, _weight_matrix(weights, "head"), device, dtype, l1),
    }


def shade_ttnn(
    ttnn,
    device,
    input_bytes: bytes,
    device_weights: dict[str, object],
    width: int,
    height: int,
    dtype,
    retained: list,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Execute projection/conv/head arithmetic through TT-NN on ttsim."""

    m = width * height
    x_np = np.empty((m, 32), dtype=np.float32)
    _decode_input(x_np, input_bytes, width, height)
    decoded = x_np[:, :16].reshape(height, width, 16)

    w_proj = device_weights["proj"]
    w_conv_stack = device_weights["conv_stack"]
    w_head = device_weights["head"]

    x_tt = _to_device(ttnn, x_np, device, dtype)
    retained.append(x_tt)
    silu = ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)
    p_tt = ttnn.matmul(x_tt, w_proj, activation=silu)
    retained.append(p_tt)
    ttnn.synchronize_device(device)
    projection = _from_device(ttnn, p_tt)[:, :16].reshape(height, width, 16).astype(np.float32)

    padded = np.pad(projection, ((1, 1), (1, 1), (0, 0)), mode="edge")
    conv_k160 = np.zeros((m, 160), dtype=np.float32)
    for tap in range(9):
        dy, dx = divmod(tap, 3)
        patch = padded[dy : dy + height, dx : dx + width, :].reshape(m, 16)
        conv_k160[:, tap * 16 : (tap + 1) * 16] = patch
    conv_tt = _to_device(ttnn, conv_k160, device, dtype)
    retained.append(conv_tt)
    accumulator = ttnn.matmul(conv_tt, w_conv_stack, activation=silu)
    retained.append(accumulator)

    hidden_tt = accumulator
    out_tt = ttnn.matmul(hidden_tt, w_head)
    retained.append(out_tt)
    ttnn.synchronize_device(device)

    hidden = _from_device(ttnn, hidden_tt)[:, :8].reshape(height, width, 8).astype(np.float32)
    output_head = np.clip(
        _from_device(ttnn, out_tt)[:, :12].reshape(height, width, 12), 0.0, 1.0
    ).astype(np.float32)

    gate = _gate(decoded)
    subpixels = output_head * gate[..., None]
    rgb = np.empty((height * 2, width * 2, 3), dtype=np.float32)
    rgb[0::2, 0::2, :] = subpixels[..., 0:3]
    rgb[0::2, 1::2, :] = subpixels[..., 3:6]
    rgb[1::2, 0::2, :] = subpixels[..., 6:9]
    rgb[1::2, 1::2, :] = subpixels[..., 9:12]
    return rgb, hidden, {
        "projection_shape": list(projection.shape),
        "projection_min": float(projection.min()),
        "projection_max": float(projection.max()),
        "conv_taps": 9,
    }


def _write_png(path: pathlib.Path, rgb: np.ndarray) -> None:
    image = np.clip(rgb, 0.0, 1.0)
    image = np.rint(image * 255.0).astype(np.uint8)
    Image.fromarray(image).save(path)


def _load_inputs(input_path: Optional[pathlib.Path],
                 input_dir: Optional[pathlib.Path],
                 max_frames: int,
                 sampling: str,
                 frame_count: int,
                 burst_segments: int,
                 burst_length: int,
                 shard_index: int = 0,
                 shard_count: int = 1) -> tuple[list[pathlib.Path], dict]:
    if input_path is not None:
        files, metadata = selected_files(
            [input_path], mode="all", sample_count=1,
            burst_segments=1, burst_length=1,
            shard_index=shard_index, shard_count=shard_count,
        )
        metadata["requested_mode"] = sampling
        return files, metadata
    if input_dir is None:
        raise ValueError("pass --input FILE or --input-dir DIR")
    files = sorted(input_dir.glob("frame_*.bin"))
    if not files:
        raise ValueError(f"no frame_*.bin found in {input_dir}")
    return selected_files(
        files, mode=sampling, max_frames=max_frames,
        sample_count=frame_count, burst_segments=burst_segments,
        burst_length=burst_length,
        shard_index=shard_index, shard_count=shard_count,
    )


def run(args: argparse.Namespace) -> int:
    if args.width <= 0 or args.height <= 0 or (args.width * args.height) % 32 != 0:
        raise ValueError("width*height must be a positive multiple of 32")
    if args.shard_count <= 0:
        raise ValueError("--shard-count must be positive")
    if args.shard_index < 0 or args.shard_index >= args.shard_count:
        raise ValueError(f"--shard-index must be in [0, {args.shard_count})")
    import ttnn

    input_files, sampling = _load_inputs(
        args.input, args.input_dir, args.max_frames,
        args.sampling, args.frame_count, args.burst_segments, args.burst_length,
        args.shard_index, args.shard_count,
    )
    print(
        f"frame selection: mode={sampling['mode']} "
        f"selected={sampling['selected_frame_count']}/{sampling['source_frame_count']}",
        flush=True,
    )
    if sampling["shard_count"] > 1:
        print(
            f"frame shard: {sampling['shard_index']}/{sampling['shard_count']} "
            f"from {sampling['pre_shard_frame_count']} pre-shard frame(s)",
            flush=True,
        )
    packed_weights = args.weights.read_bytes()
    expected_weight_bytes = 3 * golden.kTileBytes
    if len(packed_weights) != expected_weight_bytes:
        raise ValueError(
            f"weights must be {expected_weight_bytes} bytes, got {len(packed_weights)}"
        )
    input_bytes_expected = args.width * args.height * 32
    for path in input_files:
        if path.stat().st_size != input_bytes_expected:
            raise ValueError(
                f"{path} has {path.stat().st_size} bytes, expected {input_bytes_expected}"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dtype = ttnn.bfloat8_b if args.dtype == "bfloat8_b" else ttnn.bfloat16
    t0 = time.perf_counter()
    device = ttnn.open_device(device_id=0, l1_small_size=32768)
    retained: list = []
    weight_tensors: list = []
    frame_reports = []
    try:
        device_weights = _prepare_weights(ttnn, device, packed_weights, dtype)
        weight_tensors.extend([
            device_weights["proj"], device_weights["conv_stack"], device_weights["head"]
        ])
        for index, path in enumerate(input_files):
            input_bytes = bytearray(path.read_bytes())
            if args.zero_light:
                raw = np.frombuffer(input_bytes, dtype=np.uint8).reshape(-1, 32).copy()
                raw[:, 12:16] = 0  # light_dir_env_code[2]
                input_bytes = bytearray(raw.tobytes())
            input_bytes = bytes(input_bytes)

            frame_t0 = time.perf_counter()
            rgb, hidden, detail = shade_ttnn(
                ttnn, device, input_bytes, device_weights,
                args.width, args.height, dtype, retained,
            )
            rgb_words = golden.pack_r11g11b10(rgb).astype(np.uint32)
            rgb_packed = golden.decode_r11g11b10(rgb_words)

            golden_rgb, golden_hidden = golden.shade_numpy(
                input_bytes, packed_weights, args.width, args.height
            )
            pcc = golden.pcc(golden_rgb, rgb_packed)
            psnr_db = golden.psnr(golden_rgb, rgb_packed)
            hidden_max_abs = float(np.max(np.abs(golden_hidden - hidden)))
            hidden_pcc = golden.pcc(golden_hidden, hidden)
            rgb_max_abs = float(np.max(np.abs(golden_rgb - rgb_packed)))
            zero_mean = float(np.mean(rgb_packed))

            stem = f"frame_{index:04d}"
            _write_png(args.out_dir / f"{stem}.ttsim.png", rgb_packed)
            _write_png(args.out_dir / f"{stem}.golden.png", golden_rgb)
            diff = np.abs(golden_rgb - rgb_packed)
            diff_vis = np.clip(diff * args.diff_gain, 0.0, 1.0)
            _write_png(args.out_dir / f"{stem}.diff.png", diff_vis)
            side_by_side = np.concatenate(
                [np.clip(golden_rgb, 0, 1), np.clip(rgb_packed, 0, 1), diff_vis], axis=1
            )
            _write_png(args.out_dir / f"{stem}.side_by_side.png", side_by_side)
            rgb_words.reshape(args.height * 2, args.width * 2).tofile(
                args.out_dir / f"{stem}.ttsim.rgb11.bin"
            )
            hidden.astype("<f2").tofile(args.out_dir / f"{stem}.ttsim.hidden.f16.bin")

            report = {
                "frame": index,
                "source_frame_index": sampling["indices"][index],
                "input": str(path),
                "rgb_pcc": pcc,
                "rgb_psnr_db": psnr_db,
                "rgb_max_abs": rgb_max_abs,
                "hidden_pcc": hidden_pcc,
                "hidden_max_abs": hidden_max_abs,
                "output_mean_luminance": zero_mean,
                "ttsim_frame_wall_seconds": time.perf_counter() - frame_t0,
                **detail,
            }
            frame_reports.append(report)
            print(
                f"{stem}: PCC={pcc:.6f} PSNR={psnr_db:.3f}dB "
                f"hidden_max={hidden_max_abs:.3e} mean={zero_mean:.3e}",
                flush=True,
            )

            for tensor in retained:
                try:
                    ttnn.deallocate(tensor)
                except Exception:
                    pass
            retained.clear()

            if args.zero_light and zero_mean > 1e-4:
                raise RuntimeError(f"zero-light mean luminance {zero_mean} > 1e-4")
            if pcc < 0.992 or (np.isfinite(psnr_db) and psnr_db < 36.0):
                raise RuntimeError(f"quality gate failed: PCC={pcc}, PSNR={psnr_db}")
            # The hidden state is packed to FP16 on the real device; TT-NN's
            # BFP8_b activation quantization before that pack adds ~3e-3 worst
            # case.  BF16 activations are held to the tighter 2e-3 bound.
            hidden_tolerance = 5.0e-3 if args.dtype == "bfloat8_b" else 2.0e-3
            if hidden_max_abs > hidden_tolerance:
                raise RuntimeError(f"hidden error {hidden_max_abs} > {hidden_tolerance}")
    finally:
        for tensor in weight_tensors:
            try:
                ttnn.deallocate(tensor)
            except Exception:
                pass
        try:
            ttnn.close_device(device)
        except Exception:
            pass

    summary = {
        "backend": "ttsim",
        "tt_metal_version": "0.85.0",
        "ttnn_version": "0.85.0",
        "dtype": args.dtype,
        "width": args.width,
        "height": args.height,
        "output_width": args.width * 2,
        "output_height": args.height * 2,
        "input_files": [str(p) for p in input_files],
        "sampling": sampling,
        "frames": frame_reports,
        "zero_light": bool(args.zero_light),
        "ttsim_total_wall_seconds": time.perf_counter() - t0,
    }
    summary_path = args.out_dir / ("report_zero_light.json" if args.zero_light else "report.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"PASS: ttsim TT-NN render ({len(frame_reports)} frame(s)) -> {summary_path}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=pathlib.Path)
    parser.add_argument("--input-dir", type=pathlib.Path)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--sampling", choices=("all", "uniform", "burst"), default="all")
    parser.add_argument("--frame-count", type=int, default=0,
                        help="number of frames for --sampling uniform; 0 means all selected source frames")
    parser.add_argument("--burst-segments", type=int, default=3,
                        help="number of evenly spaced temporal bursts for --sampling burst")
    parser.add_argument("--burst-length", type=int, default=20,
                        help="contiguous frames per burst for --sampling burst")
    parser.add_argument("--shard-index", type=int, default=0,
                        help="0-based parallel worker shard index applied after sampling")
    parser.add_argument("--shard-count", type=int, default=1,
                        help="number of parallel worker shards applied after sampling")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--weights", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--dtype", choices=("bfloat8_b", "bfloat16"), default="bfloat8_b")
    parser.add_argument("--zero-light", action="store_true")
    parser.add_argument("--diff-gain", type=float, default=16.0)
    args = parser.parse_args(argv)
    try:
        return run(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
