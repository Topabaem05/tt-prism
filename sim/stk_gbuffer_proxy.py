#!/usr/bin/env python3
"""Build 32B/px tt-hyrender input sticks from a captured RGB game frame trace.

This is an explicitly labelled screen-space proxy G-Buffer: stock game builds
that do not expose engine depth/normal buffers are approximated from 60 FPS
RGB frames. The packed layout is byte-identical to the engine contract, which
lets the ttsim rendering path be stressed with real game motion and lighting
while keeping the provenance of the proxy fields transparent. The default
metadata remains SuperTuxKart 1.5; pass --source-game and --proxy-note for
another captured game trace.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Optional

import numpy as np
from PIL import Image


STICK_BYTES = 32


def _frame_features(image: np.ndarray) -> dict[str, np.ndarray]:
    rgb = image.astype(np.float32) / 255.0
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    # Edge gradients, robustly normalised per frame.
    gy, gx = np.gradient(lum)
    edge_mag = np.sqrt(gx * gx + gy * gy)
    norm = float(np.percentile(edge_mag, 95.0)) + 1e-4
    nx = np.clip(-gx / norm * 2.2, -0.95, 0.95).astype(np.float32)
    ny = np.clip(-gy / norm * 2.2, -0.95, 0.95).astype(np.float32)
    edge = np.clip(edge_mag / norm, 0.0, 1.0).astype(np.float32)
    depth = (-1.5 + 2.5 * lum).astype(np.float32)
    lx = np.clip((rgb[..., 0] - rgb[..., 2]) * 0.9 + 0.35, -0.9, 0.9).astype(np.float32)
    ly = np.clip((lum - 0.15) * 1.1 + 0.2, -0.9, 0.9).astype(np.float32)
    return {
        "rgb": rgb,
        "lum": lum,
        "nx": nx,
        "ny": ny,
        "edge": edge,
        "depth": depth,
        "lx": lx,
        "ly": ly,
    }


def build_stick(features: dict[str, np.ndarray],
                prev_features: dict[str, np.ndarray],
                width: int,
                height: int) -> bytes:
    u16 = np.empty((height, width, 16), dtype=np.uint16)

    def half(dst: int, values: np.ndarray) -> None:
        u16[..., dst] = np.asarray(values, dtype=np.float16).view(np.uint16)

    half(0, features["nx"])
    half(1, features["ny"])
    half(2, features["depth"])
    half(3, features["edge"])

    lum = features["lum"]
    rgb = features["rgb"]
    colorfulness = np.clip(np.max(rgb, axis=-1) - np.min(rgb, axis=-1), 0.0, 1.0)
    u16[..., 4] = ((lum * 31.0 + colorfulness * 7.0).astype(np.uint16)) % np.uint16(64)
    yy, xx = np.mgrid[0:height, 0:width]
    u16[..., 5] = ((xx * 251 + yy * 17) % 65535).astype(np.uint16)

    half(6, features["lx"])
    half(7, features["ly"])

    # Previous-frame hidden state approximates the iGPU-warped temporal feature.
    prev_lum = prev_features["lum"]
    prev_rgb = prev_features["rgb"]
    prev_edge = prev_features["edge"]
    half(8, prev_rgb[..., 0] - 0.5)
    half(9, prev_rgb[..., 1] - 0.5)
    half(10, prev_rgb[..., 2] - 0.5)
    half(11, prev_lum - 0.5)
    half(12, prev_edge)
    half(13, prev_features["nx"])
    half(14, prev_features["ny"])
    half(15, (prev_lum - lum) * 4.0)
    return u16.astype("<u2", copy=False).tobytes(order="C")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=72)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--source-video", type=str, default="")
    parser.add_argument("--source-game", type=str, default="SuperTuxKart 1.5")
    parser.add_argument(
        "--proxy-kind",
        type=str,
        default="screen-space normal/depth/light proxy from captured 60 FPS RGB frames",
    )
    parser.add_argument(
        "--proxy-note",
        type=str,
        default=(
            "The captured game does not expose engine G-Buffer targets in this trace. "
            "These fields are estimated from RGB/edges for end-to-end visual stress testing; "
            "they are not ground-truth engine depth/normal buffers."
        ),
    )
    parser.add_argument("--fps", type=float, default=60.0)
    args = parser.parse_args(argv)

    if args.width <= 0 or args.height <= 0 or (args.width * args.height) % 32 != 0:
        raise ValueError("width*height must be a positive multiple of 32")
    frames = sorted(args.frames_dir.glob("frame_*.png"))
    if not frames:
        raise ValueError(f"no frame_*.png found in {args.frames_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    first_image = Image.open(frames[0]).convert("RGB")
    first_image = first_image.resize((args.width, args.height), Image.Resampling.LANCZOS)
    prev_features = _frame_features(np.asarray(first_image))
    for index, path in enumerate(frames):
        image = Image.open(path).convert("RGB").resize((args.width, args.height), Image.Resampling.LANCZOS)
        features = _frame_features(np.asarray(image))
        stick = build_stick(features, prev_features, args.width, args.height)
        expected = args.width * args.height * STICK_BYTES
        if len(stick) != expected:
            raise RuntimeError(f"proxy stick size {len(stick)} != {expected}")
        (args.out_dir / f"frame_{index:04d}.bin").write_bytes(stick)
        prev_features = features

    manifest = {
        "source_game": args.source_game,
        "source_frames_dir": str(args.frames_dir),
        "source_video": args.source_video,
        "frame_count": len(frames),
        "fps": args.fps,
        "input_width": args.width,
        "input_height": args.height,
        "output_width": args.width * 2,
        "output_height": args.height * 2,
        "stick_bytes": STICK_BYTES,
        "proxy_kind": args.proxy_kind,
        "proxy_note": args.proxy_note,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(frames)} proxy G-Buffer frame(s) at {args.width}x{args.height} -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
