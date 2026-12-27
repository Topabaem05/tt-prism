#!/usr/bin/env python3
"""Deterministic synthetic 3D capture for the 48 B/px replay contract.

This generates engine-like shade32 + aux16 frame pairs without claiming to be
a real game-engine capture. It is a reproducible fixture for temporal SR/FG,
viewer, and capture-format work while engine instrumentation is built.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Optional

import numpy as np
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from golden_py import temporal_ref  # noqa: E402


def _shade_stick(features: np.ndarray, prev_features: np.ndarray) -> bytes:
    h, w, _ = features.shape
    u16 = np.empty((h, w, 16), dtype="<u2")
    def half(index: int, values: np.ndarray) -> None:
        u16[..., index] = np.asarray(values, dtype=np.float16).view("<u2")
    # Shading fields: oct normal, log depth, roughness/edge, material, uv,
    # light direction, and warped previous hidden.
    half(0, features[..., 0])
    half(1, features[..., 1])
    half(2, features[..., 2])
    half(3, features[..., 3])
    u16[..., 4] = (np.clip(features[..., 4], 0.0, 1.0) * 63.0).astype(np.uint16)
    yy, xx = np.mgrid[0:h, 0:w]
    u16[..., 5] = ((xx * 257 + yy * 13) % 65535).astype(np.uint16)
    half(6, features[..., 5])
    half(7, features[..., 6])
    for channel in range(8):
        half(8 + channel, prev_features[..., channel % features.shape[-1]])
    return u16.astype("<u2", copy=False).tobytes(order="C")


def generate(out_dir: pathlib.Path, width: int, height: int, frames: int) -> dict:
    if width <= 0 or height <= 0 or frames <= 0:
        raise ValueError("width/height/frames must be positive")
    if width % 2 or height % 2:
        raise ValueError("width and height must be even for 2x ground truth")
    out_dir.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    prev_features = None
    shade_hashes = []
    for frame in range(frames):
        # World background pans by one pixel per frame; bright object moves
        # two pixels per frame, giving camera + object motion vectors.
        bg_x = (xx + frame * 1.0) / max(width - 1, 1)
        bg_y = yy / max(height - 1, 1)
        object_cx = 0.25 * width + frame * 2.0
        object_cy = 0.50 * height + np.sin(frame * 0.25) * height * 0.06
        radius = max(3.0, min(width, height) * 0.10)
        dist2 = (xx - object_cx) ** 2 + (yy - object_cy) ** 2
        object_mask = dist2 <= radius * radius
        edge = np.exp(-((np.sqrt(dist2) - radius) ** 2) / 2.0).astype(np.float32)

        features = np.zeros((height, width, 7), dtype=np.float32)
        features[..., 0] = np.where(object_mask, 0.4, -0.25 + 0.1 * bg_x).astype(np.float32)
        features[..., 1] = np.where(object_mask, 0.65, 0.1 - 0.05 * bg_y).astype(np.float32)
        features[..., 2] = np.where(object_mask, 1.5, 4.0 - 1.0 * bg_y).astype(np.float32)
        features[..., 3] = np.clip(0.2 + edge, 0.0, 1.0).astype(np.float32)
        features[..., 4] = np.where(object_mask, 0.8, 0.2).astype(np.float32)
        features[..., 5] = np.clip(0.5 + 0.25 * np.sin(frame * 0.2), -1.0, 1.0).astype(np.float32)
        features[..., 6] = np.clip(0.35 + 0.15 * bg_x, -1.0, 1.0).astype(np.float32)
        if prev_features is None:
            prev_features = features.copy()

        # Auxiliary stream: camera backward MV + object-relative MV, depth,
        # occlusion/disocclusion and a static UI overlay mask.
        camera_mv = np.zeros((height, width, 2), dtype=np.float32)
        camera_mv[..., 0] = -1.0
        object_mv = np.zeros((height, width, 2), dtype=np.float32)
        object_mv[object_mask, 0] = -1.0
        linear_depth = features[..., 2].astype(np.float32)
        occlusion = np.where(edge > 0.45, temporal_ref.OCCLUDED, 0).astype(np.uint16)
        ui = np.zeros((height, width), dtype=np.uint16)
        ui_x0 = int(width * 0.80)
        ui_x1 = int(width * 0.98)
        ui_y0 = int(height * 0.84)
        ui_y1 = int(height * 0.98)
        ui[ui_y0:ui_y1, ui_x0:ui_x1] = temporal_ref.UI_HUD
        reactive = np.zeros((height, width), dtype=np.uint16)
        if frame > 0:
            reveal_x = int(max(0, object_cx - radius - 2))
            reveal_y = int(max(0, object_cy - radius))
            reactive[reveal_y : min(height, int(object_cy + radius)),
                     reveal_x : min(width, reveal_x + 3)] |= temporal_ref.DISOCLUDED
        aux_bytes = temporal_ref.pack_motion_aux(
            camera_mv, object_mv, linear_depth, occlusion, ui, reactive
        )

        stem = f"frame_{frame:04d}"
        shade_bytes = _shade_stick(features, prev_features)
        (out_dir / f"{stem}.shade32.bin").write_bytes(shade_bytes)
        (out_dir / f"{stem}.aux16.bin").write_bytes(aux_bytes)

        # Full-resolution reference RGB: sky/ground gradient + moving object + UI.
        gt_h, gt_w = height * 2, width * 2
        gy, gx = np.mgrid[0:gt_h, 0:gt_w].astype(np.float32)
        gx_n = (gx / 2.0 + frame * 1.0) / max(width - 1, 1)
        gy_n = (gy / 2.0) / max(height - 1, 1)
        rgb = np.empty((gt_h, gt_w, 3), dtype=np.float32)
        rgb[..., 0] = 0.15 + 0.55 * gx_n
        rgb[..., 1] = 0.25 + 0.45 * gy_n
        rgb[..., 2] = 0.45 + 0.25 * (1.0 - gy_n)
        gdist2 = ((gx / 2.0 - object_cx) ** 2 + (gy / 2.0 - object_cy) ** 2)
        gmask = gdist2 <= radius * radius
        rgb[gmask] = np.array([1.0, 0.45, 0.15], dtype=np.float32)
        g_ui = (gx >= ui_x0 * 2) & (gx < ui_x1 * 2) & (gy >= ui_y0 * 2) & (gy < ui_y1 * 2)
        rgb[g_ui] = np.array([0.95, 0.95, 0.98], dtype=np.float32)
        Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255.0).astype(np.uint8)).save(
            out_dir / f"{stem}.gt.png"
        )
        import hashlib
        shade_hashes.append(hashlib.sha256(shade_bytes).hexdigest())
        prev_features = features

    manifest = {
        "source_kind": "synthetic_3d_fixture",
        "note": "Deterministic synthetic capture for 48 B/px contract and temporal SR/FG tests; not a real engine dump.",
        "width": width,
        "height": height,
        "frames": frames,
        "fps": 60.0,
        "shade_stick_bytes": 32,
        "aux_stick_bytes": 16,
        "input_bytes_per_pixel": 48,
        "frame_bytes": width * height * 48,
        "output_width": width * 2,
        "output_height": height * 2,
        "shade_hashes": shade_hashes,
    }
    (out_dir / "trace_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=72)
    parser.add_argument("--frames", type=int, default=24)
    args = parser.parse_args(argv)
    manifest = generate(args.out, args.width, args.height, args.frames)
    print(f"wrote {manifest['frames']} synthetic 3D capture frame(s) at {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
