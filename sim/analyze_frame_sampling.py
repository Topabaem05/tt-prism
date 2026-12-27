#!/usr/bin/env python3
"""Quantify frame-count/subsampling tradeoffs from existing ttsim reports.

This research helper reads the committed 180-frame STK/DiRT reports and the
ignored source frame sequences, then evaluates uniform, feature-coverage and
contiguous-burst subsets. It never runs ttsim; metrics are exact subsets of
the already measured per-frame report.
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
from typing import Optional

import numpy as np
from PIL import Image


GAMES = {
    "SuperTuxKart 1.5": {
        "report": "artifacts/stk15/ttsim_render_report_180_frames.json",
        "frames": ".cache/stk_trace/frames60",
    },
    "DiRT Rally 1.1.4": {
        "report": "artifacts/dirt_rally/ttsim_render_report_180_frames.json",
        "frames": ".cache/dr_trace/frames60",
    },
}


def features(paths: list[str]) -> np.ndarray:
    rows = []
    prev = None
    for path in paths:
        rgb = np.asarray(
            Image.open(path).convert("RGB").resize((64, 36), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        gy, gx = np.gradient(lum)
        edge = float(np.mean(np.sqrt(gx * gx + gy * gy)))
        temporal_diff = 0.0 if prev is None else float(np.mean(np.abs(lum - prev)))
        colorfulness = float(np.mean(np.max(rgb, axis=-1) - np.min(rgb, axis=-1)))
        hist, _ = np.histogram(lum, bins=32, range=(0, 1))
        prob = hist / hist.sum()
        entropy = float(-np.sum(prob[prob > 0] * np.log2(prob[prob > 0])))
        rows.append([
            float(lum.mean()), float(lum.std()), edge, temporal_diff,
            colorfulness, entropy,
        ])
        prev = lum
    return np.asarray(rows, dtype=np.float32)


def burst_indices(n: int, segments: int, burst_len: int) -> list[int]:
    indices: list[int] = []
    for segment in range(segments):
        center = (segment + 0.5) * n / segments
        start = int(round(center - burst_len / 2.0))
        start = max(0, min(n - burst_len, start))
        indices.extend(range(start, start + burst_len))
    return sorted(set(indices))


def feature_coverage(n: int, k: int, feats: np.ndarray) -> list[int]:
    z = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-8)
    base = int(round(0.8 * k))
    selected = list(dict.fromkeys(np.linspace(0, n - 1, base).round().astype(int).tolist()))
    while len(selected) < k:
        best_index, best_distance = -1, -1.0
        for index in range(n):
            if index in selected:
                continue
            distance = min(float(np.linalg.norm(z[index] - z[other])) for other in selected)
            if distance > best_distance:
                best_distance, best_index = distance, index
        selected.append(best_index)
    return sorted(selected)


def evaluate(psnr: np.ndarray, pcc: np.ndarray, hidden_max: np.ndarray,
             indices: list[int]) -> dict:
    return {
        "frames": len(indices),
        "indices": indices,
        "mean_psnr_error_db": float(psnr[indices].mean() - psnr.mean()),
        "mean_pcc_error": float(pcc[indices].mean() - pcc.mean()),
        "min_psnr_gap_db": float(psnr[indices].min() - psnr.min()),
        "min_pcc_gap": float(pcc[indices].min() - pcc.min()),
        "hidden_max_gap": float(hidden_max[indices].max() - hidden_max.max()),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path,
                        default=pathlib.Path("artifacts/research/frame_sampling_analysis.json"))
    args = parser.parse_args(argv)
    result = {
        "method": "exact subset evaluation over measured 180-frame per-frame reports",
        "games": {},
    }
    for game, spec in GAMES.items():
        report = json.loads(pathlib.Path(spec["report"]).read_text())
        frames = report["frames"]
        n = len(frames)
        paths = sorted(glob.glob(str(pathlib.Path(spec["frames"]) / "frame_*.png")))
        feats = features(paths[:n])
        psnr = np.asarray([f["rgb_psnr_db"] for f in frames], dtype=np.float64)
        pcc = np.asarray([f["rgb_pcc"] for f in frames], dtype=np.float64)
        hidden = np.asarray([f["hidden_max_abs"] for f in frames], dtype=np.float64)
        game_result = {
            "report": spec["report"],
            "full_frames": n,
            "full_mean": {
                "rgb_psnr_db": float(psnr.mean()),
                "rgb_pcc": float(pcc.mean()),
                "hidden_max_abs": float(hidden.mean()),
            },
            "full_extrema": {
                "min_psnr_db": float(psnr.min()),
                "min_psnr_frame": int(psnr.argmin()),
                "min_pcc": float(pcc.min()),
                "min_pcc_frame": int(pcc.argmin()),
                "max_hidden": float(hidden.max()),
                "max_hidden_frame": int(hidden.argmax()),
            },
            "methods": {},
            "bootstrap": {},
        }
        for k in (12, 20, 30, 45, 60, 90):
            methods = game_result["methods"]
            methods[f"uniform_{k}"] = evaluate(
                psnr, pcc, hidden, np.linspace(0, n - 1, k).round().astype(int).tolist()
            )
            methods[f"feature_80_20_{k}"] = evaluate(
                psnr, pcc, hidden, feature_coverage(n, k, feats)
            )
            for segments in (2, 3, 4, 5, 6, 10, 12, 15, 20, 30):
                if k % segments == 0:
                    methods[f"bursts_{segments}x{k // segments}"] = evaluate(
                        psnr, pcc, hidden, burst_indices(n, segments, k // segments)
                    )
        rng = np.random.default_rng(123)
        for k in (30, 45, 60, 90):
            sims = rng.integers(0, n, (10000, k))
            mean_psnr = psnr[sims].mean(axis=1)
            mean_pcc = pcc[sims].mean(axis=1)
            game_result["bootstrap"][f"uniform_{k}"] = {
                "psnr_mean_ci95_half_db": float(1.96 * mean_psnr.std(ddof=1)),
                "pcc_mean_ci95_half": float(1.96 * mean_pcc.std(ddof=1)),
                "psnr_mean_abs_error_p95_db": float(np.percentile(np.abs(mean_psnr - psnr.mean()), 95)),
                "pcc_mean_abs_error_p95": float(np.percentile(np.abs(mean_pcc - pcc.mean()), 95)),
                "min_psnr_within_0p05db_prob": float(np.mean(psnr[sims].min(axis=1) <= psnr.min() + 0.05)),
                "max_hidden_within_0p0002_prob": float(np.mean(hidden[sims].max(axis=1) >= hidden.max() - 0.0002)),
            }
        result["games"][game] = game_result
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
