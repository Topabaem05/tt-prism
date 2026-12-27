#!/usr/bin/env python3
"""Summarize a captured-game ttsim render and build visual artifacts.

The input is the report.json produced by sim/ttsim_render_verify.py plus the
source RGB frames.  Outputs a compact summary JSON, curated sample PNGs, a
contact sheet and 60 FPS side-by-side / error comparison clips.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import statistics
import subprocess
import tempfile
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _stats(values: list[float]) -> dict[str, float]:
    return {
        "min": float(min(values)),
        "mean": float(sum(values) / len(values)),
        "max": float(max(values)),
    }


def _font(size: int = 14) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if pathlib.Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font) -> None:
    draw.rectangle([xy[0], xy[1], xy[0] + 256, xy[1] + 17], fill=(0, 0, 0))
    draw.text((xy[0] + 4, xy[1] + 1), text, fill=(255, 255, 255), font=font)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=pathlib.Path, required=True)
    parser.add_argument("--frames-dir", type=pathlib.Path, required=True)
    parser.add_argument("--render-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path)
    parser.add_argument("--game", required=True)
    parser.add_argument("--track", default="unknown")
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--sample-frames", default="0,60,120,179")
    parser.add_argument("--clip-prefix", default="game")
    args = parser.parse_args(argv)

    report = json.loads(args.report.read_text())
    frames = report["frames"]
    if not frames:
        raise ValueError("report contains no frames")
    n = len(frames)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    pcc = _stats([f["rgb_pcc"] for f in frames])
    psnr = _stats([f["rgb_psnr_db"] for f in frames])
    rgb_max = _stats([f["rgb_max_abs"] for f in frames])
    hidden_pcc = _stats([f["hidden_pcc"] for f in frames])
    hidden_max = [f["hidden_max_abs"] for f in frames]
    mean_lum = [f["output_mean_luminance"] for f in frames]
    frame_wall = [f["ttsim_frame_wall_seconds"] for f in frames]
    source_indices = [int(f.get("source_frame_index", f["frame"])) for f in frames]
    summary = {
        "source_game": args.game,
        "track": args.track,
        "frames": n,
        "fps": args.fps,
        "input_resolution": [report["width"], report["height"]],
        "output_resolution": [report["output_width"], report["output_height"]],
        "backend": "ttsim / TT-NN 0.85.0 / Blackhole",
        "dtype": report["dtype"],
        "rgb_pcc": pcc,
        "rgb_psnr_db": psnr,
        "rgb_max_abs": rgb_max,
        "hidden_pcc": hidden_pcc,
        "hidden_max_abs": {
            "max": float(max(hidden_max)),
            "mean": float(sum(hidden_max) / len(hidden_max)),
        },
        "output_mean_luminance": {
            "min": float(min(mean_lum)),
            "max": float(max(mean_lum)),
        },
        "ttsim_total_wall_seconds": float(report.get("ttsim_total_wall_seconds", 0.0)),
        "ttsim_frame_wall_seconds": {
            "median": float(statistics.median(frame_wall)),
            "mean": float(sum(frame_wall) / len(frame_wall)),
        },
        "pass_thresholds": {"pcc_min": 0.992, "psnr_db_min": 36.0, "hidden_max_abs": 0.005},
        "sampling": report.get("sampling"),
        "proxy_note": (
            "Input is a screen-space proxy G-Buffer derived from captured RGB gameplay frames; "
            "the game build does not expose engine depth/normal targets in this trace."
        ),
    }
    report_name = f"ttsim_render_report_{n}_frames.json"
    shutil.copyfile(args.report, out / report_name)
    (out / "ttsim_render_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.manifest is not None and args.manifest.is_file():
        manifest = json.loads(args.manifest.read_text())
        manifest["render_report"] = f"{out.name}/{report_name}"
        manifest["render_summary"] = "ttsim_render_summary.json"
        (out / "trace_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    source_files = sorted(args.frames_dir.glob("frame_*.png"))
    if len(source_files) < n:
        raise ValueError(f"source frame count {len(source_files)} < report frame count {n}")
    if any(index < 0 or index >= len(source_files) for index in source_indices):
        raise ValueError("report source_frame_index is outside the source frame sequence")
    requested = [int(x.strip()) for x in args.sample_frames.split(",") if x.strip()]
    samples: list[int] = []
    for index in requested:
        index = min(max(index, 0), n - 1)
        if index not in samples:
            samples.append(index)

    for index in samples:
        stem = f"frame_{index:04d}"
        for suffix in (".golden.png", ".ttsim.png", ".side_by_side.png", ".diff.png"):
            shutil.copyfile(args.render_dir / f"{stem}{suffix}", out / f"{stem}{suffix}")
        shutil.copyfile(source_files[source_indices[index]], out / f"{stem}.source.png")

    font = _font(13)
    header_h = 34
    row_h = 18 + report["output_height"]
    sheet = Image.new("RGB", (1024, header_h + row_h * len(samples)), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for col, title in enumerate(("Source game frame", "ttsim TT-NN", "Golden", "|error| x16")):
        _label(draw, (col * 256, 4), title, font)
    for row, index in enumerate(samples):
        y = header_h + row * row_h
        frame = frames[index]
        _label(
            draw,
            (0, y),
            f"{args.clip_prefix} frame {index:04d} | PCC {frame['rgb_pcc']:.6f} | PSNR {frame['rgb_psnr_db']:.3f} dB",
            font,
        )
        sources = (
            source_files[source_indices[index]],
            args.render_dir / f"frame_{index:04d}.ttsim.png",
            args.render_dir / f"frame_{index:04d}.golden.png",
            args.render_dir / f"frame_{index:04d}.diff.png",
        )
        for col, path in enumerate(sources):
            image = Image.open(path).convert("RGB")
            if image.size != (256, 144):
                image = image.resize((256, 144), Image.Resampling.LANCZOS)
            sheet.paste(image, (col * 256, y + 18))
    sheet.save(out / "contact_sheet.png")

    with tempfile.TemporaryDirectory(prefix="hyrender_game_video_") as tmp:
        tmp_path = pathlib.Path(tmp)
        side_dir = tmp_path / "side"
        tri_dir = tmp_path / "tri"
        side_dir.mkdir()
        tri_dir.mkdir()
        for index in range(n):
            gt = Image.open(source_files[source_indices[index]]).convert("RGB").resize(
                (256, 144), Image.Resampling.LANCZOS
            )
            tt = Image.open(args.render_dir / f"frame_{index:04d}.ttsim.png").convert("RGB")
            diff = Image.open(args.render_dir / f"frame_{index:04d}.diff.png").convert("RGB")
            side = Image.new("RGB", (512, 144))
            side.paste(gt, (0, 0))
            side.paste(tt, (256, 0))
            side.save(side_dir / f"frame_{index:04d}.png")
            tri = Image.new("RGB", (768, 144))
            tri.paste(gt, (0, 0))
            tri.paste(tt, (256, 0))
            tri.paste(diff, (512, 0))
            tri.save(tri_dir / f"frame_{index:04d}.png")
        for src_dir, filename in (
            (side_dir, f"{args.clip_prefix}_gt_vs_ttsim_60fps.mp4"),
            (tri_dir, f"{args.clip_prefix}_gt_ttsim_diff_60fps.mp4"),
        ):
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-framerate", str(args.fps),
                    "-i", str(src_dir / "frame_%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-preset", "medium", "-movflags", "+faststart",
                    str(out / filename),
                ],
                check=True,
            )

    print(
        f"wrote {out} ({n} frames): PCC mean {pcc['mean']:.6f}, "
        f"PSNR mean {psnr['mean']:.3f} dB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
