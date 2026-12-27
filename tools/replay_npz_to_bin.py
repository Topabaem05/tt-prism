#!/usr/bin/env python3
"""Convert a deterministic .npz G-Buffer sequence to the native HGBR .bin format."""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys

import numpy as np


MAGIC = b"HGBR"
VERSION = 1
HEADER = struct.Struct("<4sIIIII")


def load_frames(path: pathlib.Path, layout: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        keys = list(archive.keys())
        if "frames" in archive:
            frames = np.asarray(archive["frames"])
        else:
            numbered = sorted(
                (k for k in keys if k.startswith("frame_")),
                key=lambda k: int(k.split("_", 1)[1]),
            )
            if not numbered:
                raise ValueError("npz must contain 'frames' or numbered 'frame_N' arrays")
            frames = np.stack([np.asarray(archive[k]) for k in numbered], axis=0)

    if frames.ndim != 4:
        raise ValueError(f"frames must be 4-D, got shape {frames.shape}")
    if layout == "hwc":
        expected = (frames.shape[0], frames.shape[1], frames.shape[2], 32)
        if frames.shape != expected:
            raise ValueError(f"expected [F,H,W,32] for hwc layout, got {frames.shape}")
    elif layout == "chw":
        expected = (frames.shape[0], 32, frames.shape[2], frames.shape[3])
        if frames.shape != expected:
            raise ValueError(f"expected [F,32,H,W] for chw layout, got {frames.shape}")
        frames = np.ascontiguousarray(frames.transpose(0, 2, 3, 1))
    else:
        raise ValueError("layout must be hwc or chw")
    if frames.dtype != np.uint8:
        if np.issubdtype(frames.dtype, np.integer):
            if frames.min() < 0 or frames.max() > 255:
                raise ValueError("frame bytes must be in uint8 range")
            frames = frames.astype(np.uint8)
        else:
            raise ValueError(f"frames must be integer/uint8, got dtype {frames.dtype}")
    return np.ascontiguousarray(frames, dtype=np.uint8)


def write_hgbr(frames: np.ndarray, output: pathlib.Path) -> None:
    frame_count, height, width, _ = frames.shape
    with output.open("wb") as stream:
        stream.write(HEADER.pack(MAGIC, VERSION, width, height, frame_count, 0))
        stream.write(frames.tobytes(order="C"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=pathlib.Path, help="input .npz sequence")
    parser.add_argument("output", type=pathlib.Path, help="output HGBR .bin")
    parser.add_argument("--layout", choices=("hwc", "chw"), default="hwc")
    args = parser.parse_args(argv)
    try:
        frames = load_frames(args.input, args.layout)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_hgbr(frames, args.output)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"wrote {frames.shape[0]} frame(s), {frames.shape[2]}x{frames.shape[1]}x32 bytes "
        f"-> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

