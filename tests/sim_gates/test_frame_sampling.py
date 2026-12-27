#!/usr/bin/env python3
"""Unit checks for deterministic frame-subset planning."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim"))

from frame_sampling import (  # noqa: E402
    burst_indices,
    select_indices,
    selected_files,
    uniform_indices,
)


def main() -> int:
    uniform = uniform_indices(180, 60)
    assert len(uniform) == 60 and uniform[0] == 0 and uniform[-1] == 179
    assert uniform == sorted(set(uniform))

    burst = burst_indices(180, 3, 20)
    expected = list(range(20, 40)) + list(range(80, 100)) + list(range(140, 160))
    assert burst == expected, (burst[:5], burst[-5:])

    burst4 = burst_indices(180, 4, 15)
    assert len(burst4) == 60 and burst4 == sorted(set(burst4))
    assert burst4[:2] == [15, 16] and burst4[-2:] == [163, 164]

    metadata = select_indices(180, mode="burst", burst_segments=3, burst_length=20)
    assert metadata["source_frame_count"] == 180
    assert metadata["selected_frame_count"] == 60
    assert metadata["indices"] == expected

    files = [f"frame_{i:04d}.bin" for i in range(100)]
    selected, meta = selected_files(files, mode="burst", max_frames=80, burst_segments=2, burst_length=10)
    assert meta["source_frame_count"] == 80
    assert selected == [files[i] for i in meta["indices"]]
    assert selected[0] == files[15] and selected[-1] == files[64]

    for bad in (
        lambda: uniform_indices(10, 0),
        lambda: uniform_indices(10, 11),
        lambda: burst_indices(10, 3, 4),
        lambda: select_indices(10, mode="burst", burst_segments=0, burst_length=1),
        lambda: select_indices(10, mode="unknown"),
    ):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid sampling plan was accepted")

    print("PASS: frame sampling planner")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
