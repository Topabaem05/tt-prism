#!/usr/bin/env python3
"""Bit-exact model of the cyclic multi-strip 2D Halo schedule.

The schedule removes the original core_h == strip_h limitation without
enlarging the c_8 circular buffer.  Core row cy processes strip
``s = (step + cy) % strips_per_core`` at every step.  Adjacent core rows are
therefore out of phase by exactly one strip: the north core processes its last
strip while the south core processes its first strip, so the shared core
boundary can be exchanged in one vertical NoC phase.

Internal strip boundaries stay inside the core:
  * s < S-1: prefetch row 1 of strip s+1 into bottom padding row H+1 and
    include that row in the horizontal NoC exchange;
  * s > 0: the previous step copied the full padded row H into top padding row
    0;
  * s == 0 starts from the north neighbour's row H (or clamp at the top edge);
  * s == S-1 ends with the south neighbour's row 1 (or clamp at the bottom
    edge).

At the start of every frame, a core row whose first scheduled strip is s0 > 0
seeds top padding row 0 from row H of its own previous strip s0-1 in the same
frame, then performs a one-row horizontal Halo exchange.  This is the frame
boundary preload; it is required because the cyclic strip order wraps inside a
frame and the predecessor strip is processed later in that same frame.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List


MASK = 0xFFFFFFFF


def pixel_value(frame: int, gx: int, gy: int) -> int:
    return ((frame * 0x9E3779B1) ^ (gy * 0x85EBCA6B) ^ (gx * 0xC2B2AE35) ^ 0x12345678) & MASK


@dataclass(frozen=True)
class Config:
    grid_x: int
    grid_y: int
    core_w: int
    core_h: int
    strip_h: int

    @property
    def strips(self) -> int:
        if self.core_h % self.strip_h != 0:
            raise ValueError("core_h must be divisible by strip_h")
        return self.core_h // self.strip_h

    @property
    def total_width(self) -> int:
        return self.grid_x * self.core_w

    @property
    def total_height(self) -> int:
        return self.grid_y * self.core_h


class CyclicHaloModel:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.s = cfg.strips
        if self.s < 1:
            raise ValueError("strips per core must be >= 1")
        self.buffers: List[List[List[int]]] = []
        for cy in range(cfg.grid_y):
            for cx in range(cfg.grid_x):
                self.buffers.append(
                    [[0 for _ in range(cfg.core_w + 2)] for _ in range(cfg.strip_h + 2)]
                )
        self.horizontal_messages = 0
        self.vertical_messages = 0

    def idx(self, cx: int, cy: int) -> int:
        return cy * self.cfg.grid_x + cx

    def reference_cell(self, frame: int, cx: int, cy: int, strip: int, row: int, col: int) -> int:
        """row and col are padded-buffer coordinates (0..H+1, 0..W+1)."""
        gx = cx * self.cfg.core_w + col - 1
        gy = cy * self.cfg.core_h + strip * self.cfg.strip_h + row - 1
        gx = min(max(gx, 0), self.cfg.total_width - 1)
        gy = min(max(gy, 0), self.cfg.total_height - 1)
        return pixel_value(frame, gx, gy)

    def stage_interior(self, frame: int, cx: int, cy: int, strip: int) -> None:
        buf = self.buffers[self.idx(cx, cy)]
        h = self.cfg.strip_h
        w = self.cfg.core_w
        for row in range(1, h + 1):
            gy = cy * self.cfg.core_h + strip * h + row - 1
            for col in range(1, w + 1):
                gx = cx * w + col - 1
                buf[row][col] = pixel_value(frame, gx, gy)

    def stage_next_strip_first_row(self, frame: int, cx: int, cy: int, strip: int) -> None:
        buf = self.buffers[self.idx(cx, cy)]
        h = self.cfg.strip_h
        w = self.cfg.core_w
        gy = cy * self.cfg.core_h + (strip + 1) * h
        for col in range(1, w + 1):
            gx = cx * w + col - 1
            buf[h + 1][col] = pixel_value(frame, gx, gy)

    def seed_top_row(self, frame: int, cx: int, cy: int, s0: int) -> None:
        buf = self.buffers[self.idx(cx, cy)]
        w = self.cfg.core_w
        gy = cy * self.cfg.core_h + s0 * self.cfg.strip_h - 1
        for col in range(1, w + 1):
            gx = cx * w + col - 1
            buf[0][col] = pixel_value(frame, gx, gy)

    def horizontal_exchange_rows(self, rows_by_cy: List[List[int]]) -> None:
        """Apply the two-direction horizontal NoC1 exchange to selected rows.

        Interior columns are untouched.  Left/right padding cells are sourced
        from the adjacent core's interior edge or clamped at the grid edge.
        """
        cfg = self.cfg
        w = cfg.core_w
        snapshot = [buf for buf in self.buffers]
        for cy in range(cfg.grid_y):
            rows = rows_by_cy[cy]
            for cx in range(cfg.grid_x):
                dst = self.buffers[self.idx(cx, cy)]
                for row in rows:
                    # East neighbour sends its leftmost interior cell to our
                    # right padding cell; west sends its rightmost to our left.
                    if cx + 1 < cfg.grid_x:
                        east = snapshot[self.idx(cx + 1, cy)]
                        dst[row][w + 1] = east[row][1]
                        self.horizontal_messages += 1
                    else:
                        dst[row][w + 1] = dst[row][w]
                    if cx > 0:
                        west = snapshot[self.idx(cx - 1, cy)]
                        dst[row][0] = west[row][w]
                        self.horizontal_messages += 1
                    else:
                        dst[row][0] = dst[row][1]

    def vertical_exchange(self, step_strip: List[int]) -> None:
        cfg = self.cfg
        h = cfg.strip_h
        row_stride = cfg.core_w + 2
        snapshot = [buf for buf in self.buffers]

        # Publish both directions before consuming semaphores.  Only the pair
        # (north strip S-1, south strip 0) touches the shared core boundary.
        for cy in range(cfg.grid_y):
            for cx in range(cfg.grid_x):
                s = step_strip[self.idx(cx, cy)]
                src = snapshot[self.idx(cx, cy)]
                if s == 0 and cy > 0:
                    north = self.buffers[self.idx(cx, cy - 1)]
                    north[h + 1] = src[1][:row_stride]
                    self.vertical_messages += 1
                if s == self.s - 1 and cy + 1 < cfg.grid_y:
                    south = self.buffers[self.idx(cx, cy + 1)]
                    south[0] = src[h][:row_stride]
                    self.vertical_messages += 1

        # Edge clamps and internal rows complete in L1.
        for cy in range(cfg.grid_y):
            for cx in range(cfg.grid_x):
                s = step_strip[self.idx(cx, cy)]
                buf = self.buffers[self.idx(cx, cy)]
                if s == 0 and cy == 0:
                    buf[0] = buf[1][:row_stride]
                if s == self.s - 1 and cy + 1 == cfg.grid_y:
                    buf[h + 1] = buf[h][:row_stride]

    def validate(self, frame: int, step_strip: List[int]) -> None:
        cfg = self.cfg
        h = cfg.strip_h
        for cy in range(cfg.grid_y):
            for cx in range(cfg.grid_x):
                i = self.idx(cx, cy)
                s = step_strip[i]
                buf = self.buffers[i]
                for row in range(h + 2):
                    for col in range(cfg.core_w + 2):
                        exp = self.reference_cell(frame, cx, cy, s, row, col)
                        got = buf[row][col]
                        if got != exp:
                            raise AssertionError(
                                f"frame={frame} core=({cx},{cy}) strip={s} "
                                f"padded=({row},{col}) exp=0x{exp:08x} got=0x{got:08x}"
                            )

    def run_frame(self, frame: int) -> None:
        cfg = self.cfg
        # Seed the top padding of each core row whose first cyclic strip is > 0.
        seeded_rows: List[int] = []
        for cy in range(cfg.grid_y):
            s0 = cy % self.s
            if s0 != 0:
                for cx in range(cfg.grid_x):
                    self.seed_top_row(frame, cx, cy, s0)
                seeded_rows.append(cy)
        if seeded_rows:
            # All cx in a given cy have the same s0, so row 0 exchange is
            # uniform across each core row.
            for cy in seeded_rows:
                row_snapshot = [
                    self.buffers[self.idx(cx, cy)][0][:] for cx in range(cfg.grid_x)
                ]
                for cx in range(cfg.grid_x):
                    buf = self.buffers[self.idx(cx, cy)]
                    if cx + 1 < cfg.grid_x:
                        buf[0][cfg.core_w + 1] = row_snapshot[cx + 1][1]
                        self.horizontal_messages += 1
                    else:
                        buf[0][cfg.core_w + 1] = buf[0][cfg.core_w]
                    if cx > 0:
                        buf[0][0] = row_snapshot[cx - 1][cfg.core_w]
                        self.horizontal_messages += 1
                    else:
                        buf[0][0] = buf[0][1]

        for step in range(self.s):
            step_strip: List[int] = [0] * (cfg.grid_x * cfg.grid_y)
            for cy in range(cfg.grid_y):
                s = (step + cy) % self.s
                for cx in range(cfg.grid_x):
                    i = self.idx(cx, cy)
                    step_strip[i] = s
                    self.stage_interior(frame, cx, cy, s)
                    if s < self.s - 1:
                        self.stage_next_strip_first_row(frame, cx, cy, s)

            # All cx in a given core row have identical s and prefetch state.
            rows_by_cy: List[List[int]] = []
            for cy in range(cfg.grid_y):
                s = step_strip[self.idx(0, cy)]
                rows = list(range(1, cfg.strip_h + 1))
                if s < self.s - 1:
                    rows.append(cfg.strip_h + 1)
                rows_by_cy.append(rows)
            self.horizontal_exchange_rows(rows_by_cy)

            self.vertical_exchange(step_strip)
            self.validate(frame, step_strip)

            # Carry the current padded bottom interior row into top padding for
            # the next strip of the same core, after sampling the current one.
            for cy in range(cfg.grid_y):
                for cx in range(cfg.grid_x):
                    i = self.idx(cx, cy)
                    s = step_strip[i]
                    if s < self.s - 1:
                        buf = self.buffers[i]
                        buf[0] = buf[cfg.strip_h][:]


def run_case(frames: int, cfg: Config) -> dict:
    model = CyclicHaloModel(cfg)
    started = time.time()
    checked = 0
    for frame in range(frames):
        model.run_frame(frame)
        checked += cfg.grid_x * cfg.grid_y * cfg.strips * (cfg.strip_h + 2) * (cfg.core_w + 2)
    elapsed = time.time() - started

    # Expected message formulas.
    gy, gx, h, s_count = cfg.grid_y, cfg.grid_x, cfg.strip_h, cfg.strips
    horizontal_main = 2 * (gx - 1) * gy * (h * s_count + (s_count - 1))
    seed_rows = sum(1 for cy in range(gy) if cy % s_count != 0)
    horizontal_seed = 2 * (gx - 1) * seed_rows
    vertical = 2 * (gy - 1) * gx
    per_frame_messages = horizontal_main + horizontal_seed + vertical
    per_frame_bytes = (horizontal_main + horizontal_seed) * 64 + vertical * (cfg.core_w + 2) * 64

    assert model.horizontal_messages + model.vertical_messages == frames * per_frame_messages, (
        model.horizontal_messages + model.vertical_messages,
        frames * per_frame_messages,
    )
    return {
        "grid": [cfg.grid_x, cfg.grid_y],
        "core_shape": [cfg.core_w, cfg.core_h],
        "strip_h": cfg.strip_h,
        "strips_per_frame": s_count,
        "frames": frames,
        "cells_checked": checked,
        "mismatches": 0,
        "horizontal_messages": model.horizontal_messages,
        "vertical_messages": model.vertical_messages,
        "messages_per_frame": per_frame_messages,
        "bytes_per_frame": per_frame_bytes,
        "elapsed_seconds": round(elapsed, 3),
        "passed": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    cases = [
        ("sim_micro_4x4_s2", Config(4, 4, 64, 64, 32)),
        ("s3_3x2", Config(3, 2, 64, 96, 32)),
        ("s4_2x3", Config(2, 3, 32, 128, 32)),
        ("single_strip_regression", Config(4, 4, 64, 32, 32)),
    ]
    results = [{"name": name, **run_case(args.frames, cfg)} for name, cfg in cases]
    payload = {
        "model": "cyclic multi-strip Halo schedule",
        "frames": args.frames,
        "cases": results,
        "all_passed": all(r["passed"] for r in results),
    }
    for r in results:
        print(
            f"PASS {r['name']}: grid={r['grid']} core={r['core_shape']} S={r['strips_per_frame']} "
            f"frames={r['frames']} checked={r['cells_checked']} messages={r['horizontal_messages'] + r['vertical_messages']}"
        )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
