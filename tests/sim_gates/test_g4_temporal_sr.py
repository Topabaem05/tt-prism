#!/usr/bin/env python3
"""Unit tests for the deterministic 3D-game temporal SR/FG golden reference."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from golden_py import temporal_ref as temporal  # noqa: E402


def blank_aux(width: int, height: int, mv_x: float = 0.0, mv_y: float = 0.0):
    cam = np.zeros((height, width, 2), dtype=np.float32)
    obj = np.zeros((height, width, 2), dtype=np.float32)
    obj[..., 0] = mv_x
    obj[..., 1] = mv_y
    depth = np.linspace(0.1, 1.0, width * height, dtype=np.float32).reshape(height, width)
    return temporal.pack_motion_aux(
        cam, obj, depth,
        np.zeros((height, width), dtype=np.uint16),
        np.zeros((height, width), dtype=np.uint16),
        np.zeros((height, width), dtype=np.uint16),
    )


def test_pack_unpack() -> None:
    h, w = 3, 4
    cam = np.zeros((h, w, 2), dtype=np.float32)
    cam[..., 0] = 0.5
    cam[..., 1] = -1.0
    obj = np.zeros((h, w, 2), dtype=np.float32)
    obj[..., 0] = -2.5
    obj[..., 1] = 0.25
    depth = np.full((h, w), 0.75, dtype=np.float32)
    occ = np.full((h, w), temporal.OCCLUDED, dtype=np.uint16)
    ui = np.full((h, w), temporal.UI_HUD | temporal.UI_SUBTITLE, dtype=np.uint16)
    reactive = np.full((h, w), temporal.REACTIVE | temporal.DISOCLUDED, dtype=np.uint16)
    data = temporal.pack_motion_aux(cam, obj, depth, occ, ui, reactive)
    assert len(data) == w * h * 16
    unpacked = temporal.unpack_motion_aux(data, w, h)
    assert np.array_equal(unpacked["camera_mv"], cam)
    assert np.array_equal(unpacked["object_mv"], obj)
    assert np.array_equal(unpacked["linear_depth"], depth)
    assert np.array_equal(unpacked["occlusion_mask"], occ)
    assert np.array_equal(unpacked["ui_mask"], ui)
    assert np.array_equal(unpacked["reactive_disocclusion_mask"], reactive)
    raw = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 16)
    assert np.array_equal(raw[0, 0, 12:16], np.array([3, 0, 3, 0], dtype=np.uint8))


def test_motion_warp_and_history_masks() -> None:
    h, w = 32, 48
    prev = np.zeros((h, w, 3), dtype=np.float32)
    cur = np.zeros((h, w, 3), dtype=np.float32)
    prev_h = np.zeros((h, w, 2), dtype=np.float32)
    cur_h = np.zeros((h, w, 2), dtype=np.float32)
    prev[8:16, 8:16, :] = 0.8
    cur[8:16, 12:20, :] = 0.8
    prev_h[8:16, 8:16, :] = 0.4
    cur_h[8:16, 12:20, :] = 0.4

    aux_bytes = blank_aux(w, h, mv_x=-4.0, mv_y=0.0)
    aux = temporal.unpack_motion_aux(aux_bytes, w, h)
    # Mark a translated square/region as disoccluded.
    aux["reactive_disocclusion_mask"][8:16, 14:18] = temporal.DISOCLUDED
    # Mark a UI overlay region that must never be replaced by history.
    ui_region = np.zeros((h, w), dtype=bool)
    ui_region[24:28, 4:20] = True
    aux["ui_mask"][ui_region] = temporal.UI_HUD
    cur[ui_region] = 0.65
    prev[ui_region] = 0.1

    warped_rgb, warped_hidden, valid = temporal.warp_previous(prev, prev_h, aux, w, h)
    assert np.array_equal(warped_rgb[8:16, 12:20, :], cur[8:16, 12:20, :])
    assert np.array_equal(warped_hidden[8:16, 12:20, :], cur_h[8:16, 12:20, :])
    assert not valid[8:16, 14:18].any(), "disoccluded pixels must reject history"
    assert valid[8:16, 12:14].all(), "valid motion pixels must accept history"

    out_rgb, out_hidden, stats = temporal.temporal_sr(
        prev, prev_h, cur, cur_h, aux, w, h, history_weight=0.35
    )
    assert np.array_equal(out_rgb[ui_region], cur[ui_region]), "UI must come from current frame"
    assert np.array_equal(out_hidden[ui_region], cur_h[ui_region])
    assert np.allclose(out_rgb[8:16, 14:18], cur[8:16, 14:18]), "disocclusion must fall back to current"
    expected = 0.35 * 0.8 + 0.65 * 0.8
    assert np.allclose(out_rgb[8:16, 12:14], expected, atol=1e-6)
    assert 0.0 < stats["history_valid_fraction"] < 1.0
    assert 0.0 < stats["history_used_fraction"] < stats["history_valid_fraction"]
    assert stats["ui_fraction"] == float(ui_region.mean())


def test_frame_generation_and_metrics() -> None:
    h, w = 32, 48
    prev = np.zeros((h, w, 3), dtype=np.float32)
    nxt = np.zeros((h, w, 3), dtype=np.float32)
    prev[8:16, 8:16, :] = 1.0
    nxt[8:16, 12:20, :] = 1.0
    aux_next = temporal.unpack_motion_aux(blank_aux(w, h, mv_x=-4.0), w, h)
    disocc = np.zeros((h, w), dtype=bool)
    disocc[2:6, 20:30] = True
    aux_next["reactive_disocclusion_mask"][disocc] = temporal.DISOCLUDED
    ui = np.zeros((h, w), dtype=bool)
    ui[26:30, 2:18] = True
    aux_next["ui_mask"][ui] = temporal.UI_HUD
    nxt[ui] = 0.9
    prev[ui] = 0.2

    mid, fallback = temporal.frame_generate(prev, nxt, aux_next, w, h, alpha=0.5)
    mid2, _ = temporal.frame_generate(prev, nxt, aux_next, w, h, alpha=0.5)
    assert np.array_equal(mid, mid2), "frame generation must be deterministic"
    assert np.array_equal(mid[ui], nxt[ui]), "UI pixels must preserve the anchor frame"
    assert np.array_equal(mid[disocc], nxt[disocc]), "disoccluded region must fallback"
    assert np.all(fallback[disocc]) and np.all(fallback[ui])
    # Midpoint square should be bright in the interpolated central band.
    assert float(mid[10:14, 10:18].mean()) > 0.8
    assert float(mid[0:2, :, :].max()) < 1e-6

    # alpha endpoints preserve the corresponding frame when MV=0.
    zero_aux = temporal.unpack_motion_aux(blank_aux(w, h), w, h)
    p, _ = temporal.frame_generate(prev, nxt, zero_aux, w, h, alpha=0.0)
    n, _ = temporal.frame_generate(prev, nxt, zero_aux, w, h, alpha=1.0)
    assert np.array_equal(p, prev)
    assert np.array_equal(n, nxt)
    assert np.isclose(temporal.pcc(prev, prev), 1.0)
    assert np.isclose(temporal.psnr(prev, prev), float("inf")) or temporal.psnr(prev, prev) > 200.0
    assert np.isfinite(temporal.pcc(prev, nxt))
    assert np.isfinite(temporal.psnr(prev, nxt))


def main() -> int:
    test_pack_unpack()
    test_motion_warp_and_history_masks()
    test_frame_generation_and_metrics()
    print("PASS: temporal SR/frame-generation golden reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
