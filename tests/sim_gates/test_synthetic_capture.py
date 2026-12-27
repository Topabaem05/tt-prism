#!/usr/bin/env python3
"""Tests for the deterministic synthetic 3D-engine capture fixture."""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim"))

from golden_py import temporal_ref  # noqa: E402
from synthetic_engine_capture import generate  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="hyrender_synth_capture_") as tmp:
        out = pathlib.Path(tmp)
        manifest = generate(out, width=64, height=36, frames=6)
        assert manifest["frames"] == 6
        assert manifest["frame_bytes"] == 64 * 36 * 48
        assert len(manifest["shade_hashes"]) == 6
        assert (out / "trace_manifest.json").is_file()

        ui_masks = []
        disocc_frames = 0
        for frame in range(6):
            stem = f"frame_{frame:04d}"
            shade_path = out / f"{stem}.shade32.bin"
            aux_path = out / f"{stem}.aux16.bin"
            gt_path = out / f"{stem}.gt.png"
            assert shade_path.stat().st_size == 64 * 36 * 32
            assert aux_path.stat().st_size == 64 * 36 * 16
            assert gt_path.is_file()
            aux = temporal_ref.unpack_motion_aux(aux_path.read_bytes(), 64, 36)
            assert np.all(aux["camera_mv"][..., 0] == -1.0)
            ui = (aux["ui_mask"] & temporal_ref.UI_HUD) != 0
            assert ui.sum() > 0, "static HUD mask must be active"
            ui_masks.append(ui)
            if np.any((aux["reactive_disocclusion_mask"] & temporal_ref.DISOCLUDED) != 0):
                disocc_frames += 1
            shade = np.frombuffer(shade_path.read_bytes(), dtype="<u2").reshape(36, 64, 16)
            assert shade.shape == (36, 64, 16)
            assert np.any(shade[..., 0] != 0), "normal field should be populated"
        assert all(np.array_equal(ui_masks[0], mask) for mask in ui_masks), "UI must be static"
        assert disocc_frames >= 1, "moving object should create disocclusion frames"

        # Same seed/args must reproduce byte-identical files.
        out2 = pathlib.Path(tmp) / "repeat"
        manifest2 = generate(out2, width=64, height=36, frames=6)
        assert manifest2["shade_hashes"] == manifest["shade_hashes"]
        for frame in range(6):
            stem = f"frame_{frame:04d}"
            assert (out / f"{stem}.aux16.bin").read_bytes() == (out2 / f"{stem}.aux16.bin").read_bytes()
            assert (out / f"{stem}.gt.png").read_bytes() == (out2 / f"{stem}.gt.png").read_bytes()

    print("PASS: synthetic 3D capture fixture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
