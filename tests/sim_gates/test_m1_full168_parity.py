#!/usr/bin/env python3
"""Gate M1-Weight: C++ full168 reference vs NumPy golden."""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from golden_py import golden_ref as golden


def make_aux(width: int, height: int) -> bytes:
    aux = np.zeros((height, width, 16), dtype=np.uint8)
    lanes = aux.view("<u2").reshape(height, width, 8)
    lanes[..., 0] = np.float16(0.25).view(np.uint16)
    lanes[..., 1] = np.float16(-0.125).view(np.uint16)
    lanes[..., 2] = np.float16(0.125).view(np.uint16)
    lanes[..., 3] = np.float16(0.0).view(np.uint16)
    lanes[..., 4] = np.float16(2.0).view(np.uint16)
    lanes[3, 5, 5] = 1
    lanes[3, 6, 6] = 1
    lanes[3, 7, 7] = 2
    return aux.tobytes()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--helper", type=pathlib.Path, required=True)
    parser.add_argument("--weights", type=pathlib.Path,
                        default=REPO_ROOT / "sim" / "reference_weights_full168.bfp8")
    args = parser.parse_args()
    width = height = 32
    shade = golden.make_deterministic_input(width, height, frame=2)
    aux = make_aux(width, height)
    packed = args.weights.read_bytes()
    assert len(packed) == golden.kFullModelPackedBytes

    rgb_ref, hidden_ref = golden.shade_numpy_full168(shade, aux, packed, width, height)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        shade_path = tmp_path / "shade32.bin"
        aux_path = tmp_path / "aux16.bin"
        rgb_path = tmp_path / "rgb.bin"
        hidden_path = tmp_path / "hidden.bin"
        shade_path.write_bytes(shade)
        aux_path.write_bytes(aux)
        subprocess.run(
            [str(args.helper), "--shade", str(shade_path), "--aux", str(aux_path),
             "--weights", str(args.weights), "--rgb-out", str(rgb_path),
             "--hidden-out", str(hidden_path)],
            check=True,
        )
        rgb_words = np.frombuffer(rgb_path.read_bytes(), dtype=np.uint32).reshape(height * 2, width * 2)
        hidden_u16 = np.frombuffer(hidden_path.read_bytes(), dtype="<u2").reshape(height, width, 8)
        rgb_cpp = golden.decode_r11g11b10(rgb_words)
        hidden_cpp = hidden_u16.copy().view("<f2").astype(np.float32)

    rgb_pcc = golden.pcc(rgb_ref, rgb_cpp)
    rgb_psnr = golden.psnr(rgb_ref, rgb_cpp)
    rgb_max = float(np.max(np.abs(rgb_ref - rgb_cpp)))
    hidden_pcc = golden.pcc(hidden_ref, hidden_cpp)
    hidden_max = float(np.max(np.abs(hidden_ref - hidden_cpp)))
    print(f"full168 parity: RGB PCC={rgb_pcc:.6f} PSNR={rgb_psnr:.3f} dB "
          f"max={rgb_max:.3e}; hidden PCC={hidden_pcc:.6f} max={hidden_max:.3e}; "
          f"rgb_max={float(rgb_ref.max()):.3f}")
    failures = []
    if rgb_pcc < 0.992:
        failures.append(f"RGB PCC {rgb_pcc} < 0.992")
    if rgb_psnr < 36.0:
        failures.append(f"RGB PSNR {rgb_psnr} < 36 dB")
    if hidden_pcc < 0.992:
        failures.append(f"hidden PCC {hidden_pcc} < 0.992")
    if not np.all(np.isfinite(rgb_cpp)) or not np.all(np.isfinite(hidden_cpp)):
        failures.append("non-finite C++ full168 output")
    if float(rgb_ref.max()) < 0.05:
        failures.append("full168 RGB output is nearly zero")

    aux_zero = np.zeros((height, width, 16), dtype=np.uint8)
    aux_zero.view("<u2").reshape(height, width, 8)[..., 4] = np.float16(2.0).view(np.uint16)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        shade_path = tmp_path / "shade32.bin"
        aux_path = tmp_path / "aux16.bin"
        rgb_path = tmp_path / "rgb.bin"
        hidden_path = tmp_path / "hidden.bin"
        shade_path.write_bytes(shade)
        aux_path.write_bytes(aux_zero.tobytes())
        subprocess.run(
            [str(args.helper), "--shade", str(shade_path), "--aux", str(aux_path),
             "--weights", str(args.weights), "--rgb-out", str(rgb_path),
             "--hidden-out", str(hidden_path)],
            check=True,
        )
        masked_cpp = golden.decode_r11g11b10(
            np.frombuffer(rgb_path.read_bytes(), dtype=np.uint32).reshape(height * 2, width * 2)
        )
        masked_ref, _ = golden.shade_numpy_full168(shade, aux_zero.tobytes(), packed, width, height)
    masked_psnr = golden.psnr(masked_ref, masked_cpp)
    print(f"full168 masked parity: PSNR={masked_psnr:.3f} dB")
    if masked_psnr < 36.0:
        failures.append(f"masked PSNR {masked_psnr} < 36 dB")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print("PASS: Gate M1 full168 reference parity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
