#!/usr/bin/env python3
"""Gate G2: C++ reference backend vs NumPy/PyTorch golden and zero-light clamp."""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import tempfile
from typing import Optional

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from golden_py import golden_ref as golden  # noqa: E402

WIDTH = 256
HEIGHT = 256
OUT_W = WIDTH * 2
OUT_H = HEIGHT * 2


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def _torch_import_probe() -> bool:
    """Check torch in a child process so a broken native extension cannot abort G2."""

    try:
        result = subprocess.run(
            [sys.executable, "-c", "import torch"],
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _decode_hidden(path: pathlib.Path) -> np.ndarray:
    bits = np.fromfile(path, dtype=np.uint16)
    expected = HEIGHT * WIDTH * golden.kHiddenChannels
    if bits.size != expected:
        raise RuntimeError(f"hidden output has {bits.size} words, expected {expected}")
    values = bits.view("<f2").reshape(HEIGHT, WIDTH, golden.kHiddenChannels).astype(np.float32)
    return np.nan_to_num(values, nan=np.inf, posinf=np.inf, neginf=-np.inf)


def _decode_rgb(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    words = np.fromfile(path, dtype=np.uint32)
    expected = OUT_H * OUT_W
    if words.size != expected:
        raise RuntimeError(f"RGB output has {words.size} words, expected {expected}")
    return words.reshape(OUT_H, OUT_W), golden.decode_r11g11b10(words.reshape(OUT_H, OUT_W))


def run_gate(cli: pathlib.Path, packer: pathlib.Path) -> int:
    if not cli.is_file():
        print(f"error: hyrender_cli not found: {cli}", file=sys.stderr)
        return 2
    if not packer.is_file():
        print(f"error: hyrender_pack_weights not found: {packer}", file=sys.stderr)
        return 2

    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="hyrender-g2-") as temp_name:
        temp = pathlib.Path(temp_name)
        weights_float_path = temp / "weights.f32"
        py_packed_path = temp / "weights.py.bfp8"
        cpp_packed_path = temp / "weights.cpp.bfp8"
        normal_input_path = temp / "frame_normal.bin"
        zero_input_path = temp / "frame_zero.bin"

        weights = golden.reference_model_weights()
        weights.astype(np.float32).tofile(weights_float_path)
        py_packed = golden.pack_bfp8_b_tiles(weights, golden.kReferenceModelTiles)
        py_packed_path.write_bytes(py_packed)
        _run([
            str(packer),
            "--input", str(weights_float_path),
            "--output", str(cpp_packed_path),
            "--tile-count", str(golden.kReferenceModelTiles),
        ])
        cpp_packed = cpp_packed_path.read_bytes()
        if cpp_packed != py_packed:
            failures.append("C++ and Python BFP8_b packers differ byte-for-byte")
        else:
            print(f"BFP8_b packer parity: {len(py_packed)} bytes identical")

        normal_bytes = golden.make_deterministic_input(WIDTH, HEIGHT, frame=0, zero_light=False)
        zero_bytes = golden.make_deterministic_input(WIDTH, HEIGHT, frame=0, zero_light=True)
        normal_input_path.write_bytes(normal_bytes)
        zero_input_path.write_bytes(zero_bytes)

        rgb_path = temp / "rgb.bin"
        hidden_path = temp / "hidden.bin"
        _run([
            str(cli),
            "--profile", "SimMicro",
            "--input", str(normal_input_path),
            "--weights", str(cpp_packed_path),
            "--rgb-out", str(rgb_path),
            "--hidden-out", str(hidden_path),
        ])
        rgb_words, rgb_cpp = _decode_rgb(rgb_path)
        hidden_cpp = _decode_hidden(hidden_path)
        rgb_golden, hidden_golden = golden.shade_numpy(
            normal_bytes, cpp_packed, WIDTH, HEIGHT
        )

        similarity = golden.pcc(rgb_golden, rgb_cpp)
        psnr_db = golden.psnr(rgb_golden, rgb_cpp)
        hidden_max_abs = float(np.max(np.abs(hidden_golden - hidden_cpp)))
        hidden_similarity = golden.pcc(hidden_golden, hidden_cpp)
        rgb_max_abs = float(np.max(np.abs(rgb_golden - rgb_cpp)))

        print(f"RGB PCC: {similarity:.6f} (threshold >= 0.992)")
        print(f"RGB PSNR: {psnr_db:.3f} dB (threshold >= 36.0)")
        print(f"RGB max abs error: {rgb_max_abs:.6f}")
        print(f"hidden PCC: {hidden_similarity:.6f}; max abs error: {hidden_max_abs:.6e}")

        if not np.isfinite(similarity) or similarity < 0.992:
            failures.append(f"RGB PCC {similarity} < 0.992")
        if np.isfinite(psnr_db) and psnr_db < 36.0:
            failures.append(f"PSNR {psnr_db} dB < 36.0")
        if not np.all(np.isfinite(hidden_cpp)):
            failures.append("C++ hidden output contains non-finite values")
        if hidden_max_abs > 2.0e-3:
            failures.append(f"hidden max abs error {hidden_max_abs} > 2e-3")
        if int(np.count_nonzero(rgb_words != 0)) == 0:
            failures.append("normal-light output is entirely black")

        zero_rgb_path = temp / "rgb_zero.bin"
        zero_hidden_path = temp / "hidden_zero.bin"
        _run([
            str(cli),
            "--profile", "SimMicro",
            "--input", str(zero_input_path),
            "--weights", str(cpp_packed_path),
            "--rgb-out", str(zero_rgb_path),
            "--hidden-out", str(zero_hidden_path),
        ])
        zero_words, zero_rgb_cpp = _decode_rgb(zero_rgb_path)
        zero_mean = float(np.mean(zero_rgb_cpp))
        zero_golden, _ = golden.shade_numpy(zero_bytes, cpp_packed, WIDTH, HEIGHT)
        zero_golden_mean = float(np.mean(zero_golden))
        print(f"zero-light mean luminance: C++={zero_mean:.6e}, golden={zero_golden_mean:.6e} "
              f"(threshold <= 1e-4)")
        if zero_mean > 1.0e-4:
            failures.append(f"zero-light mean luminance {zero_mean} > 1e-4")
        if zero_golden_mean > 1.0e-4:
            failures.append(f"golden zero-light mean luminance {zero_golden_mean} > 1e-4")
        if int(np.count_nonzero(zero_words != 0)) != 0:
            print(f"note: zero-light emitted {int(np.count_nonzero(zero_words != 0))} nonzero packed word(s)")

        if _torch_import_probe():
            small_w, small_h = 32, 32
            small_bytes = golden.make_deterministic_input(small_w, small_h, frame=3)
            torch_rgb, torch_hidden = golden.shade_torch(
                small_bytes, cpp_packed, small_w, small_h
            )
            torch_rgb_np = torch_rgb.detach().cpu().numpy()
            torch_hidden_np = torch_hidden.detach().cpu().numpy()
            numpy_rgb, numpy_hidden = golden.shade_numpy(
                small_bytes, cpp_packed, small_w, small_h
            )
            torch_psnr = golden.psnr(numpy_rgb, torch_rgb_np)
            torch_hidden_err = float(np.max(np.abs(torch_hidden_np - numpy_hidden)))
            print(f"PyTorch golden parity (32x32): PSNR={torch_psnr:.3f} dB, "
                  f"hidden max abs={torch_hidden_err:.3e}")
            if np.isfinite(torch_psnr) and torch_psnr < 35.0:
                failures.append(f"PyTorch golden PSNR {torch_psnr} < 35 dB")
            if torch_hidden_err > 2.0e-3:
                failures.append(f"PyTorch golden hidden error {torch_hidden_err} > 2e-3")
        else:
            print("PyTorch not installed; optional torch golden parity skipped")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        print(f"FAILED: Gate G2 with {len(failures)} failure(s)", file=sys.stderr)
        return 1
    print("PASS: Gate G2")
    return 0


def _default_binary(name: str) -> pathlib.Path:
    for build_name in ("build", "build-release", "build-debug"):
        candidate = REPO_ROOT / build_name / name
        if candidate.is_file():
            return candidate
    return REPO_ROOT / "build" / name


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=pathlib.Path, default=_default_binary("hyrender_cli"))
    parser.add_argument(
        "--packer",
        type=pathlib.Path,
        default=_default_binary("hyrender_pack_weights"),
    )
    args = parser.parse_args(argv)
    return run_gate(args.cli, args.packer)


if __name__ == "__main__":
    raise SystemExit(main())

