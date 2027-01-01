"""Compare decoded device output with the independent Metal and saved Cycles controls."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[6]
art = root / "artifacts/research/blender-53/tensix/stream/cycles_p150"


def compare(path1, path2):
    with Image.open(path1) as a, Image.open(path2) as b:
        if a.size != b.size:
            raise ValueError("resolution mismatch")
        lhs = np.array(a.convert("RGB"), dtype="i2")
        rhs = np.array(b.convert("RGB"), dtype="i2")
    if np.ptp(lhs) < 80 or np.ptp(rhs) < 80:
        raise ValueError("empty render")
    diff = np.abs(lhs - rhs)
    mse = np.square(diff, dtype="f4").mean(dtype="f8")
    return {
        "size": list(a.size),
        "mae": float(diff.mean()),
        "psnr_db": float(10 * np.log10(255**2 / mse)) if mse else None,
        "max": int(diff.max()),
        "different_pixels": int(np.count_nonzero(diff.max(2))),
    }


if __name__ == "__main__":
    results = {
        "blender_vs_reloaded_linear": compare(art / "blender.png", art / "film.png"),
        "example_vs_stock_cycles_metal": compare(
            art / "blender.png", art / "cycles-metal.png"
        ),
        "proxy_vs_saved_cycles_cpu": compare(
            art / "demo.png", art.parent / "shared/native.png"
        ),
    }
    print(results)
    (art / "quality.json").write_text(json.dumps(results, indent=2) + "\n")
