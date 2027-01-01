"""Create a packet for an arbitrary resolution of the fixed demo. No pixels are loaded."""

import argparse
from pathlib import Path
import numpy as np


def resize(path, dst, w, h):
    with np.load(path) as source:
        data = dict(source)
    c = data["cam"]
    if not (1 <= w <= 8192 and 1 <= h <= 8192):
        raise ValueError("invalid frame size")
    f = 4.1783853 * w / 2
    c[:2] = w, h
    c.view("<f4")[4:8] = [1 / f, 1 / f, w * 0.585, h * 0.5 - 0.14 * w * 0.25]
    np.savez(dst, **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("width", type=int)
    p.add_argument("height", type=int)
    a = p.parse_args()
    resize(a.source, a.dst, a.width, a.height)
