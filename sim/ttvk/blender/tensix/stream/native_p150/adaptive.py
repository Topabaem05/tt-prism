"""Constant-background pixel must stop at 80, not the user maximum of 200."""

from build import dest
import numpy as np

with np.load(dest / "probe.npz") as z:
    data = dict(z)
c = data["cam"]
c[:3] = 1, 1, 200
c.view("f4")[6:8] = 100, 100
np.savez(dest / "adaptive.npz", **data)
