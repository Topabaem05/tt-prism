"""Verify one actual 4K film pixel using the same packed scene on TTsim."""

from build import dest
import numpy as np

with np.load(dest / "demo.npz") as z:
    data = dict(z)
c = data["cam"]
c[:18] = np.load(dest / "cam4k.npy")[:18]
c[:2] = 1, 1
c.view("f4")[6:8] -= [1920, 1080]
c[26:28] = 1920, 1080
np.savez(dest / "pixel.npz", **data)
