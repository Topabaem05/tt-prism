from packet import pack, save
from build import dest, artifact
import numpy as np, json

cfg = json.loads((artifact / "defaults.json").read_text())["settings"]
tri = np.array(
    [[[-3, -3, -3], [3, -3, -3], [0, 3, -3]], [[-2, -2, -2], [0, -2, -2], [0, 2, -2]]],
    dtype="f4",
)
norm = np.zeros_like(tri)
norm[:, :, 2] = 1
uv = tri[:, :, :2]
cam = pack.camera(8, 4, 2, 5, [0.2, 0.2, 4, 2], [0.1, 0.2, 0.4], [0, 0, 1], [1, 1, 1])
save(
    dest / "probe.npz",
    cam,
    cfg,
    tri,
    norm,
    uv,
    np.array([3, 260]),
    [([1, 1, 1], 0.4, 0, 1.5, 0, 1), ([1, 1, 1], 0, 0, 1.5, 1, 0)],
    [np.full((64, 64, 3), 0.3)],
)
