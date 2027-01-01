"""Check P150 Display P3 matrices and the separately downloaded first 23 strips."""

import hashlib
import json
import numpy as np
from build import dest, artifact
from PIL import Image

cap = dest / "full-capture"
archive = dest / "transfers"


def sha(data):
    return hashlib.sha256(data).hexdigest()


frame = json.loads((cap / "frame.json").read_text())
a = np.load(cap / "full.npy", mmap_mode="r")
counts = np.load(cap / "full.samples.npy", mmap_mode="r")
p3 = np.load(cap / "strips/full.p3.npy", mmap_mode="r")
assert a.shape == p3.shape == (2160, 3840, 4)
assert np.isfinite(p3).all() and np.allclose(p3[..., 3], 1, atol=0.005)
matrix = np.array(
    [
        [0.82259287, 0.17753395, 0],
        [0.03319951, 0.9667835, 0],
        [0.01708535, 0.07239572, 0.91030148],
    ]
)
errors = []
for i in frame["strips"]:
    y = i["y"]
    block = p3[y : y + 48]
    assert sha(block) == i["display_p3"]["sha256"]
    assert (
        "C++ bridge verified 184320 pixels"
        in (cap / f"strips/y{y:04d}.log").read_text()
    )
    delta = np.abs(block[..., :3] - np.clip(a[y : y + 48, :, :3] @ matrix.T, 0, 1))
    errors.append([float(delta.mean()), float(delta.max())])
assert np.max(errors) < 0.02
assert (
    sha(a[:1104]) == "9dafabb4d63e3fe12fc2716cde3016f9d4ea3c20b9ac8d4d29c307605aae1e02"
)
assert np.array_equal(
    np.asarray(Image.open(artifact / "p150-4k.png"))[:1104],
    np.asarray(Image.open(artifact / "p150-upper.png")),
)
stats = {
    "upper_match": True,
    "p3_max_error": np.max(errors),
    "p3_mean_error": np.mean(np.array(errors)[:, 0]),
    "crop_sample_mismatch": int(
        np.count_nonzero(
            counts[1032:1128, 1856:1984] != np.load(artifact / "crop.samples.npy")
        )
    ),
    "transfers": {
        p.name: sha(p.read_bytes())
        for p in sorted(archive.glob("ttdx-*"))
        if p.suffix in (".tar", ".zip")
    },
}
print(stats)
(artifact / "verification4k.json").write_text(json.dumps(stats, indent=2) + "\n")
