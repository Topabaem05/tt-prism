"""Verify all 45 P150 transfers, then use Blender only for the display transform."""

import bpy, json, hashlib
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parents[6]
out = root / "artifacts/research/blender-53/tensix/stream/native_p150"
base = root / ".cache/tensix/native_p150"
d = base / "full-capture"
ref = json.loads((out.parent / "shared/native.json").read_text())
meta = json.loads((d / "frame.json").read_text())
assert (
    len(meta["strips"]) == 45 and meta["size"] == [3840, 2160] and meta["rows"] == 2160
)
a = np.load(d / "full.npy", mmap_mode="r")
counts = np.load(d / "full.samples.npy", mmap_mode="r")
assert a.shape == (2160, 3840, 4) and counts.shape == (2160, 3840)
assert a.dtype == "<f4" and counts.dtype == "<u2"
assert np.isfinite(a).all() and np.all(a[..., 3] == 1)
kernel = hashlib.sha256((base / "cycles.cpp").read_bytes()).hexdigest()
table = hashlib.sha256((base / "table.bin").read_bytes()).hexdigest()
total = {}
for j, i in enumerate(meta["strips"]):
    y = j * 48
    assert i["y"] == y and i["size"] == [3840, 48]
    assert (
        i["kernel"] == kernel
        and i["table"] == table
        and i["samples"] == 200
        and i["min_samples"] == 64
    )
    assert abs(i["threshold"] - 0.01) < 1e-6 and i["bounces"] == 5
    assert (
        not i["sim"]
        and i["cores"] == 110
        and len(i["nodes"]) == 1
        and "BLACKHOLE" in i["arch"]
    )
    assert i["rgba"] == hashlib.sha256(a[y : y + 48]).hexdigest()
    c = counts[y : y + 48]
    assert np.isin(c, [80, 96, 112, 128, 144, 160, 176, 192, 200]).all()
    assert (
        dict(
            zip(
                map(str, map(int, np.unique(c))),
                map(int, np.unique(c, return_counts=True)[1]),
            )
        )
        == i["sample_counts"]
    )
    t = i["counters"]
    assert c.sum() == t["primary"] and not t["errors"]
    assert (
        t["primary"] + t["secondary"] == t["hit"] + t["miss"]
        and (c < 200).sum() == t["converged"]
    )
    for k, v in t.items():
        total[k] = total.get(k, 0) + v
crop = np.load(out / "crop.npy")
delta = abs(crop - a[1032:1128, 1856:1984])
assert float(delta.mean()) < 0.005
s = bpy.context.scene
s.view_settings.view_transform = ref["color"]
s.view_settings.look = ref["look"]
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGBA"
s.render.image_settings.color_depth = "8"
im = bpy.data.images.new(
    "Blackhole P150", width=3840, height=2160, alpha=True, float_buffer=True
)
im.pixels.foreach_set(np.ascontiguousarray(a[::-1]).ravel())
im.update()
im.save_render(str(out / "p150-4k.png"), scene=s)
bpy.data.images.remove(im)
timing = json.loads((out / "timing4k.json").read_text())
assert timing["scene"] == hashlib.sha256((base / "full.npz").read_bytes()).hexdigest()
assert timing["size"] == [3840, 2160] and timing["samples"] == 200
summary = {k: v for k, v in meta.items() if k != "strips"}
summary.update(
    counters=total,
    rgba=hashlib.sha256(a).hexdigest(),
    png=hashlib.sha256((out / "p150-4k.png").read_bytes()).hexdigest(),
    mean_spp=float(counts.mean()),
    max_spp_pixels=int((counts == 200).sum()),
    P3_seconds=sum(i["display_p3"]["seconds"] for i in meta["strips"]),
    crop_mean_error=float(delta.mean()),
    crop_max_error=float(delta.max()),
    metal_proxy_seconds=timing["median"],
    score_metal_100=100 * timing["median"] / meta["kernel_seconds"],
)
(out / "4k.json").write_text(json.dumps(summary, indent=2) + "\n")
(out / "strips.json").write_text(json.dumps(meta, indent=2) + "\n")
print(summary)
