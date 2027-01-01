"""Display only fully received strips, in top-to-bottom camera order."""

import hashlib
import json
from pathlib import Path
import bpy
import numpy as np

root = Path(__file__).resolve().parents[6]
out = root / "artifacts/research/blender-53/tensix/stream/native_p150"
base = root / ".cache/tensix/native_p150"
files = sorted((base / "upper/strips").glob("y????.json"))
assert files
kernel = hashlib.sha256((base / "cycles.cpp").read_bytes()).hexdigest()
lut = hashlib.sha256((base / "table.bin").read_bytes()).hexdigest()
films = []
samples = 0
for index, f in enumerate(files):
    assert f.stem == "y%04d" % (48 * index)
    meta = json.loads(f.read_text())
    assert meta["kernel"] == kernel and meta["table"] == lut
    assert (
        not meta["sim"]
        and meta["cores"] == 110
        and meta["samples"] == 200
        and not meta["counters"]["errors"]
    )
    pixels = np.load(f.with_suffix(".npy"))
    assert (
        pixels.shape == (48, 3840, 4)
        and np.isfinite(pixels).all()
        and np.all(pixels[..., 3] == 1)
    )
    assert hashlib.sha256(pixels).hexdigest() == meta["rgba"]
    films.append(pixels)
    samples += meta["counters"]["primary"]
a = np.concatenate(films)
h = len(a)
ref = json.loads((out.parent / "shared/native.json").read_text())
s = bpy.context.scene
s.view_settings.view_transform = ref["color"]
s.view_settings.look = ref["look"]
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGBA"
s.render.image_settings.color_depth = "8"
im = bpy.data.images.new(
    "Blackhole P150", width=3840, height=h, alpha=True, float_buffer=True
)
im.pixels.foreach_set(np.ascontiguousarray(a[::-1]).ravel())
im.update()
im.save_render(str(out / "p150-upper.png"), scene=s)
bpy.data.images.remove(im)
print("UPPER", h, samples, samples / (3840 * h), hashlib.sha256(a).hexdigest())
