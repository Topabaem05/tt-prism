"""Apply identical Blender display transforms to the verified device results."""

import hashlib, json, bpy
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parents[6]
base = root / ".cache/tensix/native_p150/recovered/capture"
out = root / "artifacts/research/blender-53/tensix/stream/native_p150"
view = json.loads((out.parent / "shared/native.json").read_text())
s = bpy.context.scene
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGBA"
s.view_settings.view_transform = view["color"]
s.view_settings.look = view["look"]
for name in ("demo", "crop", "live"):
    a = np.load(base / (name + ".npy"))
    metadata = json.loads((base / (name + ".json")).read_text())
    if metadata["sim"] or metadata["rgba"] != hashlib.sha256(a).hexdigest():
        raise RuntimeError("unverified image")
    h, w, _ = a.shape
    img = bpy.data.images.new(name, width=w, height=h, alpha=True, float_buffer=True)
    img.pixels.foreach_set(np.ascontiguousarray(a[::-1]).ravel())
    img.update()
    img.save_render(str(out / (name + ".png")), scene=s)
    bpy.data.images.remove(img)
