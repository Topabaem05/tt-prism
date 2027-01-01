"""Run in patched headless Blender only, on a free P150 with dispatch.py configured."""

import bpy
import _cycles
from pathlib import Path

p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "P150"
p.refresh_devices()
for dev in p.devices:
    dev.use = dev.type == "P150"
assert sum(d.use for d in p.devices) == 1
print("P150_DEVICES", _cycles.available_devices("P150"), flush=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.device = "GPU"
s.cycles.samples = 2
s.cycles.sampling_pattern = "TABULATED_SOBOL"
s.cycles.max_bounces = 5
s.cycles.use_denoising = False
s.cycles.use_adaptive_sampling = False
s.render.film_transparent = False
s.render.use_border = False
s.render.resolution_x = 64
s.render.resolution_y = 64
s.render.resolution_percentage = 100
l = bpy.data.objects["Light"]
l.data.type = "SUN"
l.data.angle = 0
l.data.energy = 3
cube = bpy.data.objects["Cube"]
m = bpy.data.materials.new("Reflective test")
m.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (
    0.9,
    0.1,
    0.05,
    1,
)
cube.data.materials.clear()
cube.data.materials.append(m)
s.render.filepath = str(Path.cwd() / "native.png")
s.render.image_settings.file_format = "PNG"
if bpy.ops.render.render(write_still=True) != {"FINISHED"}:
    raise RuntimeError("render failed")
print("NATIVE_FINISHED", flush=True)
