"""Render the unmodified splash file through the experimental P150 Cycles device.

Opt in to the fixed geometry and material approximation via TTDX_SPLASH_PROXY.
Keep sampling from the blend file and use the Combined pass without postprocessing.
"""

import os
import time
from pathlib import Path
import bpy
import _cycles

assert os.environ["TTDX_SPLASH_PROXY"]
s = bpy.context.scene
assert s.render.engine == "CYCLES" and s.frame_current == 396
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "P150"
p.refresh_devices()
for d in p.devices:
    d.use = d.type == "P150"
assert sum(d.use for d in p.devices) == 1
print("P150_DEVICES", _cycles.available_devices("P150"), flush=True)
s.cycles.device = "GPU"
s.cycles.use_denoising = False
r = s.render
r.use_border = r.film_transparent = r.use_compositing = r.use_sequencer = False
r.resolution_x = int(os.getenv("TTDX_WIDTH", "128"))
r.resolution_y = int(os.getenv("TTDX_HEIGHT", "72"))
r.resolution_percentage = 100
r.filepath = str(Path.cwd() / "demo-native.png")
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGBA"
r.image_settings.color_depth = "8"
for layer in s.view_layers:
    layer.use = layer == bpy.context.view_layer
    for prop in layer.bl_rna.properties:
        if (
            prop.identifier.startswith("use_pass_")
            and not prop.is_readonly
            and prop.type == "BOOLEAN"
        ):
            setattr(layer, prop.identifier, prop.identifier == "use_pass_combined")
print(
    "DEMO_SETTINGS",
    s.frame_current,
    r.resolution_x,
    r.resolution_y,
    s.cycles.samples,
    s.cycles.use_adaptive_sampling,
    s.cycles.adaptive_threshold,
    s.cycles.adaptive_min_samples,
    s.cycles.sampling_pattern,
    s.cycles.max_bounces,
    flush=True,
)
# Grease Pencil requests an EGL graphics context even in a headless Cycles job.
# Its strokes are outside the P150 packet. Do not start a separate raster renderer.
gp = [o for o in s.objects if o.type == "GREASEPENCIL"]
print("SKIP_GREASE_PENCIL", len(gp), flush=True)
for obj in gp:
    bpy.data.objects.remove(obj, do_unlink=True)
if hasattr(r, "use_freestyle"):
    r.use_freestyle = False
t = time.monotonic()
if bpy.ops.render.render(write_still=True) != {"FINISHED"}:
    raise RuntimeError("P150 render failed")
print("DEMO_FINISHED", time.monotonic() - t, flush=True)
