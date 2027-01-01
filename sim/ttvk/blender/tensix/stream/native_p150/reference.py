"""Render a 4K control with the loaded file's actual Cycles sampling settings."""

import collections
import hashlib
import json
import time
from pathlib import Path

import bpy

scene = bpy.context.scene
r, c = scene.render, scene.cycles
out = (
    Path(__file__).resolve().parents[6]
    / "artifacts/research/blender-53/tensix/stream/native_p150"
)
out.mkdir(exist_ok=True, parents=True)


def info(nt):
    if not nt:
        return []
    return [n.type for n in nt.nodes]


settings = {
    k: getattr(c, k, None)
    for k in "samples use_adaptive_sampling adaptive_threshold adaptive_min_samples sampling_pattern use_denoising denoiser max_bounces diffuse_bounces glossy_bounces transmission_bounces transparent_max_bounces volume_bounces sample_offset seed time_limit use_auto_tile tile_size texture_limit_render".split()
}
record = dict(
    blend=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest(),
    engine=r.engine,
    frame=scene.frame_current,
    version=bpy.app.version_string,
    settings=settings,
    objects=dict(collections.Counter(o.type for o in scene.objects)),
    materials=len(bpy.data.materials),
    images=len([i for i in bpy.data.images if i.packed_file]),
    material_nodes=dict(
        collections.Counter(n for m in bpy.data.materials for n in info(m.node_tree))
    ),
    group_nodes=dict(
        collections.Counter(n for nt in bpy.data.node_groups for n in info(nt))
    ),
    size=[r.resolution_x, r.resolution_y, r.resolution_percentage],
    simplify=r.use_simplify,
    subdivision=r.simplify_subdivision_render,
)
if (
    r.engine != "CYCLES"
    or record["blend"]
    != "ad16c33ac1298c8ef32ebb6af53a6f4b20730d3a37e8c97797719bb5a9c316d4"
):
    raise RuntimeError("unexpected source")
(out / "defaults.json").write_text(json.dumps(record, indent=2) + "\n")
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "METAL"
p.refresh_devices()
for d in p.devices:
    d.use = d.type == "METAL"
gpu = [d.name for d in p.devices if d.use]
if len(gpu) != 1:
    raise RuntimeError("expected exactly one Metal GPU")
c.device = "GPU"
r.resolution_x, r.resolution_y, r.resolution_percentage = 3840, 2160, 100
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGBA"
r.image_settings.color_depth = "8"
r.filepath = str(out / "metal.png")
print("START", settings, gpu, flush=True)
start = time.monotonic()
if bpy.ops.render.render(write_still=True) != {"FINISHED"}:
    raise RuntimeError("incomplete")
record.update(
    seconds=time.monotonic() - start,
    devices=gpu,
    size=[3840, 2160, 100],
    sha256=hashlib.sha256(Path(r.filepath).read_bytes()).hexdigest(),
)
(out / "metal.json").write_text(json.dumps(record, indent=2) + "\n")
print("FINISH", record["seconds"], flush=True)
