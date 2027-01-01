"""Metal control for exactly the same reduced geometry, UVs, camera and material inputs."""

import bpy, json, time, hashlib, os
import numpy as np
from pathlib import Path
from mathutils import Vector

root = Path(__file__).resolve().parents[6]
out = root / "artifacts/research/blender-53/tensix/stream/native_p150"
base = root / ".cache/tensix/native_p150"
is_full = bool(os.getenv("TTDX_FULL"))
source = base / ("full.npz" if is_full else "demo.npz")
name = "timing4k" if is_full else "timing"
with np.load(source) as scene:
    cam = scene["cam"]
    f = cam.view("f4")
    blocks = scene["pages"].reshape(-1, 8, 16)
    rows = blocks[:, 1:][np.arange(7)[None, :] < blocks[:, 0, 7, None]]
    atlas = scene["textures"]
w, h, spp, bounces = map(int, cam[:4])


def decode(a):
    return ((a[..., None] >> np.arange(0, 24, 8)) & 255).astype("f4")


p = rows[:, :9].copy().view("f4").reshape(-1, 3)
n = decode(rows[:, 9:12]).reshape(-1, 3) - 128
n /= np.maximum(1.0e-7, np.linalg.norm(n, axis=1, keepdims=True))
uv = (
    ((rows[:, 12:15, None] >> np.array([0, 16])) & 65535).astype("f4").reshape(-1, 2)
    - 32768
) / 4096
# BRISC flips the geometric normal towards wi. Orient custom split normals
# into the geometric hemisphere before handing them to Blender.
a = p.reshape(-1, 3, 3)
ng = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
n[(n * np.repeat(ng, 3, axis=0)).sum(axis=1) < 0] *= -1
k = rows[:, 15] & ~np.uint32(8)
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
r = s.render
c = s.cycles
r.engine = "CYCLES"
r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGBA"
r.filepath = str(out / "control.png")
settings = json.loads((out / "defaults.json").read_text())["settings"]
for key in (
    "samples",
    "max_bounces",
    "diffuse_bounces",
    "glossy_bounces",
    "transmission_bounces",
    "transparent_max_bounces",
    "use_adaptive_sampling",
    "adaptive_threshold",
    "adaptive_min_samples",
    "sampling_pattern",
    "seed",
    "use_denoising",
    "denoiser",
):
    setattr(c, key, settings[key])
assert c.samples == spp and c.max_bounces == bounces
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.refresh_devices()
for dev in prefs.devices:
    dev.use = dev.type == "METAL"
gpu = [d.name for d in prefs.devices if d.use]
if len(gpu) != 1:
    raise RuntimeError("expected one Metal GPU")
c.device = "GPU"


def add(data):
    obj = bpy.data.objects.new(data.name, data)
    s.collection.objects.link(obj)
    return obj


camera = bpy.data.cameras.new("P150 camera")
s.camera = add(camera)
camera.lens = float(camera.sensor_width / (w * f[4]))
camera.shift_x = float(0.5 - f[6] / w)
camera.shift_y = float((f[7] - h * 0.5) / w)
camera.clip_start = 0.0001
light = bpy.data.lights.new("Sun", "SUN")
light.angle = 0
light.energy = float(max(f[14:17]))
light.color = f[14:17] / light.energy
add(light).rotation_euler = Vector(f[11:14]).to_track_quat("Z", "Y").to_euler()
s.world = bpy.data.worlds.new("Sky")
s.world.node_tree.nodes.get("Background").inputs["Color"].default_value = (*f[8:11], 1)
mesh = bpy.data.meshes.new("Frame 396")
obj = add(mesh)
mesh.vertices.add(len(p))
mesh.vertices.foreach_set("co", p.ravel())
mesh.loops.add(len(p))
mesh.loops.foreach_set("vertex_index", np.arange(len(p), dtype="i4"))
mesh.polygons.add(len(rows))
mesh.polygons.foreach_set("loop_start", np.arange(0, len(p), 3, dtype="i4"))
mesh.polygons.foreach_set("use_smooth", np.ones(len(rows), dtype=bool))
mesh.update(calc_edges=True)
mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.ravel())
mesh.normals_split_custom_set(n.tolist())
types, indices = np.unique(k, return_inverse=True)
images = {}
for code in types:
    idx = 32 + int(code >> 8) * 8
    kind = int(code & 7)
    color = (*f[idx : idx + 3], 1)
    rough, metal, ior, trans = f[idx + 3 : idx + 7]
    tex = int(cam[idx + 7])
    m = bpy.data.materials.new("P150 " + str(code))
    tree = m.node_tree
    tree.nodes.clear()
    bsdf = tree.nodes.new(
        "ShaderNode"
        + ["BsdfDiffuse", "BsdfTransparent", "Emission", "BsdfPrincipled", "BsdfGlass"][
            kind
        ]
    )
    tree.links.new(
        bsdf.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"]
    )
    inp = bsdf.inputs["Base Color" if kind == 3 else "Color"]
    inp.default_value = color
    if kind in (3, 4):
        bsdf.inputs["IOR"].default_value = ior
        bsdf.inputs["Roughness"].default_value = rough if kind == 3 else 0
    if kind == 3:
        bsdf.inputs["Metallic"].default_value = metal
        bsdf.inputs["Transmission Weight"].default_value = trans
    if tex:
        if tex not in images:
            im = bpy.data.images.new(
                "Image " + str(tex), 64, 64, alpha=True, float_buffer=True
            )
            data = np.ones((64, 64, 4), "f4")
            data[:, :, :3] = decode(atlas[tex - 1]) / 255
            im.pixels.foreach_set(data.ravel())
            im.update()
            images[tex] = im
        tn = tree.nodes.new("ShaderNodeTexImage")
        tn.image = images[tex]
        mix = tree.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1
        mix.inputs[1].default_value = color
        tree.links.new(tn.outputs[0], mix.inputs[2])
        tree.links.new(mix.outputs[0], inp)
    mesh.materials.append(m)
mesh.polygons.foreach_set("material_index", indices.astype("i4").ravel())
mesh.update()
view = json.loads((out.parent / "shared/native.json").read_text())
s.view_settings.view_transform = view["color"]
s.view_settings.look = view["look"]
proj = s.camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=w, y=h)
intr = [
    2 / (w * proj[0][0]),
    2 / (h * proj[1][1]),
    w * (1 - proj[0][2]) / 2,
    h * (1 + proj[1][2]) / 2,
]
assert np.allclose(intr, f[4:8]), (intr, f[4:8])
print(
    "LIGHT",
    light.color,
    light.energy,
    s.world.node_tree.nodes.get("Background").inputs["Strength"].default_value,
)
print("CONTROL", len(rows), gpu, intr, flush=True)

if os.getenv("TTDX_TIMING") or is_full:
    c.use_denoising = False
    measurements = []
    for i in range(3):
        start = time.monotonic()
        if bpy.ops.render.render(write_still=False) != {"FINISHED"}:
            raise RuntimeError("Metal render incomplete")
        measurements.append(time.monotonic() - start)
    bpy.data.images["Render Result"].save_render(str(out / (name + ".png")), scene=s)
    (out / (name + ".json")).write_text(
        json.dumps(
            dict(
                devices=gpu,
                seconds=measurements,
                median=float(np.median(measurements)),
                size=[w, h],
                bounces=c.max_bounces,
                threshold=c.adaptive_threshold,
                denoise=c.use_denoising,
                samples=c.samples,
                scene=hashlib.sha256(source.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )
    print("TIMINGS", measurements, flush=True)
else:
    start = time.monotonic()
    assert bpy.ops.render.render(write_still=True) == {"FINISHED"}
    elapsed = time.monotonic() - start
    (out / "control.json").write_text(
        json.dumps(
            dict(
                devices=gpu,
                size=[w, h],
                triangles=len(rows),
                samples=c.samples,
                threshold=c.adaptive_threshold,
                denoise=c.use_denoising,
                bounces=c.max_bounces,
                seconds=elapsed,
                scene=hashlib.sha256(source.read_bytes()).hexdigest(),
                sha256=hashlib.sha256(Path(r.filepath).read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )
    print("FINISHED", elapsed, flush=True)
