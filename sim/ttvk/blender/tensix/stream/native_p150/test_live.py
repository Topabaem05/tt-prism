"""Run with factory-startup, background Blender. Only constructs and verifies geometry."""

import bpy, sys
from pathlib import Path

h = Path(__file__).resolve().parent
sys.path.insert(0, str(h))
from live import export, np

s = bpy.context.scene
s.render.engine = "CYCLES"
s.render.resolution_x = 64
s.render.resolution_y = 64
s.render.resolution_percentage = 100
s.cycles.samples = 200
s.cycles.sampling_pattern = "TABULATED_SOBOL"
s.cycles.max_bounces = 5
s.cycles.adaptive_threshold = 0.01
s.cycles.adaptive_min_samples = 0
light = bpy.data.objects["Light"]
light.data.type = "SUN"
light.data.angle = 0
light.data.energy = 2
cube = bpy.data.objects["Cube"]
m = bpy.data.materials.new("Texture PBR")
cube.data.materials.clear()
cube.data.materials.append(m)
nt = m.node_tree
n = nt.nodes.new("ShaderNodeTexImage")
n.image = bpy.data.images.new("Checker", 64, 64)
a = np.indices((64, 64))
t = ((a[0] // 8 + a[1] // 8) % 2).astype("f4")
n.image.pixels.foreach_set(np.stack([t, 1 - t, t * 0 + 0.2, t * 0 + 1], axis=2).ravel())
bsdf = nt.nodes.get("Principled BSDF")
bsdf.inputs["Metallic"].default_value = 0.3
nt.links.new(n.outputs["Color"], bsdf.inputs["Base Color"])
bpy.ops.mesh.primitive_ico_sphere_add(
    subdivisions=2, radius=0.65, location=(0, 2.1, -0.25)
)
m = bpy.data.materials.new("Glass")
bpy.context.object.data.materials.append(m)
glass = m.node_tree.nodes.new("ShaderNodeBsdfGlass")
glass.inputs["Roughness"].default_value = 0
m.node_tree.links.new(
    glass.outputs[0], m.node_tree.get_output_node("CYCLES").inputs["Surface"]
)
p = h.parents[5] / ".cache/tensix/native_p150/live.npz"
export(bpy.context.evaluated_depsgraph_get(), p)
with np.load(p) as z:
    types = set((z["pages"][:, :, 1:, 15] & 7).ravel())
    assert {3, 4} <= types and z["textures"].max() > 0 and z["cam"][18] == 64
    print("OK", types, z["cam"][:4])
