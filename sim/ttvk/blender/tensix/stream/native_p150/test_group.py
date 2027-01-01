"""A real nested Cycles material from Blender, with an independently known atlas."""

import os
from pathlib import Path
import sys
import bpy
import numpy as np

h = Path(__file__).resolve().parent
s = bpy.context.scene
s.render.engine = "CYCLES"
r = s.render
r.resolution_percentage = 100
r.resolution_x = r.resolution_y = 64
s.cycles.sampling_pattern = "TABULATED_SOBOL"
s.cycles.samples = 2
s.cycles.use_adaptive_sampling = s.cycles.use_denoising = False
s.cycles.max_bounces = 5
sun = bpy.data.objects["Light"].data
sun.type = "SUN"
sun = bpy.data.objects["Light"].data
sun.angle = 0
sun.energy = 4
m = bpy.data.materials.new("Tensix color")
cube = bpy.data.objects["Cube"]
cube.data.materials.clear()
cube.data.materials.append(m)
tree = m.node_tree
g = bpy.data.node_groups.new("P150 Group", "ShaderNodeTree")
g.interface.new_socket(name="Image", in_out="INPUT", socket_type="NodeSocketColor")
g.interface.new_socket(name="Surface", in_out="OUTPUT", socket_type="NodeSocketShader")
i = g.nodes.new("NodeGroupInput")
o = g.nodes.new("NodeGroupOutput")
mix = g.nodes.new("ShaderNodeMix")
mix.data_type = "RGBA"
mix.inputs[0].default_value = 0.25
mix.inputs[7].default_value = (0, 0, 1, 1)
g.links.new(i.outputs[0], mix.inputs[6])
bsdf = g.nodes.new("ShaderNodeBsdfPrincipled")
g.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
g.links.new(bsdf.outputs[0], o.inputs[0])
inst = tree.nodes.new("ShaderNodeGroup")
inst.node_tree = g
tree.links.new(inst.outputs[0], tree.get_output_node("CYCLES").inputs[0])
img = tree.nodes.new("ShaderNodeTexImage")
img.image = bpy.data.images.new("Checker", 64, 64, float_buffer=True)
a = np.indices((64, 64))
t = ((a[0] // 8 + a[1] // 8) % 2).astype("f4")
img.image.pixels.foreach_set(np.stack([t, 1 - t, t * 0, t * 0 + 1], axis=2).ravel())
uv = tree.nodes.new("ShaderNodeTexCoord")
tree.links.new(uv.outputs["UV"], img.inputs[0])
tree.links.new(img.outputs[0], inst.inputs[0])
if os.getenv("TTDX_DISPATCH"):
    s.cycles.device = "GPU"
    r.image_settings.file_format = "PNG"
    r.filepath = str(Path.cwd() / "group.png")
    assert bpy.ops.render.render(write_still=True) == {"FINISHED"}
else:
    sys.path.insert(0, str(h))
    from live import export

    dst = h.parents[5] / ".cache/tensix/native_p150/group.npz"
    export(bpy.context.evaluated_depsgraph_get(), dst)
    with np.load(dst) as data:
        assert list(data["mix_slots"]) == [0]
        rgb = data["mix_inputs"] @ data["mix_weights"][:, None, :, :]
        assert np.allclose(
            rgb[0], np.stack([0.75 * t, 0.75 * (1 - t), 0.25 + 0 * t], axis=2)
        )
    mix.blend_type = "SCREEN"
    bpy.context.view_layer.update()
    try:
        export(bpy.context.evaluated_depsgraph_get(), dst)
    except ValueError as exc:
        assert "unsupported color mix" in str(exc)
    else:
        raise AssertionError("unsupported blend must be rejected")
print("GROUP_VERIFIED", flush=True)
