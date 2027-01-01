"""No rendering. Check instance binding, Mix Color operations and rejection paths in Blender."""

import bpy
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live import Materials

g = bpy.data.node_groups.new("Test binding", "ShaderNodeTree")
for name, kind, direction in [
    ("Color", "Color", "INPUT"),
    ("Roughness", "Float", "INPUT"),
    ("Closure", "Shader", "OUTPUT"),
]:
    g.interface.new_socket(name=name, in_out=direction, socket_type="NodeSocket" + kind)
nodes = g.nodes
src = nodes.new("NodeGroupInput")
dst = nodes.new("NodeGroupOutput")
bsdf = nodes.new("ShaderNodeBsdfPrincipled")
math = nodes.new("ShaderNodeMath")
math.operation = "MULTIPLY"
math.inputs[1].default_value = 0.5
mix = nodes.new("ShaderNodeMix")
mix.data_type = "RGBA"
mix.inputs[0].default_value = 0.25
b = np.array([0.25, 0.25, 0.5])
mix.inputs[7].default_value = (*b, 1)
g.links.new(src.outputs[0], mix.inputs[6])
g.links.new(src.outputs[1], math.inputs[0])
g.links.new(math.outputs[0], bsdf.inputs["Roughness"])
g.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
g.links.new(bsdf.outputs[0], dst.inputs[0])


def material(i):
    m = bpy.data.materials.new(str(i))
    t = m.node_tree
    inst = t.nodes.new("ShaderNodeGroup")
    inst.node_tree = g
    inst.inputs[0].default_value = (*colors[i], 1)
    inst.inputs[1].default_value = i * 0.5
    reroute = t.nodes.new("NodeReroute")
    t.links.new(inst.outputs[0], reroute.inputs[0])
    t.links.new(reroute.outputs[0], t.get_output_node("CYCLES").inputs["Surface"])
    return m


colors = np.array([[0.25, 0.125, 0.5], [0.5, 0.75, 0.25]])
ms = [material(0), material(1)]
for op, expect in (
    ("MIX", 0.75 * colors + 0.25 * b),
    ("MULTIPLY", 0.75 * colors + 0.25 * colors * b),
    ("ADD", colors + 0.25 * b),
    ("SUBTRACT", colors - 0.25 * b),
):
    mix.blend_type = op
    pack = Materials()
    for i, m in enumerate(ms):
        assert pack.index(m) == 3 + 256 * i
        assert pack.table[i][1] == 0.25 * i
        slot, a, c, w = pack.jobs[i]
        assert slot == i
        assert np.allclose(np.concatenate((a, c), axis=-1) @ w, expect[i])
bsdf.inputs["Coat Weight"].default_value = 0.2
try:
    Materials().index(ms[0])
except ValueError as e:
    assert "Coat Weight" in str(e)
else:
    raise AssertionError("Coat not supported yet")
print(
    "PASS: two instances, rerouting, constant math, four mix modes and coat rejection."
)
