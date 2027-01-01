"""Re-run the viewport proxy exporter, retaining loop UVs and real hair strands."""

import os, json
from pathlib import Path
import bpy
import numpy as np

here = Path(__file__).resolve().parent
out = here.parents[5] / ".cache/tensix/native_p150"
os.environ.update(TTVK_STUDIO="1", TTVK_EXPORT_DIR=str(out))
source = (here.parents[2] / "export.py").read_text()
uvs = []


def capture(mesh, in_front, distinct, mask, keep, area):
    uv = np.zeros((len(area), 3, 2), "f4")
    layer = mesh.uv_layers.active
    if layer:
        loops = np.empty((len(mesh.loop_triangles), 3), "i4")
        mesh.loop_triangles.foreach_get("loops", loops.ravel())
        data = np.empty((len(mesh.loops), 2), "f4")
        layer.data.foreach_get("uv", data.ravel())
        uv = data[loops[in_front][distinct][mask][keep]]
        uv[area < 0] = uv[area < 0, ::-1]
    uvs.append(uv)


key = "face_materials.append(material[distinct][mask][keep])"
assert source.count(key) == 1
env = {"capture": capture}
exec(
    compile(
        source.replace(
            key, key + "\n            capture(mesh,in_front,distinct,mask,keep,area)"
        ),
        "export.py",
        "exec",
    ),
    env,
)
scene, dg, view = [env[k] for k in ("scene", "dg", "view")]
np.save(out / "uv.npy", np.concatenate(uvs))
for obj in scene.objects:
    if obj.type != "CURVES":
        continue
    data = obj.data
    print(
        "CURVES",
        obj.name,
        len(data.curves),
        len(data.points),
        [a.name for a in data.attributes],
        obj.evaluated_get(dg).type,
        flush=True,
    )
    if not len(data.points):
        continue
    xyz = np.empty((len(data.points), 3), "f4")
    data.attributes["position"].data.foreach_get("vector", xyz.ravel())
    radius = np.full(len(xyz), 0.0005, "f4")
    if "radius" in data.attributes:
        data.attributes["radius"].data.foreach_get("value", radius)
    mat = np.array(view @ obj.evaluated_get(dg).matrix_world)
    xyz = xyz @ mat[:3, :3].T + mat[:3, 3]
    offsets = np.array([a.value for a in data.curve_offset_data])
    np.savez(
        out / ("hair-" + obj.name + ".npz"),
        xyz=xyz,
        offsets=offsets,
        radius=radius * np.linalg.norm(mat[:3, 0]),
    )
records = {}
images = {}
for m in bpy.data.materials:
    if not m.node_tree:
        continue
    root = m.node_tree.get_output_node("CYCLES")
    if not root:
        continue

    def follow(inp):
        if not inp.is_linked:
            return None
        node = inp.links[0].from_node
        while node.type == "REROUTE" and node.inputs[0].is_linked:
            node = node.inputs[0].links[0].from_node
        return node

    start = follow(root.inputs["Surface"])
    if not start:
        continue
    seen = set()

    def visit(n):
        if not n or n in seen:
            return
        seen.add(n)
        yield n
        for inp in n.inputs:
            if inp.is_linked:
                yield from visit(follow(inp))

    nodes = list(visit(start))
    entry = {"output": start.type, "nodes": [n.type for n in nodes]}
    for n in nodes:
        if n.type in (
            "BSDF_PRINCIPLED",
            "BSDF_GLASS",
            "BSDF_DIFFUSE",
            "BSDF_TRANSPARENT",
            "EMISSION",
        ):
            entry["shader"] = n.type
            for k in [
                "Color",
                "Base Color",
                "Metallic",
                "Roughness",
                "Transmission Weight",
                "IOR",
                "Strength",
            ]:
                if k not in n.inputs:
                    continue
                v = n.inputs[k]
                if v.is_linked:
                    a = follow(v)
                    if a.type not in ("RGB", "VALUE"):
                        continue
                    v = a.outputs[0]
                entry[k] = (
                    list(v.default_value)[:3] if "Color" in k else v.default_value
                )
            break
    for n in nodes:
        if n.type != "TEX_IMAGE" or not n.image:
            continue
        im = n.image
        if im.name not in images:
            w, h = im.size
            if not w * h or im.channels != 4:
                continue
            buf = np.empty((h, w, 4), "f4")
            im.pixels.foreach_get(buf.ravel())
            images[im.name] = buf[np.arange(64) * h // 64][
                :, np.arange(64) * w // 64, :3
            ].copy()
            del buf
        entry["image"] = im.name
        break
    records[m.name] = entry
(out / "graphs.json").write_text(json.dumps(records, indent=2))
np.savez(out / "images.npz", **images)
print("EXPORT", len(records), list(images), flush=True)
