"""Approximate the demo's material slots without evaluating Cycles shader graphs."""

import json

import numpy as np
from scene import lights, require


def build(folder):
    vertices = np.load(folder / "geometry.npz")["vertices"]
    normals = np.load(folder / "normals.npz")["normals"]
    indices = np.load(folder / "slots.npz")["slots"]
    info = json.loads((folder / "geometry.json").read_text())["meshes"]
    materials = json.loads((folder / "materials.json").read_text())
    ids = np.zeros(len(vertices), "<u4")
    palette = {}
    offset = 0
    for (name, _, count), (obj, slots) in zip(info, materials, strict=True):
        require(name == obj, "material object order")
        face = indices[offset : offset + count]
        for index in np.unique(face):
            m, color = (
                slots[index]
                if index < len(slots)
                else ("default", [0.42, 0.42, 0.42, 1.0])
            )
            # Material viewport colours are linear. The original node-based fur
            # shaders often share Blender's flat grey default. Use named tints
            # for those slots; no reference frame or pixel data is involved.
            rgb = np.clip(np.array(color[:3]), 0, 1) ** (1 / 2.2)
            if m in ("hedgehog-fur", "hedgehog-fur.002", "Fur Hedgehog-mesh"):
                rgb = [0.81, 0.67, 0.46]
            if m == "Spikes Hedgehog":
                rgb = [0.51, 0.35, 0.24]
            if m.startswith("hedgehog-hat"):
                rgb = [0.99, 0.73, 0.12]
            if m == "skeleton":
                rgb = [0.90, 0.83, 0.72]
            if m == "raccoon-fur":
                rgb = [0.49, 0.45, 0.43]
            if m.endswith(("eye_highlight", "eyes_white", "eye_white")):
                rgb = [1, 1, 1]
            rgb8 = tuple(np.rint(np.array(rgb) * 255).astype(int).tolist())
            slot = palette.setdefault((m, rgb8), len(palette))
            ids[offset : offset + count][face == index] = slot
        offset += count
    require(offset == len(vertices) and len(palette) <= 128, "palette capacity")
    colors = np.array([rgb for _, rgb in palette], "<u4")
    words = colors[:, 0] | (colors[:, 1] << 8) | (colors[:, 2] << 16)
    a, b = lights(True)
    n = np.concatenate((normals, np.ones_like(normals[:, :, :1])), axis=-1)
    lamp = (np.clip(n @ a[:4, :4], 0, 1) @ b[:4, :4])[:, :, :3]
    vertices[:, :, 3:6] = lamp[:, :, ::-1]
    (folder / "palette.json").write_text(json.dumps(list(palette), indent=2))
    return {"vertices": vertices, "normals": normals, "material": ids, "palette": words}


def painted(src, materials, palette):
    result = src.copy()
    words = palette[materials].reshape(-1, 1)
    for ch in range(3):
        gain = ((words >> (8 * ch)) & 255).astype("f4") * np.float32(1 / 255)
        result[:, :, 5 - ch] *= gain
    return result
