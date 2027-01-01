# Extract evaluated viewport meshes from the camera. No reference pixels.
import collections
import json
import os
import pathlib
import time

import bpy
import numpy as np

start = time.monotonic()
scene = bpy.context.scene
scene.render.use_simplify = True
scene.render.simplify_subdivision = 0
dg = bpy.context.evaluated_depsgraph_get()
cam = scene.camera.evaluated_get(dg)
view = cam.matrix_world.normalized().inverted()
projection = np.array(cam.calc_matrix_camera(dg, x=2000, y=1000), np.float32)
print("CAM", cam.name, projection, flush=True)
counts = collections.Counter()
parts = []
items = []
normals = []
materials = []
studio = bool(os.environ.get("TTVK_STUDIO"))
with_lighting = studio or bool(os.environ.get("TTVK_LIGHTING"))
face_materials = []


def add(inst):
    obj = inst.object
    if obj.type != "MESH" or obj.hide_render or not inst.show_self:
        return
    if studio and (
        not obj.visible_camera
        or obj.name.startswith(("LGT-shadow_", "ENV-fog", "GEO-tree-lines"))
    ):
        # This path shades opaque surfaces only. Don't turn volume shells and
        # light blockers into solid foreground geometry.
        return
    mesh = obj.data
    if not len(mesh.polygons):
        return
    M = np.array(view @ inst.matrix_world, dtype=np.float32)
    bb = np.array(obj.bound_box, np.float32) @ M[:3, :3].T + M[:3, 3]
    q = bb @ projection[:3, :3].T + projection[:3, 3]
    if np.any(np.min(q + bb[:, 2, None], axis=0) > 0) or np.any(
        np.max(q - bb[:, 2, None], axis=0) < 0
    ):
        return
    counts["objects_in_frustum"] += 1
    v = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", v.ravel())
    v = v @ M[:3, :3].T + M[:3, 3]
    d = -v[:, 2]
    v[:, :2] = (v @ projection[:2, :3].T + projection[:2, 3]) / np.maximum(
        d[:, None], 0.0001
    )
    v[:, 1] *= -1
    v[:, 2] = 1 / (1 + np.maximum(d, 0))
    idx = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.loop_triangles.foreach_get("vertices", idx.ravel())
    counts["triangles_in_objects"] += len(idx)
    in_front = np.all((d > cam.data.clip_start)[idx], axis=1)
    if studio:
        polies = np.empty(len(idx), np.int32)
        mesh.loop_triangles.foreach_get("polygon_index", polies)
        slots = np.empty(len(mesh.polygons), np.int32)
        mesh.polygons.foreach_get("material_index", slots)
        material = slots[polies[in_front]]
    idx = idx[in_front]
    if not len(idx):
        return
    # Weld vertices in a small camera-space cell. This creates a low-poly proxy.
    scale = 320 if studio else 220

    def thin(scale):
        key = np.rint(
            np.clip(v, -5, 5) * np.array([scale, scale * 0.5, scale * 15], np.float32)
        ).astype("i8")
        key = key[:, 0] + 100000 * key[:, 1] + 10000000000 * key[:, 2]
        _, orig, inv = np.unique(key, return_index=True, return_inverse=True)
        t = orig[inv.reshape(-1)[idx]]
        distinct = (t[:, 0] != t[:, 1]) & (t[:, 0] != t[:, 2]) & (t[:, 1] != t[:, 2])
        return t[distinct], distinct

    t, distinct = thin(scale) if len(idx) > 2000 else (idx, slice(None))
    while len(t) > (22000 if studio else 15000) and scale > 45:
        scale *= 0.72
        t, distinct = thin(scale)
    p = v[t]
    mask = (
        (p[:, :, :2].min(1) < 1).all(1)
        & (p[:, :, :2].max(1) > -1).all(1)
        & (np.abs(p[:, :, :2]).max((1, 2)) < 20)
    )
    p = p[mask]
    t = t[mask]
    if not len(p):
        return
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    keep = np.abs(area) > 2e-7
    p = p[keep]
    t = t[keep]
    area = area[keep]
    if not len(p):
        return
    n = np.empty_like(v)
    mesh.vertices.foreach_get("normal", n.ravel())
    norm = n[t] @ np.linalg.pinv(M[:3, :3])
    norm /= np.maximum(np.linalg.norm(norm, axis=2, keepdims=True), 1e-7)
    norm = np.where(norm[:, :, 2:3] < 0, -norm, norm)
    key = np.clip(norm @ np.array([0.75, 0.56, 0.36], "f4"), 0, 1)
    fill = np.clip(norm @ np.array([-0.8, 0.1, 0.58], "f4"), 0, 1)
    rgb = (
        np.array([0.12, 0.15, 0.22], "f4")
        + key[:, :, None] * np.array([0.85, 0.71, 0.52], "f4")
        + fill[:, :, None] * np.array([0.24, 0.27, 0.31], "f4")
    )
    batch = np.concatenate((p, rgb[:, :, ::-1], np.ones_like(p[:, :, :1])), axis=-1)
    batch[area < 0] = batch[area < 0, ::-1]
    if with_lighting:
        norm[area < 0] = norm[area < 0, ::-1]
        normals.append(norm)
        materials.append(
            [
                obj.name,
                [
                    (m.name, list(m.diffuse_color))
                    if m
                    else ("default", [0.5, 0.5, 0.5, 1.0])
                    for m in mesh.materials
                ],
            ]
        )
        if studio:
            face_materials.append(material[distinct][mask][keep])
    parts.append(batch)
    items.append((obj.name, len(idx), len(p)))
    counts["submitted"] += len(p)


for inst in dg.object_instances:
    add(inst)
    if counts["submitted"] > 370000:
        raise ValueError("reduce proxy density")
if studio:
    # Hair meshes in the viewport can have one placeholder material instead
    # of the procedural strand shader. Transfer a coat from the nearest body
    # triangle, purely in 3D, before any rasterization or pixel generation.
    from mathutils.kdtree import KDTree

    lookup = {o: i for i, (o, _, _) in enumerate(items)}

    def view_centroids(index):
        p = parts[index][:, :, :3].copy()
        d = 1 / np.maximum(p[:, :, 2], 1.0e-7) - 1
        p[:, :, 0] = (p[:, :, 0] + projection[0, 2]) * d / projection[0, 0]
        p[:, :, 1] = (-p[:, :, 1] + projection[1, 2]) * d / projection[1, 1]
        p[:, :, 2] = -d
        return p.mean(axis=1)

    for obj, idx in lookup.items():
        if not obj.startswith("GEO-raccoon-fur_"):
            continue
        source = lookup[
            "GEO-raccoon-ears" if obj.endswith("_ears") else "GEO-raccoon-body"
        ]
        centers = view_centroids(source)
        tree = KDTree(len(centers))
        for k, center in enumerate(centers):
            tree.insert(center, k)
        tree.balance()
        nearest = np.fromiter(
            (tree.find(c)[1] for c in view_centroids(idx)), dtype=np.int32
        )
        face_materials[idx] = face_materials[source][nearest]
        materials[idx][1] = materials[source][1]
        smooth = normals[source][nearest].mean(1)[:, None, :]
        n = 0.35 * normals[idx] + 0.65 * smooth
        normals[idx] = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1.0e-7)
        counts["coat_transfer"] += len(nearest)

out = pathlib.Path(os.environ.get("TTVK_EXPORT_DIR", ".cache/blender53"))
out.mkdir(parents=True, exist_ok=True)
tri = np.concatenate(parts).astype("<f4")
np.savez_compressed(out / "geometry.npz", vertices=tri)
if with_lighting:
    np.savez_compressed(
        out / "normals.npz", normals=np.concatenate(normals).astype("<f4")
    )
    (out / "materials.json").write_text(json.dumps(materials, indent=2))
if studio:
    np.savez_compressed(
        out / "slots.npz", slots=np.concatenate(face_materials).astype("<i4")
    )
summary = {
    "counts": counts,
    "camera": cam.name,
    "frame": scene.frame_current,
    "extraction_seconds": time.monotonic() - start,
    "meshes": items,
}
(out / "geometry.json").write_text(json.dumps(summary, indent=2))
print("DONE", tri.shape, counts, sorted(items, key=lambda i: -i[-1])[:8], flush=True)
