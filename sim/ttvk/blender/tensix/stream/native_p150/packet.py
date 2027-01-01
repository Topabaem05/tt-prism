"""BRISC packet ABI, linear RGB texture atlas, camera-facing tapered strand segments."""

import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cycles_p150"))
import pack


def save(path, cam, settings, xyz, norm, uv, kind, materials, images, jobs=()):
    c = settings
    threshold = c["adaptive_threshold"] or max(0.001, 1 / c["samples"])
    cam[18] = max(4, c["adaptive_min_samples"] or math.ceil(16 / threshold**0.3))
    cam.view("f4")[19] = threshold * 5 if c["use_adaptive_sampling"] else 0
    cam[20:26] = [
        c[k]
        for k in (
            "diffuse_bounces",
            "glossy_bounces",
            "transmission_bounces",
            "transparent_max_bounces",
            "seed",
            "sample_offset",
        )
    ]
    if len(materials) > 124 or len(images) > 8 or not len(materials):
        raise ValueError("material capacity")
    atlas = np.zeros((8, 64, 64), "u4")
    for i, img in enumerate(images):
        q = np.rint(np.clip(img, 0, 1) * 255).astype("u4")
        atlas[i] = q[:, :, 0] | q[:, :, 1] << 8 | q[:, :, 2] << 16
    for i, (rgb, rough, metal, ior, trans, image) in enumerate(materials):
        a = cam[32 + i * 8 : 40 + i * 8]
        a.view("f4")[:7] = [*rgb, rough, metal, ior, trans]
        a[7] = image
        if image > len(images) or not np.isfinite(a.view("f4")[:7]).all() or ior < 1:
            raise ValueError("invalid material")
    if not np.isfinite(uv).all() or (kind >> 8).max() >= len(materials):
        raise ValueError("invalid vertex attributes")
    packed = np.clip(np.rint(uv * 4096 + 32768), 0, 65535).astype("u4")
    # Let the shared BVH builder permute a source index with each triangle.
    ids = np.arange(len(xyz), dtype="f4")
    tree, pages = pack.build(
        xyz, norm, np.repeat(ids[:, None], 3, axis=1), np.zeros(len(ids), "u4")
    )
    slots = pages[:, :, 1:]
    order = slots.view("f4")[..., 12].astype(int)
    slots[..., 12:15] = (packed[:, :, 0] | packed[:, :, 1] << 16)[order]
    slots[..., 15] = kind[order]
    extra = {}
    if jobs:
        slots, a, b, weights = zip(*jobs)
        extra = dict(
            mix_slots=np.array(slots, "i4"),
            mix_inputs=np.concatenate((a, b), axis=-1),
            mix_weights=np.array(weights),
        )
    np.savez_compressed(path, cam=cam, tree=tree, pages=pages, textures=atlas, **extra)


def ribbons(xyz, offsets, radius):
    ids = np.delete(np.arange(len(xyz) - 1), offsets[1:-1] - 1)
    a, b = xyz[ids], xyz[ids + 1]
    axis = np.cross(b - a, -(a + b))
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1.0e-12)
    da, db = axis * radius[ids, None], axis * radius[ids + 1, None]
    p = np.stack([a - da, a + da, b - db, b + db], axis=1)[
        :, [[0, 1, 2], [1, 3, 2]]
    ].reshape(-1, 3, 3)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-14)
    return p, np.repeat(n[:, None], 3, axis=1)
