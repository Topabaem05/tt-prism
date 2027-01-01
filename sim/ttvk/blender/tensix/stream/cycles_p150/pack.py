"""P150 scene ABI. View-space 3D triangles, no camera or light visibility tests."""

import numpy as np


def build(tri, norm, rgb, kind):
    tri = np.ascontiguousarray(tri, "<f4")
    n = len(tri)
    if (
        not 0 < n <= 8192 * 56
        or tri.shape != (n, 3, 3)
        or norm.shape != tri.shape
        or rgb.shape != (n, 3)
        or kind.shape != (n,)
    ):
        raise ValueError(
            "expected 1..458752 triangles with per-corner normals and per-face colors"
        )
    if (
        not all(np.isfinite(a).all() for a in (tri, norm, rgb))
        or not np.isin(kind, [0, 1, 2]).all()
        or rgb.min() < 0
    ):
        raise ValueError("invalid geometry or shader")
    t = np.zeros((n, 16), "<u4")
    t.view("<f4")[:, :9] = tri.reshape(n, 9)
    q = np.clip(np.rint(norm * 127 + 128), 1, 255).astype("<u4")
    t[:, 9:12] = q[:, :, 0] | (q[:, :, 1] << 8) | (q[:, :, 2] << 16)
    t.view("<f4")[:, 12:15] = rgb
    t[:, 15] = kind
    leaves = 1 << ((n - 1) // 56).bit_length()
    tree = np.zeros((max(128, leaves * 2), 8), "<u4")
    pages = np.zeros((leaves, 8, 8, 16), "<u4")
    low = tri.min(1) - 1e-6
    high = tri.max(1) + 1e-6
    centers = (low + high) * 0.5

    def emit(idx, base, span, ids):
        row = tree[idx]
        row.view("<f4")[:3] = low[ids].min(0)
        row.view("<f4")[3:6] = high[ids].max(0)
        row[6] = idx + 2 * span - 1
        axis = np.ptp(centers[ids], axis=0).argmax()
        ids = ids[centers[ids, axis].argsort(kind="stable")]
        if span > 1:
            mid = len(ids) // 2
            emit(idx + 1, base, span // 2, ids[:mid])
            emit(idx + span, base + span // 2, span // 2, ids[mid:])
        else:
            row[7] = base + 1
            for j in range(0, len(ids), 7):
                sub = ids[j : j + 7]
                box = pages[base, j // 7]
                box[0].view("<f4")[:3] = low[sub].min(0)
                box[0].view("<f4")[3:6] = high[sub].max(0)
                box[0, 7] = len(sub)
                box[1 : 1 + len(sub)] = t[sub]

    emit(0, 0, leaves, np.arange(n))
    return tree, pages


def camera(w, h, spp, bounces, proj, world, sun, power):
    if not (
        1 <= w <= 8192 and 1 <= h <= 8192 and 1 <= spp <= 256 and 0 <= bounces <= 16
    ):
        raise ValueError("invalid dimensions, samples or bounces")
    a = np.zeros(1024, "<u4")
    a[:4] = w, h, spp, bounces
    a.view("<f4")[4:17] = [*proj, *world, *sun, *power]
    if (
        not np.isfinite(a.view("<f4")[4:17]).all()
        or min(proj[:2]) <= 0
        or min(*world, *power) < 0
    ):
        raise ValueError("invalid camera or lighting")
    return a


def save(path, geometry, cam):
    tree, pages = geometry
    np.savez_compressed(path, tree=tree, pages=pages, cam=cam)


def probe(path):
    # A red diffuse wall, a clear green sheet and an emissive panel.
    v = np.array(
        [
            [[-2, -2, -3], [2, -2, -3], [2, 2, -3]],
            [[-2, -2, -3], [2, 2, -3], [-2, 2, -3]],
            [[-1, -1, -2], [0, -1, -2], [0, 1, -2]],
            [[0, -1, -2], [1, -1, -2], [0, 1, -2]],
        ],
        dtype="f4",
    )
    n = np.zeros_like(v)
    n[:, :, 2] = 1
    geo = build(
        v,
        n,
        np.array([[0.8, 0.25, 0.1]] * 2 + [[0.3, 1, 0.3], [2, 1, 0.25]]),
        np.array([0, 0, 1, 2]),
    )
    save(
        path,
        geo,
        camera(16, 16, 2, 1, [0.1, 0.1, 8, 8], [0.1, 0.2, 0.3], [0, 0, 1], [2, 2, 2]),
    )


if __name__ == "__main__":
    probe("probe.npz")
