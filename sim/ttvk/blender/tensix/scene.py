"""Shared scene layout. No colour, depth or visibility reference images are uploaded."""

import hashlib

import numpy as np

SIDE = 128
STRIDE = 192  # 64 mask pages, 128 payload pages per producer
WORDS = SIDE * SIDE
GRID = 110
COUNTERS = [
    [
        "vertices",
        "accepted",
        "clipped",
        "prepared",
        "packets",
        "attribute_pages",
        "tile_references",
    ],
    [
        "covered",
        "candidates",
        "depth_comparisons",
        "output_samples",
        "packet_reads",
        "mask_bytes",
        "rejected_samples",
        "depth_updates",
        "sfpu_tiles",
        "edge_rejects",
        "tie_corrections",
        "span_samples",
        "stored_planes",
    ],
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(cond, message):
    if not cond:
        raise ValueError(message)


def scene(data, width, height, sort=True):
    """Permute by coarse depth then Morton cell, preserving source IDs for ties."""
    src = data["vertices"].astype("<f4", copy=True)
    normals = data["normals"]
    require(
        src.shape == (len(src), 3, 7) and normals.shape == (len(src), 3, 3), "shape"
    )
    require(np.isfinite(src).all() and np.isfinite(normals).all(), "nonfinite")
    require(
        0 < width <= 3840 and 0 < height <= 2160 and 0 < len(src) <= 370000, "extent"
    )
    # Centre crop the 2:1 original when an actual 16:9 target is requested.
    src[:, :, 0] *= np.float32(2 * height / width)
    if sort:
        z = np.floor(src[:, :, 2].max(1) * 256).astype("i4")
        xy = np.clip((src[:, :, :2].mean(1) + 1) * 512, 0, 1023).astype("u4")
        key = np.zeros(len(src), "u4")
        for bit in range(10):
            for dim in (0, 1):
                key |= ((xy[:, dim] >> bit) & 1) << (2 * bit + dim)
        order = np.lexsort((key, -z))
    else:
        order = np.arange(len(src))
    n = 3 * len(src)
    padded = (n + 255) // 256 * 256
    position = np.zeros((padded, 4), "<f4")
    position[:n, :3] = src[order, :, :3].reshape(n, 3)
    position[:n, 3].view("<u4")[:] = np.repeat(order, 3)
    if "material" in data:
        position[:n, 3].view("<u4")[:] |= np.repeat(data["material"][order], 3) << 20
    color = np.zeros_like(position)
    color[:n, :3] = src[order, :, 3:6][:, :, ::-1].reshape(n, 3)
    color[:n, 3] = 1.0
    normal = np.zeros_like(position)
    normal[:n, :3] = normals[order].reshape(n, 3)
    normal[:n, 3] = 1.0
    return src, position, color, normal, order


def lights(studio=False):
    # Eight independent (nx,ny,nz,1) vectors per TT tile row.
    sunlight = np.array(
        [[0.75, -0.8, 0, 0], [0.56, 0.1, 0, 0], [0.36, 0.58, 0, 0], [0, 0, 1, 0]], "f4"
    )
    mix = np.array(
        [
            [0.85, 0.71, 0.52, 0],
            [0.24, 0.27, 0.31, 0],
            [0.12, 0.15, 0.22, 1],
            [0, 0, 0, 0],
        ],
        "f4",
    )
    if studio:
        sunlight = np.array(
            [[0.75, -0.8, 0, 0], [0.56, 0.1, 0, 0], [0.36, 0.58, -1, 0], [0, 0, 1, 1]],
            "f4",
        )
        mix = np.array(
            [
                [0.98, 0.82, 0.60, 0],
                [0.26, 0.34, 0.48, 0],
                [0.16, 0.15, 0.12, 0],
                [0.34, 0.34, 0.40, 1],
            ],
            "f4",
        )
    return tuple(np.kron(np.eye(8, dtype="f4"), a) for a in (sunlight, mix))


def tiled(data):
    """Pack 256 float4 vertices as four 16 × 16 faces for raw DMA."""
    return np.ascontiguousarray(data.reshape(-1, 2, 16, 2, 16).transpose(0, 1, 3, 2, 4))


def decode(raw, h):
    w, height = map(int, h[6:8])
    cols, nt = map(int, h[205:207])
    pages = raw.view("<u4").reshape(nt // cols, cols, 2, SIDE, SIDE)

    def plane(k):
        return np.ascontiguousarray(
            pages[:, :, k].transpose(0, 2, 1, 3).reshape(-1, cols * SIDE)[:height, :w]
        )

    return plane(0).view("u1").reshape(height, w, 4), plane(1)


def header(base, producers):
    h = base.copy()
    w, height = map(int, h[6:8])
    cols = (w + SIDE - 1) // SIDE
    nt = cols * ((height + SIDE - 1) // SIDE)
    require(nt <= 512 and 1 <= producers <= 120, "unsupported grid")
    h[204:207] = [producers, cols, nt]
    return h


def stats(rows, stage):
    require(
        np.array_equal(rows[:, 1], np.arange(len(rows)))
        and np.all(rows[:, 0] == 0x54580001 + stage),
        "invalid completion",
    )
    require(
        not rows[:, 2].any(), f"kernel error {int(np.bitwise_or.reduce(rows[:, 2])):#x}"
    )
    return dict(zip(COUNTERS[stage], rows[:, 3:].sum(0, dtype="u8").tolist()))
