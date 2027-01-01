"""TTNN worker. A physical Blackhole is mandatory unless --sim is explicit."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import ttnn as tt

ROOT = Path(__file__).resolve().parent


def display_p3(dev, rgba):
    """Scene-linear sRGB to linear Display P3 with gamut clipping on Tensix."""

    def push_matrix(a):
        return tt.from_torch(
            torch.from_numpy(a),
            dtype=tt.float32,
            layout=tt.TILE_LAYOUT,
            device=dev,
            memory_config=tt.DRAM_MEMORY_CONFIG,
        )

    cfg = tt.WormholeComputeKernelConfig(
        math_fidelity=tt.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    transform = np.eye(32, dtype="f4")
    for i in range(0, 32, 4):
        transform[i : i + 3, i : i + 3] = np.array(
            [
                [0.82259287, 0.17753395, 0],
                [0.03319951, 0.96678350, 0],
                [0.01708535, 0.07239572, 0.91030148],
            ]
        ).T
    weights = push_matrix(transform)
    buf = np.zeros(((rgba.size + 1023) // 1024, 1024), "f4")
    buf.ravel()[: rgba.size] = rgba.ravel()
    for batch in np.array_split(buf, max(1, (len(buf) + 1023) // 1024)):
        x = push_matrix(batch.reshape(-1, 32))
        y = tt.matmul(x, weights, dtype=tt.float32, compute_kernel_config=cfg)
        clipped = tt.clamp(y, min=0.0, max=1.0)
        batch[:] = tt.to_torch(clipped).detach().cpu().numpy().reshape(-1, 1024)
    result = buf.ravel()[: rgba.size].reshape(rgba.shape)
    if not np.isfinite(result).all() or not np.allclose(result[..., 3], 1, atol=0.005):
        raise RuntimeError("invalid Display P3 film")
    return result


def sha(x):
    return hashlib.sha256(x).hexdigest()


def mix_atlas(dev, atlas, jobs):
    """Evaluate linear Mix Color nodes once per atlas before BRISC traces paths."""
    slots, inputs, matrices = jobs
    m = len(slots)
    if (
        not 1 <= m <= 8
        or slots.shape != (m,)
        or slots.dtype != np.int32
        or len(set(slots)) != m
        or slots.min() < 0
        or slots.max() >= 8
        or inputs.shape != (m, 64, 64, 6)
        or matrices.shape != (m, 6, 3)
        or any(
            a.dtype != np.float32 or not np.isfinite(a).all()
            for a in (inputs, matrices)
        )
    ):
        raise ValueError("invalid texture shader")

    def send(a):
        return tt.from_torch(
            torch.from_numpy(a),
            dtype=tt.float32,
            layout=tt.TILE_LAYOUT,
            device=dev,
            memory_config=tt.DRAM_MEMORY_CONFIG,
        )

    cfg = tt.WormholeComputeKernelConfig(
        math_fidelity=tt.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    # Four distinct six-channel mixes fit side by side in one hardware tile.
    for start in range(0, m, 4):
        group = slots[start : start + 4]
        x = np.zeros((4096, 32), "f4")
        w = np.zeros((32, 32), "f4")
        for i in range(len(group)):
            x[:, i * 8 : i * 8 + 6] = inputs[start + i].reshape(-1, 6)
            w[i * 8 : i * 8 + 6, i * 8 : i * 8 + 3] = matrices[start + i]
        y = tt.matmul(send(x), send(w), dtype=tt.float32, compute_kernel_config=cfg)
        v = tt.to_torch(tt.clamp(y, min=0.0, max=1.0)).detach().cpu().numpy()
        if not np.isfinite(v).all() or v.min() < 0 or v.max() > 1:
            raise ValueError("bad texture shader output")
        for i, slot in enumerate(group):
            rgb = np.rint(v[:, i * 8 : i * 8 + 3] * 255).astype("u4")
            atlas[slot] = (rgb[:, 0] | rgb[:, 1] << 8 | rgb[:, 2] << 16).reshape(64, 64)
    print("TENSIX_MIX", m, sha(atlas), flush=True)
    return dict(texels=m * 4096, sha256=sha(atlas), mode="HiFi4 matmul + clamp")


def run(src, dst, sim, tile=None, raw=None):
    if bool(os.environ.get("TT_METAL_SIMULATOR")) != sim:
        raise ValueError("simulator mode mismatch")
    with np.load(src, allow_pickle=False) as data:
        cam, tree, pages, textures = [
            data[k] for k in ("cam", "tree", "pages", "textures")
        ]
        mix_keys = ("mix_slots", "mix_inputs", "mix_weights")
        jobs = (
            tuple(data[k] for k in mix_keys)
            if set(mix_keys).intersection(data.files)
            else None
        )
    lut = np.fromfile(ROOT / "table.bin", "<u4")
    if (
        textures.dtype != "<u4"
        or textures.size != 32768
        or lut.size != 131072
        or (pages[:, :, 1:, 15] >> 8).max() >= 124
        or cam[39::8].max() > 8
        or not np.isfinite(cam[19:20].view("f4")).all()
        or cam[25] + int(cam[2]) > 256
    ):
        raise ValueError("invalid material or sampling packet")
    if (
        any(a.dtype != "<u4" for a in [cam, tree, pages])
        or cam.shape != (1024,)
        or not 1 <= len(pages) <= 8192
        or pages.shape != (len(pages), 8, 8, 16)
        or tree.shape != (max(128, len(pages) * 2), 8)
    ):
        raise ValueError("bad geometry layout")
    if tile:
        fullw, fullh, x, y, w, h, start, count = tile
        if (
            (fullw, fullh) != tuple(cam[:2])
            or min(x, y, start) < 0
            or x + w > fullw
            or y + h > fullh
            or start + count > cam[2]
        ):
            raise ValueError("tile outside packet")
        cam[0:3] = w, h, count
        cam[19] = 0
        cam[25:28] = start, x, fullh - y - h
        cam.view("f4")[6:8] -= [x, fullh - y - h]
    w, h, spp, bounce = map(int, cam[:4])
    if not (
        0 < w <= 8192
        and 0 < h <= 8192
        and 0 < spp <= 256
        and bounce <= 16
        and not cam[17]
    ):
        raise ValueError("invalid camera")
    length = len(pages) * 2 - 1
    if (
        (tree[:length, 6] <= np.arange(length)).any()
        or (tree[:length, 6] > length).any()
        or tree[:length, 7].max() > len(pages)
        or pages[:, :, 0, 7].max() > 7
    ):
        raise ValueError("invalid BVH references")
    n = (w * h + 255) // 256
    dev = tt.open_device(device_id=0, l1_small_size=0)
    try:
        grid = dev.compute_with_storage_grid_size()
        nodes = [p.name for p in Path("/dev/tenstorrent").glob("[0-9]*")]
        mapped = "libttsim" in Path("/proc/self/maps").read_text()
        if (
            "BLACKHOLE" not in str(dev.arch()).upper()
            or mapped != sim
            or (not sim and len(nodes) != 1)
            or grid.x < 11
            or grid.y < 10
        ):
            raise ValueError("expected one Blackhole card")
        count = 1 if sim else 110
        coords = [tt.CoreCoord(i // 10, i % 10) for i in range(count)]
        cores = tt.CoreRangeSet({tt.CoreRange(coords[0], coords[-1])})
        print("DEVICE", dev.arch(), nodes, count, flush=True)

        def push(a):
            return tt.from_torch(
                torch.from_numpy(a.view("<i4").reshape(-1, 1024).copy()),
                dtype=tt.uint32,
                layout=tt.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=tt.DRAM_MEMORY_CONFIG,
            )

        def empty(n, k):
            return tt.allocate_tensor_on_device(
                tt.Shape([n, k]),
                tt.uint32,
                tt.ROW_MAJOR_LAYOUT,
                dev,
                tt.DRAM_MEMORY_CONFIG,
            )

        mix = mix_atlas(dev, textures, jobs) if jobs else None
        film = empty(2 * n, 1024)
        stats = empty(count, 16)
        tensors = [
            push(np.r_[cam, tree.ravel(), lut, textures.ravel()]),
            push(pages),
            film,
            stats,
        ]
        args = [int(a.buffer_address()) for a in tensors] + [length]
        fmt = tt.CBFormatDescriptor(
            buffer_index=0, data_format=tt.uint32, page_size=4096
        )
        cb = tt.CBDescriptor(
            total_size=1200 * 1024, core_ranges=cores, format_descriptors=[fmt]
        )
        srcfile = ROOT / "cycles.cpp"
        kernel = tt.KernelDescriptor(
            kernel_source=str(srcfile),
            core_ranges=cores,
            runtime_args=[(c, [i, count, *args]) for i, c in enumerate(coords)],
            config=tt.DataMovementConfigDescriptor()
            if hasattr(tt, "DataMovementConfigDescriptor")
            else tt.WriterConfigDescriptor(),
        )
        program = tt.ProgramDescriptor(kernels=[kernel], cbs=[cb])
        tt.synchronize_device(dev)
        t = time.monotonic()
        tt.generic_op(tensors, program)
        tt.synchronize_device(dev)
        elapsed = time.monotonic() - t

        def read(buf):
            return tt.to_torch(buf).detach().cpu().contiguous().numpy().view("<u4")

        both = (
            read(film)
            .view("<f4")
            .reshape(2, -1, 4)[:, : w * h]
            .copy()
            .reshape(2, h, w, 4)
        )
        a, aux = both
        logs = read(stats).reshape(-1, 16).sum(0, dtype="u8").tolist()
        print("COUNTS", logs, flush=True)
        if (
            not w * h <= logs[0] <= w * h * spp
            or logs[7]
            or logs[1] + logs[0] != logs[5] + logs[6]
            or not np.isfinite(a).all()
            or a[..., 3].sum(dtype="f8") != logs[0]
            or a[..., 3].min() < 1
            or a[..., 3].max() > spp
        ):
            raise ValueError("invalid device output or path counts")
        counts = a[..., 3].copy().astype("u2")
        np.save(dst.with_suffix(".samples.npy"), counts)
        a[..., 3] = 1
        np.save(dst, a)
        display = {}
        if not sim and not tile:
            tc = time.monotonic()
            p3 = display_p3(dev, a)
            display = dict(seconds=time.monotonic() - tc, sha256=sha(p3))
            np.save(dst.with_suffix(".p3.npy"), p3)
        if raw:
            if sim or not np.isfinite(aux).all():
                raise ValueError("bad film")
            np.concatenate([a, aux], axis=2)[::-1].astype("<f4").tofile(raw)
        record = {
            "size": [w, h],
            "mix": mix,
            "display_p3": display,
            "sample_counts": {
                int(k): int(v) for k, v in zip(*np.unique(counts, return_counts=True))
            },
            "mean_spp": float(counts.mean()),
            "min_samples": int(cam[18]),
            "threshold": float(cam[19].view("f4")) / 5,
            "table": sha(lut),
            "samples": spp,
            "bounces": bounce,
            "seconds_including_jit": elapsed,
            "sim": sim,
            "arch": str(dev.arch()),
            "nodes": nodes,
            "cores": count,
            "ttnn": importlib.metadata.version("ttnn"),
            "rgba": sha(a),
            "scene": sha(src.read_bytes()),
            "kernel": sha(srcfile.read_bytes()),
            "counters": dict(
                zip(
                    [
                        "primary",
                        "secondary",
                        "shadow",
                        "blocked",
                        "transparent",
                        "hit",
                        "miss",
                        "errors",
                        "principled",
                        "glass",
                        "reflection",
                        "refraction",
                        "textured",
                        "hair",
                        "converged",
                        "multi",
                    ],
                    logs,
                )
            ),
        }
        dst.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        print("DONE", dst, elapsed, record["rgba"], flush=True)
    finally:
        tt.close_device(dev)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--sim", action="store_true")
    args = p.parse_args()
    run(args.source, args.dest, args.sim)
