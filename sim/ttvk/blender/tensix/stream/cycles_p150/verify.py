"""Verify device path counters, images and inputs. Never execute code from captures."""

import argparse
import io
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CACHE = ROOT / ".cache/tensix/cycles_p150"
ART = ROOT / "artifacts/research/blender-53/tensix/stream/cycles_p150"


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def digest(data):
    return sha256(data).hexdigest()


def analytic(pixels):
    # Interior points of constant diffuse, transparent, background and emission.
    lit = np.array([0.8, 0.25, 0.1]) * (2 / np.pi + np.array([0.1, 0.2, 0.3]))
    np.testing.assert_allclose(pixels[4, 4, :3], lit, atol=2e-6)
    np.testing.assert_allclose(pixels[7, 7, :3], lit * [0.3, 1, 0.3], atol=2e-6)
    np.testing.assert_array_equal(pixels[7, 8, :3], [2, 1, 0.25])
    np.testing.assert_allclose(pixels[0, 0, :3], [0.1, 0.2, 0.3], atol=2e-6)


def check(meta, rgba, cam, sim=False):
    w, h, n, b = map(int, cam[:4])
    require(
        meta["sim"] == sim
        and meta["cores"] == (1 if sim else 110)
        and len(meta["nodes"]) == (0 if sim else 1)
        and "BLACKHOLE" in meta["arch"].upper(),
        "device",
    )
    require(
        meta["size"] == [w, h] and meta["samples"] == n and meta["bounces"] == b,
        "camera",
    )
    require(
        rgba.dtype == "<f4"
        and rgba.shape == (h, w, 4)
        and np.isfinite(rgba).all()
        and np.allclose(rgba[:, :, 3], 1)
        and rgba.min() >= 0
        and digest(rgba) == meta["rgba"],
        "RGBA",
    )
    c = meta["counters"]
    require(
        c["errors"] == 0
        and c["primary"] == w * h * n
        and c["primary"] + c["secondary"] == c["hit"] + c["miss"]
        and c["shadow"] >= c["blocked"]
        and min(c["secondary"], c["shadow"], c["transparent"]) > 0,
        "path counts",
    )


def main(path, expected):
    require(digest(path.read_bytes()) == expected, "wrong remote archive")
    with ZipFile(path) as z:
        for k in ["cycles.cpp", "kernels.json"]:
            require(z.read(k) == (CACHE / k).read_bytes(), k)
        kernel = digest(z.read("cycles.cpp"))
        require(len(json.loads(z.read("kernels.json"))) == 28, "kernel count")
        for key in ["probe", "example", "demo", "film"]:
            src = (
                z.read("capture/scene.npz")
                if key == "film"
                else (CACHE / (key + ".npz")).read_bytes()
            )
            meta = json.loads(z.read(f"capture/{key}.json"))
            require(
                meta["scene"] == digest(src) and meta["kernel"] == kernel,
                key + " source",
            )
            a = np.load(io.BytesIO(z.read(f"capture/{key}.npy")), allow_pickle=False)
            with np.load(io.BytesIO(src)) as d:
                cam = d["cam"]
                check(meta, a, cam)
                if key == "demo":
                    require(
                        tuple(cam[:4]) == (3840, 2160, 1, 1)
                        and d["pages"][:, :, 0, 7].sum() == 282612,
                        "demo input",
                    )
                if key == "probe":
                    smoke = json.loads((CACHE / "smoke.json").read_text())
                    sim = np.load(CACHE / "smoke.npy")
                    check(smoke, sim, cam, True)
                    require(
                        smoke["kernel"] == kernel
                        and smoke["scene"] == meta["scene"]
                        and smoke["counters"] == meta["counters"],
                        "TTsim case mismatch",
                    )
                    np.testing.assert_array_equal(a, sim)
                    analytic(a)
                if key == "film":
                    require(
                        b"BLENDER_RENDERED TTDX_P150_PATHS" in z.read("blender.log"),
                        "Blender",
                    )
                    require(meta["counters"]["blocked"] > 0, "no occlusion")
            print(key, meta["seconds_including_jit"], meta["counters"])
            (ART / f"{key}.json").write_bytes(z.read(f"capture/{key}.json"))
            np.save(CACHE / (key + ".npy"), a)
        (ART / "blender.png").write_bytes(z.read("capture/blender.png"))
        for k in ["kernels.json", "smoke.json", "smoke.npy"]:
            (ART / k).write_bytes((CACHE / k).read_bytes())
        (ART / "capture.sha256").write_text(expected + "  " + path.name + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("digest")
    a = p.parse_args()
    main(a.archive, a.digest)
