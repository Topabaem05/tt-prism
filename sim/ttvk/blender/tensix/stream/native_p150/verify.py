"""Verify TTNN captures, compare the two controls, and report measured work only."""

import json, hashlib, shutil
from PIL import Image
import numpy as np
from build import dest, artifact
from metrics import compare


def sha(a):
    return hashlib.sha256(a).hexdigest()


folder = dest / "recovered"
cap = folder / "capture"
registry = (folder / "registry.log").read_text()
assert "Cycles P150 registry: 1" in registry and "P150_BLACKHOLE_0" in registry
shutil.copy(folder / "registry.log", artifact / "registry.txt")
results = {}
films = {}
p3_checks = {}
for name in ["probe", "tile", "live", "demo", "crop"]:
    item = json.loads((cap / (name + ".json")).read_text())
    w, h = item["size"]
    logs = (folder / (name + ".log")).read_text()
    assert f"C++ bridge verified {w * h} pixels" in logs
    assert (
        item["sim"] is False
        and item["cores"] == 110
        and "BLACKHOLE" in item["arch"]
        and len(item["nodes"]) == 1
    )
    assert item["kernel"] == sha((dest / "cycles.cpp").read_bytes())
    assert item["table"] == sha((dest / "table.bin").read_bytes())
    pix = np.load(cap / (name + ".npy"))
    films[name] = pix
    count = np.load(cap / (name + ".samples.npy"))
    assert (
        pix.shape == (h, w, 4)
        and sha(pix) == item["rgba"]
        and np.isfinite(pix).all()
        and (pix[..., 3] == 1).all()
    )
    assert count.shape == (h, w) and count.sum() == item["counters"]["primary"]
    if name in ("demo", "crop", "live"):
        assert (
            item["samples"] == 200
            and item["bounces"] == 5
            and abs(item["threshold"] - 0.01) < 1e-6
        )
        assert (
            item["min_samples"] == 64
            and np.isin(count, [*range(80, 200, 16), 200]).all()
        )
        assert (count < 200).sum() == item["counters"]["converged"]
        shutil.copy(cap / (name + ".samples.npy"), artifact)
        shutil.copy(cap / (name + ".npy"), artifact)
    if name != "tile":
        got = np.load(cap / (name + ".p3.npy"))
        assert sha(got) == item["display_p3"]["sha256"]
        matrix = np.array(
            [
                [0.82259287, 0.17753395, 0],
                [0.03319951, 0.9667835, 0],
                [0.01708535, 0.07239572, 0.91030148],
            ]
        )
        err = np.abs(np.clip(pix[..., :3] @ matrix.T, 0, 1) - got[..., :3])
        p3_checks[name] = dict(max=float(err.max()), mean=float(err.mean()))
        assert err.max() < 0.02
    assert not item["counters"]["errors"]
    shutil.copy(cap / (name + ".json"), artifact)
    results[name] = item
    print(name, item["mean_spp"], item["seconds_including_jit"], item["counters"])
assert (
    results["probe"]["rgba"]
    == results["tile"]["rgba"]
    == json.loads((artifact / "smoke.json").read_text())["rgba"]
)
assert (
    results["live"]["counters"]["textured"] > 0
    and results["live"]["counters"]["refraction"] > 0
)
demo = results["demo"]
control = json.loads((artifact / "control.json").read_text())
assert control["scene"] == demo["scene"] == sha((dest / "demo.npz").read_bytes())
for n in ("control", "metal"):
    assert (
        sha((artifact / (n + ".png")).read_bytes())
        == json.loads((artifact / (n + ".json")).read_text())["sha256"]
    )


def score(lhs, rhs):
    d = np.array(lhs.convert("RGB"), dtype="f8") - np.array(
        rhs.convert("RGB"), dtype="f8"
    )
    return dict(
        psnr_db=float(10 * np.log10(255**2 / (d * d).mean())), mae=float(abs(d).mean())
    )


with (
    Image.open(artifact / "metal.png") as ref,
    Image.open(artifact / "demo.png") as img,
    Image.open(artifact / "crop.png") as crop,
):
    assert (
        ref.size == (3840, 2160) and img.size == (256, 144) and crop.size == (128, 96)
    )
    quality = dict(
        demo_vs_metal_proxy=compare(artifact / "demo.png", artifact / "control.png"),
        demo_vs_downsampled_original=score(
            img, ref.resize(img.size, Image.Resampling.LANCZOS)
        ),
        crop_vs_original=score(crop, ref.crop((1856, 1032, 1984, 1128))),
    )
timing = json.loads((artifact / "timing.json").read_text())
assert (
    timing["scene"] == demo["scene"]
    and not timing["denoise"]
    and timing["samples"] == 200
)
quality["demo_vs_metal_no_denoise"] = compare(
    artifact / "demo.png", artifact / "timing.png"
)
report = dict(
    quality=quality,
    linear_p3_error=p3_checks,
    probe_tile_sim_identical=True,
    units="Metal Blender render median of 3 vs one TTNN generic_op incl JIT and sync. Both exclude denoise and saving. Not identical shader or timer scopes.",
    metal_seconds=timing["median"],
    p150_seconds=demo["seconds_including_jit"],
    relative_to_metal_100=100 * timing["median"] / demo["seconds_including_jit"],
)
if (dest / "pixel.json").exists():
    pixel = np.load(dest / "pixel.npy")[0, 0]
    report["sim_center_pixel_error"] = float(np.max(abs(pixel - films["crop"][48, 64])))
print(report)
(artifact / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
