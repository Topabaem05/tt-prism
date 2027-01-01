"""Frame 396 viewport proxy. Persist every material substitution alongside the image."""

from build import dest, artifact
from packet import np, save, pack, ribbons
import json

config = json.loads((artifact / "defaults.json").read_text())["settings"]
# Build the same viewport inputs directly from extract.py outputs.
# A clean checkout has no intermediate caches from previous renderers.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from studio import build as studio_inputs

geometry = studio_inputs(dest)
p = geometry["vertices"][:, :, :3].astype("f8")
n = geometry["normals"]
slots = geometry["material"]
d = 1 / p[:, :, 2] - 1
tri = np.stack(
    ((p[:, :, 0] - 0.17) * d / 4.1783853, (-p[:, :, 1] - 0.14) * d / 8.3567706, -d),
    axis=2,
)
uv = np.load(dest / "uv.npy")
palette = json.loads((dest / "palette.json").read_text())
graphs = json.loads((dest / "graphs.json").read_text())
images = np.load(dest / "images.npz")
atlas = []
materials = []
types = []
report = {}
for i, (name, srgb) in enumerate(palette):
    g = graphs.get(name, {})
    s = np.array(srgb) / 255
    rgb = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    kind = 3
    rough, metal, ior, trans = 0.62, 0, 1.5, 0
    source = "palette, approximate Principled"
    tex = g.get("image")
    if tex and "normal" in tex:
        tex = None
    if g.get("output") == "BSDF_PRINCIPLED":
        rgb = g["Base Color"]
        rough, metal, ior, trans = [
            g[k] for k in ["Roughness", "Metallic", "IOR", "Transmission Weight"]
        ]
        source = "Principled inputs"
    elif g.get("output") == "BSDF_DIFFUSE" and tex:
        rgb = [1, 1, 1]
        kind = 0
        source = "diffuse with image"
    elif name == "window_glass":
        kind = 4
        rgb = [0.83, 0.86, 0.92]
        source = "Mix Shader approximated by smooth glass"
    elif name == "default":
        kind = 2
        source = "emission proxy"
    elif name in ("beer_can", "spear-scissors"):
        metal, rough = 0.85, 0.3
    if tex and tex not in atlas:
        atlas.append(tex)
    materials.append(
        (rgb, rough, metal, ior, trans, atlas.index(tex) + 1 if tex else 0)
    )
    types.append(kind)
    report[name] = dict(
        output=g.get("output"),
        source=source,
        image=tex,
        triangles=int(np.sum(slots == i)),
    )
kind = (slots.astype("u4") << 8) | np.array(types, dtype="u4")[slots]
strands = {}
for f in sorted(dest.glob("hair-*.npz")):
    with np.load(f) as data:
        pos, norm = ribbons(data["xyz"], data["offsets"], data["radius"])
        strands[f.stem] = len(data["offsets"]) - 1
    mat = 40 if "spikes" in f.name else 15
    tri = np.concatenate([tri, pos])
    n = np.concatenate([n, norm])
    uv = np.concatenate([uv, np.zeros((len(pos), 3, 2))])
    kind = np.concatenate([kind, np.full(len(pos), mat * 256 + 8 + 3, "u4")])
sun = np.array([0.83, 0.49, 0.28])
sun /= np.linalg.norm(sun)


def camera(w, h):
    f = 4.1783853 * w / 2
    return pack.camera(
        w,
        h,
        config["samples"],
        config["max_bounces"],
        [1 / f, 1 / f, w * 0.585, h * 0.5 - 0.14 * w * 0.25],
        [0.55, 0.62, 0.82],
        sun,
        [6.2, 4.8, 3.15],
    )


save(
    dest / "demo.npz",
    camera(256, 144),
    config,
    tri,
    n,
    uv,
    kind,
    materials,
    [images[k] for k in atlas],
)
np.save(dest / "cam4k.npy", camera(3840, 2160))
(artifact / "materials.json").write_text(
    json.dumps(
        dict(triangles=len(tri), strands=strands, materials=report, images=atlas),
        indent=2,
    )
    + "\n"
)
print(len(tri), strands, atlas)
