"""Validate all TTNN submissions in the captured headless Blender logs."""

import ast
import hashlib
import json
import shutil

import numpy as np
from PIL import Image

from build import artifact, dest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(name, directory, meta, size, samples):
    log = (directory / (name + ".log")).read_text()
    stats = [
        ast.literal_eval(line[7:])
        for line in log.splitlines()
        if line.startswith("COUNTS ")
    ]
    assert stats and all(
        len(s) == 16 and not s[7] and s[0] + s[1] == s[5] + s[6] for s in stats
    )
    batches = len(stats)
    assert log.count("DEVICE Arch.BLACKHOLE ['0'] 110") == batches == log.count("DONE ")
    assert not meta["sim"] and meta["cores"] == 110 and meta["ttnn"] == "0.85.0"
    assert meta["kernel"] == sha(dest / "cycles.cpp") and meta["table"] == sha(
        dest / "table.bin"
    )
    aggregate = dict(zip(meta["counters"], map(sum, zip(*stats))))
    assert aggregate["primary"] == np.prod(size) * samples
    assert aggregate["principled"] > 0
    png = directory / (name + ".png")
    with Image.open(png) as im:
        assert im.size == size and np.asarray(im.convert("RGB")).std() > 5
    shutil.copy(png, artifact)
    return dict(
        size=size,
        sha256=sha(png),
        batches=batches,
        submitted_spp=samples,
        samples_per_batch=[s[0] // np.prod(size).item() for s in stats],
        kernel_seconds=sum(
            float(x.split()[2]) for x in log.splitlines() if x.startswith("DONE ")
        ),
        counters=aggregate,
    )


summary = {}
smoke = dest / "native-capture"
assert "P150_BLACKHOLE_0" in (smoke / "registry-check.txt").read_text()
meta = json.loads(next((smoke / "details").glob("batch-*.json")).read_text())
summary["native"] = verify("native", smoke, meta, (64, 64), 2)
d = dest / "native-demo"
report = json.loads((d / "demo-native.json").read_text())
settings = report["settings"].split()
assert (
    settings[1:6] == ["396", "128", "72", "200", "True"]
    and abs(float(settings[6]) - 0.01) < 1e-7
    and settings[7:] == ["0", "TABULATED_SOBOL", "5"]
)
demo = verify("demo-native", d, report["last_batch"], (128, 72), 200)
assert report["counters"] == demo["counters"]
assert all(
    demo["counters"][key]
    for key in ("hair", "textured", "refraction", "reflection", "multi")
)
demo.update(settings=report["settings"], render_seconds=report["seconds"])
summary["demo"] = demo
shutil.copy(d / "demo-native.json", artifact)
g = dest / "native-group"
meta = json.loads((g / "group-batch.json").read_text())
group = verify("group", g, meta, (64, 64), 2)
expected = json.loads((artifact / "group-sim.json").read_text())["mix"]
assert meta["mix"] == expected and group["counters"]["textured"] > 0
assert (g / "group.log").read_text().count(
    "TENSIX_MIX 1 " + expected["sha256"]
) == group["batches"]
summary["group"] = group | {"mix": expected}
shutil.copy(g / "group-batch.json", artifact)
(artifact / "native-renders.json").write_text(json.dumps(summary, indent=2) + "\n")
print([(k, v["batches"], v["kernel_seconds"]) for k, v in summary.items()])
