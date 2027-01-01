"""Resume a 3840x2160 frame from validated full-width P150 film strips."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile
import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def publish(path, msg):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(msg, indent=2) + "\n")
    tmp.replace(path)


def main():
    start = time.monotonic()
    root = Path.cwd()
    cache = root / "strips"
    cache.mkdir(exist_ok=True)
    w, h, step = 3840, 2160, 48
    kernel = sha(Path("cycles.cpp").read_bytes())
    assert kernel == "e40b747a0ab4f51c5027ac6a874c79ac66a3979bcf53ed82042e256172dc4e4a"
    assert (
        sha(Path("demo.npz").read_bytes())
        == "0bae1b3b00dd925ee71fae94b69df6becbc3ffcea1e4b4b93ce4912437b6a350"
    )
    with np.load("demo.npz") as data:
        packet = dict(data)
    c = packet["cam"]
    full = np.load("cam4k.npy")
    assert (
        tuple(full[:4]) == (w, h, 200, 5)
        and c[18] == 64
        and abs(c.view("f4")[19] - 0.05) < 1e-6
    )
    os.environ["TTDX_DISPATCH"] = str(root / "dispatch.py")
    os.environ["TTDX_PACKET"] = str(cache / "current.npz")
    subprocess.run(["./registry"], check=True)
    items = []
    # The same pixel seed is used both in a strip and in a single full-frame call.
    for y in range(0, h, step):
        top = time.monotonic()
        c[:18] = full[:18]
        c[1] = step
        c[26:28] = 0, y
        c.view("f4")[7] -= y
        np.savez(cache / "current.npz", **packet)
        job = sha((cache / "current.npz").read_bytes())
        name = "y%04d" % y
        dst = cache / (name + ".npy")
        meta = cache / (name + ".json")
        log = cache / (name + ".log")
        os.environ["TTDX_OUTPUT"] = str(dst)
        if (
            not meta.exists()
            or not log.exists()
            or "bridge verified" not in log.read_text()
        ):
            with log.open("w") as f:
                subprocess.run(
                    ["./check", str(w), str(step)],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        data = json.loads(meta.read_text())
        assert (
            data["scene"] == job
            and data["kernel"] == kernel
            and data["size"] == [w, step]
        )
        assert not data["sim"] and data["cores"] == 110 and len(data["nodes"]) == 1
        assert (
            data["counters"]["errors"] == 0
            and data["samples"] == 200
            and data["bounces"] == 5
        )
        assert data["rgba"] == sha(np.load(dst)) and data["display_p3"][
            "sha256"
        ] == sha(np.load(cache / (name + ".p3.npy")))
        counts = np.load(cache / (name + ".samples.npy"))
        assert (
            np.isin(counts, [*range(80, 200, 16), 200]).all()
            and counts.sum() == data["counters"]["primary"]
        )
        items.append(data | dict(y=y))
        seconds = sum(i["seconds_including_jit"] for i in items)
        progress = dict(
            rows=y + step,
            height=h,
            kernel_seconds=seconds,
            elapsed=time.monotonic() - start,
        )
        publish(root.parent / "progress.json", progress)
        print(name, round(time.monotonic() - top, 2), progress, flush=True)
    for suffix in (".npy", ".samples.npy", ".p3.npy"):
        arr = np.concatenate(
            [np.load(cache / ("y%04d" % i["y"] + suffix)) for i in items]
        )
        np.save(cache / ("full" + suffix), arr)
        del arr
    progress["identical_crop"] = np.array_equal(
        np.load(cache / "full.npy", mmap_mode="r")[1032:1128, 1856:1984],
        np.load(root / "capture/crop.npy"),
    )
    publish(cache / "frame.json", dict(size=[w, h], strips=items, **progress))
    temp = root / "transfer.part"
    with zipfile.ZipFile(
        temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as z:
        for name in ["frame.json", "full.npy", "full.samples.npy"]:
            z.write(cache / name, name)
    result = root.parent / "ttdx-4k-results.zip"
    temp.replace(result)
    print(sha(result.read_bytes()), result, flush=True)


if __name__ == "__main__":
    main()
