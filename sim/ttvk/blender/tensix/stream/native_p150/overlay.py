"""Update only the Python modules of the matching Blender 5.3.1 headless build."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import tarfile

base = Path(__file__).resolve().parent
patch = base / "blender-5.3.1-p150.patch"


def overlay(src, folder):
    with tempfile.TemporaryDirectory() as temp:
        tree = Path(temp)
        dest = tree / "intern/cycles/blender/addon"
        dest.mkdir(parents=True)
        subprocess.run(
            [
                "git",
                "apply",
                "--include=intern/cycles/blender/addon/p150_*.py",
                str(patch),
            ],
            cwd=tree,
            check=True,
        )
        modules = list(dest.glob("p150_*.py"))
        assert len(modules) == 4
        files = {Path("5.3/scripts/addons_core/cycles") / p.name: p for p in modules}
        for name in (
            "worker.py",
            "test_group.py",
            "native_demo.py",
            "native_smoke.py",
            patch.name,
        ):
            files[Path("p150") / name] = base / name
        for target, source in files.items():
            dst = folder / target
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dst)
            if dst.suffix == ".py":
                compile(dst.read_text(), str(dst), "exec")
        if src:
            for name in ("cycles.cpp", "table.bin", "demo.npz"):
                assert (
                    hashlib.sha256((src / name).read_bytes()).digest()
                    == hashlib.sha256((folder / "p150" / name).read_bytes()).digest()
                )
        return files.keys()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    d = args.directory.resolve()
    if args.pack:
        bundle = d / "ttdx-blender-p150.tar.gz"
        assert (
            hashlib.sha256(bundle.read_bytes()).hexdigest()
            == "cb01c3eb5c7ed55ee846335be5ba28862f7dc1a5a28c3026bd149672a1b0dfc1"
        )
        with tempfile.TemporaryDirectory(dir=d) as work:
            subprocess.run(["tar", "xzf", str(bundle)], cwd=work, check=True)
            install = Path(work) / "install"
            files = overlay(d, install)
            with tarfile.open(d / "overlay.tar.gz", "w:gz") as t:
                for k in files:
                    t.add(install / k, arcname="install/" + str(k))
            out = d / "blender-5.3.1-p150-linux-x64.tar.gz"
            subprocess.run(["tar", "czf", str(out), "install"], cwd=work, check=True)
            print(hashlib.sha256(out.read_bytes()).hexdigest(), out.name, sep="  ")
    else:
        overlay(None, d)
