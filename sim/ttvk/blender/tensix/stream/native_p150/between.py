"""Run the native smoke check between two strips of our own 4K job."""

from pathlib import Path
import os
import signal
import subprocess
import time
import sys


def status(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].strip().split()[0]


def test():
    subprocess.run(["bash", sys.argv[2]], check=True)


def run(pid):
    parent = Path("/proc") / str(pid)
    if Path("../ttdx-4k-results.zip").is_file():
        return test()
    if (parent / "cwd").resolve(strict=True) != Path("../experiment").resolve(
        strict=True
    ) or (parent / "cmdline").read_bytes().split(b"\0")[:3] != [
        os.fsencode(sys.executable),
        b"-u",
        b"../ttdx-frame.py",
    ]:
        raise RuntimeError("no matching frame controller")
    if status(pid) in ("T", "t", "Z"):
        raise RuntimeError("not running")
    # Suspend the Python loop, never a device worker. The child completes, releases the
    # card, and remains waitable while its parent is temporarily stopped.
    try:
        os.kill(pid, signal.SIGSTOP)
        for j in range(50):
            if status(pid) == "T":
                break
            time.sleep(0.1)
        if status(pid) != "T":
            raise RuntimeError("controller still active")
        print("Waiting for submitted work to finish", flush=True)
        children = parent / "task" / str(pid) / "children"
        for j in range(600):
            pids = children.read_text().split()
            if all(status(p) == "Z" for p in pids):
                break
            time.sleep(2)
        else:
            raise RuntimeError("strip timed out")
        print("Starting exclusive Blender device check", flush=True)
        test()
    finally:
        os.kill(pid, signal.SIGCONT)
        print("Frame controller resumed", flush=True)


run(int(sys.argv[1]))
