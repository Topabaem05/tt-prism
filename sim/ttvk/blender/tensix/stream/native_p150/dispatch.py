#!/usr/bin/env python3
"""Cycles bridge. One worker process per scheduled tile and sample range."""

import os
from pathlib import Path
import sys
import tempfile
from worker import run

if __name__ == "__main__":
    dst, *args = sys.argv[1:]
    packet = Path(os.environ["TTDX_PACKET"]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as work:
        output = Path(os.environ.get("TTDX_OUTPUT", Path(work) / "device.npy"))
        run(packet, output, False, tuple(map(int, args)) if args else None, dst)
