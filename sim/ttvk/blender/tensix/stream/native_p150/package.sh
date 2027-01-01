#!/usr/bin/env bash
set -eu
source_dir="$(cd "$(dirname "$0")" && pwd)"
cd .cache/tensix/native_p150
cp "$source_dir"/{dispatch.py,worker.py,run.sh,check_bridge.cpp,bridge.h} .
zip -j -q "$HOME/Downloads/ttdx-sobol.zip" *.txt cycles.cpp table.bin worker.py check_bridge.cpp bridge.h dispatch.py run.sh demo.npz cam4k.npy probe.npz kernels.json registry live.npz
shasum -a 256 "$HOME/Downloads/ttdx-sobol.zip"
