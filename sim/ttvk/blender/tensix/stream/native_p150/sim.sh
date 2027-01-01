#!/bin/bash
set -eu
target=.cache/tensix/native_p150
root=/usr/local/lib/python3.12/dist-packages/ttnn
docker run --rm --platform linux/amd64 -v "$PWD/$target:/workspace" \
  -v "${HYRENDER_TTSIM_LIB:-$PWD/../../tento-worldsim/.sim/libttsim_bh.so}:/sim/libttsim_bh.so:ro" \
  -v tento-tt-metal-cache:/root/.cache/tt-metal-cache -e TT_METAL_RUNTIME_ROOT=$root -e TT_METAL_HOME=$root \
  -e TT_METAL_SIMULATOR=/sim/libttsim_bh.so -e TT_METAL_SLOW_DISPATCH_MODE=1 -e TT_METAL_DISABLE_SFPLOADMACRO=1 \
  -w /workspace tt-hyrender-ttsim:0.85.0 timeout 240 python3 -u worker.py probe.npz smoke.npy --sim
