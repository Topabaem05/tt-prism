#!/usr/bin/env bash
set -euo pipefail
mkdir -p capture
chmod +x dispatch.py registry
export TTDX_DISPATCH="$PWD/dispatch.py"
./registry | tee registry.log
g++ -std=c++17 -O2 check_bridge.cpp -o check
python3 - <<'PY'
import numpy as np
with np.load('demo.npz') as z:
    data=dict(z)
c=data['cam']
c[:18]=np.load('cam4k.npy')[:18]
c[:2]=128,96
c.view('f4')[6:8]-=[1856,1032]
c[26:28]=1856,1032
np.savez('crop.npz',**data)
PY
run(){
  n="$1"; shift
  export TTDX_PACKET="$PWD/$n.npz" TTDX_OUTPUT="$PWD/capture/$n.npy"
  ./check "$@" >"$n.log" 2>&1 || { tail -18 "$n.log"; return 1; }
  grep -E 'DEVICE |COUNTS|DONE|bridge verified' "$n.log"
}
run probe 8 4
cp probe.npz tile.npz
run tile 8 4 0 0 8 4 0 2
run live 64 64
run demo 256 144
run crop 128 96
python3 -m zipfile -c ../ttdx-sobol-results.zip capture *.log
sha256sum ../ttdx-sobol-results.zip
