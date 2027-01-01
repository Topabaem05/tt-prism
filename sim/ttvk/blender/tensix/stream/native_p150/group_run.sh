#!/usr/bin/env bash
set -euo pipefail
export TTDX_OUTPUT="$PWD/group-batch.npy"
install/blender-p150 -b --factory-startup --disable-autoexec --python-exit-code 9 -P install/p150/test_group.py -- --cycles-device P150 > group.log 2>&1 || { tail -30 group.log; exit 1; }
grep -E 'GROUP_VERIFIED|TENSIX_MIX|COUNTS' group.log
grep -q GROUP_VERIFIED group.log
python3 - <<'PY'
from pathlib import Path
import json
log=Path("group.log").read_text()
meta=json.loads(Path("group-batch.json").read_text())
assert meta["cores"]==110 and not meta["sim"] and len(meta["nodes"])==1
assert not meta["counters"]["errors"] and meta["counters"]["textured"]>0
assert meta["mix"]["sha256"]=="1bc39fc5f2a4f90008035111547cf373618fa8ad87780c7f4970f9624e5159bd"
assert log.count("TENSIX_MIX 1 "+meta["mix"]["sha256"])==log.count("COUNTS ")>0
PY
python3 -m zipfile -c ../ttdx-group.zip group.log group-batch.json group.png
sha256sum ../ttdx-group.zip
