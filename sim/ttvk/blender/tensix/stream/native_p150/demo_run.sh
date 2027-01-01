#!/usr/bin/env bash
# Run on the dedicated P150 after unpacking the Linux bundle.
set -euo pipefail
echo 'ad16c33ac1298c8ef32ebb6af53a6f4b20730d3a37e8c97797719bb5a9c316d4  ttdx-demo.blend' | sha256sum -c -
export TTDX_SPLASH_PROXY="$PWD/install/p150/demo.npz"
export TTDX_OUTPUT="$PWD/last-demo-batch.npy"
install/blender-p150 -b --factory-startup --disable-autoexec ttdx-demo.blend --python-exit-code 9 -P native_demo.py -- --cycles-device P150 >demo-native.log 2>&1 || { tail -35 demo-native.log; exit 1; }
grep -E 'DEMO_|P150_DEVICES|using explicit|COUNTS' demo-native.log |tail -25
grep -q DEMO_FINISHED demo-native.log
grep -q 'using explicit simplified' demo-native.log
python3 - <<'PY'
import json, ast
from pathlib import Path
s=Path('demo-native.log').read_text().splitlines()
stats=[ast.literal_eval(x[7:]) for x in s if x.startswith("COUNTS ")]
a=json.load(open("last-demo-batch.json"))
assert stats and not a['sim'] and a["cores"]==110 and len(a["nodes"])==1
totals=dict(zip(a['counters'],map(sum,zip(*stats))))
assert not totals["errors"] and totals["primary"]>0
Path("demo-native.json").write_text(json.dumps(dict(
    batches=len(stats), counters=totals, seconds=float(next(x.split()[1] for x in s if x.startswith("DEMO_FINISHED "))),
    settings=next(x for x in s if x.startswith("DEMO_SETTINGS ")),
    last_batch=a),indent=2)+"\n")
PY
python3 -m zipfile -c ../ttdx-native-demo.zip demo-native.log demo-native.json demo-native.png
sha256sum ../ttdx-native-demo.zip
