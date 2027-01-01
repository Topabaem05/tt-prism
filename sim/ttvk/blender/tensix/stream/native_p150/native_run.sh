#!/usr/bin/env bash
# In the separate native build tree. Leave device ownership to the 4K render.
set -euo pipefail
export TTDX_DISPATCH="$PWD/submit.sh"
export TTDX_WORKER="$PWD/../experiment/dispatch.py"
export TTDX_PYTHON="$(command -v python3)"
export TTDX_TRACE="$PWD/details"
mkdir -p details
cat >submit.sh <<'WRAPPER'
#!/usr/bin/env bash
set -eu
unset PYTHONHOME PYTHONPATH LD_PRELOAD LD_LIBRARY_PATH
export TTDX_OUTPUT="$TTDX_TRACE/batch-$$.npy"
exec "$TTDX_PYTHON" "$TTDX_WORKER" "$@"
WRAPPER
chmod +x submit.sh
export LD_LIBRARY_PATH="$PWD/egl/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
test -x install/blender
install/blender -b --factory-startup --disable-autoexec --python-exit-code 9 --python-expr 'import bpy, _cycles; print("AVAILABLE", _cycles.available_devices("P150")); p=bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type="P150";p.refresh_devices();print("PREFERENCES", [(d.name,d.type,d.use) for d in p.devices if d.type=="P150"])' > registry-check.txt 2>&1
cat registry-check.txt
grep -q P150_BLACKHOLE_0 registry-check.txt
install/blender -b --factory-startup --disable-autoexec --python-exit-code 9 -P native_smoke.py -- --cycles-device P150 >native.log 2>&1 || { tail -30 native.log; exit 1; }
grep -E 'P150_DEVICES|NATIVE_FINISHED|COUNTS|DONE' native.log
python3 - <<'PY'
from pathlib import Path
import json, numpy as np
batches=list(Path('details').glob('batch-*.json'))
assert batches
for p in batches:
    b=json.loads(p.read_text())
    assert b['sim'] is False and b['cores']==110 and len(b['nodes'])==1 and not b['counters']['errors']
    assert b['counters']['principled']>0
assert sum(json.loads(p.read_text())['counters']['primary'] for p in batches)==8192
PY
python3 -m zipfile -c ../ttdx-native-results.zip registry-check.txt native.log native.png details
sha256sum ../ttdx-native-results.zip
