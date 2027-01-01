#!/usr/bin/env bash
# Package the headless Blender install together with the matching TTNN dispatch.
set -euo pipefail
mkdir -p install/p150
cp ../experiment/{worker.py,cycles.cpp,table.bin,dispatch.py,kernels.json,Apache2-license.txt,BSD-3-Clause-license.txt,demo.npz} install/p150/
cp blender-5.3.1-p150.patch native_smoke.py ttdx-build5.sh ttdx-build.sh install/p150/
cp -a egl/usr/lib/x86_64-linux-gnu/libEGL.so* install/lib/
cat > install/blender-p150 <<'WRAPPER'
#!/usr/bin/env bash
set -eu
DIR="$(cd "$(dirname "$0")" && pwd)"
export TTDX_PYTHON="${TTDX_PYTHON:-$(command -v python3)}"
export TTDX_DISPATCH="$DIR/p150/dispatch"
export LD_LIBRARY_PATH="$DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$DIR/blender" "$@"
WRAPPER
cat > install/p150/dispatch <<'WRAPPER'
#!/usr/bin/env bash
set -eu
unset PYTHONHOME PYTHONPATH LD_PRELOAD LD_LIBRARY_PATH
exec "$TTDX_PYTHON" "$(dirname "$0")/dispatch.py" "$@"
WRAPPER
chmod +x install/{blender-p150,p150/dispatch}
install/blender-p150 --factory-startup -b --disable-autoexec --python-exit-code 9 --python-expr 'import _cycles; print("DEVICES",_cycles.available_devices("P150"))'
tar -cf - install |gzip -1 > binary.tmp
mv binary.tmp ../ttdx-blender-p150.tar.gz
sha256sum ../ttdx-blender-p150.tar.gz
du -h ../ttdx-blender-p150.tar.gz
