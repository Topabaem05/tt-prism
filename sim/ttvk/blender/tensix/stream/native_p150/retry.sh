#!/usr/bin/env bash
# Add EGL headers and runtime to a local directory, without modifying Ubuntu.
set -euo pipefail
mkdir -p egl
(
 cd egl
 cat >packages.sha256 <<'SUMS'
2a1f5391086b08e84eafdc60243e49795e6182c3fe170b28c8abc4cd7026a2b1  libegl-dev_1.4.0-1_amd64.deb
4a35c0e925e15a076e7ce11d7c76f8ecb16615fc347c2c09afa4c205a7ca8ec4  libegl1_1.4.0-1_amd64.deb
6cda0891ca38204ab3a9a2a9279ecb99989ab100d6e48101306efce28f0759a2  libgl-dev_1.4.0-1_amd64.deb
85d752919e06e1f8a6ef113c668f8c7f69229bb13d7a2f34c2a45a0abe22991a  libglvnd-core-dev_1.4.0-1_amd64.deb
486473b82c475d8137d2a061adb22fbcd1d681936e9d85a3ca7f8b4b83e2ccde  libopengl0_1.4.0-1_amd64.deb
SUMS
 while read -r hash file;do
   curl --fail --retry 2 -sSL "https://archive.ubuntu.com/ubuntu/pool/main/libg/libglvnd/$file" -o "$file"
   echo "$hash  $file" | sha256sum -c -
   dpkg-deb -x "$file" .
 done < packages.sha256
 test -f usr/include/EGL/eglplatform.h
 test -f usr/include/KHR/khrplatform.h
)
while pgrep -f '^ninja .* -C build install' >/dev/null;do sleep 10;done
asset=blender/source/blender/editors/asset/intern/asset_indexer_remote_listing_v1.cc
grep -q '^#include <charconv>' "$asset" || sed -i '9i#include <charconv>' "$asset"
export CPATH="$PWD/egl/usr/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$PWD/egl/usr/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nice -n 12 ninja -k 16 -j 12 -C build install
export TTDX_DISPATCH="$PWD/../experiment/dispatch.py"
install/blender -b --factory-startup --python-exit-code 8 --python-expr 'import _cycles; print("NATIVE_REGISTRY", _cycles.available_devices("P150"))'
