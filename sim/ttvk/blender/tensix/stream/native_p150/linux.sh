#!/usr/bin/env bash
# Isolated, unprivileged Linux build of headless Blender and the native device.
set -euo pipefail
here=$PWD
exec > >(tee "$here/build.log") 2>&1
trap 'echo "failed on line $LINENO"' ERR
cat /etc/os-release | head -3
for tool in g++ gcc clang++ cmake ninja; do
  "$tool" --version 2>/dev/null |head -1 || true
done
ls /usr/bin/{clang*,g++*} /usr/lib/llvm-*/bin/clang++ || :
for file in /sys/fs/cgroup/memory/memory.limit_in_bytes /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us;do
  test ! -f "$file" || cat "$file"
done
if test ! -e blender/CMakeLists.txt;then
  curl -fsSL --retry 2 'https://codeload.github.com/blender/blender/tar.gz/refs/tags/v5.3.1' -o blender.tar.gz
  mkdir -p blender
  tar -xzf blender.tar.gz --strip-components=1 -C blender
  (cd blender && git apply --check ../blender-5.3.1-p150.patch && git apply ../blender-5.3.1-p150.patch)
fi
test -e blender/intern/cycles/device/p150_bridge.h
if [ "$(stat -c '%s' blender/release/datafiles/startup.blend)" -lt 1024 ]; then
  if [ ! -d release-files/.git ]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 -b v5.3.1 https://projects.blender.org/blender/blender.git release-files
  fi
  (
    cd release-files
    test "$(git rev-parse HEAD)" = 6dba84d904e6d8ed72ba6c96396bd0417bf821b5
    git lfs pull --exclude='tests/**'
    git lfs ls-files --name-only | while IFS= read -r name; do
      case "$name" in tests/*)continue;; esac
      if [ -f "../blender/$name" ] && head -c 42 "../blender/$name" | grep -q 'version https://git-lfs';then
        cp "$name" "../blender/$name"
      fi
    done
  )
  test "$(stat -c '%s' blender/release/datafiles/startup.blend)" -gt 1024
fi
if ! test -d blender/lib/linux_x64/.git;then
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth=1 -b blender-v5.3-release https://projects.blender.org/blender/lib-linux_x64.git blender/lib/linux_x64
fi
(
  cd blender/lib/linux_x64
  test "$(git rev-parse HEAD)" = e92f1a54a92c774fbeb0cf51c4652bc510d9a50a
  git lfs pull
)
echo "Blender sources and Linux dependencies present"
if test -x "$here/tools/bin/x86_64-conda-linux-gnu-g++";then
  export CC="$here/tools/bin/x86_64-conda-linux-gnu-gcc" CXX="$here/tools/bin/x86_64-conda-linux-gnu-g++"
elif command -v g++-14 >/dev/null;then
  export CC=gcc-14 CXX=g++-14
elif command -v clang++ >/dev/null && test "$(clang++ -dumpversion |cut -d. -f1)" -ge 17;then
  export CC=clang CXX=clang++
fi
# Clang 20 with Ubuntu 22.04 libstdc++ 12 does not provide std::tie via <sstream>.
metadata=blender/source/blender/gpu/shader_tool/metadata.hh
grep -q '^#include <tuple>' "$metadata" || sed -i '10i#include <tuple>' "$metadata"
cmake -S blender -B build -G Ninja -C blender/build_files/cmake/config/blender_lite.cmake \
 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$here/install" \
 -DCMAKE_C_FLAGS_RELEASE="-O1 -DNDEBUG" -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" \
 -DWITH_HEADLESS=ON -DWITH_CYCLES=ON -DWITH_CYCLES_DEVICE_CUDA=OFF -DWITH_CYCLES_DEVICE_HIP=OFF \
 -DWITH_CYCLES_DEVICE_OPTIX=OFF -DWITH_OPENIMAGEDENOISE=ON -DWITH_EMBREE=ON \
 -DWITH_LIBS_PRECOMPILED=ON -DWITH_PYTHON_INSTALL=ON -DWITH_PYTHON_INSTALL_NUMPY=ON \
 -DWITH_VULKAN_BACKEND=OFF -DWITH_OPENGL_BACKEND=ON -DWITH_CYCLES_KERNEL_AVX2=OFF \
 -DWITH_GHOST_WAYLAND=OFF -DWITH_GHOST_X11=OFF -DWITH_GHOST_DBUS=OFF -DWITH_DOC_MANPAGE=OFF
nice -n 12 cmake --build build -j "${JOBS:-12}" --target install
TTDX_DISPATCH="$here/../experiment/dispatch.py" install/blender -b --factory-startup --python-exit-code 8 --python-expr 'import _cycles; print("NATIVE_REGISTRY", _cycles.available_devices("P150"))'
