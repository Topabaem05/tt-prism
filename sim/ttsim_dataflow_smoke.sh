#!/usr/bin/env bash
# Compile and execute the production BRISC/NRISC dataflow kernels on ttsim.
# Run inside the tt-hyrender-ttsim container with /workspace = repository and
# TT_METAL_SIMULATOR pointing at libttsim_bh.so.
set -euo pipefail

P="${TT_METAL_RUNTIME_ROOT:-/usr/local/lib/python3.12/dist-packages/ttnn}"
HEADER_ROOT="${TT_METAL_HEADER_ROOT:-/workspace/ttdev/usr/include}"
BUILD_DIR="${TTSIM_BUILD_DIR:-/workspace/build}"
mkdir -p "${BUILD_DIR}"

build_tool() {
    local src="$1"
    local out="$2"
    shift 2
    local need_build=0
    if [[ ! -x "${out}" || "${src}" -nt "${out}" ]]; then
        need_build=1
    fi
    for dep in "$@"; do
        if [[ -e "${dep}" && "${dep}" -nt "${out}" ]]; then
            need_build=1
        fi
    done
    if [[ "${need_build}" -eq 1 ]]; then
        g++ -std=c++20 -O2 -DSPDLOG_FMT_EXTERNAL -DFMT_HEADER_ONLY \
            -I"${HEADER_ROOT}" -I/workspace/include \
            "${src}" -o "${out}" \
            -L"${P}/build/lib" -Wl,-rpath,"${P}/build/lib" \
            -ltt_metal -ltt_stl -ltt-umd -ltracy -lfmt -lpthread -latomic -ldl
    fi
}

build_tool /workspace/sim/ttsim_brisc_3d_compile.cpp \
    "${BUILD_DIR}/ttsim_brisc_3d_compile"
build_tool /workspace/sim/ttsim_nrisc_compile.cpp \
    "${BUILD_DIR}/ttsim_nrisc_compile" \
    /workspace/kernels/dataflow/device_kernel_abi.hpp

"${BUILD_DIR}/ttsim_brisc_3d_compile" \
    --kernel /workspace/kernels/dataflow/brisc_ingress_egress_3d.cpp
"${BUILD_DIR}/ttsim_nrisc_compile" \
    --kernel /workspace/kernels/dataflow/nrisc_noc_halo_sync.cpp
