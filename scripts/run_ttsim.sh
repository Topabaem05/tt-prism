#!/usr/bin/env bash
# Build and run the real TT-Metal/ttsim probes in the Colima Docker profile.
#
# Default (100-frame S=1/S=2, 10-frame S=3, 2-frame 192x96 P150 probe):
#   ./scripts/run_ttsim.sh
# Single-strip / cyclic S=2 / S=3 / optional topology frame counts:
#   ./scripts/run_ttsim.sh --halo-frames 100 --halo-multistrip-frames 100 \
#     --halo-s3-frames 10 --halo-p150-frames 2 --halo-core-w 192 \
#     --halo-p150-budget-kib 1500
# Render a replay frame directory with TT-NN on ttsim:
#   ./scripts/run_ttsim.sh --render-input-dir .cache/stk_trace/gbuf128 \
#     --render-width 128 --render-height 72 --render-max-frames 6
# Render only (skip Halo/JIT probes) with the 60-frame burst policy:
#   ./scripts/run_ttsim.sh --render-only --render-input-dir DIR \
#     --render-sampling burst --render-burst-segments 3 --render-burst-length 20
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
docker_context="${HYRENDER_DOCKER_CONTEXT:-colima-ttsim}"
base_image="${HYRENDER_TTSIM_BASE_IMAGE:-tento-worldsim-ttsim:local}"
image="${HYRENDER_TTSIM_IMAGE:-tt-hyrender-ttsim:0.85.0}"
halo_frames=100
halo_multistrip_frames=100
halo_s3_frames=10
halo_p150_frames=2
halo_core_w=192
halo_p150_budget_kib=1500
render_input_dir=""
render_max_frames=0
render_width=128
render_height=72
render_out_dir="artifacts/ttsim_render"
render_only=0
render_sampling="all"
render_frame_count=0
render_burst_segments=3
render_burst_length=20
render_shard_index=0
render_shard_count=1
weights_rel="sim/reference_weights.bfp8"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --halo-frames) halo_frames="$2"; shift 2 ;;
        --halo-multistrip-frames) halo_multistrip_frames="$2"; shift 2 ;;
        --halo-s3-frames) halo_s3_frames="$2"; shift 2 ;;
        --halo-p150-frames) halo_p150_frames="$2"; shift 2 ;;
        --halo-core-w) halo_core_w="$2"; shift 2 ;;
        --halo-p150-budget-kib) halo_p150_budget_kib="$2"; shift 2 ;;
        --render-input-dir) render_input_dir="$2"; shift 2 ;;
        --render-max-frames) render_max_frames="$2"; shift 2 ;;
        --render-width) render_width="$2"; shift 2 ;;
        --render-height) render_height="$2"; shift 2 ;;
        --render-out-dir) render_out_dir="$2"; shift 2 ;;
        --render-only) render_only=1; shift ;;
        --render-sampling) render_sampling="$2"; shift 2 ;;
        --render-frame-count) render_frame_count="$2"; shift 2 ;;
        --render-burst-segments) render_burst_segments="$2"; shift 2 ;;
        --render-burst-length) render_burst_length="$2"; shift 2 ;;
        --render-shard-index) render_shard_index="$2"; shift 2 ;;
        --render-shard-count) render_shard_count="$2"; shift 2 ;;
        --weights) weights_rel="$2"; shift 2 ;;
        --help|-h) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

for numeric_value in \
    "${halo_frames}" "${halo_multistrip_frames}" "${halo_s3_frames}" \
    "${halo_p150_frames}" "${halo_core_w}" "${halo_p150_budget_kib}" \
    "${render_max_frames}" \
    "${render_width}" "${render_height}" "${render_frame_count}" \
    "${render_burst_segments}" "${render_burst_length}" \
    "${render_shard_index}" "${render_shard_count}"
do
    if [[ ! "${numeric_value}" =~ ^[0-9]+$ ]]; then
        echo "numeric argument expected, got: ${numeric_value}" >&2
        exit 2
    fi
done

if (( (10#${halo_core_w} < 32) || ((10#${halo_core_w} % 32) != 0) )); then
    echo "invalid --halo-core-w: ${halo_core_w} (must be a positive multiple of 32)" >&2
    exit 2
fi

render_shard_count_value=$((10#${render_shard_count}))
render_shard_index_value=$((10#${render_shard_index}))
if (( render_shard_count_value < 1 )); then
    echo "invalid --render-shard-count: ${render_shard_count}" >&2
    exit 2
fi
if (( render_shard_index_value >= render_shard_count_value )); then
    echo "invalid --render-shard-index: ${render_shard_index} (must be < --render-shard-count ${render_shard_count})" >&2
    exit 2
fi

case "${render_sampling}" in
    all|uniform|burst) ;;
    *) echo "invalid --render-sampling: ${render_sampling}" >&2; exit 2 ;;
esac
if [[ "${render_only}" -eq 1 && -z "${render_input_dir}" ]]; then
    echo "--render-only requires --render-input-dir" >&2
    exit 2
fi

docker_cmd=(docker)
if [[ -n "${docker_context}" ]]; then
    docker_cmd+=(--context "${docker_context}")
fi

if ! "${docker_cmd[@]}" image inspect "${base_image}" >/dev/null 2>&1; then
    echo "base image not found: ${base_image}" >&2
    echo "Build the ttnn 0.85.0 + SFPI image first; see docs/ttsim_verification.md." >&2
    exit 2
fi
if ! "${docker_cmd[@]}" image inspect "${image}" >/dev/null 2>&1; then
    echo "building ${image} from sim/Dockerfile.ttsim ..."
    "${docker_cmd[@]}" build --platform linux/amd64 -f "${repo_root}/sim/Dockerfile.ttsim" \
        -t "${image}" "${repo_root}"
fi

header_root="${repo_root}/.cache/ttmetal/root"
if [[ ! -f "${header_root}/usr/include/tt-metalium/host_api.hpp" ]]; then
    echo "fetching official tt-metalium-dev/examples 0.85.0 packages ..."
    mkdir -p "${repo_root}/.cache/ttmetal"
    cache_dir="${repo_root}/.cache/ttmetal"
    base_url="https://github.com/tenstorrent/tt-metal/releases/download/v0.85.0"
    for deb in tt-metalium-dev_0.85.0.ubuntu24.04_amd64.deb tt-metalium-examples_0.85.0.ubuntu24.04_amd64.deb; do
        if [[ ! -f "${cache_dir}/${deb}" ]]; then
            curl -fL --retry 2 -sS -o "${cache_dir}/${deb}" "${base_url}/${deb}"
        fi
    done
    "${docker_cmd[@]}" run --rm --platform linux/amd64 \
        -v "${cache_dir}:/workspace-cache" "${image}" bash -lc '
            set -e; cd /workspace-cache; rm -rf root; mkdir root
            for f in *.deb; do dpkg-deb -x "$f" root; done'
fi

sim_lib="${HYRENDER_TTSIM_LIB:-}"
if [[ -z "${sim_lib}" ]]; then
    for candidate in \
        "${repo_root}/../../tento-worldsim/.sim/libttsim_bh.so" \
        "${repo_root}/../tento-worldsim/.sim/libttsim_bh.so" \
        "${HOME}/sim/libttsim_bh.so" \
        "${repo_root}/.cache/ttsim/libttsim_bh.so"
    do
        if [[ -f "${candidate}" ]]; then
            sim_lib="$(cd "$(dirname "${candidate}")" && pwd)/$(basename "${candidate}")"
            break
        fi
    done
fi
if [[ -z "${sim_lib}" || ! -f "${sim_lib}" ]]; then
    echo "libttsim_bh.so not found; set HYRENDER_TTSIM_LIB=/path/to/libttsim_bh.so" >&2
    exit 2
fi

build_dir="${repo_root}/.cache/ttsim_build"
mkdir -p "${build_dir}" "${repo_root}/artifacts/ttsim"
mkdir -p "${repo_root}/${render_out_dir}"

render_block=''
if [[ -n "${render_input_dir}" ]]; then
    input_rel="${render_input_dir#${repo_root}/}"
    out_rel="${render_out_dir#${repo_root}/}"
    weights_abs="/workspace/${weights_rel#${repo_root}/}"
    render_block="python3 -u /workspace/sim/ttsim_render_verify.py --input-dir /workspace/${input_rel} --max-frames ${render_max_frames} --sampling ${render_sampling} --frame-count ${render_frame_count} --burst-segments ${render_burst_segments} --burst-length ${render_burst_length} --shard-index ${render_shard_index} --shard-count ${render_shard_count} --width ${render_width} --height ${render_height} --weights ${weights_abs} --out-dir /workspace/${out_rel}"
fi

probe_block='set -e
P=/usr/local/lib/python3.12/dist-packages/ttnn
build_tool() {
    local src="$1" out="$2"
    shift 2
    local need_build=0
    if [ ! -x "$out" ] || [ "$src" -nt "$out" ]; then
        need_build=1
    fi
    for dep in "$@"; do
        if [ -e "$dep" ] && [ "$dep" -nt "$out" ]; then
            need_build=1
        fi
    done
    if [ "$need_build" -eq 1 ]; then
        g++ -std=c++20 -O2 -DSPDLOG_FMT_EXTERNAL -DFMT_HEADER_ONLY -I/workspace/ttdev/usr/include "$src" -o "$out" -L$P/build/lib -Wl,-rpath,$P/build/lib -ltt_metal -ltt_stl -ltt-umd -ltracy -lfmt -lpthread -latomic -ldl
    fi
}
build_tool /workspace/sim/ttsim_halo_verify.cpp /workspace/build/ttsim_halo_verify /workspace/kernels/dataflow/noc_halo_protocol.hpp /workspace/kernels/dataflow/ttsim_halo_probe.cpp
build_tool /workspace/sim/ttsim_compute_compile.cpp /workspace/build/ttsim_compute_compile
build_tool /workspace/sim/ttsim_brisc_compile.cpp /workspace/build/ttsim_brisc_compile
build_tool /workspace/sim/ttsim_brisc_3d_compile.cpp /workspace/build/ttsim_brisc_3d_compile
build_tool /workspace/sim/ttsim_nrisc_compile.cpp /workspace/build/ttsim_nrisc_compile /workspace/kernels/dataflow/device_kernel_abi.hpp
build_tool /workspace/sim/ttsim_brisc3d_verify.cpp /workspace/build/ttsim_brisc3d_verify
timeout 240 /workspace/build/ttsim_halo_verify --frames '"${halo_frames}"' --kernel /workspace/kernels/dataflow/ttsim_halo_probe.cpp --json-out /workspace/artifacts/ttsim/halo_probe.json
timeout 300 /workspace/build/ttsim_halo_verify --frames '"${halo_multistrip_frames}"' --core-h 64 --kernel /workspace/kernels/dataflow/ttsim_halo_probe.cpp --json-out /workspace/artifacts/ttsim/halo_multistrip_probe.json
timeout 300 /workspace/build/ttsim_halo_verify --frames '"${halo_s3_frames}"' --core-h 96 --kernel /workspace/kernels/dataflow/ttsim_halo_probe.cpp --json-out /workspace/artifacts/ttsim/halo_s3_probe.json
timeout 300 /workspace/build/ttsim_halo_verify --frames '"${halo_p150_frames}"' --core-h 96 --core-w '"${halo_core_w}"' --l1-budget-kib '"${halo_p150_budget_kib}"' --kernel /workspace/kernels/dataflow/ttsim_halo_probe.cpp --json-out /workspace/artifacts/ttsim/halo_p150_probe.json
timeout 120 /workspace/build/ttsim_halo_verify --frames 1 --core-h 64 --max-l1-profile --kernel /workspace/kernels/dataflow/ttsim_halo_probe.cpp --json-out /workspace/artifacts/ttsim/l1_max_profile.json
timeout 120 /workspace/build/ttsim_compute_compile --kernel /workspace/kernels/compute/trisc_neural_shade_sr.cpp
timeout 120 /workspace/build/ttsim_brisc_compile --kernel /workspace/kernels/dataflow/brisc_ingress_egress.cpp
timeout 120 /workspace/build/ttsim_brisc_3d_compile --kernel /workspace/kernels/dataflow/brisc_ingress_egress_3d.cpp
timeout 120 /workspace/build/ttsim_nrisc_compile --kernel /workspace/kernels/dataflow/nrisc_noc_halo_sync.cpp
timeout 180 /workspace/build/ttsim_brisc3d_verify --kernel /workspace/kernels/dataflow/ttsim_brisc3d_probe.cpp > /workspace/artifacts/ttsim/brisc3d_probe.txt
cat /workspace/artifacts/ttsim/brisc3d_probe.txt
'
if [[ "${render_only}" -eq 1 ]]; then
    probe_block='set -e
'
fi
container_script="${probe_block}${render_block}"

"${docker_cmd[@]}" run --rm --platform linux/amd64 \
    -v "${repo_root}:/workspace" \
    -v "${header_root}:/workspace/ttdev:ro" \
    -v "$(cd "$(dirname "${sim_lib}")" && pwd):/workspace/simlib:ro" \
    -v "${build_dir}:/workspace/build" \
    -v tento-tt-metal-cache:/root/.cache/tt-metal-cache \
    -e TT_METAL_RUNTIME_ROOT=/usr/local/lib/python3.12/dist-packages/ttnn \
    -e TT_METAL_HOME=/usr/local/lib/python3.12/dist-packages/ttnn \
    -e TT_METAL_SIMULATOR=/workspace/simlib/$(basename "${sim_lib}") \
    -e TT_METAL_SLOW_DISPATCH_MODE=1 \
    -e TT_METAL_DISABLE_SFPLOADMACRO=1 \
    "${image}" bash -lc "${container_script}"
