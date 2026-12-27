#!/usr/bin/env bash
# Run official tt-npe synthetic Halo/I/O workloads and regenerate the budget.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
docker_context="${HYRENDER_DOCKER_CONTEXT:-colima-ttsim}"
image="${HYRENDER_TTSIM_IMAGE:-tt-hyrender-ttsim:0.85.0}"
npe_root="${repo_root}/.cache/ttnpe"

if [[ ! -f "${npe_root}/build/tt_npe/libtt_npe.so" || ! -f "${npe_root}/build/tt_npe/tt_npe_pybind.cpython-312-x86_64-linux-gnu.so" ]]; then
    echo "tt-npe is not built at ${npe_root}/build; see docs/ttsim_verification.md for the build command." >&2
    exit 2
fi

docker --context "${docker_context}" run --rm --platform linux/amd64 \
    -v "${repo_root}:/workspace" \
    -v "${npe_root}:/workspace/ttnpe" \
    -e PYTHONPATH=/workspace/ttnpe/build/tt_npe \
    -e LD_LIBRARY_PATH=/workspace/ttnpe/build/tt_npe \
    -e TT_NPE_DEVICE_MODEL_CONFIG_DIR=/workspace/ttnpe/repo/tt_npe/data/device/models \
    "${image}" bash -lc \
    'python3 -u /workspace/sim/run_ttnpe_workload.py --out /workspace/artifacts/perf/ttnpe_results.json'

if [[ -x "${repo_root}/.venv/bin/python" ]]; then
    python_bin="${repo_root}/.venv/bin/python"
else
    python_bin="python3"
fi
"${python_bin}" "${repo_root}/sim/perf_budget.py" \
    --npe-json "${repo_root}/artifacts/perf/ttnpe_results.json" \
    --out-json "${repo_root}/artifacts/perf/frame_budget.json" \
    --out-md "${repo_root}/artifacts/perf/frame_budget.md"
