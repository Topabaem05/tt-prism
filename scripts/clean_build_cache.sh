#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"

removed=0
remove_path() {
    local target="$1"
    if [[ -e "${target}" ]]; then
        rm -rf "${target}"
        echo "removed ${target}"
        removed=$((removed + 1))
    fi
}

shopt -s nullglob
for target in \
    "${repo_root}/build" \
    "${repo_root}/build-"* \
    "${repo_root}/cmake-build-"* \
    "${repo_root}/.cache/ttsim_build" \
    "${repo_root}/.cache/ttmetal/build" \
    "${repo_root}/.cache/ttnpe/build" \
    "${repo_root}/.cache/ttnpe/repo/.cpmcache" \
    "${repo_root}/.cache/stk" \
    "${repo_root}/generated" \
    "${repo_root}/.pytest_cache" \
    "${repo_root}/test-output" \
    "${repo_root}/compile_commands.json" \
    "${repo_root}/CMakeFiles"
do
    remove_path "${target}"
done

while IFS= read -r -d '' cache_dir; do
    if [[ "${cache_dir}" != "${repo_root}/.venv/"* ]]; then
        rm -rf "${cache_dir}"
        echo "removed ${cache_dir}"
        removed=$((removed + 1))
    fi
done < <(find "${repo_root}" -type d -name __pycache__ -prune -print0 2>/dev/null)

echo "build cache cleanup complete (${removed} item(s) removed)"
