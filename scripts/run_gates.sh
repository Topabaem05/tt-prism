#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
build_dir="${HYRENDER_BUILD_DIR:-${repo_root}/build}"
build_type="${HYRENDER_BUILD_TYPE:-RelWithDebInfo}"
clean_after=0

for arg in "$@"; do
    case "${arg}" in
        --clean-after) clean_after=1 ;;
        *) echo "unknown argument: ${arg}" >&2; exit 2 ;;
    esac
done

if command -v ninja >/dev/null 2>&1; then
    generator=(-G Ninja)
else
    generator=(-G "Unix Makefiles")
fi

cmake -S "${repo_root}" -B "${build_dir}" "${generator[@]}" -DCMAKE_BUILD_TYPE="${build_type}"
cmake --build "${build_dir}" --parallel
ctest --test-dir "${build_dir}" --output-on-failure

if [[ "${clean_after}" -eq 1 ]]; then
    "${script_dir}/clean_build_cache.sh"
fi
