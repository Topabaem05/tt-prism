#!/usr/bin/env bash
# sim_env.sh - configure the tt-hyrender simulator/emulator environment.
#
# Usage (source so the exports persist in the calling shell):
#   source configs/sim_env.sh wormhole [/path/to/libttsim_wh.so]
#   source configs/sim_env.sh blackhole [/path/to/libttsim_bh.so]
#   source configs/sim_env.sh emule [/path/to/libttsim_{wh,bh}.so]
#
# The script is designed to be sourced: it never calls `exit` and does not
# change shell options, so a failed validation reports an error and returns
# non-zero without terminating the user's shell.

_hyrender_sim_env_main() {
    local mode="${1:-}"
    local explicit_path="${2:-}"
    local extra="${3:-}"
    local usage="usage: source configs/sim_env.sh <wormhole|blackhole|emule> [path/to/simulator_lib]"
    local expected_family=""

    if [[ -n "${extra}" ]]; then
        printf 'sim_env: unexpected extra argument: %s\n' "${extra}" >&2
        printf '%s\n' "${usage}" >&2
        return 2
    fi

    if [[ -z "${mode}" ]]; then
        printf '%s\n' "${usage}" >&2
        return 2
    fi

    case "${mode}" in
        wormhole)
            expected_family="wh"
            ;;
        blackhole)
            expected_family="bh"
            ;;
        emule)
            expected_family=""
            ;;
        *)
            printf 'sim_env: unsupported simulator mode: %s\n' "${mode}" >&2
            printf '%s\n' "${usage}" >&2
            return 2
            ;;
    esac

    local sim_path="${explicit_path}"
    local should_check=0

    if [[ -n "${sim_path}" ]]; then
        should_check=1
    else
        case "${mode}" in
            wormhole)
                sim_path="${TT_METAL_SIMULATOR:-/opt/tt-sim/wormhole/libttsim_wh.so}"
                should_check=1
                ;;
            blackhole)
                sim_path="${TT_METAL_SIMULATOR:-/opt/tt-sim/blackhole/libttsim_bh.so}"
                should_check=1
                ;;
            emule)
                sim_path="${TT_METAL_SIMULATOR:-}"
                should_check=0
                ;;
        esac
    fi

    local sim_dir=""
    local soc_path=""

    if [[ "${should_check}" -eq 1 ]]; then
        if [[ ! -f "${sim_path}" ]]; then
            printf 'sim_env: simulator library not found: %s\n' "${sim_path}" >&2
            return 1
        fi

        local base="${sim_path##*/}"
        local wh_match=0
        local bh_match=0
        case "${base}" in
            libttsim_wh|libttsim_wh.so*|libttsim_wh.dylib*)
                wh_match=1
                ;;
            libttsim_bh|libttsim_bh.so*|libttsim_bh.dylib*)
                bh_match=1
                ;;
        esac

        if [[ "${expected_family}" == "wh" && "${wh_match}" -ne 1 ]]; then
            printf 'sim_env: simulator library "%s" does not match Wormhole libttsim_wh (expected libttsim_wh.so)\n' "${base}" >&2
            return 1
        fi
        if [[ "${expected_family}" == "bh" && "${bh_match}" -ne 1 ]]; then
            printf 'sim_env: simulator library "%s" does not match Blackhole libttsim_bh (expected libttsim_bh.so)\n' "${base}" >&2
            return 1
        fi
        if [[ -z "${expected_family}" && "${wh_match}" -ne 1 && "${bh_match}" -ne 1 ]]; then
            printf 'sim_env: simulator library "%s" does not match libttsim_wh or libttsim_bh\n' "${base}" >&2
            return 1
        fi

        sim_dir="$(dirname -- "${sim_path}")"
        soc_path="${sim_dir}/soc_descriptor.yaml"
        if [[ ! -f "${soc_path}" ]]; then
            printf 'sim_env: missing soc_descriptor.yaml beside simulator library: %s\n' "${soc_path}" >&2
            return 1
        fi
    fi

    export TT_METAL_SLOW_DISPATCH_MODE=1
    export TT_METAL_DISABLE_SFPLOADMACRO=1
    export TT_METAL_SIMULATOR="${sim_path}"

    if [[ "${mode}" == "emule" ]]; then
        export TT_METAL_EMULE_MODE=1
    else
        unset TT_METAL_EMULE_MODE
    fi

    export HYRENDER_SIM_MODE="${mode}"

    printf 'tt-hyrender simulator environment:\n'
    printf '  HYRENDER_SIM_MODE=%s\n' "${mode}"
    if [[ -n "${sim_path}" ]]; then
        printf '  TT_METAL_SIMULATOR=%s\n' "${sim_path}"
        if [[ -n "${soc_path}" ]]; then
            printf '  soc_descriptor.yaml=%s\n' "${soc_path}"
        else
            printf '  soc_descriptor.yaml=<not checked>\n'
        fi
    else
        printf '  TT_METAL_SIMULATOR=<unset>\n'
        printf '  soc_descriptor.yaml=<not checked>\n'
    fi
    printf '  TT_METAL_SLOW_DISPATCH_MODE=%s\n' "${TT_METAL_SLOW_DISPATCH_MODE}"
    printf '  TT_METAL_DISABLE_SFPLOADMACRO=%s\n' "${TT_METAL_DISABLE_SFPLOADMACRO}"
    if [[ "${mode}" == "emule" ]]; then
        printf '  TT_METAL_EMULE_MODE=%s\n' "${TT_METAL_EMULE_MODE}"
    else
        printf '  TT_METAL_EMULE_MODE=<unset>\n'
    fi

    return 0
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    _hyrender_sim_env_main "$@"
    exit $?
fi

_hyrender_sim_env_main "$@"
