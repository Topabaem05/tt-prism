#!/usr/bin/env bash
# Rebuild the two per-game 60 FPS comparison clips on demand from the tracked
# side-by-side PNG frames.  Large video artifacts are intentionally ignored
# in git; run this script locally (or attach outputs to a release) instead.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "ffmpeg is required to rebuild demo videos" >&2
    exit 2
fi

rebuild_clip() {
    local source_dir="$1"
    local prefix="$2"
    local pattern="$3"
    local out="$4"
    if ! compgen -G "${source_dir}/${pattern}" >/dev/null; then
        echo "skip: no matching PNG frames for ${out}" >&2
        return 0
    fi
    ffmpeg -y -v error -framerate 60 -pattern_type glob -i "${source_dir}/${pattern}" +        -c:v libx264 -pix_fmt yuv420p -crf 18 "${source_dir}/${out}"
    echo "wrote ${source_dir}/${out}"
}

rebuild_clip "${repo_root}/artifacts/stk15" "stk15_lighthouse" \
    "frame_*.side_by_side.png" "stk15_lighthouse_gt_vs_ttsim_60fps.mp4"
rebuild_clip "${repo_root}/artifacts/stk15" "stk15_lighthouse" \
    "frame_*.diff.png" "stk15_lighthouse_gt_ttsim_diff_60fps.mp4"
rebuild_clip "${repo_root}/artifacts/dirt_rally" "dirt_rally" \
    "frame_*.side_by_side.png" "dirt_rally_gt_vs_ttsim_60fps.mp4"
rebuild_clip "${repo_root}/artifacts/dirt_rally" "dirt_rally" \
    "frame_*.diff.png" "dirt_rally_gt_ttsim_diff_60fps.mp4"
