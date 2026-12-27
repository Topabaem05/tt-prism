"""Deterministic frame-subset selection for capture -> ttsim validation.

The default policy is a three-by-twenty contiguous burst schedule over the full
source clip: one second of continuous 60 fps coverage split across three evenly
spaced segments. Uniform selection is kept for metric-only runs.
"""

from __future__ import annotations

def uniform_indices(frame_count: int, sample_count: int) -> list[int]:
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if sample_count <= 0 or sample_count > frame_count:
        raise ValueError("sample_count must be in [1, frame_count]")
    if sample_count == frame_count:
        return list(range(frame_count))
    denominator = sample_count - 1
    return [int(round(i * (frame_count - 1) / denominator)) for i in range(sample_count)]


def burst_indices(frame_count: int, segments: int, burst_length: int) -> list[int]:
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if segments <= 0 or burst_length <= 0:
        raise ValueError("segments and burst_length must be positive")
    if segments * burst_length > frame_count:
        raise ValueError(
            f"segments*burst_length ({segments * burst_length}) exceeds frame_count ({frame_count})"
        )
    indices: list[int] = []
    for segment in range(segments):
        center = (segment + 0.5) * frame_count / segments
        start = int(round(center - burst_length / 2.0))
        start = max(0, min(frame_count - burst_length, start))
        indices.extend(range(start, start + burst_length))
    unique = sorted(set(indices))
    if len(unique) != segments * burst_length:
        raise ValueError("burst layout overlaps; reduce burst_length or segments")
    return unique


def _validate_shard_args(shard_index: int, shard_count: int) -> None:
    if isinstance(shard_count, bool) or not isinstance(shard_count, int):
        raise ValueError("shard_count must be an integer")
    if isinstance(shard_index, bool) or not isinstance(shard_index, int):
        raise ValueError("shard_index must be an integer")
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(f"shard_index must be in [0, {shard_count})")


def select_indices(frame_count: int,
                   mode: str = "all",
                   sample_count: int = 0,
                   burst_segments: int = 3,
                   burst_length: int = 20,
                   shard_index: int = 0,
                   shard_count: int = 1) -> dict:
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    _validate_shard_args(shard_index, shard_count)
    if mode == "all":
        indices = list(range(frame_count))
        params = {}
    elif mode == "uniform":
        count = sample_count if sample_count > 0 else frame_count
        indices = uniform_indices(frame_count, count)
        params = {"frame_count": count}
    elif mode == "burst":
        indices = burst_indices(frame_count, burst_segments, burst_length)
        params = {"burst_segments": burst_segments, "burst_length": burst_length}
    else:
        raise ValueError(f"unknown sampling mode: {mode}")
    pre_shard_frame_count = len(indices)
    indices = indices[shard_index::shard_count]
    return {
        "mode": mode,
        "source_frame_count": frame_count,
        "pre_shard_frame_count": pre_shard_frame_count,
        "selected_frame_count": len(indices),
        "indices": indices,
        "shard_index": shard_index,
        "shard_count": shard_count,
        **params,
    }


def selected_files(files: list, mode: str = "all", max_frames: int = 0,
                   sample_count: int = 0, burst_segments: int = 3,
                   burst_length: int = 20, shard_index: int = 0,
                   shard_count: int = 1) -> tuple[list, dict]:
    """Apply max_frames (source window cap) then deterministic sampling."""
    source = files[:max_frames] if max_frames > 0 else files
    metadata = select_indices(
        len(source), mode=mode, sample_count=sample_count,
        burst_segments=burst_segments, burst_length=burst_length,
        shard_index=shard_index, shard_count=shard_count,
    )
    return [source[index] for index in metadata["indices"]], metadata

