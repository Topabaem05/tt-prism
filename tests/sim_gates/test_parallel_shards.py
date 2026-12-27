#!/usr/bin/env python3
"""Standalone checks for parallel worker sharding of ttsim frame selection."""

from __future__ import annotations

import contextlib
import io
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim"))

from frame_sampling import select_indices, selected_files  # noqa: E402
import ttsim_render_verify  # noqa: E402

METADATA_KEYS = (
    "mode",
    "source_frame_count",
    "pre_shard_frame_count",
    "selected_frame_count",
    "indices",
    "shard_index",
    "shard_count",
)


def _check_metadata(meta: dict, shard_index: int, shard_count: int,
                    pre_count: int) -> None:
    for key in METADATA_KEYS:
        assert key in meta, f"missing metadata key: {key}"
    assert meta["shard_index"] == shard_index
    assert meta["shard_count"] == shard_count
    assert meta["pre_shard_frame_count"] == pre_count
    assert meta["selected_frame_count"] == len(meta["indices"])
    assert meta["selected_frame_count"] == len(
        range(shard_index, pre_count, shard_count)
    )


def _check_mode_sharding(mode: str, frame_count: int, shard_counts, **kwargs) -> None:
    base = select_indices(frame_count, mode=mode, **kwargs)
    assert base["shard_index"] == 0
    assert base["shard_count"] == 1
    assert base["pre_shard_frame_count"] == base["selected_frame_count"]
    base_indices = base["indices"]
    base_count = base["selected_frame_count"]
    assert base_count > 0

    files = [f"frame_{i:04d}.bin" for i in range(frame_count)]
    base_files, base_meta = selected_files(files, mode=mode, **kwargs)
    assert base_meta == base
    assert base_files == [files[i] for i in base_indices]

    for shard_count in shard_counts:
        shard_lists: list[list[int]] = []
        shard_file_lists: list[list[str]] = []
        for shard_index in range(shard_count):
            meta = select_indices(
                frame_count, mode=mode, shard_index=shard_index,
                shard_count=shard_count, **kwargs,
            )
            _check_metadata(meta, shard_index, shard_count, base_count)
            assert meta["source_frame_count"] == frame_count
            expected = base_indices[shard_index::shard_count]
            assert meta["indices"] == expected
            assert all(0 <= i < frame_count for i in meta["indices"])
            shard_lists.append(meta["indices"])

            shard_files, file_meta = selected_files(
                files, mode=mode, shard_index=shard_index,
                shard_count=shard_count, **kwargs,
            )
            assert file_meta == meta
            assert shard_files == [files[i] for i in meta["indices"]]
            shard_file_lists.append(shard_files)

            # Report mapping: local frame index -> original source frame index.
            for local_index, path in enumerate(shard_files):
                source_index = meta["indices"][local_index]
                assert path == files[source_index]

        for left in range(shard_count):
            for right in range(left + 1, shard_count):
                assert set(shard_lists[left]).isdisjoint(shard_lists[right])

        # Shards partition the pre-shard selection and interleave back into it.
        merged_indices = [idx for shard in shard_lists for idx in shard]
        merged_files = [path for shard in shard_file_lists for path in shard]
        assert set(merged_indices) == set(base_indices)
        assert sorted(merged_indices) == sorted(base_indices)
        assert sorted(merged_files) == sorted(base_files)
        max_len = max(len(shard) for shard in shard_lists)
        interleaved_indices = [
            shard[position]
            for position in range(max_len)
            for shard in shard_lists
            if position < len(shard)
        ]
        assert interleaved_indices == base_indices
        interleaved_files = [
            shard[position]
            for position in range(max_len)
            for shard in shard_file_lists
            if position < len(shard)
        ]
        assert interleaved_files == base_files


def main() -> int:
    for mode, kwargs in (
        ("uniform", {"sample_count": 60}),
        ("burst", {"burst_segments": 3, "burst_length": 20}),
    ):
        _check_mode_sharding(mode, 180, (1, 2, 3, 4, 7, 60, 61), **kwargs)

    # max_frames cap applies before sampling and sharding; source indices stay mapped.
    files = [f"frame_{i:04d}.bin" for i in range(180)]
    unsharded_files, unsharded_meta = selected_files(
        files, mode="burst", max_frames=150, burst_segments=3, burst_length=20,
    )
    shard_files_all = []
    shard_indices_all = []
    for shard_index in range(4):
        shard_files, meta = selected_files(
            files, mode="burst", max_frames=150, burst_segments=3, burst_length=20,
            shard_index=shard_index, shard_count=4,
        )
        assert meta["source_frame_count"] == 150
        assert meta["pre_shard_frame_count"] == unsharded_meta["selected_frame_count"]
        assert shard_files == [files[i] for i in meta["indices"]]
        shard_files_all.append(shard_files)
        shard_indices_all.append(meta["indices"])
    assert sorted(
        path for shard in shard_files_all for path in shard
    ) == sorted(unsharded_files)
    merged_meta_indices = [
        idx for shard in shard_indices_all for idx in shard
    ]
    assert sorted(merged_meta_indices) == sorted(unsharded_meta["indices"])
    assert len(merged_meta_indices) == len(set(merged_meta_indices))

    # shard_count=1 preserves the default selection exactly.
    files = [f"frame_{i:04d}.bin" for i in range(100)]
    default_selected, default_meta = selected_files(
        files, mode="burst", max_frames=80, burst_segments=2, burst_length=10,
    )
    one_selected, one_meta = selected_files(
        files, mode="burst", max_frames=80, burst_segments=2, burst_length=10,
        shard_index=0, shard_count=1,
    )
    assert one_selected == default_selected
    assert one_meta == default_meta

    # Render-verify pass-through and report source_frame_index mapping.
    with tempfile.TemporaryDirectory() as tmp:
        input_dir = pathlib.Path(tmp)
        source_files = [input_dir / f"frame_{i:04d}.bin" for i in range(80)]
        for path in source_files:
            path.write_bytes(b"")
        base_files, _ = ttsim_render_verify._load_inputs(
            None, input_dir, 0, "burst", 0, 3, 20, 0, 1,
        )
        merged = []
        for shard_index in range(3):
            shard_files, sampling = ttsim_render_verify._load_inputs(
                None, input_dir, 0, "burst", 0, 3, 20, shard_index, 3,
            )
            assert sampling["shard_index"] == shard_index
            assert sampling["shard_count"] == 3
            assert shard_files == [source_files[i] for i in sampling["indices"]]
            for local_index, path in enumerate(shard_files):
                source_index = sampling["indices"][local_index]
                assert path == input_dir / f"frame_{source_index:04d}.bin"
            merged.extend(shard_files)
        assert sorted(merged) == sorted(base_files)
        assert len(merged) == len(set(merged))

        single = source_files[5]
        one_files, one_sampling = ttsim_render_verify._load_inputs(
            single, None, 0, "all", 0, 3, 20, 0, 1,
        )
        assert one_files == [single]
        assert one_sampling["shard_index"] == 0
        assert one_sampling["shard_count"] == 1
        empty_files, empty_sampling = ttsim_render_verify._load_inputs(
            single, None, 0, "all", 0, 3, 20, 1, 2,
        )
        assert empty_files == []
        assert empty_sampling["selected_frame_count"] == 0

        # CLI numeric and range validation fails before touching ttnn/outputs.
        cli_base = [
            "--input-dir", str(input_dir), "--width", "64", "--height", "32",
            "--weights", str(input_dir / "weights.bin"),
            "--out-dir", str(input_dir / "out"),
        ]
        for extra, needle in (
            (["--shard-count", "0"], "shard-count"),
            (["--shard-index", "-1"], "shard-index"),
            (["--shard-index", "2", "--shard-count", "2"], "shard-index"),
            (["--shard-index", "1", "--shard-count", "1"], "shard-index"),
        ):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = ttsim_render_verify.main(cli_base + extra)
            assert rc == 1, (extra, rc)
            assert needle in stderr.getvalue(), (extra, stderr.getvalue())
        assert not (input_dir / "out").exists()
        for extra in (["--shard-index", "abc"], ["--shard-count", "1.5"]):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                try:
                    ttsim_render_verify.main(cli_base + extra)
                except SystemExit as exc:
                    assert exc.code == 2, (extra, exc.code)
                else:
                    raise AssertionError(f"invalid numeric shard arg accepted: {extra}")

    bad_calls = (
        lambda: select_indices(10, mode="all", shard_count=0),
        lambda: select_indices(10, mode="all", shard_count=-1),
        lambda: select_indices(10, mode="all", shard_index=-1, shard_count=2),
        lambda: select_indices(10, mode="all", shard_index=2, shard_count=2),
        lambda: select_indices(10, mode="all", shard_index=3, shard_count=2),
        lambda: select_indices(10, mode="all", shard_index=0.5, shard_count=2),
        lambda: select_indices(10, mode="all", shard_index=0, shard_count=2.0),
        lambda: select_indices(10, mode="all", shard_index=True, shard_count=2),
        lambda: select_indices(10, mode="all", shard_index=0, shard_count=True),
        lambda: select_indices(10, mode="all", shard_index="0", shard_count=2),
        lambda: select_indices(10, mode="all", shard_index=0, shard_count="2"),
        lambda: selected_files(files, mode="all", shard_count=0),
        lambda: selected_files(files, mode="burst", shard_index=1, shard_count=1),
    )
    for label, bad in enumerate(bad_calls):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid shard args accepted (case {label})")

    print("PASS: parallel frame sharding")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
