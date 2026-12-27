# Verification artifacts

These files are outputs from the real ttsim/TT-Metal 0.85.0 and SuperTuxKart 1.5
verification run on 2026-12-27. They are committed as small evidence files;
raw STK frames, TT-Metal module caches and source checkouts stay under .cache
and are ignored.

The ttsim Halo probe reports cover 100 frames on a 4x4 physical-core subset:
the single-strip case checks 19,200 Halo samples, and the cyclic 64x64/S=2
case checks 200 strip executions / 38,400 Halo samples (159,600 Halo payload
writes; semaphore/barrier/sample-export traffic is excluded), both with zero
mismatches. The L1 report configures the full BlackholeP150 CB set
(1,287,936 bytes per core) and runs the 2-strip cyclic Halo check with 0
mismatches while retaining the 64-wide SimMicro Halo geometry.
`halo_s3_probe.json` and `halo_p150_probe.json` add the real S=3 (64x96) and
192x96 P150-geometry checks (0 mismatches; P150 budget 1,500 KiB).
`brisc3d_probe.txt` records the real ttsim nonzero-strip 48 B/px BRISC data
movement check (196,608 bytes, 0 mismatches).
`multistrip_model.json` records the exhaustive padded-cell model checks for
S=1..4.

The stk15 directory contains the SuperTuxKart 1.5 60 FPS trace summary,
contact sheet, per-frame ttsim output PNGs and two side-by-side MP4 clips.
The ttsim run used TT-NN bfloat8_b on the simulator-backed Blackhole device.
The input is a screen-space proxy G-Buffer because the stock STK 1.5 release
does not expose engine depth/normal buffers; this limitation is recorded in
the trace manifest and docs/ttsim_verification.md.

The dirt_rally directory contains the second-game generalization check on
DiRT Rally 1.1.4: built-in benchmark capture provenance, 180-frame ttsim
render summary/report, zero-light report, contact sheet, four source/ttsim/
golden/diff sample PNGs and 60 FPS comparison MP4s. The capture includes the
cockpit/HUD and uses the same screen-space proxy contract; it is not an
engine depth/normal G-Buffer.

The perf directory contains official tt-npe synthetic workload results for the
cyclic multi-strip Halo traffic and frame I/O, plus the derived frame-time
budget. Burst-window DRAM utilization can exceed 100%;
the 16.6 ms-normalized utilization and the stated TFLOP/s assumptions should be
used when reading the budget table.

The research directory contains `frame_sampling_analysis.json` (exact subset
analysis over the 180-frame STK and DiRT reports: uniform, feature-coverage and
contiguous-burst layouts), `frame_optimization_sources.json` (collected
Tenstorrent/VQA references), and `optimized_render_benchmarks.json` (STK/DiRT
pre/post optimization timings, numerical checks and matmul scaling), and
`p150_rtx5070_target.json` (P150 vs RTX 5070 specification/roofline target
model), and `p150_rtx5070_3d_game_target.json` (hybrid 3D-game scenarios vs
RTX 5070 4K native/DLSS/MFG benchmarks). See
`docs/frame_count_optimization_research.md` for the resulting 60-frame policy
and throughput optimization results, and `docs/p150_rtx5070_target_design.md`
plus `docs/p150_3d_game_target_design.md` for the P150 near-RTX 5070-class
architecture targets.
