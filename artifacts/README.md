# Verification artifacts

These files are outputs from the real ttsim/TT-Metal 0.85.0 and SuperTuxKart 1.5
verification run on 2026-12-27. They are committed as small evidence files;
raw STK frames, TT-Metal module caches and source checkouts stay under .cache
and are ignored.

The ttsim Halo probe report covers 100 frames on a 4x4 physical-core subset
with a single 32-row strip per core, 12,800 checked Halo samples and zero
mismatches. The L1 report configures the full BlackholeP150 CB set
(1,287,936 bytes per core) and completes the same Halo sample check.

The stk15 directory contains the SuperTuxKart 1.5 60 FPS trace summary,
contact sheet, per-frame ttsim output PNGs and two side-by-side MP4 clips.
The ttsim run used TT-NN bfloat8_b on the simulator-backed Blackhole device.
The input is a screen-space proxy G-Buffer because the stock STK 1.5 release
does not expose engine depth/normal buffers; this limitation is recorded in
the trace manifest and docs/ttsim_verification.md.

The perf directory contains official tt-npe synthetic workload results and the
derived frame-time budget. Burst-window DRAM utilization can exceed 100%;
the 16.6 ms-normalized utilization and the stated TFLOP/s assumptions should be
used when reading the budget table.
