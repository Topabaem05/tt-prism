# Real ttsim and SuperTuxKart 1.5 verification

This document records evidence produced on the local Apple M5 Pro host using
the running Colima profile named ttsim, the prebuilt ttnn 0.85.0 image, and the
official libttsim_bh.so (ttsim v1.19.0). The default host CMake gates remain
unchanged; this is the optional simulator proof pipeline.

## What actually ran

* Official TT-Metal hello-world compute kernel JIT-compiled and ran on ttsim;
  UNPACK, MATH and PACK all printed their responses.
* The shared two-phase Halo protocol in kernels/dataflow/noc_halo_protocol.hpp
  ran on 16 Tensix cores (4x4 physical cores selected through logical-worker
  mapping). The single-strip 100-frame run checked 19,200 corner/edge/interior
  samples with zero mismatches and 79,200 Halo payload writes. The cyclic multi-strip
  run (4x4, 64x64 cores, S=2, 100 frames = 200 strip executions) used the same
  c_8 buffer and completed with 38,400 samples, zero mismatches, 159,600 NoC
  payload writes and 20,198,400 payload bytes without a hang. These counters
  cover Halo payload writes only; semaphore atomics, barrier messages and the
  64-byte sample-export writes are excluded (the 48-byte sample payload is
  zero-padded to a deterministic 64-byte page).
  The S=3 probe (4x4, 64x96 cores, 100 frames = 300 strips) completed with
  57,600 samples, 0 mismatches and 238,800 payload writes. The 192x96 P150 geometry
  probe completed 10 frames / 3 strips per frame on 4x4 cores with 5,760 samples,
  0 mismatches, 23,880 payload writes and a dynamic 1,421.75 KiB/core CB layout
  under a 1,500 KiB budget / 1,536 KiB P150 capacity.
* The BlackholeP150 maximum CB set (1,287,936 B = 1,257.75 KiB per core) was
  configured with CreateCircularBuffer and executed the 2-strip cyclic probe on
  ttsim with zero sample mismatches. That run validates full CB allocation
  acceptance; the Halo compute geometry remains 4x4 SimMicro (64-wide), and
  the JSON records that geometry scope separately.
* sim/multistrip_halo_model.py verified every padded cell, not only exported
  samples, for S=1, S=2, S=3 and S=4 cyclic schedules over 100 frames with 0
  mismatches and exact NoC message counts (4x4/64x64/S=2: 7,180,800 cells,
  159,600 messages).
* The production BRISC ingress/egress source JIT-compiled and returned in a
  zero-strip compile smoke. The production TRISC neural shade/SR compute
  source JIT-compiled on all TRISC threads and returned with zero microbatches.
  Thus all five RISC roles are compiled by the real TT-Metal RISC-V toolchain.
  The new 48 B/px BRISC 3D ingress/egress kernel also JIT-compiled and returned
  with 25 zero runtime arguments on the same ttsim image. Its nonzero-strip
  probe moved 2x2 cores x 32x32 pixels x 48 B =196,608 bytes through a
  98,304-byte c0 double buffer (128 rows of 1,536 B) and read back
  byte-identical DRAM data with 0 mismatches.
* TT-NN bfloat8_b GEMM/SiLU/clamp executed on ttsim for 180 SuperTuxKart 1.5
  proxy-G-Buffer frames (128x72 input -> 256x144 output), producing images,
  diff maps, packed R11G11B10 and FP16 hidden outputs.
* The same capture -> 32B/px proxy contract -> ttsim TT-NN render pipeline ran
  on 180 DiRT Rally 1.1.4 frames from a built-in benchmark capture: every frame
  passed (RGB PCC mean 0.998869, PSNR mean 78.234 dB) and the zero-light gate
  returned mean luminance 0.
* Official tt-npe was built from source inside the same Linux x86_64 container,
  and synthetic Halo and frame-I/O workloads were simulated for SimMicro,
  WormholeN150 and BlackholeP150.

## Reproduction commands

From the repository root on the Mac with docker --context colima-ttsim
available:

    ./scripts/run_ttsim.sh
    # optional short smoke:
    ./scripts/run_ttsim.sh --halo-frames 2 --halo-multistrip-frames 2
    ./scripts/run_ttsim.sh --render-input-dir .cache/stk_trace/gbuf128 \
      --render-width 128 --render-height 72 --render-max-frames 180 \
      --render-out-dir artifacts/ttsim_render
    # 60-frame burst regression without rerunning Halo/JIT probes:
    ./scripts/run_ttsim.sh --render-only \
      --render-input-dir .cache/stk_trace/gbuf128 \
      --render-sampling burst --render-burst-segments 3 --render-burst-length 20 \
      --render-width 128 --render-height 72 --render-out-dir .cache/bench/stk60

The run_ttsim.sh script checks or builds the derived image, downloads the
official tt-metalium-dev/examples 0.85.0 packages needed for host headers, and
runs the single-strip, cyclic multi-strip and L1 Halo probes plus the
BRISC/TRISC smokes. The container mounts the project, headers,
libttsim_bh.so and the warm tento-tt-metal-cache Docker volume.
The default run writes artifacts/ttsim/halo_probe.json and
halo_multistrip_probe.json; the curated committed copies are named
halo_100_frames.json and halo_multistrip_100_frames.json.

tt-npe is built and run with:

    git clone --depth 1 https://github.com/tenstorrent/tt-npe.git .cache/ttnpe/repo

    # build tt-npe in the container from the cached checkout
    docker --context colima-ttsim run --rm --platform linux/amd64 \
      -v "$PWD/.cache/ttnpe:/workspace/ttnpe" tt-hyrender-ttsim:0.85.0 \
      bash -lc 'cd /workspace/ttnpe; cmake -S repo -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc \
        -DCMAKE_CXX_COMPILER=g++ -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DWITH_PYTHON_BINDINGS=ON -DBUILD_TESTING=OFF \
        -DENABLE_LIBCXX=OFF -DENABLE_CCACHE=OFF; \
        cmake --build build --target tt_npe tt_npe_pybind --parallel 4'

    docker --context colima-ttsim run --rm --platform linux/amd64 \
      -v "$PWD:/workspace" -v "$PWD/.cache/ttnpe:/workspace/ttnpe" \
      -e PYTHONPATH=/workspace/ttnpe/build/tt_npe \
      -e LD_LIBRARY_PATH=/workspace/ttnpe/build/tt_npe \
      -e TT_NPE_DEVICE_MODEL_CONFIG_DIR=/workspace/ttnpe/repo/tt_npe/data/device/models \
      tt-hyrender-ttsim:0.85.0 bash -lc \
      'python3 -u /workspace/sim/run_ttnpe_workload.py \
        --out /workspace/artifacts/perf/ttnpe_results.json'
    .venv/bin/python sim/perf_budget.py

## ttsim numerical results

The SuperTuxKart 1.5 trace used the lighthouse track, 60 FPS, a 3-second
180-frame window, a 256x144 reference sequence and 128x72 half-resolution
proxy G-Buffer input. Every frame passed the gate:

| Metric | Minimum | Mean | Maximum | Threshold |
|---|---:|---:|---:|---:|
| RGB PCC | 0.998823 | 0.998929 | 0.998970 | >= 0.992 |
| RGB PSNR (dB) | 78.192 | 78.408 | 79.225 | >= 36.0 |
| hidden max abs error | - | 0.002913 | 0.003891 | <= 0.005 for bfloat8_b |

The zero-light forced run produced TT-NN mean luminance 0.000000e+00 and zero
packed RGB words. The hidden maximum error is larger than the pure reference
G2 value because TT-NN stores intermediate activations in bfloat8_b before the
host-side FP16 output packing; the FP16 packed hidden contract itself is
unchanged.

The ttsim wall time of the original 180-frame baseline is about 141 seconds
including startup; it is a functional simulator and is never treated as a real
FPS measurement. The optimized pipeline (`--sampling burst`, 3x20 frames,
conv-tap K-concatenation, fused SiLU and host clamp) reduced the 60-frame STK
run to 23.98 s and the 60-frame DiRT run to 24.28 s; see
`docs/frame_count_optimization_research.md` and
`artifacts/research/optimized_render_benchmarks.json`. The historical
180-frame PNG/MP4 and metric artifacts above remain the full-audit baseline.

## SuperTuxKart 1.5 provenance

* Game: official SuperTuxKart 1.5 macOS signed release and tag 1.5 source.
* Native run: lighthouse, automatic profile driver, 1920x1200, OpenGL 4.1 on
  Apple M5 Pro. The game's own profile log reported 1445 frames over 12.595 s
  = 114.728 FPS; a separate run reported 1205 frames / 11.026 s = 109.287 FPS.
* Screen capture: macOS screencapture video, 1920x1200, 59.94 FPS, 510 frames.
  The 3-second game window was extracted with ffmpeg at 60 FPS.
* Proxy G-Buffer: the stock 1.5 binary does not expose engine depth/normal
  render targets. sim/stk_gbuffer_proxy.py therefore builds the exact 32B/px
  input contract from screen-space luminance gradients, edges, depth/light
  estimates and previous-frame RGB/edge features. These are explicitly
  screen-space proxy fields, not ground-truth engine G-Buffer targets. A real
  in-engine capture patch is the natural next step for PBR-exact G-Buffer
  validation.

## Cross-game generalization: DiRT Rally 1.1.4

The second-game check used the installed DiRT Rally 1.1.4 macOS port (Feral
Interactive, x86_64 under Rosetta) and its built-in command-line benchmark
mode (`-benchmark <xml>`). The capture configuration selected track
`uk / hafren_rally_01 / route_2`, car `555` livery 17 upgrade level 5, day/dry
lighting, one car, `cycle_camera=true`, and an infinite benchmark loop while
recording. The game rendered fullscreen at 1920x1200; macOS `screencapture`
recorded 5.028 s / 266 H.264 frames at 59.94 fps. A 3-second window was
extracted at 60 fps into 180 frames, downscaled to 256x144 as the reference
sequence and 128x72 as the proxy input.

The same screen-space proxy packer (`sim/stk_gbuffer_proxy.py`, now accepting
`--source-game`/`--proxy-kind`/`--proxy-note`) produced exact 32B/px sticks and
the same `ttsim` TT-NN bfloat8_b path rendered all 180 output frames. The
functional simulator wall time was 158.6 s (mean 0.877 s/frame), which is not a
real FPS measurement.

| Metric | SuperTuxKart 1.5 | DiRT Rally 1.1.4 | Threshold |
|---|---:|---:|---:|
| RGB PCC min / mean / max | 0.998823 / 0.998929 / 0.998970 | 0.998728 / 0.998869 / 0.999060 | >= 0.992 |
| RGB PSNR dB min / mean / max | 78.192 / 78.408 / 79.225 | 77.590 / 78.234 / 78.661 | >= 36.0 |
| hidden max abs error (mean / max) | 0.002913 / 0.003891 | 0.003047 / 0.004013 | <= 0.005 |
| output mean luminance min / max | 0.001283 / 0.001467 | 0.001284 / 0.001551 | normal-light smoke |
| zero-light mean luminance | 0.000000 | 0.000000 | <= 1e-4 |
| frames passed | 180 / 180 | 180 / 180 | every frame |

The DiRT Rally capture includes cockpit/HUD overlays, different contrast and
motion statistics, and a different engine/rendering path from SuperTuxKart.
This shows the G-Buffer stick contract, proxy packer and ttsim TT-NN render
path are game-agnostic once RGB frames can be captured; no game-specific
kernel or runtime branch is required for this proxy-replay stage. The output is
still the fixed reference network's output (not a reconstruction of the source
RGB), and the game does not expose engine depth/normal buffers in this trace.
Real production use still needs per-engine G-Buffer capture instrumentation
and wiring of the full production BRISC/NRISC/TRISC pipeline.

## tt-npe communication and frame budget

The synthetic tt-npe Halo workload models the cyclic multi-strip schedule
step by step. Horizontal NoC1 transfers cover rows 1..32, plus the prefetched
row 33 when s < S-1; vertical NoC0 full-row transfers happen only at shared
core boundaries (s=0 and s=S-1). Each step's horizontal and vertical phases are
run as separate serial NPE workloads to mirror kernel ordering, and the
one-row frame-boundary seed is its own serial workload. Because the probe
kernel inserts a global barrier after each step, the NPE cycle estimates of
the serialized phase workloads are summed for one frame. The I/O workload
models one DRAM shard read and one RGB+hidden write per core per frame.
Results are in artifacts/perf/ttnpe_results.json and the budget table is in
artifacts/perf/frame_budget.md.

Compared with the earlier per-strip-multiplied assumption, the exact cyclic
schedule reduces Halo traffic and time materially (the seed adds only 0.6-0.8%
messages, while vertical full-row transfers drop from every strip to once per
core row pair per frame):

| Profile | Halo cycles/frame (old -> cyclic) | Halo bytes/frame (old -> cyclic) | NoC mean link util | Burst DRAM util | DRAM util at 16.6 ms | Serial budget (STK host) | Pipeline max |
|---|---:|---:|---:|---:|---:|---:|---:|
| SimMicro | 2,382 -> 1,626 (-31.7%) | 301,056 -> 201,984 (-32.9%) | 22.69% | 73.84% | 0.05% | 9.416 ms | 8.716 ms |
| WormholeN150 | 9,186 -> 4,252 (-53.7%) | 4,171,776 -> 1,868,160 (-55.2%) | 38.37% | 120.35% | 0.83% | 13.376 ms | 8.716 ms |
| BlackholeP150 | 7,776 -> 3,192 (-59.0%) | 9,584,640 -> 3,659,136 (-61.8%) | 59.30% | 431.54% | 1.77% | 14.178 ms | 8.716 ms |

The NoC utilization column is cycle-weighted over the serialized Halo phase
workloads and frame I/O (`sum(util_i * cycles_i) / total_cycles`), so the I/O
component dominates it. Peak component utilizations and peak burst link
utilizations remain in the JSON.

The host STK measurement is full RGB shading at 1920x1200. All profile host
G-Buffer inputs are at or below that pixel count (SimMicro 2.84%, Wormhole
42.67%, BlackholeP150 96.00%), so using the unscaled 8.716 ms is conservative
for the host input pass; output resolution is produced by the TT 2x upscale.
`frame_budget.json` also records pixel-scaled sensitivities. PCIe I/O time in
the table is an explicit assumed-bandwidth model (24 GB/s SimMicro/Wormhole,
50 GB/s BlackholeP150), not a measured PCIe result.

The burst DRAM column is normalized over tt-npe's short NOC-limited simulation
window and can exceed 100%; it is a pacing/overlap warning, not a sustained
60 FPS utilization claim. The 16.6 ms-normalized column is below 2% for all
profiles. Compute budget numbers use an explicit 0.5M-MAC/px dense model and
8 TFLOP/s effective per-core assumption; they are not a measured silicon clock.

## Deliberate boundaries

* The original lockstep strip schedule could not source an internal strip
  boundary from a single 34-row c8 buffer. That issue is resolved by the cyclic
  schedule implemented in noc_halo_protocol.hpp and validated on ttsim:
  core row cy processes strip (step+cy)%S; internal boundaries use a padded
  row-H carry and row-H+1 prefetch, while shared core boundaries exchange rows
  only when the north core is on S-1 and the south core is on 0. A frame-start
  row-0 seed covers cores whose first cyclic strip is > 0. The real ttsim probe
  exercises 4x4/S=2 (64x64); S=3 and S=4 are covered by the exhaustive model.
* The 180-frame image/quality run executes the arithmetic through TT-NN
  operators on ttsim, while the production TRISC kernel is separately
  JIT-compiled. Wiring the full production BRISC/TRISC pipeline to the same
  frame buffers is the next integration step. At present
  `nrisc_noc_halo_sync.cpp` invokes one strip per call with the original
  non-cyclic vertical helper, and `brisc_ingress_egress.cpp` iterates strips
  0..S-1; the cyclic schedule is in the shared header and the validated ttsim
  probe. The NPE serial phase/step model therefore describes the probe
  schedule, not an already-executing production pipeline.
* BRISC/NRISC/TRISC source files target TT-Metal 0.85.0 include paths and APIs;
  the older SDD snippets used compute_kernel_api/... paths, which do not match
  the installed 0.85.0 kernel layout.
* No physical-card cycle counter, PCIe BAR/KMD run, or cloud N300 smoke was
  executed on this host.

## Artifacts

* artifacts/ttsim/halo_100_frames.json - 100-frame Halo probe report.
* artifacts/ttsim/halo_multistrip_100_frames.json - 100-frame cyclic 64x64/S=2
  Halo probe report (38,400 samples, 0 mismatches).
* artifacts/ttsim/halo_s3_probe.json and halo_p150_probe.json - real ttsim
  S=3 (64x96) and P150 geometry (192x96, 1500 KiB budget) Halo probe reports.
* artifacts/ttsim/multistrip_model.json - padded-cell model results for S=1..4.
* artifacts/ttsim/l1_max_profile.json - 1,257.75 KiB L1 allocation report.
* artifacts/ttsim/brisc3d_probe.txt - real ttsim 48 B/px BRISC nonzero-strip
  probe output (196,608 bytes, 0 mismatches).
* artifacts/stk15/ttsim_render_summary.json - aggregate 180-frame TT-NN metrics.
* artifacts/stk15/ttsim_render_report_180_frames.json - per-frame metrics.
* artifacts/stk15/zero_light_report.json - forced zero-light ttsim run.
* artifacts/stk15/contact_sheet.png - STK / ttsim / Golden / amplified diff.
* artifacts/stk15/stk15_lighthouse_gt_vs_ttsim_60fps.mp4 and
  artifacts/stk15/stk15_lighthouse_gt_ttsim_diff_60fps.mp4 - 60 FPS comparison clips.
* artifacts/dirt_rally/ttsim_render_summary.json and
  ttsim_render_report_180_frames.json - DiRT Rally 1.1.4 180-frame render metrics.
* artifacts/dirt_rally/contact_sheet.png and
  dirt_rally_gt_vs_ttsim_60fps.mp4 /
  dirt_rally_gt_ttsim_diff_60fps.mp4 - DiRT Rally source / ttsim / Golden
  comparison imagery and 60 FPS clips.
* artifacts/dirt_rally/zero_light_report.json - DiRT Rally zero-light gate.
* artifacts/dirt_rally/trace_manifest.json and capture_ffprobe.txt -
  benchmark provenance and 1920x1200 59.94 fps capture metadata.
* artifacts/perf/ttnpe_results.json - raw tt-npe Halo and I/O stats.
* artifacts/perf/frame_budget.md and frame_budget.json - budget table and details.
* artifacts/research/frame_sampling_analysis.json and
  frame_optimization_sources.json - frame-count subset analysis and collected
  optimization references (see docs/frame_count_optimization_research.md).
* artifacts/research/optimized_render_benchmarks.json and
  p150_rtx5070_target.json - optimized two-game measurements and P150 target
  roofline model (see docs/p150_rtx5070_target_design.md).
* artifacts/research/p150_rtx5070_3d_game_target.json - hybrid 3D-game
  scenarios vs RTX 5070 4K benchmarks (see docs/p150_3d_game_target_design.md).
