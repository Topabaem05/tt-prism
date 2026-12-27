# Frame-count and throughput optimization research

Date: 2026-12-27. This report covers the two interpretations of "frame-count
optimization": (A) reducing the number of frames needed for a trustworthy
simulator/quality gate, and (B) increasing rendered frames per wall-clock
second for a fixed workload. The local analysis uses the already measured
180-frame SuperTuxKart 1.5 and DiRT Rally 1.1.4 reports; no new simulator
render was needed to evaluate subsets because every reported frame metric is
preserved per frame.

## Baseline measurements

Both games currently use 180 frames (3.0 s at 60 fps), 128x72 proxy G-Buffer
input, 256x144 output, and TT-NN `bfloat8_b` on `ttsim`.

| Game | Frames | Total ttsim wall | Mean/frame | Median/frame | PCC sd | PSNR sd (dB) |
|---|---:|---:|---:|---:|---:|---:|
| SuperTuxKart 1.5 | 180 | 141.257 s | 0.782 s | 0.787 s | 3.3e-5 | 0.221 |
| DiRT Rally 1.1.4 | 180 | 158.620 s | 0.877 s | 0.826 s | 8.9e-5 | 0.296 |

The host-side work inside a frame (NumPy golden golden/shade, R11G11B10 pack/
decode, PNG and binary writes) measured 0.0148 s/frame for a representative
STK sample: about 1.9% of the STK frame time and 1.7% of the DiRT frame time.
The TT-NN/ttsim operations and device transfers therefore account for roughly
98% of the current simulator wall time. Do not optimize PNG/golden first.

The per-frame report includes the actual extrema and their locations:

| Game | Min PSNR (frame) | Min PCC (frame) | Max hidden error (frame) |
|---|---:|---:|---:|
| SuperTuxKart 1.5 | 78.192 dB (155) | 0.998823 (10) | 0.003891 (63) |
| DiRT Rally 1.1.4 | 77.590 dB (141) | 0.998728 (53) | 0.004013 (124) |

## A. Reducing the number of frames

### Local subset experiment

`sim/analyze_frame_sampling.py` evaluates exact subsets of the two 180-frame
reports. The raw results are in
`artifacts/research/frame_sampling_analysis.json`. Uniform K-frame selection is
compared with feature coverage (80% uniform + 20% farthest visual-feature
points) and contiguous temporal bursts (dividing 180 frames into equal segments
and choosing a contiguous clip from each).

Uniform sampling results (difference from the full 180-frame mean, worst-case
gap relative to the full extrema, and bootstrap 95% CI half-width for mean
PSNR):

| K | STK mean PSNR err | STK min-PSNR gap | STK 95% CI | DiRT mean PSNR err | DiRT min-PSNR gap | DiRT 95% CI |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | +0.0001 dB | +0.0248 dB | 0.080 dB | +0.0168 dB | +0.1221 dB | 0.106 dB |
| 45 | +0.0009 dB | 0.0000 dB | 0.065 dB | +0.0136 dB | +0.0067 dB | 0.086 dB |
| 60 | +0.0046 dB | 0.0000 dB | 0.056 dB | -0.0034 dB | +0.0008 dB | 0.073 dB |
| 90 | -0.0050 dB | 0.0000 dB | 0.046 dB | -0.0023 dB | 0.0000 dB | 0.061 dB |

At K=60, the 99th/95th percentile bootstrap mean-PSNR error is about 0.056 dB
(STK) and 0.073 dB (DiRT); the full extrema are captured within 0.001 dB. K=30
still clears the 36 dB gate by a huge margin, but has a larger chance of
missing a rare worst frame (DiRT min-PSNR gap 0.122 dB; hidden-max coverage
probability only 0.15-0.28). K=12-20 is suitable for crash/compile smoke only,
not for reporting the worst-case numeric margin.

For 60 frames, contiguous-burst layouts give both temporal coverage and short
continuous motion clips:

| 60-frame layout | STK mean PSNR err | STK min gap | STK hidden gap | DiRT mean PSNR err | DiRT min gap | DiRT hidden gap |
|---|---:|---:|---:|---:|---:|---:|
| 2 x 30 contiguous | -0.067 dB | +0.040 dB | -0.00044 | -0.081 dB | 0.000 dB | 0.00000 |
| 3 x 20 contiguous | -0.016 dB | 0.000 dB | -0.00023 | -0.020 dB | 0.000 dB | -0.00006 |
| 4 x 15 contiguous | -0.002 dB | 0.000 dB | 0.00000 | +0.002 dB | +0.048 dB | -0.00029 |
| 6 x 10 contiguous | +0.003 dB | +0.032 dB | -0.00029 | +0.029 dB | +0.007 dB | -0.00049 |

The 4 x 15 layout gives the lowest mean bias across both games, while 3 x 20
captures the exact per-frame PSNR minimum in both games. Hidden-max gap is
small relative to the 0.005 tolerance; if the report must state the exact
observed worst hidden frame, keep the full 180-frame audit as a periodic run.

### External guidance collected

* **ITU-T P.1203** defines a 1-second output sampling interval and a 20 s
  measurement window for 10 s sequences. This is a concrete standards
  precedent for evaluating on a time-sampled grid rather than only one frame;
  60 frames at 60 fps is exactly one second.
* **GStreamer VMAF** exposes a `subsample` property that computes quality on
  every Nth frame, while motion scores are computed for every frame. The
  lesson for this project is to separate numeric quality subsampling from
  temporal/motion analysis; a 60-frame numeric subset does not replace a
  motion/flicker check.
* **FasterVQA / Neighbourhood Representative Sampling (arXiv:2210.05357)**
  partitions video into uniform temporal segments and samples continuous
  mini-clips inside each segment. Its highlights explicitly note that plain
  uniform isolated-frame sampling can miss complicated inter-frame variation.
  This directly motivates the 3 x 20 / 4 x 15 contiguous-burst layout.
* **KFS-Bench (WACV 2026)** identifies scene coverage and sampling balance as
  key factors in key-frame sampling; this supports uniform segment coverage
  plus deliberate event/log coverage rather than arbitrary first-N frames.
* **Modular Blind VQA (CVPR 2024)** uses a sparse uniform keyframe set as a
  standard efficient baseline; it is a safe default for unbiased mean metrics.
* **FS-MOVIE (SPIE 2018)** reports that temporal subsampling changes
  flicker-sensitive VQA accuracy (for example, Temporal FS-MOVIE SROCC rose
  from 0.8156 with every-8th-frame sampling to 0.8413 with all frames). Keep
  dense/contiguous frames when the question is flicker, shimmer or motion
  artifact visibility.

### Recommended sampling policy

1. **Smoke (12 frames / ~0.2 s):** 4 short bursts across the clip. Check
   compilation, deadlocks, shape contracts and gross numeric failures.
2. **Default gate (60 frames / 1.0 s total):** 3 x 20 or 4 x 15 contiguous
   bursts, evenly spaced across the source clip. Use this for routine STK/DiRT
   regression, reporting mean PCC/PSNR with an explicit ~0.06-0.08 dB 95% CI,
   and cutting simulator wall time by 67% (about 47 s STK / 53 s DiRT plus
   startup).
3. **Temporal/flicker gate:** preserve at least one contiguous 60-frame
   (1.0 s) 60 fps clip, plus the burst set for scene coverage. Do not downsample
   motion scores/visual inspection to isolated frames.
4. **Full audit (180 frames / 3.0 s):** run for release evidence, cross-game
   checks or when the hidden-max/PCC margin is close to the threshold. This
   retains exact worst-frame locations and full 60 fps comparison video.

This policy is now implemented in `sim/frame_sampling.py` and exposed as
`ttsim_render_verify.py --sampling burst --burst-segments 3 --burst-length 20`
plus `run_ttsim.sh --render-only`. A real 60-frame STK run selected source
indices 20-39, 80-99 and 140-159 and took 62.1 s of `ttsim` wall time before the
throughput changes (vs 141.3 s for the earlier 180-frame run), with PCC mean
0.998932 and PSNR mean 78.391 dB matching the pre-optimization exact-subset
prediction. After the conv-stack/SiLU/host-clamp optimizations below, the same
60-frame run took 23.98 s (mean 0.393 s/frame) with PCC mean 0.999085, PSNR
mean 79.408 dB and hidden max 0.002818. On DiRT Rally 1.1.4 the optimized
60-frame burst run took 24.28 s (mean 0.398 s/frame) versus 158.62 s for the
original 180-frame baseline (-84.7% wall time), with PCC mean 0.999054, PSNR
mean 79.005 dB, hidden max 0.002845 and zero-light mean luminance 0. The raw
numbers are in `artifacts/research/optimized_render_benchmarks.json`.

Parallel validation sharding is also implemented: `--shard-index` /
`--shard-count` (render verify) and `--render-shard-index` /
`--render-shard-count` (run_ttsim.sh) split the deterministic sampling plan
round-robin across workers. A real two-worker ttsim test rendered source
indices `[0,2,4]` and `[1,3,5]` concurrently and both passed; the Python
`gate_parallel_shards` test verifies disjointness and union reconstruction.

The order should follow variance, not a fixed frame count: compare the running
mean/worst error and stop once the configured CI or margin is stable. For a
fixed runtime budget, 60 frames is the best current tradeoff on both games.

## B. Increasing frame throughput

### What is actually expensive now

* Host golden/pack/PNG/bin work is only ~0.0148 s/frame (<2%). The simulator
  spends almost all wall time inside TT-NN/ttsim calls and tensor transfers.
* `sim/ttsim_render_verify.py::shade_ttnn` reconstructs 11 weight matrices and
  uploads 11 device tensors per frame (`w_proj`, 9 `w_conv` taps, `w_head`),
  then deallocates all frame tensors at the end of each frame. Over 180 frames
  that is 1,980 weight uploads; hoisting them to the device once per process
  removes 1,980 transfers/allocations and keeps weights resident across frames.
  This is implemented in `_prepare_weights()`: a 10-frame STK A/B run changed
  11.154 s -> 9.904 s total (-11.2%) with bit-identical PCC/PSNR/hidden metrics.
* The 3x3 convolution block currently runs nine `[M,32] x [32,32]` matmuls and
  eight separate adds (17 device ops) per frame. Because the nine taps are
  summed, concatenating the nine 16-channel tap inputs along K and stacking the
  nine 16->8 weight blocks gives one `[M,160] x [160,32]` matmul (144 real K
  channels padded to a 160 tile multiple). This cuts the padded conv K work from
  9 x 32 = 288 to 160 (-44%) and replaces 17 ops with one. It changes floating
  accumulation order, so it requires a full PCC/PSNR/hidden parity re-gate, but
  is the highest-impact compute/dispatch optimization identified. It is now
  implemented in `sim/ttsim_render_verify.py` (`_conv_stack_matrix`): host FP32
  equivalence error against the original 9-tap sum is 1.8e-7, and a warm
  10-frame STK A/B changed 9.904 s (hoisted baseline) -> 5.076 s total, with
  0.465 s mean frame time (the first frame after a cold JIT cache includes
  about 6.0 s compile time). On the 10-frame check, TT-NN vs golden PCC was
  about 0.9990 and PSNR about 79.9 dB, passing the gate with more margin; the
  static weight tensor count also drops from 11 to 3.
* Projection and conv matmuls now use TT-NN's fused SiLU activation
  (`ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)`), removing two separate device
  ops. Across 10-frame A/B runs fused SiLU measured 5.011-5.273 s versus
  5.076 s for the separate-SiLU graph, within roughly 5% ttsim noise, with
  identical metrics; it is retained for the smaller device graph and potential
  real-silicon dispatch savings, without claiming a ttsim speedup.
* The head-output `[0,1]` clamp was moved from a separate device op to the
  host after `to_torch`; the decoded values are bit-identical. The 10-frame A/B
  changed 5.273 s -> 4.263 s (-19.2%), leaving only three device matmuls per
  frame. The final 60-frame STK burst run took 23.98 s (mean 0.393 s/frame),
  down from 62.1 s for the same 60-frame subset before throughput changes and
  from 141.3 s for the original 180-frame baseline (-83.0% wall time).
* A separate buffer-reuse experiment (`allocate_tensor_on_device` +
  `copy_host_to_device_tensor` + `optional_output_tensor`, with host clamp)
  was implemented and measured, but slowed the 10-frame ttsim run to 5.833 s
  (+16%) versus 5.011 s, so it was reverted. Re-test that path only with native
  silicon profiling, where allocation and dispatch costs differ from ttsim.
* Static weights are now allocated with `ttnn.L1_MEMORY_CONFIG` (all three
  matrices fit well inside a Tensix core's L1). A K=160 matmul microbenchmark
  changed ~0.130 s -> ~0.127 s (~2%) with bit-identical results; the warm
  10-frame end-to-end run measured 4.223 s versus 4.263 s, within noise. Keep
  for P150 silicon because keeping weights in L1 avoids repeated DRAM fetches.
  [ttnn.matmul API](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.matmul.html),
  [MatmulMultiCoreReuseMultiCastProgramConfig](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.MatmulMultiCoreReuseMultiCastProgramConfig.html)
* **Metal Trace** can capture the repeated graph once and replay it per frame,
  removing Python/dispatch overhead. It requires stable shapes and buffers;
  combine it with hoisted static weights and persistent I/O tensors. Official
  TT-NN tutorial: [TT-NN introduction / JIT and Metal Trace](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/tutorials/tutorials/ttnn_intro.html).
* **Batched matmul / `fuse_batch`:** process several frames or taps in one
  tensor/dispatch using the multicast matmul program config's batch fusion and
  block dimensions. On real silicon this also enables block-sharded multi-core
  reuse; on ttsim, memory pressure must be measured. Official docs:
  [TT-NN matmul](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.matmul.html),
  [multicast program config](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.MatmulMultiCoreReuseMultiCastProgramConfig.html).
  A local M-scaling microbenchmark measured 0.134 s for `M=9216` and 0.252 s
  for `M=18432` (2x M -> ~1.9x time), i.e. near-linear compute scaling. Micro-
  batching should therefore be treated as a dispatch-overhead reduction, not a
  free multiplier for ttsim throughput.
* **ttsim-specific behavior:** keep `TT_METAL_SLOW_DISPATCH_MODE=1`; the
  official ttsim lesson states fast dispatch can run slower and is not
  deterministic under simulation, and hardware cycle/performance counters are
  intentionally divergent. Use ttsim wall-clock timing only for simulation
  throughput; real FPS needs silicon profiling or the NoC/GEMM models.
  [Twenty-and-Ten Things with ttsim](https://docs.tenstorrent.com/tt-vscode-toolkit/lessons/ttsim-twenty-and-ten/)
* **Warm cache and stable shapes:** TT-NN JIT caching depends on tensor shape,
  dtype and layout; first execution compiles, later executions use cache, and
  official profiling guidance says to warm the program cache before measuring
  host times. Keep 128x72/256x144 shapes stable across frames and do not vary
  dtype between measured runs.
  [Profiling TT-NN operations](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/profiling_ttnn_operations.html)
* **Real-silicon profiling path:** use `tools/tracy/profile_this.py` or Tracy
  `--profiler-capture-perf-counters` (`fpu`, `pack`, `l1_*`, etc.) and the
  `tt_llk_perf` derived metrics to tune multicast/block configs; `ttsim` cannot
  supply these cycle numbers. `ttnn.synchronize_device()` is required for wall
  timing because TT-NN queues ops asynchronously.
  [Profiling TT-NN operations](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/profiling_ttnn_operations.html),
  [ttnn.synchronize_device](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.synchronize_device.html)
* **Parallel simulation workers:** `ttsim` simulates one chip per process. For
  validation campaigns, split a frame sequence across independent simulator
  processes (and Docker/paired temp directories) to use the M5 Pro's cores.
  This is a campaign-throughput lever, not a per-frame latency optimization;
  it should be benchmarked for CPU/memory contention before adoption.

### Suggested implementation order

1. Add 60-frame burst sampling to the render runner (largest, measured win:
   ~67% less simulator time with small metric error).
2. Hoist static weights and precompute host weight matrices once per run;
   keep persistent activation buffers and measure a 10-frame A/B wall time.
3. Replace nine conv matmuls + eight adds with one K-concatenated matmul;
   re-run G2-style parity on both games and verify hidden/PCC margins.
4. Fuse SiLU where valid, then test Metal Trace replay on ttsim; profile
   device-vs-host wall time before/after on a real card or cloud smoke.
5. Tune real-silicon multicast/shared-memory matmul configs only after the
   graph is reduced; use Tracy/tt_llk_perf counters, not ttsim cycles.

## Collected sources

The machine-readable list of titles, URLs and extraction notes is in
`artifacts/research/frame_optimization_sources.json`.
The P150 near-RTX 5070-class architecture/performance target derived from
these results is in `docs/p150_rtx5070_target_design.md`.

* Tenstorrent, *Twenty-and-Ten Things You Can Do with ttsim*:
  https://docs.tenstorrent.com/tt-vscode-toolkit/lessons/ttsim-twenty-and-ten/
* Tenstorrent, *TT-NN Introduction* (JIT caching, Metal Trace):
  https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/tutorials/tutorials/ttnn_intro.html
* Tenstorrent, *Profiling TT-NN Operations*:
  https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/profiling_ttnn_operations.html
* Tenstorrent, *ttnn.matmul*:
  https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.matmul.html
* Tenstorrent, *ttnn.MatmulMultiCoreReuseMultiCastProgramConfig*:
  https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.MatmulMultiCoreReuseMultiCastProgramConfig.html
* Tenstorrent, *ttnn.synchronize_device*:
  https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.synchronize_device.html
* ITU-T P.1203 (2017), parametric bitstream-based quality assessment:
  https://www.itu.int/epublications/publication/itu-t-p-1203-2017-10-parametric-bitstream-based-quality-assessment-of-progressive-download-and-adaptive-audiovisual-streaming-services-over-reliable-t
* GStreamer VMAF element documentation (`subsample` property):
  https://gstreamer.freedesktop.org/documentation/vmaf/index.html
* Wu et al., *Neighbourhood Representative Sampling for Efficient End-to-end
  Video Quality Assessment*: https://arxiv.org/abs/2210.05357
* Wen et al., *Modular Blind Video Quality Assessment* (CVPR 2024):
  https://openaccess.thecvf.com/content/CVPR2024/papers/Wen_Modular_Blind_Video_Quality_Assessment_CVPR_2024_paper.pdf
* Li et al., *KFS-Bench: Comprehensive Evaluation of Key Frame Sampling in
  Long Video Understanding* (WACV 2026):
  https://openaccess.thecvf.com/content/WACV2026/papers/Li_KFS-Bench_Comprehensive_Evaluation_of_Key_Frame_Sampling_in_Long_Video_WACV_2026_paper.pdf
* Choi et al., *Video quality assessment accounting for temporal visual
  masking of local flicker* (SPIE 2018):
  http://www.live.ece.utexas.edu/publications/2018/LarkKwonChoi_SPIC_2018_Video_quality_assessment_accounting_for_temporal_visual_masking_of_local_flicker.pdf
