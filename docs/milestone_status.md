# tt-hyrender milestone status

Date: 2026-12-27 (KST). Baseline: commit `4a0b6cb` on `main`
(`https://github.com/Topabaem05/tt-prism`). This is a point-in-time status
snapshot; the detailed evidence remains in `docs/verification.md`,
`docs/ttsim_verification.md`, `docs/p150_3d_game_target_design.md`, and
`artifacts/`.

## Executive status

* **Functional and numerical verification track (no physical card): ~85%**.
  All 11 host gates pass, the five RISC roles plus the 48 B/px BRISC kernel
  JIT-compile on TT-Metal 0.85.0, the Halo protocol and 48 B/px ingress run
  on ttsim, and two games' proxy-G-Buffer sequences render on ttsim with
  PCC > 0.9988 and PSNR > 77.5 dB.
* **Real-engine, real-silicon, and 4K performance track: ~10%**. A 48 B/px
  contract, Full120 L1 map, deterministic temporal SR/frame-generation
  reference, synthetic capture fixture, and P150/RTX 5070 roofline model
  exist, but there is no real engine G-Buffer capture, trained SR/FG network,
  end-to-end production TRISC pipeline, or measured P150 4K performance yet.
* **Estimated overall milestone completion: ~65%** using the weighted rubric
  below. This is an internal assessment, not an external certification.
* **Current test status:** 11/11 gates PASS, 16.80 s total on Apple M5 Pro
  (re-run 2026-12-27 KST). No physical Tenstorrent card is installed.

## Milestone rubric and status

| ID | Milestone | Weight | Status | Reached | Evidence / limit |
|---|---|---:|---|---:|---|
| M1 | Contracts, static L1 layout, reference arithmetic, BFP8_b packer | 15% | **Done** | 100% | G0/G3/G4-layout pass; Full120 3D map 1,532,160 B = 1,496.25 KiB under 1,500 KiB budget / 1,536 KiB capacity; 7,752 NoC offsets aligned |
| M2 | 2D NoC Halo deadlock-free + cyclic multi-strip | 15% | **Done in model/ttsim 4x4** | 85% | ttsim S=1/2/3 and 192x96 P150-geometry probes: 0 mismatches; exhaustive model S=1..4: 0 mismatches; full 120-core ttsim Halo grid not run |
| M3 | ttsim numerical/render proof + cross-game proxy replay | 15% | **Done for proxy inputs** | 85% | 180 STK + 180 DiRT proxy frames passed; zero-light luminance 0; real engine G-Buffer targets not captured |
| M4 | Frame-count / throughput optimization | 10% | **Done in ttsim path** | 80% | 3x20 burst sampling; 60-frame STK 23.98 s / DiRT 24.28 s; fused conv K=160, SiLU, host clamp, L1 weights; no measured hardware cycles |
| M5 | 48 B/px 3D-game contract, Full120 L1, BRISC3D ingress | 15% | **Partial** | 70% | MotionAuxStick + 16 B offsets + L1 repartition + nonzero-strip BRISC3D ttsim probe (196,608 B, 0 mismatches); aux not yet consumed by TRISC/NRISC pipeline |
| M6 | Temporal SR / frame-generation reference | 10% | **Partial** | 50% | deterministic NumPy golden and C++ `render_frame_3d` pass; no trained network or TT-NN/TT-Metal SR/FG compute path |
| M7 | Real 3D-engine G-Buffer capture (STK 1.5 / Godot) | 10% | **Planned** | 5% | capture plan + synthetic 48 B fixture exist; engine instrumentation not implemented |
| M8 | Real P150/cloud 4K performance and RTX 5070 comparison | 10% | **Design only** | 5% | official specs + roofline model only; no P150 clock/FPS, DMA-BUF ring, or same-title RTX 5070 run |

The weighted estimate is `0.15*1.00 + 0.15*0.85 + 0.15*0.85 + 0.10*0.80 +
0.15*0.70 + 0.10*0.50 + 0.10*0.05 + 0.10*0.05 = 0.65`.

## Verified results (objective evidence)

### Host and reference gates (11/11 PASS)

| Gate | Result | Key numbers |
|---|---|---|
| G0 static L1 / alignment / packer | PASS | SimMicro 784,128 B; WormholeN150 and legacy BlackholeP150 1,287,936 B; Full120 2D 1,455,872 B (1,421.75 KiB); 0 misaligned offsets; BFP8_b tile 1,088 B |
| G1 Halo deadlock | PASS | 4x4 cores, 64x64/core, 100 frames, 0 timeouts, 156,000 messages, max boundary error 7.45e-8 <= 1e-3 |
| G2 numerical parity | PASS | C++ vs golden RGB PCC 0.999982, PSNR 94.974 dB, max error 2.44e-4; hidden max 1.53e-5; zero-light 0; PyTorch 32x32 PSNR 182.502 dB |
| G3 48 B/px contract | PASS | 16 B `MotionAuxStick` `alignas(16)`; field offsets 0/4/8/10/12/14; 48 B/input px with `PackedPixelStick` |
| G4 Full120 3D L1 | PASS | `make_l1_memory_map_3d()`: 1,532,160 B = 1,496.25 KiB; 39.75 KiB capacity headroom; 64 B aligned |
| G4 temporal SR/FG | PASS | motion warp, disocclusion/occlusion/UI rejection, frame generation, PCC/PSNR golden tests |
| G4 engine temporal | PASS | `render_frame_3d`: exact aux-size validation, frame-0 identity, 0.35 history blend, 2x RGB / 1x hidden warp, masked fallback |
| Synthetic capture | PASS | deterministic 48 B/px fixture with camera pan, moving object, UI mask, disocclusion, GT PNG |
| Sampling / shards | PASS | uniform + 3x20 burst planner; disjoint shards; two real ttsim workers rendered `[0,2,4]` and `[1,3,5]` |
| Multistrip model | PASS | exhaustive padded-cell check, S=1..4, 100 frames each, 0 mismatches (S=2 primary: 7,180,800 cells) |

### Real ttsim / TT-Metal 0.85.0 evidence

* JIT compilation of all five RISC roles (BRISC, NRISC, TRISC 0/1/2) and the
  48 B/px BRISC 3D kernel succeeds on the official `libttsim_bh.so` backend.
* Halo probes on 4x4 physical cores: S=1 100 frames (19,200 samples), S=2 100
  frames (38,400 samples), S=3 100 frames (57,600 samples), and 192x96 P150
  geometry 10 frames (5,760 samples); every case has **0 mismatches** and no
  hang. S=2/S=3 payload writes are 159,600 and 238,800 respectively.
* 48 B/px BRISC3D nonzero-strip probe: 2x2 cores, 64x64 input, 196,608 bytes
  moved through a 98,304 B c0 double buffer, 128 row shards verified,
  byte-identical DRAM readback, 0 mismatches.
* TT-NN bfloat8_b rendering on ttsim:
  * SuperTuxKart 1.5, 180 proxy frames: PCC mean 0.998929 (min 0.998823),
    PSNR mean 78.408 dB (min 78.192), hidden max 0.003891, wall 141.3 s.
  * Optimized 60-frame burst: 23.98 s (0.393 s/frame), PCC mean 0.999085,
    PSNR mean 79.408 dB, hidden max 0.002818.
  * DiRT Rally 1.1.4, 180 proxy frames: PCC mean 0.998869 (min 0.998728),
    PSNR mean 78.234 dB (min 77.590), wall 158.6 s.
  * Optimized 60-frame burst: 24.28 s (0.398 s/frame), PCC mean 0.999054,
    PSNR mean 79.005 dB, hidden max 0.002845.
  * Forced zero-light output mean luminance is exactly 0 in both games.

ttsim wall times are functional-simulator timings and are **not** real FPS.

### Frame budget and P150 design projections

* Cyclic Halo scheduling reduced tt-npe Halo cycles/frame by 31.7% (SimMicro),
  53.7% (WormholeN150), and 59.0% (BlackholeP150); Halo bytes/frame dropped
  32.9%, 55.2%, and 61.8% respectively.
* With the measured STK host full-RGB reference (114.7 FPS / 8.716 ms), the
  serial+host frame budget is 9.416 ms (SimMicro), 13.376 ms (WormholeN150),
  14.178 ms (BlackholeP150), all below 16.6 ms; pipeline maximum 8.716 ms is
  host-limited. PCIe timings are an assumed-bandwidth model, not measured.
* P150 3D-game target design (10x12 = 120 cores, 192x96/core, 1920x1152 ->
  3840x2304 full grid / 3840x2160 crop):
  * 48 B input + 16 B RGB + 16 B hidden = 80 B/input px = 176,947,200 B
    (168.75 MiB)/frame; DRAM 0.346 ms at 512 GB/s; PCIe 1.38-3.54 ms.
  * Dense 0.5M MAC/px model: 2.212 TFLOP/frame; 664 TFLOPS BLOCKFP8 peak
    gives 3.33 ms at 100% utilization and 4.441 ms at 75%; target <=4.5 ms
    needs >=74.0% utilization.
  * Projected scenarios: native 4K-class 114.7 FPS host-limited; 2x SR
    class >=100 FPS requires the host G-Buffer stage >=100 FPS; MFG x4
    class reaches 164 FPS output at 41 FPS host base and 297.6 FPS device
    ceiling (requires <=3.0 ms per generated frame).
* RTX 5070 4K reference points (independent reviews, not P150 measurements):
  Cyberpunk 2077 RT native 43 FPS; DLSS 4 Quality 71, Balanced 84,
  Performance 100, Ultra Performance 147; MFG x4 154 FPS. Other reviewed 4K
  native titles span 41-78 FPS.

**All P150 FPS and utilization values above are design projections until
measured on real P150 silicon.** P150 has no raster/ROP/ray-tracing hardware;
the 3D-game architecture is a hybrid host-GPU raster + P150 neural
shading/SR/frame-generation pipeline.

## Remaining gap (ordered by dependency)

1. **Wire the 48 B/px auxiliary stream through NRISC and TRISC/tile compute.**
   `brisc_ingress_egress_3d.cpp` stages c0, but
   `kernels/compute/trisc_neural_shade_sr.cpp` still follows the legacy
   32 B/px activation path and does not consume camera/object MVs, depth,
   occlusion/UI/reactive masks, or produce temporal SR/FG output. The full
   production BRISC -> NRISC -> TRISC frame pipeline is not end-to-end yet.
2. **Implement real engine G-Buffer capture.** Instrument SuperTuxKart 1.5
   source (primary) or a Godot 4 Forward+ scene (fallback) per
   `docs/engine_gbuffer_capture_plan.md`: depth/normals, camera+object MVs,
   occlusion/UI/reactive/disocclusion masks, 48 B/px dumps, and full-resolution
   GT RGB. Current STK/DiRT traces use screen-space proxy G-Buffers; the
   committed synthetic fixture only exercises the harness.
3. **Build and validate a trained SR/frame-generation network.** The NumPy and
   C++ temporal references are deterministic contracts, not a production
   model. Need a model within the <=4.5 ms shading and <=3.0 ms/generated-frame
   budgets, then TT-NN/TT-Metal parity and temporal flicker/ghosting/latency
   gates on real engine captures.
4. **Run real P150 or cloud-instance measurements.** Measure host G-Buffer
   time, DMA-BUF/PCIe ring overlap, matmul/SR/FG stage times with
   Tracy/`tt_llk_perf` (`fpu`, `pack`, `l1_*`), and 4K median/1%/0.1% low
   timestamps. Run the same scenes/settings on RTX 5070 for native, DLSS
   Quality/Performance, and MFG x4 comparison. Only then claim the 4K60 /
   100 FPS / 154 FPS target tiers.
5. **Optional simulator completeness:** run the Halo probe on the full 120-core
   ttsim grid if runtime argument/launch limits allow (current ttsim proof is
   4x4 physical cores with P150 geometry), and add a timed optimized
   180-frame audit if needed.

## Boundaries and claims not to make

* ttsim wall time is not hardware frame time; ttsim has no usable cycle/FPS
  proof for P150.
* The 11 gates demonstrate the portable reference model, contracts, and
  simulator execution slices; they do not prove a complete production 4K
  rendering pipeline.
* Proxy-G-Buffer STK/DiRT runs prove game-agnostic replay of the fixed
  reference network; they are not real engine depth/normal/motion validation.
* The C++ `render_frame_3d` and Python temporal reference are deterministic
  contracts, not a trained neural SR/frame-generation model.
* No real P150 measurements, PCIe/DMA-BUF ring timings, or RTX 5070 same-title
  comparisons exist in this repository yet.

## Reproduce current checks

```bash
cd /Users/topamini/code/tt-DX/tt-hyrender
./scripts/run_gates.sh
./scripts/clean_build_cache.sh
```

Simulator and render commands are listed in `docs/ttsim_verification.md`.
Latest curated artifacts: `artifacts/ttsim/halo_100_frames.json`,
`halo_multistrip_100_frames.json`, `halo_s3_probe.json`,
`halo_p150_probe.json`, `brisc3d_probe.txt`,
`artifacts/research/optimized_render_benchmarks.json`,
`artifacts/research/p150_rtx5070_3d_game_target.json`, and
`artifacts/perf/frame_budget.md`.
