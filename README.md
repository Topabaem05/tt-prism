# tt-hyrender

Hybrid neural rendering reference implementation for the documented
Tenstorrent/host-iGPU architecture. The repository runs its complete G0/G1/G2
verification suite without a Tenstorrent card or the TT-Metal SDK, while the
matching TT-Metal kernel sources and simulator environment script live in the
tree for integration.

The portable C++20 reference backend implements the 32-byte G-Buffer input
contract, strip-mined L1 circular buffer layout, BFP8_b 1,088-byte face-tile
packer, deterministic 2D NoC Halo exchange model, merged 3x3 neural shading
with SiLU and energy clamp, and 2x PixelShuffle into R11G11B10 plus FP16 hidden
state. The TT-Metal kernel sources and simulator environment script are kept as
integration inputs; the default host build compiles and gates the portable
reference backend.

## Build and run

```bash
python3.12 -m venv .venv   # use a Python 3.10-3.13 with a NumPy wheel
.venv/bin/python -m pip install -r requirements.txt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
ctest --test-dir build --output-on-failure
```

`scripts/run_gates.sh` performs the same configure/build/test sequence and
`--clean-after` removes build trees and Python caches when finished. The
standalone `scripts/clean_build_cache.sh` can be run at any time.

## Gates

| Gate | Entry point | What passes locally |
|---|---|---|
| G0 | `test_g0_static_l1_layout` | L1 <= 1,260 KiB and Wormhole, 64-byte NoC alignment, BFP8_b tile/round-trip, half/R11G11B10 contract |
| G1 | `test_g1_halo_deadlock` | SimMicro 4x4, 64x64 cores, 100 frames, four-way halo, zero deadlock timeouts, max boundary error <= 1e-3 |
| G2 | `test_g2_ttsim_numerical.py` | SimMicro full frame vs NumPy Golden, PCC >= 0.992, PSNR >= 36 dB, zero-light luminance <= 1e-4 |
| G3 | `test_g3_motion_aux_contract` | 16 B motion/UI-mask auxiliary stick, 48 B/px 3D-game input contract, offsets/alignment/mask semantics |
| G4 layout | `test_g4_full120_3d_layout` | Full120 48 B/px L1 map: 1,532,160 B (1,496.25 KiB) under P150 1,500 KiB budget / 1,536 KiB capacity |
| G4 temporal | `test_g4_temporal_sr.py` | deterministic motion-warp temporal SR/frame-generation golden with disocclusion/UI history rejection |
| G4 engine temporal | `test_g4_engine_temporal` | C++ `render_frame_3d` / `required_aux_bytes`: frame-0 identity, history weight 0.35, masked/UI/out-of-bounds fallback, 2x RGB / 1x hidden warp |
| Synthetic capture | `gate_synthetic_capture` | deterministic 48 B/px synthetic 3D fixture with camera/object motion, UI, disocclusion and GT images |
| Sampling / shards | `gate_frame_sampling`, `gate_parallel_shards` | 3x20 burst planner and disjoint parallel-worker shards for ttsim render campaigns |

G0/G1 test the portable architectural model. G2 is written to run the same
binary with `TT_METAL_SIMULATOR`, `TT_METAL_SLOW_DISPATCH_MODE=1`, and
`TT_METAL_DISABLE_SFPLOADMACRO=1` when a TT-Metal build is supplied; this
environment records the reference backend result because no TT-Metal SDK or
simulator library is installed. The TT-Metal kernels are integration sources
and are not compiled by the default host build.

## Simulator environment

```bash
source configs/sim_env.sh blackhole /opt/tt-sim/blackhole/libttsim_bh.so
source configs/sim_env.sh emule
```

The script exports the three required variables and checks that the matching
`soc_descriptor.yaml` sits beside the simulator library. See
`configs/profiles.yaml` for the three RenderProfile definitions.

## Layout and profiles

The maximum profile (BlackholeP150, 12x9 cores, 160x128 low-resolution pixels
per core) uses 1,257.75 KiB of circular buffers per core: `c_0` is strip
double-buffered at 320 KiB, `c_8` is the single striped halo buffer at 344.25
KiB, and the remaining six CBs use 593.5 KiB. Input is 1920x1152; the full 2x
grid output is 3840x2304, with a 3840x2160 presentation crop metadata entry in
the profile file. This keeps the SDD grid values intact while satisfying the
1,260 KiB gate.

A P150-specific full-core target profile, `BlackholeP150Full120`, maps 10x12 =
120 cores of 192x96 to the same 1920x1152 -> 3840x2304 output and validates its
1,421.75 KiB/core circular-buffer layout against a 1,500 KiB P150 budget inside
the 1,536 KiB hardware L1. The 16 B motion/visibility/UI-mask auxiliary stream
(`MotionAuxStick`) extends the 32 B shading stick to the 48 B/px 3D-game
contract. `make_l1_memory_map_3d()`/`gate_g4_full120_3d` cover the 48 B/px
L1 repartition (1,496.25 KiB), and `brisc_ingress_egress_3d.cpp` is the
48 B/px BRISC ingress/egress integration kernel.

The Blackhole display-crop/full-grid difference is an explicit ruling in
`docs/architecture_contract.md`. Hardware compaction/layout adaptation for the
TT-Metal BFP8_b tensor API is isolated to the optional backend; the reference
packer byte layout is canonical for simulation and parity tests.

## Tools

```bash
build/hyrender_pack_weights --default-reference --output weights.bfp8
build/hyrender_cli --profile SimMicro --print-sizes
build/hyrender_cli --profile SimMicro --input frame.bin --weights weights.bfp8 \
  --rgb-out rgb.bin --hidden-out hidden.bin
```

See `docs/architecture_contract.md` for exact binary layouts and equations.
`docs/verification.md` records the reproduced gate metrics and the TT-Metal
hardware/simulator validation boundary.

The optional real-simulator proof pipeline is documented in
`docs/ttsim_verification.md`: `scripts/run_ttsim.sh` runs the production Halo
protocol (single-strip and cyclic 64x64/S=2 multi-strip), the five-RISC JIT
compile checks and L1 profiles on Colima ttsim, and
`sim/ttsim_render_verify.py` renders SuperTuxKart 1.5 proxy-G-Buffer frames
through TT-NN on ttsim. The same path was also verified on 180 DiRT Rally 1.1.4
benchmark frames (see `docs/ttsim_verification.md`). Curated images, clips and
tt-npe/frame-budget evidence are under `artifacts/`.

`docs/frame_count_optimization_research.md` records the collected frame-count
and throughput research: a 60-frame contiguous-burst validation policy (67%
less simulator time with <=0.02 dB mean PSNR bias in the two-game subset study)
and a TT-NN graph/dispatch optimization plan. Local data and sources are under
`artifacts/research/`.

`docs/p150_rtx5070_target_design.md` and
`artifacts/research/p150_rtx5070_target.json` define the P150 target design:
120-core 10x12 candidate geometry, 4K60 3840x2304/3840x2160 frame budget,
75% BLOCKFP8 compute-stage utilization target, and a comparison against the
official Blackhole p150a and RTX 5070 specifications.

`docs/p150_3d_game_target_design.md` extends this to complete 3D games:
hybrid host G-Buffer raster + 48 B/px motion/UI-mask stream + P150 neural
shading/2x SR/frame generation, targeting 4K60 native, 100 FPS DLSS-class 2x
SR, and 154 FPS MFG x4-class output against RTX 5070 4K benchmarks.
`docs/engine_gbuffer_capture_plan.md` is the plan for replacing proxy inputs
with real 3D-engine depth/normal/motion/UI-mask captures and validating the
neural SR/frame-generation stages.

`docs/milestone_status.md` records the current milestone completion, verified
evidence, explicit simulator/hardware boundaries, and the remaining work
toward real P150 4K execution.

