# Verification report

Date: 2026-12-27 (KST). Host: Apple Silicon macOS, AppleClang 21, CMake,
Ninja, Python 3.12 virtual environment with NumPy 2.5.5 and PyTorch 2.16.0.
No physical Tenstorrent card is installed. A prebuilt ttnn 0.85.0 + SFPI +
ttsim v1.19.0 image is available in the Colima profile `ttsim`; the real
follow-up runs and their artifacts are recorded in
`docs/ttsim_verification.md` and `artifacts/`.

## Reproduced commands

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./scripts/run_gates.sh
```

The default CMake build produces `hyrender`, `hyrender_cli`,
`hyrender_pack_weights`, `test_g0_static_l1_layout`, and
`test_g1_halo_deadlock`, `test_g3_motion_aux_contract` and
`test_g4_full120_3d_layout`. `gate_g2` and the
Python sampling/sharding gates invoke the Python 3.12 venv when present.

## Gate results

| Gate | Result | Evidence |
|---|---|---|
| G0 | PASS | SimMicro 784,128 B (765.75 KiB); WormholeN150 and legacy BlackholeP150 1,287,936 B (1,257.75 KiB) each under default 1,260 KiB; `BlackholeP150Full120` 1,455,872 B (1,421.75 KiB) under explicit 1,500 KiB P150 budget/1,536 KiB capacity; 7,752 NoC offsets checked, 0 misaligned; BFP8_b tiles 1,088 B, reference cosine 0.999951 |
| G1 | PASS | 4x4 cores, 64x64 pixels/core, 100 frames; 0 timeouts; 156,000 halo messages; 4,800 semaphore waits; 19,968,000 halo bytes; max boundary error 7.45e-8 <= 1e-3; 0 alignment errors |
| G2 | PASS | C++ vs NumPy/PyTorch golden: RGB PCC 0.999982 >= 0.992; PSNR 94.974 dB >= 36.0; RGB max error 2.44e-4; hidden PCC 1.000000, max error 1.53e-5; zero-light C++ and golden mean luminance 0 <= 1e-4; optional PyTorch 32x32 parity PSNR 182.502 dB |
| G3 aux contract | PASS | 16 B `MotionAuxStick` (`alignas(16)`), offsets 0/4/8/10/12/14, 48 B/input px with `PackedPixelStick`, FP16x2 motion round trip and occlusion/UI/reactive-disocclusion mask isolation |
| G4 Full120 3D L1 | PASS | `make_l1_memory_map_3d()` 10x12/192x96 with 48 B/px c0 and 180 KiB c2 totals 1,532,160 B = 1,496.25 KiB, 64-byte aligned, validates under 1,500 KiB budget / 1,536 KiB P150 capacity; legacy 1,260 KiB gate rejects as expected |
| G4 temporal SR/FG | PASS | `golden_py/temporal_ref.py` deterministic motion warp, disocclusion/occlusion/UI history rejection, frame generation and PCC/PSNR metrics; synthetic moving square, UI overlay and disocclusion tests pass |
| G4 engine temporal | PASS | `HyRenderEngine::render_frame_3d` with `required_aux_bytes()`: exact size/moved-from validation, frame-0 identity, zero-MV weight-0.35 history blend, 2x RGB / 1x hidden fractional warp, occlusion/reactive/disocclusion/UI/out-of-bounds forced-current, determinism |
| Synthetic capture | PASS | deterministic 48 B/px synthetic 3D fixture: shade32/aux16 byte sizes, camera/object motion, static UI mask, disocclusion frames, GT PNG and repeat regeneration hashes |
| Frame sampling / shards | PASS | deterministic uniform and 3x20 burst planner checks; shards are disjoint and union reconstructs the base plan; two real ttsim workers rendered `[0,2,4]` and `[1,3,5]` concurrently and passed |
| Multistrip model | PASS | 4x4/64x64/S=2, S=3, S=4 and S=1 regression, 100 frames each; every padded cell checked (7,180,800 cells for the primary S=2 case), 0 mismatches, exact cyclic NoC message counts |

G2 also checks that the C++ and Python BFP8_b packers produce byte-identical
3,264-byte reference weight files and that normal-light output is not empty.

## Additional checks

* `golden_py/model_reparam.py` self-tests with PyTorch 2.16: identity, stride 2,
  channel-changing, grouped, and asymmetric-stride RepVGG blocks; maximal
  fused-vs-deploy difference about 1.4e-6.
* Replay HGBR `.bin` producer, pinned-buffer callback, 64-byte host alignment,
  NPZ-to-BIN conversion, and frame wrapping smoke-tested.
* `hyrender_cli --print-sizes` for all four profiles:
  * SimMicro: input 2,097,152 B, output 262,144 words, hidden 524,288 words,
    L1 784,128 B/core.
  * WormholeN150: input 31,457,280 B, output 3,932,160 words, hidden 7,864,320
    words, L1 1,287,936 B/core.
  * BlackholeP150: input 70,778,880 B, output 8,847,360 words, hidden
    17,694,720 words, L1 1,287,936 B/core (full 3840x2304 grid; 3840x2160 is a
    presentation crop).
  * BlackholeP150Full120: input 70,778,880 B, output 8,847,360 words, hidden
    17,694,720 words, L1 1,455,872 B/core (120 cores, 10x12 grid; profile L1
    budget 1,500 KiB, P150 capacity 1,536 KiB).
* Kernel sources `kernels/dataflow/*.cpp` and
  `kernels/compute/trisc_neural_shade_sr.cpp` pass a host C++ syntax check.
  In addition, TT-Metal 0.85.0 JIT compiled the production BRISC and
  TRISC0/1/2 kernels on ttsim; the shared `noc_halo_protocol.hpp` ran on
  4x4 cores for 100 frames with 19,200 Halo samples checked and 0 mismatches.
  The cyclic multi-strip schedule (`core_h=64`, `S=2`, `strip=(step+core_gy)%2`)
  ran for 100 frames (200 strip executions): 38,400 corner/edge/interior samples,
  0 mismatches, 159,600 Halo payload writes (20,198,400 payload bytes; semaphore
  atomics, barrier messages and sample exports are excluded), and the unchanged
  784,128-byte SimMicro CB footprint. The 1,287,936-byte BlackholeP150 CB map
  was also accepted and ran the 2-strip cyclic probe for one frame with 0
  mismatches while retaining the 64-wide SimMicro Halo geometry.
  The extended ttsim run also passed S=3 (64x96, 100 frames, 57,600 samples, 0
  mismatches) and P150 geometry (192x96, 10 frames, 5,760 samples, 0 mismatches,
  dynamic 1,421.75 KiB CB layout under 1,500 KiB budget). The new 48 B/px BRISC
  3D kernel JIT-compiled and returned with zero strips.
  Its nonzero-strip ttsim probe additionally moved 196,608 bytes across a 2x2
  grid (128 row shards of 1,536 bytes; 49,152-byte shards into a 98,304-byte
  double-buffer c0) and verified byte-identical DRAM readback with 0 mismatches.
  The production NRISC kernel now also has a zero-strip JIT smoke (22 frozen
  runtime args, cyclic multi-strip and c8 semaphore handshake paths compiled by
  the TT-Metal RISC-V toolchain); `sim/ttsim_dataflow_smoke.sh` runs the
  standalone BRISC/NRISC compile checks inside the same ttsim container.
* `sim/multistrip_halo_model.py` checks every padded cell against the
  clamp-to-edge reference rather than sampled cells only: 4x4/64x64/S=2
  checked 7,180,800 cells over 100 frames, plus S=3, S=4 and S=1 regression
  cases, all with 0 mismatches and exact NoC message counts.
* Real ttsim TT-NN bfloat8_b rendering of 180 SuperTuxKart 1.5 proxy-G-Buffer
  frames passed every frame: RGB PCC mean 0.998929 (min 0.998823), PSNR mean
  78.408 dB (min 78.192), zero-light mean luminance 0.000000e+00.
* Cross-game check: 180 DiRT Rally 1.1.4 built-in-benchmark frames (Hafren
  Rally route_2, 1920x1200 capture downscaled to 128x72 proxy input) rendered
  through the same ttsim TT-NN bfloat8_b path; all 180 passed with RGB PCC
  mean 0.998869 (min 0.998728), PSNR mean 78.234 dB (min 77.590), hidden max
  abs error 0.004013, and zero-light mean luminance 0.

## Hardware/simulator boundary

The portable G0/G1/G2 gates still exercise the reference architectural model.
The separate real ttsim follow-up compiled the five RISC kernels with the
TT-Metal RISC-V toolchain, executed the Halo NoC/semaphore protocol on 4x4
cores for 100 frames (single-strip and cyclic 2-strip/64x64), allocated the
full 1,257.75 KiB CB map, and rendered 180 SuperTuxKart 1.5 plus 180 DiRT Rally
1.1.4 proxy-G-Buffer frames through TT-NN bfloat8_b operations.
The remaining limits are explicit in `docs/ttsim_verification.md`: the actual
cyclic probe covers 4x4/S=2 while S=3/S=4 are verified in the bit-exact model,
the full production BRISC-to-TRISC frame pipeline is not yet wired end to end,
the stock SuperTuxKart 1.5 binary does not expose engine depth/normal targets,
and no physical-card clock cycle or PCIe KMD test was run.
