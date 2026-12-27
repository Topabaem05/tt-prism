# P150 3D-game target design: match or beat RTX 5070-class 4K gaming

Date: 2026-12-27. This document extends the P150 roofline design to complete
3D-game rendering. P150 is an AI accelerator without raster/ROP/ray-tracing
hardware, so the design is a **hybrid 3D pipeline**: host GPU/iGPU creates the
low-resolution G-Buffer plus motion/visibility masks; P150 executes neural
shading, 2x super-resolution, temporal filtering and optional frame generation
to the 4K display stream. "RTX 5070-class" is defined against measured RTX
5070 4K benchmarks below. All P150 FPS values are design projections until
measured on real P150 silicon.

## RTX 5070 4K reference points

Independent reviews (not marketing material):

* TechPowerUp RTX 5070 FE review, DLSS 4 page (Cyberpunk 2077 RT):
  native 43 FPS; DLSS 4 Transformer Quality 71, Balanced 84, Performance 100,
  Ultra Performance 147 FPS; MFG x2 84, x3 121, x4 154 FPS; latency rises from
  47 ms native to 54 ms at x4.
* PCGamesN RTX 5070 review: Black Ops 6 4K native 65 FPS / upscale+FG 89 FPS;
  F1 24 4K native 53 / upscale+FG 94 FPS; Indiana Jones 4K native 64 FPS.
* GamersNexus 4K native raster: Cyberpunk 41, Starfield 54, Dragon's Dogma 56,
  FFXIV 78 FPS. Competitive titles such as Doom Eternal run much higher on the
  GPU (CPU/host-limited in practice).

This gives four concrete 3D-game tiers for the P150 target:

| Tier | RTX 5070 4K reference | P150 hybrid target |
|---|---:|---:|
| Native 4K class | 41-78 FPS demanding titles | >=60 FPS sustained, 1% low >=50 |
| DLSS Quality/Performance class | 71-100 FPS | >=100 FPS with 2x neural SR |
| Multi Frame Generation class | 121-154 FPS | >=154 FPS output with 3 generated frames/source |
| Competitive/high-refresh | 300+ FPS where host/CPU allows | host-limited; compact model ceiling >>1000 FPS |

The remainder of this document specifies how to hit the first three tiers and
how to verify them.

## Hybrid pipeline and target numbers

The host raster stage produces a 1920x1152 G-Buffer; P150 produces 3840x2304
(display crop 3840x2160). For real 3D games, the pipeline needs explicit motion
and visibility data in addition to the existing 32 B/px stick:

### 3D-game input contract (48 B/input px)

Keep the existing 32 B/px shading stick, and add a separate 16 B/px auxiliary
stream (same 4K target geometry):

| Auxiliary field | Bytes | Purpose |
|---|---:|---|
| camera motion vector (FP16x2) | 4 | temporal reprojection, SR/frame-gen warp |
| object motion vector (FP16x2) | 4 | moving geometry/vehicle/character warp |
| linear depth + occlusion mask | 4 | disocclusion rejection, history validation |
| UI / reactive / disocclusion mask | 4 | preserve HUD/subtitles/transparent effects |

This mirrors the extra signals used by neural supersampling/frame generation
systems (depth and motion vectors; NVIDIA DLSS 4 emphasizes motion vectors,
depth, masks and UI handling). Frame traffic becomes:

The 16 B `MotionAuxStick` (`alignas(16)`, fields at bytes 0/4/8/10/12/14,
mask bit constants and static layout asserts) is now implemented in
`include/hyrender/gbuffer_contract.hpp` and covered by the standalone
`gate_g3_motion_aux` test. `golden_py/temporal_ref.py` (with
`gate_g4_temporal_sr`) now provides deterministic motion-warp/history-rejection
SR and frame-generation references, and `kernels/dataflow/brisc_ingress_egress_3d.cpp`
stages contiguous 48 B/px sticks into c0 (JIT compiled by the 3D BRISC smoke and
byte-identically exercised for nonzero strips on ttsim: 196,608 bytes, 0
mismatches). The C++ reference engine also exposes `render_frame_3d` /
`required_aux_bytes()` (`gate_g4_engine_temporal`) and
`sim/synthetic_engine_capture.py` generates deterministic 48 B/px capture
fixtures (`gate_synthetic_capture`).
Wiring the auxiliary stream through the full TRISC/tile pipeline and using
trained SR/FG networks remain implementation work.

* 48 B input + 16 B RGB + 16 B hidden = 80 B/input px
* 176.95 MB = 168.75 MiB/frame (10.6 GB/s at 60 FPS)
* DRAM at 512 GB/s: 0.346 ms/frame
* PCIe conservative 50 GB/s: 3.54 ms; raw 128 GB/s: 1.38 ms

### Full 120-core P150 L1 repartition

With the 10x12 / 192x96 P150 design (120 cores, unchanged 1920x1152 input):

| Buffer | Size |
|---|---:|
| c0 48 B/px double strip | 576.0 KiB (589,824 B) |
| c1 | 8.0 KiB |
| c2 weights (shrunk; dense weights sharded/L2/GDDR) | 180.0 KiB (184,320 B) |
| c8 halo | 412.25 KiB (422,144 B) |
| c16 + c17 | 128.0 KiB |
| c24 + c25 | 192.0 KiB |
| **Total CB** | **1,496.25 KiB (1,532,160 B)** |
| P150 L1 capacity | 1,536.0 KiB; **39.75 KiB headroom** |

The base 32 B/px Full120 profile (`profile_blackhole_p150_full120`, total
1,455,872 B =1,421.75 KiB) is implemented in the host engine/CLI with a
profile-specific 1,500 KiB budget and 1,536 KiB capacity. The 48 B repartition
is now implemented by `make_l1_memory_map_3d()` and validated by
`gate_g4_full120_3d` at 1,532,160 B =1,496.25 KiB. The legacy 1,260 KiB
cross-profile gate remains untouched for legacy profiles.

### Stage budgets

From `sim/p150_3d_game_target.py` / `artifacts/research/p150_rtx5070_3d_game_target.json`:

| Stage | Target budget | Evidence/assumption |
|---|---:|---|
| Host G-Buffer raster | <=8.72 ms (>=115 FPS) full-RGB bound; target >=100 FPS | measured STK 1920x1200 full RGB on M5 Pro; G-Buffer-only should be faster; RTX 5070 1440p class is 89-172 FPS in reviews |
| PCIe/DMA 48 B stream | 1.38-3.54 ms, overlapped | raw/theoretical vs conservative 50 GB/s; DMA-BUF double/triple buffer |
| P150 dense shading | <=4.44 ms (75% BLOCKFP8 util) | 0.5M MAC/px, 2.21 TFLOP/frame, 664 TFLOPS peak |
| P150 generated frame | <=3.0 ms/frame | frame-interpolation/optical-flow headroom target; must be measured with a trained model |
| NoC Halo + I/O | 0.08 ms model | existing tt-npe 108-core frame;120-core scale small |
| Output/display | 3840x2304 full grid, 3840x2160 crop | existing profile |

## Three 3D-game scenarios

### Scenario A: native-class 4K60 (no frame generation)

Host G-Buffer stage >=60 FPS, P150 shading <=4.5 ms. Using the measured
114.7 FPS host full-RGB reference and P150 ceiling 1000/4.441 =225 FPS, the
model pipeline is host-limited at **114.7 FPS**, above RTX 5070's native 4K
41-78 FPS band for demanding titles. If host is only a weaker iGPU, the target
falls back to host G-Buffer-only optimization, or delegates raster to the host
GPU while P150 offloads neural shading.

### Scenario B: DLSS Quality/Performance-class 4K (2x neural SR, no MFG)

Target **>=100 FPS** with 2x neural SR from 1920x1152 to 3840x2304. Required: host
G-Buffer stage >=100 FPS and P150 shading <=4.441 ms. The measured 114.7 FPS
host reference just clears 100 FPS (about 8.72 ms host period vs 10 ms target),
so the design needs the G-Buffer-only pass to be at least 15% faster than the
full-RGB STK reference or host GPU raster at 1440p-class speed. RTX 5070's
Cyberpunk DLSS Performance is 100 FPS; other reviewed 4K DLSS/frame-gen results
are 89-157 FPS, so the P150 target is a credible 5070-class envelope once host
headroom is verified.

### Scenario C: Multi Frame Generation-class (4K 154 FPS output)

For every source frame, P150 runs shading plus three generated frames:
`4.441 + 3 x 3.0 = 13.441 ms/source frame`, a device ceiling of:

* `4 / 0.013441 = 297.6` output FPS if source frames are available at >=74.4 FPS;
* at host 41 FPS (heavy 4K title), output = `4 x 41 = 164` FPS;
* at host 60 FPS, output = `240` FPS; at host 71 FPS, output = `284` FPS;
* at host >=74.4 FPS, output is device-limited to `297.6` FPS.

Thus the design envelope covers and exceeds RTX 5070's 154 FPS MFG x4 reference
at host base 41 FPS, provided a trained frame-generation network meets the
3.0 ms/frame budget and visual/latency acceptance. RTX 5070's measured MFG x4
latency is 54 ms from 43 ms native; P150 design must also report latency and
prefer x2 for competitive titles. Do not claim this tier until a real P150
model/measurement exists.

## 3D-game architecture design

1. **Host stage:** raster/geometry/PBR lighting deferred G-Buffer at 1920x1152
   (or 1280x768/1440-class fallback for weaker hosts); output 48 B/px with
   camera/object MVs, depth, occlusion and UI masks. Target >=100 FPS on the
   chosen host or offload raster to an RTX 5070-class GPU while keeping it free
   from neural/post work. Capture engine inputs from an open-source 3D game
   (SuperTuxKart source patch or Godot/Blender-style renderer) rather than
   screen-space proxy for real depth/normal/MV validation.
2. **DMA/ring:** pinned host buffer + Linux DMA-BUF zero-copy; N-buffer ring
   (input G-Buffer + aux, output RGB + hidden) so host, PCIe and P150 overlap.
   Avoid full-frame host copies; 48 B stream is 3.54 ms at conservative 50 GB/s
   and must not be serialized.
3. **P150 neural shade/SR:** keep the optimized 3x-matmul graph (projection,
   K=160 conv, head) with fused SiLU, L1 weights, host clamp; add temporal
   warping history (hidden/previous RGB/depth/MV) and 2x PixelShuffle. For the
   dense 0.5M model use block-sharded multicast matmuls across 120 cores and
   >=75% BLOCKFP8 utilization; for the compact reference the stage is
   sub-0.2 ms and the host/PCIe stages dominate.
4. **P150 frame generation:** reuse motion/depth/UI auxiliary stream; optical
   flow + blend network budget 3.0 ms/generated frame; preserve UI/reactive
   masks; output intermediate frames into a display ring. Measure latency and
   temporal PSNR/flicker, not average FPS alone.
5. **Scheduling/isolation:** S=3 cyclic Halo strips for 96-row cores; two-queue
   overlap of G-Buffer DMA, neural shading and frame-generation jobs; leave
   headroom for input sampling and display pacing. Real P150 profiling must use
   Tracy/`tt_llk_perf` FPU/pack/L1 counters; ttsim remains functional proof only.

## Verification gates and plan

1. **Contract/unit:** extend the G-Buffer contract with the 48 B motion/mask
   stream and golden reference for SR/FG; verify byte layouts, alignment,
   golden vs TT-NN PCC/PSNR/hidden/zero-light, and frame-gen temporal metrics.
   The 48 B `MotionAuxStick` contract and `gate_g3_motion_aux` are implemented;
   the concrete real-engine capture plan is in `docs/engine_gbuffer_capture_plan.md`.
2. **Engine-G-Buffer game trace:** instrument an open-source 3D game engine to
   dump real depth/normal/motion/UI G-Buffer; replay 60-frame burst and full
   180-frame audits on ttsim, then on real P150. Keep the existing DiRT Rally
   and SuperTuxKart proxy traces as visual-stress baselines.
3. **Real P150/cloud benchmark:** measure host G-Buffer time, DMA-BUF/PCIe
   ring time, P150 matmul/SR utilization (>=75% dense), frame-gen 3.0 ms and
   end-to-end 4K timestamps (median/1%/0.1% low) on P150. Add RTX 5070 reference
   runs for the same titles/settings (native, DLSS Quality/Performance, MFG x4).
4. **Go/no-go target:** native 4K>=60 FPS, DLSS-class 2x SR>=100 FPS, MFG x4
   output>=154 FPS at host base>=41 FPS with latency/quality accepted; if any
   miss, report the measured bottleneck and keep the target projection, never
   substitute ttsim FPS.

## Sources

* [TechPowerUp RTX 5070 FE review — DLSS 4](https://www.techpowerup.com/review/nvidia-geforce-rtx-5070-founders-edition/39.html)
* [PCGamesN RTX 5070 review](https://www.pcgamesn.com/nvidia/geforce-rtx-5070-review)
* [GamersNexus RTX 5070 FE review](https://gamersnexus.net/gpus/nvidia-selling-lies-rtx-5070-founders-edition-review-benchmarks)
* [NVIDIA RTX Blackwell GPU Architecture PDF](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf)
* [Tenstorrent Blackhole PCIe Cards](https://docs.tenstorrent.com/aibs/blackhole/index.html)
* [Xiao et al., Neural Supersampling for Real-Time Rendering (SIGGRAPH 2020)](https://dl.acm.org/doi/10.1145/3386569.3392376)
* [Li et al., Neural Super-Resolution for Real-time Rendering with Radiance Demodulation (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_Neural_Super-Resolution_for_Real-time_Rendering_with_Radiance_Demodulation_CVPR_2024_paper.pdf)
* [NVIDIA DLSS 4 research overview](https://research.nvidia.com/labs/adlr/DLSS4/)
* [Efficient neural supersampling on a novel gaming dataset (2023)](https://arxiv.org/abs/2308.01483)
