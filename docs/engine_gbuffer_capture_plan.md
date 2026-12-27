# Real 3D-engine G-Buffer capture and neural SR/FG validation plan

Date: 2026-12-27. Status: implementation plan, not an executed capture. The
existing SuperTuxKart 1.5 and DiRT Rally 1.1.4 traces use screen-space proxy
G-Buffers. This plan replaces them with engine-authored depth/normals/motion/
mask targets and validates neural shading, super-resolution and frame
generation on those real 3D-game signals.

## Why the proxy is insufficient

Current proxy replay verifies the TT-NN arithmetic and the 32 B/px contract,
but it derives normals/depth from RGB edges. It cannot validate:

* disocclusion and history rejection for temporal SR/frame generation;
* camera/object motion warping or moving-geometry ghosting;
* UI/HUD/subtitle preservation and reactive-mask behavior;
* alpha/transparency, shadow, or material-boundary seams in a real renderer;
* per-frame temporal flicker against a full-resolution ground-truth sequence.

The 3D-game input contract implemented in `include/hyrender/gbuffer_contract.hpp`
is 48 B/input px:

* 32 B `PackedPixelStick` (existing shading fields),
* 16 B `MotionAuxStick`: camera MV FP16x2 (4 B), object MV FP16x2 (4 B),
  linear depth + occlusion mask (4 B), UI/reactive/disocclusion masks (4 B).

Implemented prerequisites now include the 48 B/px L1 map
(`make_l1_memory_map_3d`, `gate_g4_full120_3d`), the 48 B/px BRISC ingress
kernel (`brisc_ingress_egress_3d.cpp`, JIT-compiled and byte-identically
exercised for nonzero strips on ttsim), the deterministic temporal
SR/frame-generation references (`golden_py/temporal_ref.py` and C++
`HyRenderEngine::render_frame_3d`, `gate_g4_temporal_sr` /
`gate_g4_engine_temporal`), and a deterministic synthetic 48 B/px fixture
generator (`sim/synthetic_engine_capture.py`, `gate_synthetic_capture`). The
real engine capture instrumentation itself is not implemented yet.

## Engine instrumentation choice

### Primary: SuperTuxKart 1.5 source (open-source STK)

Use the open-source `supertuxkart/stk-code` tag 1.5 / Irrlicht-based Antarctica
renderer because the existing capture, proxy packer, replay manifest and
reference videos already use STK 1.5. Add a compile-time/debug option
`--capture-gbuffer <dir>` without changing normal gameplay rendering:

1. **Scene pass:** in the renderer's scene loop, bind an auxiliary FBO/color
   attachment or perform a deterministic second scene pass at 1920x1152 (the
   P150 input resolution). Write world normal (`RGBA16F` or packed oct16),
   linear depth (`R32F`/`R16F`) and material/light summary into the shading
   target corresponding to `PackedPixelStick`.
2. **Motion pass:** during camera/game update, capture previous and current
   view-projection matrices and per-object transforms. Render a motion-vector
   buffer (RG) in screen space; for skinned/dynamic objects use previous/current
   skinned transforms or a velocity render target. Add `camera_mv`, `object_mv`
   and linear depth to `MotionAuxStick`.
3. **Visibility/UI pass:** render occlusion/history-validity masks and a UI
   overlay mask; mark HUD/subtitles/reticle as UI, transparent/reactive effects
   as reactive, and freshly revealed pixels as disoccluded. Resolve into the
   final 16 B auxiliary stream.
4. **Readback:** use double/triple-buffered PBOs/FBO readbacks so capture does
   not serialize the game loop. Write `frame_XXXX.shade32.bin` and
   `frame_XXXX.aux16.bin` plus `trace_manifest.json` (resolution, FPS, track,
   raw engine tags, camera hash, ground-truth RGB path).
5. **Replay/ground truth:** also dump full-resolution 3840x2304 RGB reference
   frames using the game's existing post-process/upscale path (or render the
   deterministic camera at 2x for offline ground truth). Keep game timing logs
   separate from capture-frame writing so production FPS claims use uncaptured
   runs.

### Fallback/cross-engine: Godot 4 sample

If STK's forward renderer makes MRT instrumentation too invasive, use an
open-source Godot 4 Forward+ sample as the second engine: a small scene with
static geometry, a moving vehicle/character, skinned mesh, transparent glass,
shadowed lighting and HUD. A SubViewport/CompositorEffect or RenderData shader
can emit depth, normals, motion vectors and UI masks without touching engine
internals, while STK remains the real-game reference. This provides a second
independent 3D engine for the same 48 B contract.

## Capture scenarios and benchmark set

| Scene | Purpose | Frame window |
|---|---|---|
| STK lighthouse/road race | existing lighting/track/HUD continuity | 180 frames @60fps (3 s) |
| STK sharp camera turn/clean disocclusion | history rejection, motion vectors | 60 frames |
| Godot moving object across static background | object-MV ghosting test | 60-frame bursts |
| Transparent glass + UI overlay scene | reactive/UI mask preservation | 60 frames |
| Static scene with camera pan | low-motion temporal stability | 60 frames |
| Forced zero-light variant | energy clamp/leakage on real G-Buffer | 1-12 frames |

Use `sim/frame_sampling.py` (`3x20` or `4x15` bursts) for routine gates and
`--shard-index/--shard-count` to split 60/180-frame runs across up to four
parallel ttsim workers. Keep full 180-frame captures for temporal flicker clips
and latency measurements.

## Neural SR and frame-generation reference/validation

Add two reference stages on top of the existing shade/SR graph (the current
2x PixelShuffle/energy clamp remains the baseline):

1. **Neural SR reference:** warp previous-frame features using camera/object
   MVs, reject invalid history with linear depth + occlusion mask, blend
   current shading and warped history, then apply 2x PixelShuffle. Output a
   full-resolution image and hidden FP16 state. The golden reference must be
   deterministic in NumPy (matching the current `golden_ref.py` pattern) for
   TT-NN parity.
2. **Frame-generation reference:** synthesize intermediate frame(s) from two
   shaded frames plus camera/object MVs, depth, occlusion and UI/reactive masks.
   Keep UI-mask pixels composited from the source frame; reject disoccluded
   history. Budget <=3.0 ms/generated frame for the dense 4K target; store the
   FFN/MAC count in the manifest and gate it against the 3.0 ms budget.

Quality gates (compared with engine ground truth, and TT-NN vs golden):

| Metric | Gate target |
|---|---:|
| RGB PCC / PSNR vs golden | >=0.992 / >=36 dB (existing baseline) |
| Zero-light mean luminance | <=1e-4 |
| SR temporal flicker energy vs ground truth | report and bound by scene baseline; no regression >2x |
| Disocclusion/ghosting error on masked regions | report per scene; reject if warp ghosting exceeds current history-free baseline |
| UI/transparent mask preservation | 0 UI-mask pixels altered by temporal warp |
| Frame-generation temporal PSNR/PCC | measured per scene; baseline gate documented before TT-NN port |
| Latency (source-to-display ring) | report median/1%/0.1% low; for MFG x4 include base-frame latency and generated-frame pacing |

## Ttsim and P150 execution plan

1. **Offline ttsim campaign:** run 60-frame burst shards through
   `scripts/run_ttsim.sh --render-only --render-sampling burst
   --render-shard-count 4 --render-shard-index N` and merge reports with
   `sim/build_game_render_artifacts.py`; compare real engine G-Buffer output
   against the existing proxy traces.
2. **Temporal clips:** also render a contiguous 60-frame (1 s) segment from the
   real engine at 3840x2160 comparison resolution; run frame-generation
   comparisons and inspect Ghosting/Flicker/UI in the generated 60fps clips.
3. **P150 hardware/cloud:** profile the real P150 with Tracy /
   `tools/tracy/profile_this.py` and `tt_llk_perf` hardware counters
   (`fpu`, `pack`, `l1_*`); record host G-Buffer time, DMA-BUF ring time,
   matmul/SR/FG stage times and 4K display timestamps. Do not use ttsim
   cycle counters or wall time as P150 FPS.
4. **RTX 5070 comparison:** run the same scene/settings on RTX 5070 for
   native 4K, DLSS Quality/Performance and MFG x4, recording 1% lows and
   latency. Acceptance: 4K native >=60 FPS, 2x SR class >=100 FPS, MFG x4
   >=154 FPS at host base >=41 FPS, subject to measured quality/latency.

## Sources

* [SuperTuxKart source repository](https://github.com/supertuxkart/stk-code)
* [Xiao et al., Neural Supersampling for Real-Time Rendering (SIGGRAPH 2020)](https://dl.acm.org/doi/10.1145/3386569.3392376)
* [Li et al., Neural Super-Resolution for Real-time Rendering with Radiance Demodulation (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_Neural_Super-Resolution_for_Real-time_Rendering_with_Radiance_Demodulation_CVPR_2024_paper.pdf)
* [Efficient neural supersampling on a novel gaming dataset (2023)](https://arxiv.org/abs/2308.01483)
* [NVIDIA DLSS 4 research overview](https://research.nvidia.com/labs/adlr/DLSS4/)
* [Tenstorrent Profiling TT-NN Operations](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/profiling_ttnn_operations.html)
* [TechPowerUp RTX 5070 FE DLSS 4 benchmarks](https://www.techpowerup.com/review/nvidia-geforce-rtx-5070-founders-edition/39.html)
