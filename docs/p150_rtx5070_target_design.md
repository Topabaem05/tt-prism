# P150 near-RTX 5070-class target design

Date: 2026-12-27. Target: design the Blackhole P150 path of tt-hyrender toward
RTX 5070-class real-time neural game rendering performance, while keeping the
existing simulator and numerical gates intact.

This is a design and roofline plan, not a claim of measured P150 FPS. P150 is a
PCIe accelerator without a raster display pipeline; the hybrid architecture
still needs the host iGPU (or a GPU) for rasterizing the G-Buffer. "RTX 5070
class" here means **4K-class 3840x2304 (3840x2160 display crop) at 60 FPS for
the neural shading/upscaling pipeline**, with the host G-Buffer stage, PCIe
transfer and P150 compute overlapped. It does not mean that P150 replaces an
RTX 5070 for rasterization or ray tracing.

## Official hardware comparison

Sources: Tenstorrent [Blackhole PCIe Cards documentation](https://docs.tenstorrent.com/aibs/blackhole/index.html)
and [Blackhole p150 product page](https://tenstorrent.com/en/hardware/cards),
NVIDIA [GeForce RTX 5070 specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/)
and [RTX Blackwell architecture PDF](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf).

| Specification | Blackhole p150a | GeForce RTX 5070 | P150 / RTX 5070 |
|---|---:|---:|---:|
| Compute cores | 120 Tensix | 6144 CUDA + 192 Tensor | different model |
| Clock | up to 1.35 GHz | 2.51 GHz boost | - |
| Peak low-precision tensor | 664 TFLOPS BLOCKFP8 | ~247 TFLOPS FP8 dense (988 AI TOPS marketing/FP4-class) | ~2.7x on dense FP8 |
| FP32 / vector | not the primary tensor path | 30.9 TFLOPS | - |
| On-chip SRAM / cache | 180 MB SRAM | 6 MB L1 + 48 MB L2 | 3.3x capacity incl. L2 |
| Memory | 32 GB GDDR6, 512 GB/s | 12 GB GDDR7, 672 GB/s | capacity 2.67x, bandwidth 0.76x |
| Host interface | PCIe 5.0 x16, 4x QSFP-DD 800G | PCIe 5.0 x16 | P150 has 800G card mesh |
| Board power | 300 W | 250 W | 1.2x |
| Primary strength | BF8/BF16 tensor throughput, large on-chip SRAM/capacity | raster/RT, GDDR7 bandwidth, mature graphics stack | complementary |

Independent RTX 5070 4K raster game reviews put demanding titles roughly in the
41-78 FPS band (Cyberpunk 2077 41, Starfield 54, Dragon's Dogma 2 56, FFXIV 78;
GamersNexus, March 2025). A 60 FPS 4K hybrid target is therefore in the RTX 5070
performance class, while 1440p RTX 5070 results are mostly 72-172 FPS.

## Workload and roofline

The existing `BlackholeP150` profile is 12x9 = 108 active Tensix cores, each
160x128 input pixels, input 1920x1152, full output 3840x2304, display crop
3840x2160. Frame traffic is:

* 32 B/input px G-Buffer read = 70.78 MB
* 16 B/input px packed R11G11B10 RGB write = 35.39 MB
* 16 B/input px hidden state write = 35.39 MB
* total = 141,557,760 B = 135.0 MiB/frame (8.49 GB/s at 60 FPS)

`sim/p150_target_model.py` produces `artifacts/research/p150_rtx5070_target.json`.
Key results on the full 120-core P150 peak (664 TFLOPS BLOCKFP8):

| Model assumption | MAC/px | TFLOP/frame | P150 peak time | 60% util | 75% util | 80% util |
|---|---:|---:|---:|---:|---:|---:|
| Current compact reference | 1,504 | 0.00665 | 0.010 ms | 0.017 ms | 0.013 ms | 0.012 ms |
| Padded TT-NN reference | 11,264 | 0.0498 | 0.075 ms | 0.125 ms | 0.100 ms | 0.094 ms |
| SDD dense target budget | 500,000 | 2.212 | 3.331 ms | 5.552 ms | 4.441 ms | 4.164 ms |

Other stage estimates at the target profile:

* DRAM time for 135 MiB at 512 GB/s: **0.276 ms** (not bandwidth bound;
  8.49 GB/s at 60 FPS is ~1.7% of P150 sustained bandwidth).
* PCIe transfer: **2.831 ms** with the conservative 50 GB/s effective model;
  **1.106 ms** at the raw 128 GB/s PCIe 5.0 aggregate rate. Zero-copy/DMA-BUF
  and overlap are mandatory to keep this off the critical path.
* NoC Halo + I/O cycle estimate from the existing tt-npe model:
  105,702 cycles/frame = **0.078 ms** at P150's 1.35 GHz AI clock (108-core
  model; still negligible at 120 cores).
* Host G-Buffer reference: SuperTuxKart native full RGB measured 8.716 ms at
  1920x1200; pixel-scaled to 1920x1152 is **8.367 ms**. A G-Buffer-only host
  pass should be lower; the unscaled 8.716 ms is the current conservative bound.

For the pessimistic 0.5M-MAC/px dense model, the 75% utilization point gives
serial STK-host `8.716 + 2.831 + 4.441 + 0.078 = 16.067 ms`, just inside the
16.6 ms budget; the overlapped pipeline is gated by the 8.716 ms host stage
(theoretical ~114 FPS pipeline throughput). With a 4.5 ms compute-stage target,
P150 needs **>=74.0% BLOCKFP8 utilization**; with STK host and no overlap, serial
16.6 ms requires **>=66.1% utilization**. These are the concrete utilization
targets, not FPS claims from ttsim.

## Architecture design decisions

### 1. Reclaim all 120 Tensix cores (host profile implemented; device probe pending)

The current profile leaves 12 of 120 physical P150 cores outside the 12x9 render
grid. A uniform 120-tile alternative with the same 1920x1152 input and
3840x2304 output is **10 columns x 12 rows, core 192x96, strip height 32**:

* core_w=192 and core_h=96 are tile-aligned; input/output resolution is
  unchanged.
* estimated CB footprint: 1,455,872 B = **1,421.75 KiB/core** (c0 384 KiB,
  c8 412.25 KiB, c2 297.5 KiB, remaining 328 KiB); it fits P150's 1,536 KiB/core
  L1 with 114.25 KiB headroom.
* It exceeds the conservative 1,260 KiB cross-profile gate by 161.75 KiB, so
  the host now provides `profile_blackhole_p150_full120()` and CLI profile
  `BlackholeP150Full120` with profile-specific validation: budget 1,500 KiB,
  capacity 1,536 KiB. The legacy `validate_l1_layout(map)` call still rejects
  it under the 1,260 KiB cross-profile gate. Keep 12x9 as the baseline until a
  120-core ttsim probe and real P150 measurement are added.

The alternative heterogeneous 12x10 layout (8 rows of 128 + 2 rows of 64 =1152
height, same CB footprint as today) also uses 120 cores but requires
heterogeneous row scheduling; the uniform 10x12 design is simpler and
preferred if a P150-specific L1 budget is approved.

### 2. Make tensor utilization the first-class metric

Target the dense 0.5M-MAC/px model at **>=75% BLOCKFP8 utilization** on the
compute stage (<=4.44 ms/frame at 120 cores), with a 4.5 ms hard ceiling. Keep
the compact 1,504-MAC/px graph and padded TT-NN graph as correctness fixtures;
the compact graph is compute-free relative to the memory/host stages.

Use the current optimized graph as the starting point: static weights in L1,
K=160 conv matmul, fused SiLU, host clamp, 60-frame burst sampling. On P150:

* keep weights resident in L1/L2 as far as the 1,536 KiB/core budget allows;
  for the 0.5M dense model, shard weights across cores or stream the ~0.5 MB
  BFP8 model from GDDR6 (0.5 MB x 60 FPS = 30 MB/s, negligible bandwidth) while
  keeping intermediate activations on-chip;
* use `MatmulMultiCoreReuseMultiCastProgramConfig` with a 10x12/12x9 core grid,
  block/sub-block tile sizes tuned per M/K/N, fused activation and `fuse_batch`
  where shapes permit (official `ttnn.matmul` and program-config docs);
* tile M across the 120 cores so each core's output block and L1 accumulator
  fit, with double-buffered input strips and multicast reuse of weights;
* measure utilization with Tracy / `tools/tracy/profile_this.py` and
  `tt_llk_perf` hardware counters (`fpu`, `pack`, `l1_*`) — never with ttsim
  cycle counters, which are intentionally divergent.

### 3. Overlap the four pipeline stages

The projected stage times at target are: host G-Buffer 8.37-8.72 ms, PCIe
1.1-2.83 ms, P150 dense compute 4.44 ms at 75% utilization, NoC 0.08 ms. They
must be pipelined rather than serially summed:

1. Host iGPU writes frame N+1 G-Buffer into a pinned/DMA-BUF ring while P150
   processes frame N and DMA drains frame N-1 outputs.
2. Use Linux DMA-BUF / pinned zero-copy bridge instead of host memcpy; keep
   frame N input and outputs in double buffers.
3. Schedule strips with `s=(step+cy)%S` (S=3 for core_h=96) so horizontal and
   vertical Halo phases overlap with compute; the ttsim probe already proves the
   schedule for S<=2, and the model supports S=3/4.
4. Target the **max stage <= 10 ms** (pipeline throughput >=100 FPS theoretical)
   and **serial-with-STK-host <= 16.6 ms** at 75% utilization as the go/no-go
   envelope; if the dense model is not used, compact graph leaves the host
   stage as the only bottleneck.

### 4. Memory and capacity strategy

P150 has 180 MB SRAM and 32 GB GDDR6 versus RTX 5070's 48 MB L2 + 6 MB L1 and
12 GB GDDR7. Exploit that asymmetry:

* keep all small neural weights (reference 3,264 B; compact and dense models
  up to a few MB) in on-chip/L2 storage and shard larger weights across the
  NoC ring rather than replicating them per core;
* keep temporal hidden/previous-frame buffers resident in GDDR6/SRAM and avoid
  round-tripping them through the host;
* respect the 512 GB/s bandwidth ceiling: 135 MiB/frame at 60 FPS is only
  1.7% of bandwidth, but avoid extra full-frame DRAM copies (each adds 0.28 ms);
* use 32 GB capacity for multi-frame traces, 4K temporal history and larger
  neural shading models without violating the 12 GB RTX-class footprint.

### 5. Verification gates for the target

The target is accepted only when all of these pass on a real P150 (or a
representative cloud instance) and are reproducible in the repo:

| Gate | Target | Tool |
|---|---:|---|
| Numerical parity | PCC >=0.992, PSNR >=36 dB, hidden max <=5e-3, zero-light <=1e-4 | ttsim/TT-NN + golden, existing scripts |
| Dense compute stage | <=4.5 ms at 3840x2304-equivalent 1920x1152 input | Tracy/tt_llk_perf, P150 |
| BLOCKFP8 utilization | >=75% across active cores for dense 0.5M model | hardware perf counters |
| Overlapped pipeline | <=16.6 ms/frame, target <=10 ms | DMA-BUF ring + host/device timeline |
| NoC Halo | no deadlock over 100+ frames; <=0.2 ms/frame | ttsim probe + NPE / real device |
| L1 residency | <=1,500 KiB/core for P150-specific layout; <=1,536 KiB physical | static validator + device run |
| 4K class | 60 FPS sustained 4K-class crop target, 1% low >=50 FPS | captured frame timestamps |

Until real P150 measurements exist, the JSON model is the planning ceiling and
the existing `artifacts/perf/frame_budget.md` is the conservative serial budget;
ttsim gives functional/bit-exact proof only and must never be reported as P150
FPS.

The complete 3D-game extension (host raster G-Buffer, 48 B/px motion/UI-mask
stream, 2x neural SR and frame generation against RTX 5070 native/DLSS/MFG
benchmarks) is in `docs/p150_3d_game_target_design.md`.

## Collected sources

* [Tenstorrent Blackhole PCIe Cards documentation](https://docs.tenstorrent.com/aibs/blackhole/index.html)
* [Tenstorrent Blackhole p150 product page](https://tenstorrent.com/en/hardware/cards)
* [NVIDIA GeForce RTX 5070 Family specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/)
* [NVIDIA RTX Blackwell GPU Architecture PDF](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf)
* [Tenstorrent ttsim lesson](https://docs.tenstorrent.com/tt-vscode-toolkit/lessons/ttsim-twenty-and-ten/)
* [TT-NN matmul / program config docs](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.matmul.html)
* [Tenstorrent Profiling TT-NN Operations](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/profiling_ttnn_operations.html)
* [GamersNexus RTX 5070 FE review](https://gamersnexus.net/gpus/nvidia-selling-lies-rtx-5070-founders-edition-review-benchmarks)
* [Tom's Hardware RTX 5070 review](https://www.tomshardware.com/pc-components/gpus/nvidia-geforce-rtx-5070-review-founders-edition/4)
