# tt-hyrender implementation contract

This file is the single interface authority for the implementation tasks. It
resolves ambiguities in the two pasted design notes so that independently
written modules link together and the G0/G1/G2 gates are reproducible on a
machine with no Tenstorrent card or TT-Metal SDK.

## 1. Scope and backend policy

`hyrender` exposes one host API. The default build always contains the portable
C++20 `Reference` backend, which models the documented data contracts, L1
layout, strip-mined neural shading, 2x pixel shuffle, energy clamp, and packed
output. `ExecutionBackend::TT_Metal` is a reserved backend slot for a linked
TT-Metal implementation and throws `std::runtime_error` in this host-only
snapshot. There must be no `#ifdef SIM` or emulator-detection
branches in host or device code. Platform feature guards (`__linux__`, Vulkan)
are allowed in the host interop bridge.

TT-Metal kernel files under `kernels/` are maintained as integration sources.
They are not compiled by default CMake configuration because this environment
does not contain the Tensix RISC-V compiler or headers. The default gates test
the portable architectural model; `configs/sim_env.sh` and the kernel sources
provide the matching tt-emule/ttsim path when the SDK is available.

## 2. Canonical data contracts

Header: `include/hyrender/gbuffer_contract.hpp`

```cpp
namespace hyrender {
inline constexpr uint32_t kGBufferStickBytes = 32;
inline constexpr uint32_t kHiddenChannels = 8;
inline constexpr uint32_t kHiddenBytes = 16;
inline constexpr uint32_t kUpscaleFactor = 2;
inline constexpr uint32_t kOutputWordsPerInputPixel = 4;
inline constexpr uint32_t kOutputBytesPerInputPixel = 16;
inline constexpr uint32_t kMotionAuxStickBytes = 16;
inline constexpr uint32_t kInputBytesPerInputPixel3DGame = 48;

struct alignas(32) PackedPixelStick {
    uint16_t oct_normal_xy[2];             // bytes 0x00..0x03
    uint16_t log_depth;                    // bytes 0x04..0x05
    uint16_t roughness_edge_prior;         // bytes 0x06..0x07
    uint16_t mat_id;                       // bytes 0x08..0x09
    uint16_t uv_packed;                    // bytes 0x0a..0x0b
    uint16_t light_dir_env_code[2];        // bytes 0x0c..0x0f
    uint16_t warped_prev_hidden[8];        // bytes 0x10..0x1f
};
struct alignas(16) OutputStick2x { uint32_t rgb[4]; }; // TL, TR, BL, BR
struct alignas(16) HiddenStick { uint16_t values[8]; };
struct alignas(16) MotionAuxStick {               // 16 B/px 3D-game auxiliary
    uint16_t camera_mv[2];                       // bytes 0x00..0x03 FP16x2
    uint16_t object_mv[2];                       // bytes 0x04..0x07 FP16x2
    uint16_t linear_depth;                       // bytes 0x08..0x09
    uint16_t occlusion_mask;                     // bytes 0x0a..0x0b
    uint16_t ui_mask;                            // bytes 0x0c..0x0d
    uint16_t reactive_disocclusion_mask;         // bytes 0x0e..0x0f
};

uint16_t float_to_half_bits(float value);
float half_bits_to_float(uint16_t bits);
uint32_t pack_r11g11b10(float r, float g, float b);
void unpack_r11g11b10(uint32_t packed, float& r, float& g, float& b);
} // namespace hyrender
```

`PackedPixelStick`, `OutputStick2x`, `HiddenStick`, and `MotionAuxStick` sizes
are fixed by `static_assert` to 32, 16, 16, and 16 bytes. The 3D-game input
contract pairs the 32 B shading stick with this 16 B motion/visibility/UI-mask
stick, giving 48 B per input pixel; mask bit semantics are exposed as
`kOcclusionMask*`, `kUiMask*`, and `kReactiveDisocclusionMask*` constants. Half
conversion is IEEE-754 binary16
(round to nearest even, finite inputs; infinities/NaNs sanitize to saturated
finite values). R11G11B10 is unsigned: R bits 0..10, G bits 11..21, B bits
22..31; each has a 5-bit exponent with bias 15; R/G have 6 mantissa bits and B
has 5. Negative components clamp to zero; large finite inputs clamp to the
format maximum. The helper functions are inline in the header so host code has
no extra dependency.

## 3. L1 memory map

Header: `include/hyrender/l1_memory_map.hpp`

The legacy maximum profile uses 1,257.75 KiB of circular buffers, under the
1,260 KiB gate and the 1,464 KiB Wormhole L1. The `c_8` halo buffer is a single striped
buffer (344.25 KiB), and `c_0` is a two-strip input buffer (320 KiB); this is
the single-buffer variant called out in the SDD note.

```cpp
namespace hyrender {
inline constexpr uint32_t kWormholeL1Bytes = 1464u * 1024u;
inline constexpr uint32_t kBlackholeL1Bytes = 1536u * 1024u;
inline constexpr uint32_t kL1CbBudgetBytes = 1260u * 1024u;
inline constexpr uint32_t kBfp8TileBytes = 1088u;

enum class CBIndex : uint32_t { c0 = 0, c1 = 1, c2 = 2, c8 = 8,
                                 c16 = 16, c17 = 17, c24 = 24, c25 = 25 };
enum class SemaphoreId : uint32_t { north = 0, south = 1, east = 2, west = 3 };

struct CircularBufferSpec {
    CBIndex index;
    const char* name;
    uint32_t bytes;
    uint32_t noc_alignment;
};

struct L1MemoryMap {
    uint32_t grid_x, grid_y, core_w, core_h, strip_h, num_conv_layers;
    std::array<CircularBufferSpec, 8> buffers;
    std::array<uint64_t, 8> offsets;
    uint32_t total_cb_bytes;
    uint32_t semaphore_bytes;
};

L1MemoryMap make_l1_memory_map(uint32_t grid_x, uint32_t grid_y,
                              uint32_t core_w, uint32_t core_h,
                              uint32_t strip_h = 32,
                              uint32_t num_conv_layers = 6);
struct LayoutValidation {
    bool ok = false;
    uint32_t total_bytes = 0;
    uint32_t budget_bytes = 0;
    std::vector<std::string> errors;
};
LayoutValidation validate_l1_layout(const L1MemoryMap& map);
bool is_noc_aligned(uint64_t offset, uint32_t alignment = 32);
} // namespace hyrender
```

Circular buffer sizes, in the fixed array order `c0,c1,c2,c8,c16,c17,c24,c25`:

| CB | Formula | BlackholeP150 / WormholeN150 | SimMicro |
|---|---|---:|---:|
| c0 | `core_w * strip_h * 32 * 2` | 327,680 B (320 KiB) | 131,072 B (128 KiB) |
| c1 | `64 * 64 * 2` | 8,192 B (8 KiB) | 8,192 B |
| c2 | `280 * 1088` | 304,640 B (297.5 KiB) | 304,640 B |
| c8 | `(core_w + 2) * (strip_h + 2) * 64` | 352,512 B (344.25 KiB) | 143,616 B (140.25 KiB) |
| c16 | `32 * 2048` | 65,536 B (64 KiB) | 65,536 B |
| c17 | `32 * 2048` | 65,536 B (64 KiB) | 65,536 B |
| c24 | `core_w * strip_h * 4 * 4` | 81,920 B (80 KiB) | 32,768 B (32 KiB) |
| c25 | `core_w * strip_h * 16` | 81,920 B (80 KiB) | 32,768 B (32 KiB) |

For both full profiles the sum is 1,287,936 B = 1,257.75 KiB. For SimMicro it
is 784,128 B = 765.75 KiB. `semaphore_bytes = 4 * sizeof(uint32_t) = 16` and is
reported separately from the CB budget. Every base offset is 64-byte aligned.
Validation enforces: `core_w % 32 == 0`, `strip_h % 32 == 0`, `core_h > 0`,
`grid_x > 0`, `grid_y > 0`, every CB size and base offset aligned to 64 B, and
`total_cb_bytes <= kL1CbBudgetBytes <= kWormholeL1Bytes`.

## 4. Weight packer

Header: `include/hyrender/weight_packer.hpp`

```cpp
namespace hyrender {
inline constexpr uint32_t kBfp8TileSide = 32;
inline constexpr uint32_t kBfp8TileElements = 1024;
inline constexpr uint32_t kBfp8BlockElements = 16;
inline constexpr uint32_t kBfp8TileBytes = 1088;
inline constexpr uint32_t kReferenceModelTiles = 3;
inline constexpr uint32_t kReferenceModelWeightFloats = 3072;

std::vector<uint8_t> pack_bfp8_b_tiles(std::span<const float> weights,
                                      uint32_t tile_count);
std::vector<float> unpack_bfp8_b_tiles(std::span<const uint8_t> packed,
                                      uint32_t tile_count);
std::vector<float> make_reference_model_weights(); // 3072 floats
std::vector<uint8_t> pack_reference_model_weights();
double cosine_similarity(std::span<const float> a, std::span<const float> b);
} // namespace hyrender
```

Reference `BFP8_b` tile layout (1,088 bytes): 32x32 elements are split into 64
consecutive 16-element blocks. For each block, bytes 0..15 are signed 8-bit
mantissas and byte 16 is the shared biased exponent. Exponent 0 encodes an
all-zero block. Otherwise `e = int(E) - 127`, each mantissa `m` is signed
two's-complement `int8_t`, and `value = float(m) * 2^(e-7)`. Packing uses
`e = clamp(floor(log2(max_abs)) + 1, -126, 127)` so the block maximum maps into
the signed 8-bit range `[64,128)` without clipping, stores `E = e + 127`,
quantizes `round_to_nearest(x / 2^(e-7))` to `[-127,127]`, and emits
two's-complement bytes. Non-finite input is treated as zero. Tile bytes are
concatenated in tile order; each tile is exactly 1,088 bytes.

Reference model weights (3,072 floats) are deterministic integer-hash values:

```text
u(i) = (((i * 2654435761) mod 1000) / 1000.0) - 0.5
tile 0, index (o*16+i), o,i in [0,16):  (o==i ? 0.4 : 0) + 0.2*u(o*16+i)
tile 1+2, W_conv index ((oc*16+ic)*9+tap), oc<8,ic<16,tap<9:
                                             0.10*u(4096+index)
tile 2, offset 128 + (o*8+i), o<12,i<8:     (o%8==i ? 0.5 : 0) + 0.25*u(8192+o*8+i)
all remaining tile positions = 0
```

All products use 64-bit unsigned arithmetic and are reduced mod 1000. The
packer's round-trip cosine similarity on these weights must be >= 0.999.

## 5. Reference neural shading equation

For each input pixel, decode the 32-byte stick into 16 `float32` channels:

```text
x[0]=oct_normal_xy[0], x[1]=oct_normal_xy[1], x[2]=log_depth,
x[3]=roughness_edge_prior, x[4]=mat_id/65535, x[5]=uv_packed/65535,
x[6]=light_dir_env_code[0], x[7]=light_dir_env_code[1],
x[8..15]=warped_prev_hidden[0..7]
```

All FP16 fields are converted with IEEE-half semantics. The model uses the
three unpacked BFP8_b tiles above:

1. `proj[i] = SiLU(sum_j W_proj[i,j] * x[j])`, i in [0,16), with `SiLU(v) =
   v / (1 + exp(-v))`. SiLU is evaluated in float32 with a numerically stable
   implementation (negative branch avoids overflow).
2. For each pixel, `acc[oc] = sum_{tap=0..8} sum_{ic=0..15}
   W_conv[oc,ic,tap] * proj[y+dy, x+dx, ic]`, where `tap=3*dy'+dx'`, `dy=dy'-1`,
   `dx=dx'-1`. Global image borders use clamp-to-edge padding. `h[oc] =
   SiLU(acc[oc])`, oc in [0,8). The eight `h` values are the next-frame hidden
   output.
3. For each pixel, `o[oc] = sum_{ic=0..7} W_out[oc,ic] * h[ic]`, oc in [0,12).
   `light_mag = sqrt(light_x^2 + light_y^2)`, `gate = clamp(1.5*light_mag,
   0, 1)`. If `light_x == 0 && light_y == 0`, `gate = 0`. For subpixel `s` in
   0..3 (0=TL, 1=TR, 2=BL, 3=BR), `rgb[s][c] = clamp(o[3*s + c], 0, 1) *
   gate`, c in [0,3). This is both the pbnds+ energy clamp and zero-light gate.
4. PixelShuffle writes subpixel s to output coordinate
   `(2*y + (s>=2), 2*x + (s%2))`. R/G/B are packed into R11G11B10 words.

The reference engine computes the full image in fixed core order
`(cy, cx)`, with a local `(core_h+2) x (core_w+2)` padded halo and performs
the 3x3 accumulation only for local core pixels. Pixels belonging to adjacent
cores supply the halo; grid-exterior halos use clamp-to-edge. This keeps the
reference engine bit-pattern deterministic and matches the NoC Halo model.

## 6. Host engine API

Header: `include/hyrender/hyrender_engine.hpp`

```cpp
namespace hyrender {
struct RenderProfile {
    uint32_t grid_x, grid_y, core_w, core_h, strip_h, num_conv_layers;
};
enum class ExecutionBackend { Reference, TT_Metal };

RenderProfile profile_sim_micro();
RenderProfile profile_wormhole_n150();
RenderProfile profile_blackhole_p150();
RenderProfile profile_blackhole_p150_full120();

class HyRenderEngine {
public:
    explicit HyRenderEngine(const RenderProfile& profile, int device_id = 0,
                            ExecutionBackend backend = ExecutionBackend::Reference);
    ~HyRenderEngine();
    HyRenderEngine(HyRenderEngine&&) noexcept;
    HyRenderEngine& operator=(HyRenderEngine&&) noexcept;
    HyRenderEngine(const HyRenderEngine&) = delete;
    HyRenderEngine& operator=(const HyRenderEngine&) = delete;

    void upload_weights_bfp8(std::span<const uint8_t> packed_bfp8_tiles);
    void render_frame(std::span<const uint8_t> host_gbuffer_sticks_32b,
                      std::span<uint32_t> host_out_rgb_r11g11b10,
                      std::span<uint16_t> host_out_hidden_fp16);
    void render_frame_3d(std::span<const uint8_t> host_shade32,
                         std::span<const uint8_t> host_aux16,
                         std::span<uint32_t> host_out_rgb_r11g11b10,
                         std::span<uint16_t> host_out_hidden_fp16);
    [[nodiscard]] size_t total_l1_cb_bytes_per_core() const noexcept;
    [[nodiscard]] const RenderProfile& profile() const noexcept;
    [[nodiscard]] size_t required_input_bytes() const noexcept;
    [[nodiscard]] size_t required_aux_bytes() const noexcept;
    [[nodiscard]] size_t required_output_words() const noexcept;
    [[nodiscard]] size_t required_hidden_words() const noexcept;
    [[nodiscard]] uint64_t frames_rendered() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace hyrender
```

`upload_weights_bfp8` requires `3 * 1088` bytes. `render_frame` requires exact
sizes computed from `width = grid_x * core_w` and `height = grid_y * core_h`:
input `width*height*32` bytes, output `width*height*4` uint32 words (2x2 RGB
words per input pixel, 16 bytes per input pixel, arranged output-major row by
row), hidden `width*height*8`
uint16 words (row-major hidden stick order). Invalid sizes or a render before a
valid upload throw `std::invalid_argument`/`std::runtime_error`.
`render_frame_3d` additionally requires `required_aux_bytes() =
width*height*16` for `MotionAuxStick`; frame 0 seeds history, later frames
apply motion-warped temporal SR with 0.35 history weight, 2x RGB/1x hidden
warp, and occlusion/reactive/disocclusion/UI/out-of-bounds history rejection
(C++ gate `gate_g4_engine_temporal`).

Profiles:

| Profile | grid | core | input | upscaled output |
|---|---|---|---|---|
| SimMicro | 4x4 | 64x64 | 256x256 | 512x512 |
| WormholeN150 | 8x8 | 160x96 | 1280x768 | 2560x1536 |
| BlackholeP150 | 12x9 | 160x128 | 1920x1152 | 3840x2304 full (display crop 3840x2160) |
| BlackholeP150Full120 | 10x12 | 192x96 | 1920x1152 | 3840x2304 full (display crop 3840x2160) |

The legacy Blackhole grid is kept as specified (12x9, 160x128); the display
crop is metadata for presentation, while the engine and gates use the complete
2x grid output. A P150-specific target profile, `BlackholeP150Full120`, uses
10x12 =120 cores of 192x96 at the same 1920x1152 input and 3840x2304 output;
its circular buffers total 1,455,872 B =1,421.75 KiB, validated with a
profile-specific 1,500 KiB budget and 1,536 KiB P150 capacity. The original
1,260 KiB cross-profile gate remains the default validation path and rejects
the Full120 profile when called without explicit budget/capacity.

For the 48 B/px 3D-game path, `make_l1_memory_map_3d()` grows c0 to the
two-strip 48 B/px double buffer (589,824 B), shrinks c2 to 180 KiB
(184,320 B), and totals 1,532,160 B =1,496.25 KiB, leaving 39.75 KiB under
the 1,536 KiB P150 capacity. Its gate is `gate_g4_full120_3d`. The companion
BRISC kernel `kernels/dataflow/brisc_ingress_egress_3d.cpp` accepts contiguous
48 B/px row-major input (`input_48b_addr_lo/hi` at runtime args 23/24) and is
JIT-compiled by the ttsim BRISC 3D smoke.

## 7. NoC Halo model

Header: `include/hyrender/noc_halo_model.hpp`

```cpp
namespace hyrender {
struct HaloRunStats {
    uint32_t frames_completed = 0;
    uint32_t deadlock_timeouts = 0;
    uint64_t halo_messages = 0;
    uint64_t halo_bytes = 0;
    uint64_t semaphore_waits = 0;
    bool last_frame_completed = false;
};

class NoCHaloModel {
public:
    NoCHaloModel(uint32_t grid_x, uint32_t grid_y, uint32_t core_w,
                 uint32_t core_h, uint32_t channels = 1);
    bool run_frame(std::span<const float> input,
                   std::span<const float> weights_3x3,
                   std::span<float> output);
    [[nodiscard]] HaloRunStats stats() const noexcept;
    [[nodiscard]] const L1MemoryMap& memory_map() const noexcept;
    [[nodiscard]] uint32_t width() const noexcept;
    [[nodiscard]] uint32_t height() const noexcept;
    [[nodiscard]] uint64_t last_alignment_errors() const noexcept;
};
} // namespace hyrender
```

Input and output layouts are `[y][x][channel]` with `channels` channels.
`weights_3x3` layout is `[tap][ic][oc]` with tap-major 3x3, length
`9*channels*channels`. The model allocates each core's padded L1 strip
`(core_h+2)*(core_w+2)*channels*4` bytes, 64-byte aligns every row stride, and
performs the two-phase orthogonal sweep for every frame:

1. Horizontal exchange on NoC1: each core sends its left/right interior edge
   columns to the west/east neighbor's padding column; grid-border cores copy
   clamp-to-edge locally. Barrier, then increment neighbor `sem_west`/`sem_east`.
   `sem_east`/`sem_west` denote data arriving from the east/west neighbor
   (filling the local right/left pad); `sem_north`/`sem_south` denote data
   arriving from the north/south neighbor. `nrisc_noc_halo_sync.cpp` uses the
   same convention.
2. Wait for `sem_east` (if an east neighbor exists) and `sem_west` (if a west
   neighbor exists), consuming one count per frame.
3. Vertical exchange on NoC0: send the entire padded row `(core_w+2)*channels*
   4` bytes north/south; grid-border cores copy clamp-to-edge locally. Barrier,
   then increment neighbor `sem_south`/`sem_north`.
4. Wait for `sem_north` and `sem_south`. Run the 3x3 convolution for local
   pixels only and write the output. All semaphore counts return to zero before
   the next frame.

Each frame counts every inter-core transfer in `halo_messages`/`halo_bytes` and
each blocking decrement in `semaphore_waits`. A deterministic wait-for model
must leave no pending waits after phase 4; any pending wait increments
`deadlock_timeouts` and makes `run_frame` return false. Duplicate/missing
semaphore counts are also an error. `last_alignment_errors` must stay zero.

### Single-strip c8 working buffer and cyclic multi-strip schedule

The portable reference model above allocates one padded buffer covering the
whole core (`core_h+2` rows) for clarity. The device profile instead keeps one
strip-sized `c_8` buffer `(strip_h+2)*(core_w+2)*64` bytes and processes
`S = core_h / strip_h` strips per frame. Lockstep strip iteration (`s=0..S-1`)
cannot source an internal strip boundary without a second halo buffer: when
the south core is on strip `S-1`, its north neighbor still needs strip `S-2`'s
last row, not the south core's first row.

The implemented schedule removes that limit without changing the L1 budget.
Core row `cy` processes strip `(step + cy) % S` at each step, so adjacent core
rows differ in phase by one:

1. Horizontal NoC1 exchange covers rows `1..strip_h`, plus row `strip_h+1`
   when `s < S-1`. Row `strip_h+1` is prefetched from row 1 of the same core's
   next strip; row 0 is never exchanged horizontally in this main phase.
2. Vertical NoC0 exchange moves the full padded row only at shared core
   boundaries: `s == 0` publishes row 1 to the north neighbor's bottom pad and
   receives row `strip_h` into top pad; `s == S-1` publishes row `strip_h` to
   the south neighbor's top pad and receives row 1 into bottom pad. All sends
   precede semaphore waits, preserving the deadlock-free ordering.
3. After sampling/consuming strip `s`, if `s < S-1`, copy the complete padded
   row `strip_h` into row 0 for the next internal strip. At the top/bottom grid
   edges the corresponding boundary clamps to the adjacent interior row.
4. At the start of each frame, a core row whose first scheduled strip is
   `s0 > 0` seeds row 0 from the last row of its own strip `s0-1` in that frame
   and exchanges the two row-0 horizontal Halo cells. A global barrier separates
   this seed exchange from step 0 so the reusable horizontal semaphores cannot
   accumulate stale counts.

The shared protocol helpers in `kernels/dataflow/noc_halo_protocol.hpp`
implement this schedule. `sim/multistrip_halo_model.py` checks every padded cell
against the clamp-to-edge reference for `S=1..4`, and the real `ttsim` Halo
probe executes `S=2` on a 4x4 grid for 100 frames with the unchanged
784,128-byte SimMicro CB footprint.

## 8. IGBuffer producers and Vulkan interop

Header: `include/hyrender/igbuffer_producer.hpp` (and optional
`include/hyrender/vulkan_interop.hpp` for the bridge classes).

```cpp
struct FrameView {
    uint32_t width, height;
    uint64_t frame_index;
    std::span<const uint8_t> sticks_32b;
};
class IGBufferProducer {
public:
    virtual ~IGBufferProducer() = default;
    virtual FrameView produce(uint64_t frame_index) = 0;
};

class ReplayGBufferProducer final : public IGBufferProducer {
public:
    ReplayGBufferProducer(uint32_t width, uint32_t height,
                          std::filesystem::path bin_path);
    static ReplayGBufferProducer from_frames(
        uint32_t width, uint32_t height,
        std::vector<std::vector<uint8_t>> frames);
    FrameView produce(uint64_t frame_index) override;
    [[nodiscard]] uint32_t frame_count() const noexcept;
};

enum class InteropMode { HostPinned, DmaBufExternal };
class VulkanIGpuProducer final : public IGBufferProducer {
public:
    struct Config {
        uint32_t width, height;
        InteropMode mode = InteropMode::HostPinned;
        uint32_t ring_frames = 2;
    };
    using RenderCallback = std::function<std::size_t(
        uint64_t frame_index, uint8_t* pinned, std::size_t capacity)>;
    VulkanIGpuProducer(Config config, RenderCallback callback);
    FrameView produce(uint64_t frame_index) override;
    [[nodiscard]] void* host_pointer() const noexcept;
    [[nodiscard]] std::size_t host_buffer_bytes() const noexcept;
    [[nodiscard]] bool pinned() const noexcept;
    [[nodiscard]] InteropMode mode() const noexcept;
};
```

Replay `.bin` format: 24-byte little-endian header `{magic "HGBR", version=1,
width, height, frame_count, reserved=0}`, followed by `frame_count` frames of
`width*height*32` bytes. Frames wrap modulo `frame_count`. Malformed files
throw `std::runtime_error`. Raw frame directories and `.npz` can be converted
to this format with a Python helper; the native producer accepts `.bin`.

`HostPinnedBuffer` allocates 64-byte aligned memory and attempts `mlock` on
POSIX (failure is reported by `pinned()`, not fatal). `InteropMode::DmaBufExternal`
is supported on Linux by importing a DMA-BUF fd with `mmap`; on other
platforms constructing it throws a clear runtime error. `VulkanIGpuProducer`
allocates one pinned output buffer of `width*height*32` bytes and calls the
callback; callback returns the number of bytes written (or throws). The
produced `FrameView` always points at that 32-byte-aligned buffer. The
callback is the hook for the Vulkan render pass / host-visible external memory
path; no fake rasterizer is provided.

## 9. Golden Python contract

`golden_py/golden_ref.py` implements the same equations with NumPy float32 and
exposes:

```python
kReferenceModelTiles = 3
kTileBytes = 1088
def reference_model_weights() -> np.ndarray          # (3072,) float32
def pack_bfp8_b_tiles(weights: np.ndarray, tile_count: int) -> bytes
def unpack_bfp8_b_tiles(packed: bytes, tile_count: int) -> np.ndarray
def make_deterministic_input(width: int, height: int, frame: int = 0,
                             zero_light: bool = False) -> bytes
def shade_numpy(input_bytes: bytes, packed_weights: bytes) -> tuple[np.ndarray, np.ndarray]
def decode_r11g11b10(words: np.ndarray) -> np.ndarray
def pack_r11g11b10(rgb: np.ndarray) -> np.ndarray
def pcc(a: np.ndarray, b: np.ndarray) -> float
def psnr(a: np.ndarray, b: np.ndarray) -> float
```

Deterministic input: for each pixel `(y,x)` compute a 32-bit integer hash from
`x,y,frame`, map it to a deterministic sequence of signed values in roughly
`[-1,1]`; write normal xy, log depth, roughness, mat id/uv as uint16 fields,
nonzero light xy in [-1,1] (zero when `zero_light=True`), and eight previous
hidden FP16 values. All half fields are encoded with `np.float16` and stored
little-endian. `shade_numpy` returns `(rgb_float32 [2H,2W,3], hidden_float32
[H,W,8])` using the clamped equations above. Optional Torch helpers may be
provided when PyTorch is installed, but NumPy is the gate dependency.

`golden_py/model_reparam.py` implements PyTorch RepVGG branch merging
(3x3 + 1x1 + identity branches, compatible BatchNorm folding, padding 1) to a
single 3x3 Conv2d; import must not crash when torch is absent (raise an
informative error only when Torch functions are called).

## 10. Verification gates and local execution

* `test_g0_static_l1_layout`: all profiles satisfy <= 1,260 KiB and Wormhole;
  all CB bases, row strides, and stick offsets are 64-byte aligned; BFP8_b tile
  size is 1,088 bytes; reference weight cosine is >= 0.999; R11G11B10 and
  half helpers round-trip within their format limits; contract sizes hold.
* `test_g1_halo_deadlock`: SimMicro 4x4, 64x64 cores, 1 channel, BF16-rounded
  3x3 weights, 100 consecutive frames with changing input. Every frame matches
  monolithic clamp-to-edge convolution, max boundary error <= 1e-3, timeouts 0,
  semaphore waits complete, corner/edge/interior cores all execute messages.
* `test_g2_ttsim_numerical`: SimMicro full frame through `hyrender_cli` with
  packed weights, compared against `golden_ref.shade_numpy`: PCC >= 0.992,
  PSNR >= 36.0 dB, hidden finite and close, zero-light mean output luminance
  <= 1e-4. The gate records that local execution uses the portable reference
  backend; when TT-Metal/ttsim is available the same binary and test use
  `TT_METAL_SIMULATOR`, `TT_METAL_SLOW_DISPATCH_MODE=1`, and
  `TT_METAL_DISABLE_SFPLOADMACRO=1`.

Build and test commands:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
ctest --test-dir build --output-on-failure
```

`hyrender_cli --profile SimMicro --input frame.bin --weights weights.bfp8
--rgb-out rgb.bin --hidden-out hidden.bin` runs the reference engine on raw
files. `hyrender_pack_weights --input weights.f32 --output weights.bfp8
--tile-count 3` packs raw float32 tiles. `scripts/clean_build_cache.sh`
removes build trees and Python caches without touching source or `.venv`.
