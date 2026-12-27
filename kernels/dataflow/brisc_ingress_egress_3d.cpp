// TT-Metal BRISC ingress/egress kernel for the tt-hyrender 3D 48 B/px path.
//
// This is an integration source for the Tensix BRISC thread. It is kept out of
// the default host CMake build because the repository is also verified on
// machines without a TT-Metal SDK. The host must configure the circular
// buffers with the exact byte capacities for the 3D-game Full120 L1
// repartition:
//   c_0  raw 48-byte 3D input sticks (32 B shading + 16 B motion/mask),
//        two 32-row strip pages. For the Full120 192x96 core (core_w=192,
//        strip_h=32), one strip is 192 * 32 * 48 = 294,912 B and the two-page
//        c0 48 B/px double strip is 576.0 KiB (589,824 B). The complete
//        Full120 3D-game CB layout is 1,496.25 KiB (1,532,160 B) under the
//        1,536 KiB P150 L1 capacity, leaving 39.75 KiB headroom.
//   c_1  64 x 64 FP16 material latent LUT, loaded once
//   c_24 packed R11G11B10 2x RGB output strip
//   c_25 FP16x8 next-frame hidden strip
//
// Runtime arguments (all uint32_t pairs for 64-bit device addresses):
//   0  c_0 input CB id
//   1  c_1 material LUT CB id
//   2  c_24 RGB output CB id
//   3  c_25 hidden output CB id
//   4  core_x
//   5  core_y
//   6  grid_x
//   7  grid_y
//   8  core_w                 (multiple of 32; 192 on Full120)
//   9  core_h                 (multiple of 32; 64, 96 or 128)
//   10 strip_h               (32)
//   11 number_of_strips      (core_h / strip_h)
//   12 input_width
//   13 input_height
//   14 output_width           (2 * grid_x * core_w)
//   15 input_addr_lo         (retained at the 32B-kernel offset for runtime-arg
//                             layout compatibility; the 3D path reads the
//                             interleaved 48-byte buffer at args 23/24)
//   16 input_addr_hi
//   17 material_lut_addr_lo  (64*64 FP16 material latent table)
//   18 material_lut_addr_hi
//   19 rgb_addr_lo            (device address of 2x R11G11B10 output)
//   20 rgb_addr_hi
//   21 hidden_addr_lo         (device address of next-frame FP16x8 hidden)
//   22 hidden_addr_hi
//   23 input_48b_addr_lo      (device address of row-major 48-byte 3D input:
//                             32 B shading stick + 16 B motion/visibility/UI
//                             mask stick, packed contiguously per pixel)
//   24 input_48b_addr_hi
//
// The BRISC thread owns the 48 B/px c_0 ingress, one-time c_1 loading, and
// c_24/c_25 egress. c_16/c_17 tile ownership belongs to the TRISC pipeline; the
// 3x3 tap addresses are derived from the 64-byte c_8 halo sticks by the compute
// side without duplicating an im2col tensor. Every DRAM transfer is a multiple
// of 32 bytes; every local c_0 row in the 3D path is a multiple of 48 bytes and
// is 64-byte aligned because core_w is validated as a multiple of 32.

#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t kGBufferStickBytes = 32u;
constexpr uint32_t kMotionAuxStickBytes = 16u;
constexpr uint32_t kInputBytesPerInputPixel3DGame = 48u;
static_assert(kGBufferStickBytes + kMotionAuxStickBytes ==
                  kInputBytesPerInputPixel3DGame &&
              kInputBytesPerInputPixel3DGame == 48u,
              "3D-game input contract must be 48 B/px");
constexpr uint32_t kHiddenBytesPerPixel = 16u;
constexpr uint32_t kOutputBytesPerPixel = 4u;
constexpr uint32_t kMaterialLutBytes = 64u * 64u * 2u;

[[nodiscard]] inline uint64_t join_device_addr(uint32_t lo, uint32_t hi) {
    return (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
}

inline void dma_read_or_trap(uint64_t src, uint32_t dst_l1, uint32_t bytes) {
    if (bytes == 0u) {
        return;
    }
    noc_async_read(src, dst_l1, bytes);
}

inline void dma_write_or_trap(uint32_t src_l1, uint64_t dst, uint32_t bytes) {
    if (bytes == 0u) {
        return;
    }
    noc_async_write(src_l1, dst, bytes);
}

// Load the 8 KiB active material latent table once at frame start. The
// producer keeps it L1-resident for all strips of the frame.
void load_material_lut(uint32_t cb_lut, uint64_t lut_addr) {
    cb_reserve_back(cb_lut, 1u);
    const uint32_t l1_dst = get_write_ptr(cb_lut);
    dma_read_or_trap(lut_addr, l1_dst, kMaterialLutBytes);
    noc_async_read_barrier();
    cb_push_back(cb_lut, 1u);
}

// Stage one core_w x strip_h shard of contiguous 48-byte 3D input sticks
// (32 B shading + 16 B motion/mask) from the row-major host buffer into c_0.
// Each local row is a contiguous core_w*48-byte DMA at a 48-byte-per-pixel
// global stride, and the two c_0 pages implement the 48 B/px strip double
// buffer from the Full120 L1 budget (589,824 B for the 192x96 Full120 core).
void stage_input_strip_3d(uint32_t cb_in,
                          uint64_t input_48b_base,
                          uint32_t input_width,
                          uint32_t core_x,
                          uint32_t core_y,
                          uint32_t core_w,
                          uint32_t core_h,
                          uint32_t strip_h,
                          uint32_t strip_index) {
    const uint32_t row_bytes = core_w * kInputBytesPerInputPixel3DGame;
    const uint64_t global_row_pitch =
        static_cast<uint64_t>(input_width) * kInputBytesPerInputPixel3DGame;
    const uint32_t base_row = core_y * core_h + strip_index * strip_h;
    const uint32_t base_col = core_x * core_w;

    cb_reserve_back(cb_in, 1u);
    const uint32_t l1_base = get_write_ptr(cb_in);
    for (uint32_t row = 0; row < strip_h; ++row) {
        const uint64_t src = input_48b_base +
                             static_cast<uint64_t>(base_row + row) * global_row_pitch +
                             static_cast<uint64_t>(base_col) * kInputBytesPerInputPixel3DGame;
        dma_read_or_trap(src, l1_base + row * row_bytes, row_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_in, 1u);
}

// Drain one 2x RGB output strip from c_24. The local row is 2*core_w words;
// global rows use the full 2x output pitch, so one DMA is issued per row.
void drain_rgb_strip(uint32_t cb_out_rgb,
                     uint64_t rgb_base,
                     uint32_t output_width,
                     uint32_t core_x,
                     uint32_t core_y,
                     uint32_t core_w,
                     uint32_t core_h,
                     uint32_t strip_h,
                     uint32_t strip_index) {
    const uint32_t local_row_bytes = 2u * core_w * kOutputBytesPerPixel;
    const uint32_t base_out_row = 2u * (core_y * core_h + strip_index * strip_h);
    const uint32_t base_out_col = 2u * core_x * core_w;

    cb_wait_front(cb_out_rgb, 1u);
    const uint32_t l1_base = get_read_ptr(cb_out_rgb);
    for (uint32_t row = 0; row < 2u * strip_h; ++row) {
        const uint64_t dst = rgb_base +
                             (static_cast<uint64_t>(base_out_row + row) * output_width + base_out_col) *
                                 kOutputBytesPerPixel;
        dma_write_or_trap(l1_base + row * local_row_bytes, dst, local_row_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out_rgb, 1u);
}

// Drain one FP16x8 next-frame hidden strip from c_25. Hidden egress remains
// the 16 B/px stream shared with the existing 2D kernel.
void drain_hidden_strip(uint32_t cb_out_hidden,
                        uint64_t hidden_base,
                        uint32_t input_width,
                        uint32_t core_x,
                        uint32_t core_y,
                        uint32_t core_w,
                        uint32_t core_h,
                        uint32_t strip_h,
                        uint32_t strip_index) {
    const uint32_t local_row_bytes = core_w * kHiddenBytesPerPixel;
    const uint64_t global_row_pitch = static_cast<uint64_t>(input_width) * kHiddenBytesPerPixel;
    const uint32_t base_row = core_y * core_h + strip_index * strip_h;
    const uint32_t base_col = core_x * core_w;

    cb_wait_front(cb_out_hidden, 1u);
    const uint32_t l1_base = get_read_ptr(cb_out_hidden);
    for (uint32_t row = 0; row < strip_h; ++row) {
        const uint64_t dst = hidden_base +
                             static_cast<uint64_t>(base_row + row) * global_row_pitch +
                             static_cast<uint64_t>(base_col) * kHiddenBytesPerPixel;
        dma_write_or_trap(l1_base + row * local_row_bytes, dst, local_row_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out_hidden, 1u);
}

} // namespace

void kernel_main() {
    const uint32_t cb_in = get_arg_val<uint32_t>(0);
    const uint32_t cb_lut = get_arg_val<uint32_t>(1);
    const uint32_t cb_out_rgb = get_arg_val<uint32_t>(2);
    const uint32_t cb_out_hidden = get_arg_val<uint32_t>(3);
    const uint32_t core_x = get_arg_val<uint32_t>(4);
    const uint32_t core_y = get_arg_val<uint32_t>(5);
    const uint32_t core_w = get_arg_val<uint32_t>(8);
    const uint32_t core_h = get_arg_val<uint32_t>(9);
    const uint32_t strip_h = get_arg_val<uint32_t>(10);
    const uint32_t number_of_strips = get_arg_val<uint32_t>(11);
    const uint32_t input_width = get_arg_val<uint32_t>(12);
    const uint32_t output_width = get_arg_val<uint32_t>(14);
    // Args 15/16 (the legacy 32B input address) remain in the runtime-arg
    // layout but are unused in the 3D path; the interleaved 48-byte stream is
    // supplied at args 23/24.
    const uint64_t material_lut_base = join_device_addr(get_arg_val<uint32_t>(17), get_arg_val<uint32_t>(18));
    const uint64_t rgb_base = join_device_addr(get_arg_val<uint32_t>(19), get_arg_val<uint32_t>(20));
    const uint64_t hidden_base = join_device_addr(get_arg_val<uint32_t>(21), get_arg_val<uint32_t>(22));
    const uint64_t input_48b_base =
        join_device_addr(get_arg_val<uint32_t>(23), get_arg_val<uint32_t>(24));

    // Alignment invariants mirrored from Gate G0. A production host fills
    // every core row with a multiple of 64 bytes; c_0/c_24/c_25 base pointers
    // are 64-byte aligned by CreateCircularBuffer. Zero strips returns before
    // any DMA so the JIT smoke can compile and return on ttsim.
    if (number_of_strips == 0u || core_w == 0u || strip_h == 0u ||
        (core_w % 32u) != 0u || (strip_h != 32u) || (strip_h % 32u) != 0u ||
        (number_of_strips * strip_h != core_h)) {
        return;
    }

    load_material_lut(cb_lut, material_lut_base);
    for (uint32_t strip = 0; strip < number_of_strips; ++strip) {
        stage_input_strip_3d(cb_in, input_48b_base, input_width, core_x, core_y,
                             core_w, core_h, strip_h, strip);
        // The TRISC/NoC pipeline produces c_24 and c_25 after consuming c_0.
        // Waiting on the output CBs provides the per-strip reuse boundary for
        // the two c_0 pages and keeps IRQ/DMA ordering deterministic.
        drain_rgb_strip(cb_out_rgb, rgb_base, output_width, core_x, core_y,
                        core_w, core_h, strip_h, strip);
        drain_hidden_strip(cb_out_hidden, hidden_base, input_width, core_x, core_y,
                           core_w, core_h, strip_h, strip);
    }
}
