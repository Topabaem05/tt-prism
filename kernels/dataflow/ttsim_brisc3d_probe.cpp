// Nonzero-strip ttsim functional probe for the tt-hyrender 48 B/px BRISC path.
//
// Runs on BRISC (DataMovementProcessor::RISCV_0) over a 2x2 grid. Each core
// reads its core_w x strip_h x 48-byte shard from the row-major DRAM input
// buffer into c_0 with one 1536-byte DMA per row, waits for the read barrier,
// then writes the same rows back to the DRAM output buffer. The c_0 circular
// buffer is configured by the host as a 98,304-byte double strip with 64-byte
// pages; one strip occupies 49,152 bytes (768 pages).
//
// Runtime arguments:
//   0  c_0 CB id
//   1  core_x
//   2  core_y
//   3  grid_x
//   4  grid_y
//   5  core_w                 (32)
//   6  core_h                 (32)
//   7  strip_h                (32)
//   8  number_of_strips       (1; nonzero)
//   9  input_width            (64)
//   10 input_height           (64)
//   11 input DRAM base addr   (InterleavedAddrGen base, 32-bit device address)
//   12 output DRAM base addr  (InterleavedAddrGen base, 32-bit device address)

#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t kBytesPerPixel = 48u;
constexpr uint32_t kStripRows = 32u;
constexpr uint32_t kRowBytes = 32u * kBytesPerPixel;          // 1536 B
constexpr uint32_t kStripBytes = kStripRows * kRowBytes;      // 49152 B
constexpr uint32_t kRedundantStripBytes = 2u * kStripBytes;   // 98304 B
constexpr uint32_t kCBPageSize = 64u;
constexpr uint32_t kPagesPerStrip = kStripBytes / kCBPageSize; // 768

static_assert(kRowBytes == 1536u, "32 pixels * 48 B/px must be a 1536-byte row");
static_assert(kStripBytes == 49152u, "32 rows * 1536 B must be 49152 bytes");
static_assert(kRedundantStripBytes == 98304u,
              "double strip c_0 must be 98304 bytes");
static_assert((kStripBytes % kCBPageSize) == 0u,
              "strip bytes must be an integer number of 64-byte CB pages");
static_assert((kRowBytes % kCBPageSize) == 0u,
              "local row stride must be 64-byte aligned");
static_assert((kBytesPerPixel % 16u) == 0u,
              "48-byte pixels keep every 16-byte NoC transaction aligned");

inline uint64_t row_page_noc_addr(const InterleavedAddrGen<true>& gen,
                                  uint32_t page_id) {
    // The host gives the DRAM buffer a 1536-byte page size, so each 32-pixel
    // half-row is one DRAM page and consecutive pages follow row-major order.
    return gen.get_noc_addr(page_id, 0u);
}

} // namespace

void kernel_main() {
    const uint32_t cb_in = get_arg_val<uint32_t>(0);
    const uint32_t core_x = get_arg_val<uint32_t>(1);
    const uint32_t core_y = get_arg_val<uint32_t>(2);
    const uint32_t grid_x = get_arg_val<uint32_t>(3);
    const uint32_t grid_y = get_arg_val<uint32_t>(4);
    const uint32_t core_w = get_arg_val<uint32_t>(5);
    const uint32_t core_h = get_arg_val<uint32_t>(6);
    const uint32_t strip_h = get_arg_val<uint32_t>(7);
    const uint32_t number_of_strips = get_arg_val<uint32_t>(8);
    const uint32_t input_width = get_arg_val<uint32_t>(9);
    const uint32_t input_height = get_arg_val<uint32_t>(10);
    const uint32_t input_dram_addr = get_arg_val<uint32_t>(11);
    const uint32_t output_dram_addr = get_arg_val<uint32_t>(12);

    // Keep the probe nonzero-strip and reject a geometry that cannot describe
    // the exact 48-byte row-major 64x64 / 2x2 input contract.
    if (number_of_strips == 0u || core_w != 32u || strip_h != kStripRows ||
        core_h != number_of_strips * strip_h ||
        input_width != grid_x * core_w || input_height != grid_y * core_h ||
        core_x >= grid_x || core_y >= grid_y) {
        return;
    }

    const InterleavedAddrGen<true> input_gen = {
        .bank_base_address = input_dram_addr,
        .page_size = kRowBytes,
    };
    const InterleavedAddrGen<true> output_gen = {
        .bank_base_address = output_dram_addr,
        .page_size = kRowBytes,
    };

    // Number of 1536-byte half-row pages across one global input row. For the
    // host geometry this is 64 / 32 == 2, matching the 2-column core grid.
    const uint32_t page_columns = input_width / core_w;

    for (uint32_t strip = 0u; strip < number_of_strips; ++strip) {
        cb_reserve_back(cb_in, kPagesPerStrip);
        const uint32_t l1_base = get_write_ptr(cb_in);

        const uint32_t base_row = core_y * core_h + strip * strip_h;

        // Exact 48 B/px row-major shard: each core reads 32 contiguous
        // 1536-byte rows from pages (global_row * page_columns + core_x).
        for (uint32_t row = 0u; row < strip_h; ++row) {
            const uint32_t global_row = base_row + row;
            const uint32_t page_id = global_row * page_columns + core_x;
            const uint64_t src = row_page_noc_addr(input_gen, page_id);
            noc_async_read(src, l1_base + row * kRowBytes, kRowBytes);
        }

        // All 32 row reads must land in c_0 before that same L1 data is used
        // as the source of the egress writes.
        noc_async_read_barrier();

        for (uint32_t row = 0u; row < strip_h; ++row) {
            const uint32_t global_row = base_row + row;
            const uint32_t page_id = global_row * page_columns + core_x;
            const uint64_t dst = row_page_noc_addr(output_gen, page_id);
            noc_async_write(l1_base + row * kRowBytes, dst, kRowBytes);
        }

        noc_async_write_barrier();
        cb_push_back(cb_in, kPagesPerStrip);
    }
}
