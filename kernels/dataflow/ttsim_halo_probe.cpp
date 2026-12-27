// ttsim architecture probe: runs the production two-phase Halo protocol on a
// 4x4 SimMicro grid for multiple 32-row strips/frames, then exports eight
// corner/edge Halo samples per core per strip to DRAM for CPU verification.
//
// This kernel is used only by sim/ttsim_halo_verify.cpp. It uses the same
// noc_halo_protocol.hpp helpers as kernels/dataflow/nrisc_noc_halo_sync.cpp.
//
// Runtime args:
//   0 cb8, 1 core_w, 2 strip_h, 3 neighbor_mask (N=1,S=2,E=4,W=8),
//   4..11 east/west/north/south physical x,y,
//   12 sem_north_id, 13 sem_south_id, 14 sem_east_id, 15 sem_west_id,
//   16 barrier_arrive_id, 17 barrier_release_id,
//   18 core_index, 19 core_grid_x, 20 core_grid_y,
//   21 own_phys_x, 22 own_phys_y,
//   23 num_frames, 24 num_strips, 25 core_h, 26 grid_x, 27 grid_y,
//   28 total_width, 29 total_height,
//   30 output_dram_addr, 31 cb_scratch,
//   32..63 physical x,y pairs for all grid core indices (cy*grid_x+cx).

#include "api/dataflow/dataflow_api.h"
#include "noc_halo_protocol.hpp"

namespace {

constexpr uint32_t kStickBytes = 64u;
constexpr uint32_t kSampleWords = 8u;

[[nodiscard]] inline uint32_t pixel_value(uint32_t frame, uint32_t gx, uint32_t gy) {
    return (frame * 0x9E3779B1u) ^ (gy * 0x85EBCA6Bu) ^ (gx * 0xC2B2AE35u) ^ 0x12345678u;
}

inline void global_strip_barrier(uint32_t core_index,
                                 uint32_t grid_cores,
                                 uint32_t barrier_arrive_id,
                                 uint32_t barrier_release_id,
                                 uint32_t phys_args_start) {
    const uint32_t arrive_addr = static_cast<uint32_t>(get_semaphore(barrier_arrive_id));
    const uint32_t release_addr = static_cast<uint32_t>(get_semaphore(barrier_release_id));
    auto* arrive_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrive_addr);
    auto* release_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release_addr);
    const uint32_t leader_x = get_arg_val<uint32_t>(phys_args_start);
    const uint32_t leader_y = get_arg_val<uint32_t>(phys_args_start + 1u);

    noc_semaphore_inc(get_noc_addr(leader_x, leader_y, arrive_addr), 1u, 0u);
    noc_async_atomic_barrier(0u);

    if (core_index == 0u) {
        noc_semaphore_wait(arrive_ptr, grid_cores);
        noc_semaphore_set(arrive_ptr, 0u);
        noc_semaphore_set(release_ptr, 1u);
        for (uint32_t i = 1u; i < grid_cores; ++i) {
            const uint32_t x = get_arg_val<uint32_t>(phys_args_start + 2u * i);
            const uint32_t y = get_arg_val<uint32_t>(phys_args_start + 2u * i + 1u);
            noc_semaphore_inc(get_noc_addr(x, y, release_addr), 1u, 0u);
        }
        noc_async_atomic_barrier(0u);
    }

    noc_semaphore_wait(release_ptr, 1u);
    noc_semaphore_set(release_ptr, 0u);
    noc_async_atomic_barrier(0u);
}

} // namespace

void kernel_main() {
    const uint32_t cb8 = get_arg_val<uint32_t>(0);
    const uint32_t core_w = get_arg_val<uint32_t>(1);
    const uint32_t strip_h = get_arg_val<uint32_t>(2);
    const uint32_t neighbor_mask = get_arg_val<uint32_t>(3);
    const uint32_t east_x = get_arg_val<uint32_t>(4);
    const uint32_t east_y = get_arg_val<uint32_t>(5);
    const uint32_t west_x = get_arg_val<uint32_t>(6);
    const uint32_t west_y = get_arg_val<uint32_t>(7);
    const uint32_t north_x = get_arg_val<uint32_t>(8);
    const uint32_t north_y = get_arg_val<uint32_t>(9);
    const uint32_t south_x = get_arg_val<uint32_t>(10);
    const uint32_t south_y = get_arg_val<uint32_t>(11);
    const uint32_t sem_north_id = get_arg_val<uint32_t>(12);
    const uint32_t sem_south_id = get_arg_val<uint32_t>(13);
    const uint32_t sem_east_id = get_arg_val<uint32_t>(14);
    const uint32_t sem_west_id = get_arg_val<uint32_t>(15);
    const uint32_t barrier_arrive_id = get_arg_val<uint32_t>(16);
    const uint32_t barrier_release_id = get_arg_val<uint32_t>(17);
    const uint32_t core_index = get_arg_val<uint32_t>(18);
    const uint32_t core_gx = get_arg_val<uint32_t>(19);
    const uint32_t core_gy = get_arg_val<uint32_t>(20);
    const uint32_t num_frames = get_arg_val<uint32_t>(23);
    const uint32_t num_strips = get_arg_val<uint32_t>(24);
    const uint32_t core_h = get_arg_val<uint32_t>(25);
    const uint32_t grid_x = get_arg_val<uint32_t>(26);
    const uint32_t grid_y = get_arg_val<uint32_t>(27);
    const uint32_t total_width = get_arg_val<uint32_t>(28);
    const uint32_t total_height = get_arg_val<uint32_t>(29);
    const uint32_t output_dram_addr = get_arg_val<uint32_t>(30);
    const uint32_t cb_scratch = get_arg_val<uint32_t>(31);

    const bool has_north = (neighbor_mask & 0x1u) != 0u;
    const bool has_south = (neighbor_mask & 0x2u) != 0u;
    const bool has_east = (neighbor_mask & 0x4u) != 0u;
    const bool has_west = (neighbor_mask & 0x8u) != 0u;
    const uint32_t grid_cores = grid_x * grid_y;
    const uint32_t row_stride = (core_w + 2u) * kStickBytes;
    const uint32_t c8_bytes = (strip_h + 2u) * row_stride;

    // c8 is one striped halo buffer. Reserve all of its 64-byte pages once and
    // keep its base pointer for the whole probe.
    cb_reserve_back(cb8, c8_bytes / kStickBytes);
    const uint32_t l1_pad_base = get_write_ptr(cb8);

    cb_reserve_back(cb_scratch, 1u);
    const uint32_t scratch_base = get_write_ptr(cb_scratch);
    auto* scratch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_base);

    const InterleavedAddrGen<true> output_gen = {
        .bank_base_address = output_dram_addr,
        .page_size = kStickBytes,
    };

    const uint32_t sample_rows[kSampleWords] = {0u, 0u, strip_h + 1u, strip_h + 1u,
                                                0u, strip_h + 1u, strip_h / 2u, strip_h / 2u};
    const uint32_t sample_cols[kSampleWords] = {0u, core_w + 1u, 0u, core_w + 1u,
                                                core_w / 2u, core_w / 2u, 0u, core_w + 1u};

    for (uint32_t frame = 0u; frame < num_frames; ++frame) {
        for (uint32_t strip = 0u; strip < num_strips; ++strip) {
            // Populate the local interior (lane 0) for this strip. Halo cells
            // are filled only by the NoC protocol below.
            for (uint32_t row = 0u; row < strip_h; ++row) {
                const uint32_t gy = core_gy * core_h + strip * strip_h + row;
                const uint32_t local_row = l1_pad_base + (row + 1u) * row_stride;
                for (uint32_t col = 0u; col < core_w; ++col) {
                    const uint32_t gx = core_gx * core_w + col;
                    auto* cell = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        local_row + (col + 1u) * kStickBytes);
                    cell[0] = pixel_value(frame, gx, gy);
                }
            }
            __asm__ volatile("" ::: "memory");

            hyrender_noc::horizontal_halo_exchange(
                l1_pad_base, core_w, strip_h, has_east, has_west,
                east_x, east_y, west_x, west_y, sem_east_id, sem_west_id);
            hyrender_noc::vertical_halo_exchange(
                l1_pad_base, core_w, strip_h, has_north, has_south,
                north_x, north_y, south_x, south_y, sem_north_id, sem_south_id);

            // Export the eight bottom/top/left/right corner and edge samples.
            for (uint32_t i = 0u; i < kSampleWords; ++i) {
                const uint32_t addr = hyrender_noc::pad_row_addr(l1_pad_base, sample_rows[i], row_stride) +
                                      sample_cols[i] * kStickBytes;
                const auto* cell = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(addr);
                scratch[i] = cell[0];
            }
            __asm__ volatile("" ::: "memory");

            const uint32_t page_id = (frame * num_strips + strip) * grid_cores + core_index;
            const uint64_t dst = output_gen.get_noc_addr(page_id, 0u, 0u);
            noc_async_write(scratch_base, dst, kSampleWords * sizeof(uint32_t), 0u);
            noc_async_write_barrier(0u);

            // No core may enter the next strip until every core has sampled
            // its halo padding, otherwise a fast core could overwrite a slow
            // neighbor's padding before the sample export completes.
            global_strip_barrier(core_index, grid_cores, barrier_arrive_id,
                                 barrier_release_id, 32u);
        }
    }
}
