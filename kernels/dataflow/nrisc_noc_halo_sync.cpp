// TT-Metal NRISC two-phase orthogonal Halo exchange kernel (TT-Metal 0.85).
//
// Shared protocol: noc_halo_protocol.hpp. One invocation synchronizes all S
// cyclic strips of a frame; core row cy processes (step + cy) % S.
//
// Frozen runtime args:
//   0 c8_l1_base, 1 core_w, 2 strip_h, 3 neighbor_mask,
//   4..11 east/west/north/south physical NoC x,y,
//   12 sem_north_id, 13 sem_south_id, 14 sem_east_id, 15 sem_west_id,
//   16 core_gy, 17 num_strips, 18 sem_c8_interior_ready_id,
//   19 sem_c8_halo_done_id, 20 coordinator_noc_x, 21 coordinator_noc_y.

#include "api/dataflow/dataflow_api.h"
#include "noc_halo_protocol.hpp"
#include "device_kernel_abi.hpp"

void kernel_main() {
    const uint32_t l1_pad_base = get_arg_val<uint32_t>(0);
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
    const uint32_t core_gy = get_arg_val<uint32_t>(16);
    const uint32_t num_strips = get_arg_val<uint32_t>(17);
    const uint32_t sem_c8_interior_ready_id = get_arg_val<uint32_t>(18);
    const uint32_t sem_c8_halo_done_id = get_arg_val<uint32_t>(19);
    const uint32_t coord_x = get_arg_val<uint32_t>(20);
    const uint32_t coord_y = get_arg_val<uint32_t>(21);

    const bool has_north = (neighbor_mask & hyrender::abi::kNeighborNorth) != 0u;
    const bool has_south = (neighbor_mask & hyrender::abi::kNeighborSouth) != 0u;
    const bool has_east = (neighbor_mask & hyrender::abi::kNeighborEast) != 0u;
    const bool has_west = (neighbor_mask & hyrender::abi::kNeighborWest) != 0u;

    if ((core_w % 32u) != 0u || strip_h != 32u || num_strips == 0u) {
        return;
    }

    const uint32_t sem_c8_interior_ready_addr =
        static_cast<uint32_t>(get_semaphore(sem_c8_interior_ready_id));
    const uint32_t sem_c8_halo_done_addr =
        static_cast<uint32_t>(get_semaphore(sem_c8_halo_done_id));
    auto* c8_halo_done_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_c8_halo_done_addr);

    // Frame seed: core rows with s0 > 0 exchange the seed row's east/west
    // halo cells once before entering the cyclic strip loop.
    const uint32_t first_strip = core_gy % num_strips;
    if (first_strip != 0u) {
        hyrender_noc::horizontal_halo_exchange_row(
            l1_pad_base, core_w, 0u, has_east, has_west,
            east_x, east_y, west_x, west_y, sem_east_id, sem_west_id);
    }

    for (uint32_t step = 0u; step < num_strips; ++step) {
        const uint32_t strip =
            hyrender::abi::cyclic_strip_index(step, core_gy, num_strips);

        hyrender_noc::wait_semaphore_and_reset(sem_c8_interior_ready_addr);
        hyrender_noc::horizontal_halo_exchange(
            l1_pad_base, core_w, strip_h, has_east, has_west,
            east_x, east_y, west_x, west_y, sem_east_id, sem_west_id,
            strip + 1u < num_strips);
        hyrender_noc::vertical_halo_exchange_cyclic(
            l1_pad_base, core_w, strip_h, strip, num_strips,
            has_north, has_south, north_x, north_y, south_x, south_y,
            sem_north_id, sem_south_id);

        __asm__ volatile("" ::: "memory");
        noc_semaphore_set(c8_halo_done_ptr, 1u);

        if (strip + 1u < num_strips) {
            hyrender_noc::carry_strip_bottom_to_top(l1_pad_base, core_w, strip_h);
        }
    }

    (void)coord_x;
    (void)coord_y;
}
