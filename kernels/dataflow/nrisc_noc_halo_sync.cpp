// TT-Metal NRISC two-phase orthogonal Halo exchange kernel (TT-Metal 0.85).
//
// The shared protocol implementation lives in noc_halo_protocol.hpp so the
// production NRISC kernel and the ttsim architecture probe execute identical
// NoC/semaphore code. One 32-row strip is synchronized per invocation.
//
// Runtime args:
//   0 l1_pad_base, 1 core_w, 2 strip_h, 3 neighbor_mask (N=1,S=2,E=4,W=8),
//   4..11 east/west/north/south physical NoC x,y,
//   12 sem_north_id, 13 sem_south_id, 14 sem_east_id, 15 sem_west_id.
//
// Semantics:
//   sem_east  = data arriving from the east neighbor (our right pad)
//   sem_west  = data arriving from the west neighbor (our left pad)
//   sem_north = data arriving from the north neighbor (our top pad)
//   sem_south = data arriving from the south neighbor (our bottom pad)
// Each consumed semaphore is reset locally to zero so consecutive strips and
// frames remain deadlock-free without a host-side semaphore reset.

#include "api/dataflow/dataflow_api.h"
#include "noc_halo_protocol.hpp"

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

    const bool has_north = (neighbor_mask & 0x1u) != 0u;
    const bool has_south = (neighbor_mask & 0x2u) != 0u;
    const bool has_east = (neighbor_mask & 0x4u) != 0u;
    const bool has_west = (neighbor_mask & 0x8u) != 0u;

    // 64-byte sticks imply a 64-byte-aligned row stride for every profile.
    if ((core_w % 32u) != 0u || strip_h != 32u) {
        return;
    }

    hyrender_noc::horizontal_halo_exchange(
        l1_pad_base, core_w, strip_h, has_east, has_west,
        east_x, east_y, west_x, west_y, sem_east_id, sem_west_id);
    hyrender_noc::vertical_halo_exchange(
        l1_pad_base, core_w, strip_h, has_north, has_south,
        north_x, north_y, south_x, south_y, sem_north_id, sem_south_id);
}
