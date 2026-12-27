#pragma once

#include "api/dataflow/dataflow_api.h"

#include <cstdint>

namespace hyrender_noc {

constexpr uint32_t kStickBytes = 64u;

[[nodiscard]] inline uint32_t pad_row_addr(uint32_t pad_base, uint32_t row, uint32_t row_stride) {
    return pad_base + row * row_stride;
}

inline void copy_l1_local(uint32_t dst_addr, uint32_t src_addr, uint32_t bytes) {
    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    const auto* src = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_addr);
    const uint32_t words = bytes / sizeof(uint32_t);
    for (uint32_t i = 0; i < words; ++i) {
        dst[i] = src[i];
    }
    __asm__ volatile("" ::: "memory");
}

inline void wait_semaphore_and_reset(uint32_t sem_addr) {
    auto* ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
    noc_semaphore_wait(ptr, 1u);
    noc_semaphore_set(ptr, 0u);
}

// Phase 1: horizontal exchange on NoC1. All sends complete before any wait on
// sem_east/sem_west, so no cyclic wait can form. A core with an east neighbor
// waits on sem_east (data arriving from east); a core with a west neighbor
// waits on sem_west (data arriving from west).
inline void horizontal_halo_exchange(uint32_t l1_pad_base,
                                     uint32_t core_w,
                                     uint32_t strip_h,
                                     bool has_east,
                                     bool has_west,
                                     uint32_t east_x,
                                     uint32_t east_y,
                                     uint32_t west_x,
                                     uint32_t west_y,
                                     uint32_t sem_east_id,
                                     uint32_t sem_west_id,
                                     bool include_bottom_prefetch = false) {
    const uint32_t row_stride = (core_w + 2u) * kStickBytes;
    const uint32_t last_row = strip_h + (include_bottom_prefetch ? 1u : 0u);

    if (has_east) {
        for (uint32_t row = 1u; row <= last_row; ++row) {
            const uint32_t row_base = pad_row_addr(l1_pad_base, row, row_stride);
            const uint32_t src = row_base + core_w * kStickBytes;
            const uint32_t dst_local = row_base;
            const uint64_t dst_noc = get_noc_addr(east_x, east_y, dst_local);
            noc_async_write(src, dst_noc, kStickBytes, 1u);
        }
    } else {
        for (uint32_t row = 1u; row <= last_row; ++row) {
            const uint32_t row_base = pad_row_addr(l1_pad_base, row, row_stride);
            copy_l1_local(row_base + (core_w + 1u) * kStickBytes,
                          row_base + core_w * kStickBytes,
                          kStickBytes);
        }
    }

    if (has_west) {
        for (uint32_t row = 1u; row <= last_row; ++row) {
            const uint32_t row_base = pad_row_addr(l1_pad_base, row, row_stride);
            const uint32_t src = row_base + kStickBytes;
            const uint32_t dst_local = row_base + (core_w + 1u) * kStickBytes;
            const uint64_t dst_noc = get_noc_addr(west_x, west_y, dst_local);
            noc_async_write(src, dst_noc, kStickBytes, 1u);
        }
    } else {
        for (uint32_t row = 1u; row <= last_row; ++row) {
            const uint32_t row_base = pad_row_addr(l1_pad_base, row, row_stride);
            copy_l1_local(row_base, row_base + kStickBytes, kStickBytes);
        }
    }

    noc_async_write_barrier(1u);

    const uint32_t sem_east_addr = static_cast<uint32_t>(get_semaphore(sem_east_id));
    const uint32_t sem_west_addr = static_cast<uint32_t>(get_semaphore(sem_west_id));

    if (has_east) {
        noc_semaphore_inc(get_noc_addr(east_x, east_y, sem_west_addr), 1u, 1u);
    }
    if (has_west) {
        noc_semaphore_inc(get_noc_addr(west_x, west_y, sem_east_addr), 1u, 1u);
    }
    if (has_east || has_west) {
        noc_async_atomic_barrier(1u);
    }

    if (has_east) {
        wait_semaphore_and_reset(sem_east_addr);
    }
    if (has_west) {
        wait_semaphore_and_reset(sem_west_addr);
    }
}

// Horizontal exchange of one already populated padded row. This is used to
// seed row 0 at a frame boundary for core rows whose first cyclic strip is > 0:
// the interior cells come from the previous strip's last row in the current
// frame, while these two writes fill the left/right Halo cells.
inline void horizontal_halo_exchange_row(uint32_t l1_pad_base,
                                         uint32_t core_w,
                                         uint32_t row,
                                         bool has_east,
                                         bool has_west,
                                         uint32_t east_x,
                                         uint32_t east_y,
                                         uint32_t west_x,
                                         uint32_t west_y,
                                         uint32_t sem_east_id,
                                         uint32_t sem_west_id) {
    const uint32_t row_stride = (core_w + 2u) * kStickBytes;
    const uint32_t row_base = pad_row_addr(l1_pad_base, row, row_stride);

    if (has_east) {
        noc_async_write(row_base + core_w * kStickBytes,
                        get_noc_addr(east_x, east_y, row_base),
                        kStickBytes, 1u);
    } else {
        copy_l1_local(row_base + (core_w + 1u) * kStickBytes,
                      row_base + core_w * kStickBytes,
                      kStickBytes);
    }
    if (has_west) {
        noc_async_write(row_base + kStickBytes,
                        get_noc_addr(west_x, west_y, row_base + (core_w + 1u) * kStickBytes),
                        kStickBytes, 1u);
    } else {
        copy_l1_local(row_base, row_base + kStickBytes, kStickBytes);
    }

    noc_async_write_barrier(1u);

    const uint32_t sem_east_addr = static_cast<uint32_t>(get_semaphore(sem_east_id));
    const uint32_t sem_west_addr = static_cast<uint32_t>(get_semaphore(sem_west_id));
    if (has_east) {
        noc_semaphore_inc(get_noc_addr(east_x, east_y, sem_west_addr), 1u, 1u);
    }
    if (has_west) {
        noc_semaphore_inc(get_noc_addr(west_x, west_y, sem_east_addr), 1u, 1u);
    }
    if (has_east || has_west) {
        noc_async_atomic_barrier(1u);
    }
    if (has_east) {
        wait_semaphore_and_reset(sem_east_addr);
    }
    if (has_west) {
        wait_semaphore_and_reset(sem_west_addr);
    }
}

// Phase 2: vertical sweep on NoC0 using the complete padded row width. The
// already-filled horizontal halos travel with each row, so one contiguous
// transfer per direction also fills both diagonal corner padding cells.
inline void vertical_halo_exchange(uint32_t l1_pad_base,
                                   uint32_t core_w,
                                   uint32_t strip_h,
                                   bool has_north,
                                   bool has_south,
                                   uint32_t north_x,
                                   uint32_t north_y,
                                   uint32_t south_x,
                                   uint32_t south_y,
                                   uint32_t sem_north_id,
                                   uint32_t sem_south_id) {
    const uint32_t row_stride = (core_w + 2u) * kStickBytes;
    const uint32_t pad_top_row = pad_row_addr(l1_pad_base, 0u, row_stride);
    const uint32_t pad_first_interior = pad_row_addr(l1_pad_base, 1u, row_stride);
    const uint32_t pad_last_interior = pad_row_addr(l1_pad_base, strip_h, row_stride);
    const uint32_t pad_bottom_row = pad_row_addr(l1_pad_base, strip_h + 1u, row_stride);

    if (has_north) {
        noc_async_write(pad_first_interior,
                        get_noc_addr(north_x, north_y, pad_bottom_row),
                        row_stride,
                        0u);
    } else {
        copy_l1_local(pad_top_row, pad_first_interior, row_stride);
    }
    if (has_south) {
        noc_async_write(pad_last_interior,
                        get_noc_addr(south_x, south_y, pad_top_row),
                        row_stride,
                        0u);
    } else {
        copy_l1_local(pad_bottom_row, pad_last_interior, row_stride);
    }

    noc_async_write_barrier(0u);

    const uint32_t sem_north_addr = static_cast<uint32_t>(get_semaphore(sem_north_id));
    const uint32_t sem_south_addr = static_cast<uint32_t>(get_semaphore(sem_south_id));
    if (has_north) {
        noc_semaphore_inc(get_noc_addr(north_x, north_y, sem_south_addr), 1u, 0u);
    }
    if (has_south) {
        noc_semaphore_inc(get_noc_addr(south_x, south_y, sem_north_addr), 1u, 0u);
    }
    if (has_north || has_south) {
        noc_async_atomic_barrier(0u);
    }

    if (has_north) {
        wait_semaphore_and_reset(sem_north_addr);
    }
    if (has_south) {
        wait_semaphore_and_reset(sem_south_addr);
    }
}

// Cyclic multi-strip vertical phase. A core row cy processes strip
// s = (step + cy) % num_strips, so the north core is on its last strip exactly
// when the south core is on its first strip. The shared core boundary is
// exchanged only at s == 0 / s == num_strips - 1; internal strip boundaries are
// handled by row-H carry (top) and row-H+1 prefetch (bottom). For
// num_strips == 1 this reduces to vertical_halo_exchange above.
inline void vertical_halo_exchange_cyclic(uint32_t l1_pad_base,
                                          uint32_t core_w,
                                          uint32_t strip_h,
                                          uint32_t strip_index,
                                          uint32_t num_strips,
                                          bool has_north,
                                          bool has_south,
                                          uint32_t north_x,
                                          uint32_t north_y,
                                          uint32_t south_x,
                                          uint32_t south_y,
                                          uint32_t sem_north_id,
                                          uint32_t sem_south_id) {
    const uint32_t row_stride = (core_w + 2u) * kStickBytes;
    const uint32_t pad_top_row = pad_row_addr(l1_pad_base, 0u, row_stride);
    const uint32_t pad_first_interior = pad_row_addr(l1_pad_base, 1u, row_stride);
    const uint32_t pad_last_interior = pad_row_addr(l1_pad_base, strip_h, row_stride);
    const uint32_t pad_bottom_row = pad_row_addr(l1_pad_base, strip_h + 1u, row_stride);
    const bool needs_top_boundary = (strip_index == 0u);
    const bool needs_bottom_boundary = (strip_index + 1u == num_strips);
    const bool send_to_north = needs_top_boundary && has_north;
    const bool send_to_south = needs_bottom_boundary && has_south;

    // Publish both directions before waiting on any semaphore so the exchange
    // cannot form a cyclic wait.
    if (send_to_north) {
        noc_async_write(pad_first_interior,
                        get_noc_addr(north_x, north_y, pad_bottom_row),
                        row_stride,
                        0u);
    }
    if (send_to_south) {
        noc_async_write(pad_last_interior,
                        get_noc_addr(south_x, south_y, pad_top_row),
                        row_stride,
                        0u);
    }
    if (send_to_north || send_to_south) {
        noc_async_write_barrier(0u);
    }

    const uint32_t sem_north_addr = static_cast<uint32_t>(get_semaphore(sem_north_id));
    const uint32_t sem_south_addr = static_cast<uint32_t>(get_semaphore(sem_south_id));
    if (send_to_north) {
        noc_semaphore_inc(get_noc_addr(north_x, north_y, sem_south_addr), 1u, 0u);
    }
    if (send_to_south) {
        noc_semaphore_inc(get_noc_addr(south_x, south_y, sem_north_addr), 1u, 0u);
    }
    if (send_to_north || send_to_south) {
        noc_async_atomic_barrier(0u);
    }

    if (needs_top_boundary && has_north) {
        wait_semaphore_and_reset(sem_north_addr);
    } else if (needs_top_boundary) {
        copy_l1_local(pad_top_row, pad_first_interior, row_stride);
    }
    if (needs_bottom_boundary && has_south) {
        wait_semaphore_and_reset(sem_south_addr);
    } else if (needs_bottom_boundary) {
        copy_l1_local(pad_bottom_row, pad_last_interior, row_stride);
    }
}

// Carry the complete padded last interior row into top padding for the next
// strip of this core. Called only when strip_index + 1 < num_strips.
inline void carry_strip_bottom_to_top(uint32_t l1_pad_base,
                                      uint32_t core_w,
                                      uint32_t strip_h) {
    const uint32_t row_stride = (core_w + 2u) * kStickBytes;
    copy_l1_local(pad_row_addr(l1_pad_base, 0u, row_stride),
                  pad_row_addr(l1_pad_base, strip_h, row_stride),
                  row_stride);
}

} // namespace hyrender_noc
