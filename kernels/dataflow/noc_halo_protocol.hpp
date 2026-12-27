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
                                     uint32_t sem_west_id) {
    const uint32_t row_stride = (core_w + 2u) * kStickBytes;

    if (has_east) {
        for (uint32_t row = 1u; row <= strip_h; ++row) {
            const uint32_t row_base = pad_row_addr(l1_pad_base, row, row_stride);
            const uint32_t src = row_base + core_w * kStickBytes;
            const uint32_t dst_local = row_base;
            const uint64_t dst_noc = get_noc_addr(east_x, east_y, dst_local);
            noc_async_write(src, dst_noc, kStickBytes, 1u);
        }
    } else {
        for (uint32_t row = 1u; row <= strip_h; ++row) {
            const uint32_t row_base = pad_row_addr(l1_pad_base, row, row_stride);
            copy_l1_local(row_base + (core_w + 1u) * kStickBytes,
                          row_base + core_w * kStickBytes,
                          kStickBytes);
        }
    }

    if (has_west) {
        for (uint32_t row = 1u; row <= strip_h; ++row) {
            const uint32_t row_base = pad_row_addr(l1_pad_base, row, row_stride);
            const uint32_t src = row_base + kStickBytes;
            const uint32_t dst_local = row_base + (core_w + 1u) * kStickBytes;
            const uint64_t dst_noc = get_noc_addr(west_x, west_y, dst_local);
            noc_async_write(src, dst_noc, kStickBytes, 1u);
        }
    } else {
        for (uint32_t row = 1u; row <= strip_h; ++row) {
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

} // namespace hyrender_noc
