#include "hyrender/noc_halo_model.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace hyrender {

namespace {

constexpr uint64_t kProtocolStickBytes = 64u;

[[nodiscard]] std::size_t checked_pixel_count(uint32_t width, uint32_t height) {
    const uint64_t count = static_cast<uint64_t>(width) * height;
    if (count == 0u || count > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::invalid_argument("invalid NoC Halo model dimensions");
    }
    return static_cast<std::size_t>(count);
}

} // namespace

NoCHaloModel::NoCHaloModel(uint32_t grid_x,
                           uint32_t grid_y,
                           uint32_t core_w,
                           uint32_t core_h,
                           uint32_t channels)
    : grid_x_(grid_x),
      grid_y_(grid_y),
      core_w_(core_w),
      core_h_(core_h),
      channels_(channels) {
    if (grid_x == 0 || grid_y == 0 || core_w < 2 || core_h < 2 || channels == 0) {
        throw std::invalid_argument("NoCHaloModel requires non-zero grid/core/channel dimensions");
    }
    if (core_w > std::numeric_limits<uint32_t>::max() / 2u ||
        core_h > std::numeric_limits<uint32_t>::max() / 2u) {
        throw std::invalid_argument("NoCHaloModel core dimensions overflow");
    }
    const uint64_t width64 = static_cast<uint64_t>(grid_x_) * core_w_;
    const uint64_t height64 = static_cast<uint64_t>(grid_y_) * core_h_;
    if (width64 == 0u || height64 == 0u ||
        width64 > std::numeric_limits<uint32_t>::max() ||
        height64 > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("NoCHaloModel full-grid dimensions overflow");
    }
    width_ = static_cast<uint32_t>(width64);
    height_ = static_cast<uint32_t>(height64);
    pad_w_ = core_w_ + 2u;
    pad_h_ = core_h_ + 2u;

    const uint64_t per_core = static_cast<uint64_t>(pad_w_) * pad_h_ * channels_;
    if (per_core > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::invalid_argument("NoCHaloModel padded buffer size overflow");
    }
    floats_per_core_ = static_cast<std::size_t>(per_core);
    const uint64_t total = static_cast<uint64_t>(grid_x_) * grid_y_;
    if (total > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max() / floats_per_core_)) {
        throw std::invalid_argument("NoCHaloModel padded buffer allocation overflow");
    }
    padded_.assign(static_cast<std::size_t>(total) * floats_per_core_, 0.0f);
    const size_t cores = static_cast<size_t>(total);
    sem_east_.assign(cores, 0u);
    sem_west_.assign(cores, 0u);
    sem_north_.assign(cores, 0u);
    sem_south_.assign(cores, 0u);
    memory_map_ = make_l1_memory_map(grid_x_, grid_y_, core_w_, core_h_, 32u, 6u);
    check_alignment();
}

std::size_t NoCHaloModel::core_index(uint32_t cx, uint32_t cy) const noexcept {
    return static_cast<std::size_t>(cy) * grid_x_ + cx;
}

std::size_t NoCHaloModel::pad_float_index(uint32_t core,
                                          uint32_t row,
                                          uint32_t col,
                                          uint32_t channel) const noexcept {
    return static_cast<std::size_t>(core) * floats_per_core_ +
           (static_cast<std::size_t>(row) * pad_w_ + col) * channels_ + channel;
}

void NoCHaloModel::check_alignment() {
    const uint64_t row_stride_bytes = static_cast<uint64_t>(pad_w_) * kProtocolStickBytes;
    if (!is_noc_aligned(row_stride_bytes, 32u)) {
        ++alignment_errors_;
    }
    for (uint32_t row = 0; row < pad_h_; ++row) {
        const uint64_t row_offset = static_cast<uint64_t>(row) * row_stride_bytes;
        if (!is_noc_aligned(row_offset, kProtocolStickBytes)) {
            ++alignment_errors_;
        }
        for (uint32_t col = 0; col < pad_w_; ++col) {
            const uint64_t offset = row_offset + static_cast<uint64_t>(col) * kProtocolStickBytes;
            if (!is_noc_aligned(offset, 32u) || !is_noc_aligned(offset, kProtocolStickBytes)) {
                ++alignment_errors_;
            }
        }
    }
}

void NoCHaloModel::fill_interiors(std::span<const float> input) {
    std::fill(padded_.begin(), padded_.end(), 0.0f);
    for (uint32_t cy = 0; cy < grid_y_; ++cy) {
        for (uint32_t cx = 0; cx < grid_x_; ++cx) {
            const uint32_t core = static_cast<uint32_t>(core_index(cx, cy));
            for (uint32_t ly = 0; ly < core_h_; ++ly) {
                const uint32_t gy = cy * core_h_ + ly;
                for (uint32_t lx = 0; lx < core_w_; ++lx) {
                    const uint32_t gx = cx * core_w_ + lx;
                    const size_t in_base = (static_cast<size_t>(gy) * width_ + gx) * channels_;
                    for (uint32_t c = 0; c < channels_; ++c) {
                        padded_[pad_float_index(core, ly + 1u, lx + 1u, c)] = input[in_base + c];
                    }
                }
            }
        }
    }
}

bool NoCHaloModel::phase1_horizontal() {
    // Phase 1: NoC1 carries one 64-byte channel stick per row for each
    // east/west neighbor. All sends are delivered before any wait.
    for (uint32_t cy = 0; cy < grid_y_; ++cy) {
        for (uint32_t cx = 0; cx < grid_x_; ++cx) {
            const uint32_t core = static_cast<uint32_t>(core_index(cx, cy));
            if (cx > 0u) {
                const uint32_t west = static_cast<uint32_t>(core_index(cx - 1u, cy));
                for (uint32_t r = 1; r <= core_h_; ++r) {
                    for (uint32_t c = 0; c < channels_; ++c) {
                        padded_[pad_float_index(core, r, 0u, c)] =
                            padded_[pad_float_index(west, r, core_w_, c)];
                    }
                }
                // Data arriving from the west neighbor fills the left pad.
                sem_west_[core] = static_cast<uint8_t>(sem_west_[core] + 1u);
                stats_.halo_messages += core_h_;
                stats_.halo_bytes += static_cast<uint64_t>(core_h_) * kProtocolStickBytes;
            } else {
                for (uint32_t r = 1; r <= core_h_; ++r) {
                    for (uint32_t c = 0; c < channels_; ++c) {
                        padded_[pad_float_index(core, r, 0u, c)] =
                            padded_[pad_float_index(core, r, 1u, c)];
                    }
                }
            }

            if (cx + 1u < grid_x_) {
                const uint32_t east = static_cast<uint32_t>(core_index(cx + 1u, cy));
                for (uint32_t r = 1; r <= core_h_; ++r) {
                    for (uint32_t c = 0; c < channels_; ++c) {
                        padded_[pad_float_index(core, r, core_w_ + 1u, c)] =
                            padded_[pad_float_index(east, r, 1u, c)];
                    }
                }
                // Data arriving from the east neighbor fills the right pad.
                sem_east_[core] = static_cast<uint8_t>(sem_east_[core] + 1u);
                stats_.halo_messages += core_h_;
                stats_.halo_bytes += static_cast<uint64_t>(core_h_) * kProtocolStickBytes;
            } else {
                for (uint32_t r = 1; r <= core_h_; ++r) {
                    for (uint32_t c = 0; c < channels_; ++c) {
                        padded_[pad_float_index(core, r, core_w_ + 1u, c)] =
                            padded_[pad_float_index(core, r, core_w_, c)];
                    }
                }
            }
        }
    }

    for (uint32_t cy = 0; cy < grid_y_; ++cy) {
        for (uint32_t cx = 0; cx < grid_x_; ++cx) {
            const uint32_t core = static_cast<uint32_t>(core_index(cx, cy));
            const bool expect_east = (cx + 1u < grid_x_);
            const bool expect_west = (cx > 0u);
            if (expect_east) {
                if (sem_east_[core] == 0u) {
                    ++stats_.deadlock_timeouts;
                    return false;
                }
                --sem_east_[core];
                ++stats_.semaphore_waits;
            }
            if (expect_west) {
                if (sem_west_[core] == 0u) {
                    ++stats_.deadlock_timeouts;
                    return false;
                }
                --sem_west_[core];
                ++stats_.semaphore_waits;
            }
        }
    }
    return true;
}

bool NoCHaloModel::phase2_vertical() {
    // Phase 2: NoC0 carries a full padded row including the already-completed
    // horizontal halos. This propagates all four diagonal corners.
    for (uint32_t cy = 0; cy < grid_y_; ++cy) {
        for (uint32_t cx = 0; cx < grid_x_; ++cx) {
            const uint32_t core = static_cast<uint32_t>(core_index(cx, cy));
            for (uint32_t col = 0; col < pad_w_; ++col) {
                for (uint32_t c = 0; c < channels_; ++c) {
                    if (cy > 0u) {
                        const uint32_t north = static_cast<uint32_t>(core_index(cx, cy - 1u));
                        padded_[pad_float_index(core, 0u, col, c)] =
                            padded_[pad_float_index(north, core_h_, col, c)];
                    } else {
                        padded_[pad_float_index(core, 0u, col, c)] =
                            padded_[pad_float_index(core, 1u, col, c)];
                    }
                    if (cy + 1u < grid_y_) {
                        const uint32_t south = static_cast<uint32_t>(core_index(cx, cy + 1u));
                        padded_[pad_float_index(core, core_h_ + 1u, col, c)] =
                            padded_[pad_float_index(south, 1u, col, c)];
                    } else {
                        padded_[pad_float_index(core, core_h_ + 1u, col, c)] =
                            padded_[pad_float_index(core, core_h_, col, c)];
                    }
                }
            }
            if (cy > 0u) {
                // This core's top interior row fills the north neighbor's
                // bottom padding row, which the north neighbor waits on via
                // sem_south.
                const uint32_t north = static_cast<uint32_t>(core_index(cx, cy - 1u));
                sem_south_[north] = static_cast<uint8_t>(sem_south_[north] + 1u);
                stats_.halo_messages += 1u;
                stats_.halo_bytes += static_cast<uint64_t>(pad_w_) * kProtocolStickBytes;
            }
            if (cy + 1u < grid_y_) {
                // This core's bottom interior row fills the south neighbor's
                // top padding row, which the south neighbor waits on via
                // sem_north.
                const uint32_t south = static_cast<uint32_t>(core_index(cx, cy + 1u));
                sem_north_[south] = static_cast<uint8_t>(sem_north_[south] + 1u);
                stats_.halo_messages += 1u;
                stats_.halo_bytes += static_cast<uint64_t>(pad_w_) * kProtocolStickBytes;
            }
        }
    }

    for (uint32_t cy = 0; cy < grid_y_; ++cy) {
        for (uint32_t cx = 0; cx < grid_x_; ++cx) {
            const uint32_t core = static_cast<uint32_t>(core_index(cx, cy));
            const bool expect_north = (cy > 0u);
            const bool expect_south = (cy + 1u < grid_y_);
            if (expect_north) {
                if (sem_north_[core] == 0u) {
                    ++stats_.deadlock_timeouts;
                    return false;
                }
                --sem_north_[core];
                ++stats_.semaphore_waits;
            }
            if (expect_south) {
                if (sem_south_[core] == 0u) {
                    ++stats_.deadlock_timeouts;
                    return false;
                }
                --sem_south_[core];
                ++stats_.semaphore_waits;
            }
        }
    }

    for (size_t i = 0; i < sem_east_.size(); ++i) {
        if (sem_east_[i] != 0u || sem_west_[i] != 0u || sem_north_[i] != 0u || sem_south_[i] != 0u) {
            ++stats_.deadlock_timeouts;
            return false;
        }
    }
    return true;
}

void NoCHaloModel::convolve(std::span<const float> weights_3x3, std::span<float> output) {
    for (uint32_t cy = 0; cy < grid_y_; ++cy) {
        for (uint32_t cx = 0; cx < grid_x_; ++cx) {
            const uint32_t core = static_cast<uint32_t>(core_index(cx, cy));
            for (uint32_t ly = 0; ly < core_h_; ++ly) {
                const uint32_t gy = cy * core_h_ + ly;
                for (uint32_t lx = 0; lx < core_w_; ++lx) {
                    const uint32_t gx = cx * core_w_ + lx;
                    const size_t out_base = (static_cast<size_t>(gy) * width_ + gx) * channels_;
                    for (uint32_t oc = 0; oc < channels_; ++oc) {
                        float acc = 0.0f;
                        for (uint32_t tap = 0; tap < 9u; ++tap) {
                            const int32_t dy = static_cast<int32_t>(tap / 3u) - 1;
                            const int32_t dx = static_cast<int32_t>(tap % 3u) - 1;
                            const uint32_t pr = static_cast<uint32_t>(static_cast<int32_t>(ly + 1u) + dy);
                            const uint32_t pc = static_cast<uint32_t>(static_cast<int32_t>(lx + 1u) + dx);
                            for (uint32_t ic = 0; ic < channels_; ++ic) {
                                const float act = padded_[pad_float_index(core, pr, pc, ic)];
                                const float weight = weights_3x3[(static_cast<size_t>(tap) * channels_ + ic) * channels_ + oc];
                                acc += act * weight;
                            }
                        }
                        output[out_base + oc] = acc;
                    }
                }
            }
        }
    }
}

bool NoCHaloModel::run_frame(std::span<const float> input,
                             std::span<const float> weights_3x3,
                             std::span<float> output) {
    stats_.last_frame_completed = false;
    const size_t pixels = checked_pixel_count(width_, height_);
    const size_t expected_io = pixels * channels_;
    const size_t expected_weights = 9u * channels_ * channels_;
    if (input.size() != expected_io || output.size() != expected_io || weights_3x3.size() != expected_weights) {
        return false;
    }

    std::fill(sem_east_.begin(), sem_east_.end(), 0u);
    std::fill(sem_west_.begin(), sem_west_.end(), 0u);
    std::fill(sem_north_.begin(), sem_north_.end(), 0u);
    std::fill(sem_south_.begin(), sem_south_.end(), 0u);

    fill_interiors(input);
    if (!phase1_horizontal()) {
        return false;
    }
    if (!phase2_vertical()) {
        return false;
    }
    convolve(weights_3x3, output);
    ++stats_.frames_completed;
    stats_.last_frame_completed = true;
    return true;
}

} // namespace hyrender

