#pragma once

#include "hyrender/l1_memory_map.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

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
    NoCHaloModel(uint32_t grid_x,
                 uint32_t grid_y,
                 uint32_t core_w,
                 uint32_t core_h,
                 uint32_t channels = 1);

    bool run_frame(std::span<const float> input,
                   std::span<const float> weights_3x3,
                   std::span<float> output);

    [[nodiscard]] HaloRunStats stats() const noexcept { return stats_; }
    [[nodiscard]] const L1MemoryMap& memory_map() const noexcept { return memory_map_; }
    [[nodiscard]] uint32_t width() const noexcept { return width_; }
    [[nodiscard]] uint32_t height() const noexcept { return height_; }
    [[nodiscard]] uint32_t channels() const noexcept { return channels_; }
    [[nodiscard]] uint64_t last_alignment_errors() const noexcept { return alignment_errors_; }

private:
    [[nodiscard]] std::size_t core_index(uint32_t cx, uint32_t cy) const noexcept;
    [[nodiscard]] std::size_t pad_float_index(uint32_t core,
                                              uint32_t row,
                                              uint32_t col,
                                              uint32_t channel) const noexcept;
    void fill_interiors(std::span<const float> input);
    bool phase1_horizontal();
    bool phase2_vertical();
    void convolve(std::span<const float> weights_3x3, std::span<float> output);
    void check_alignment();

    uint32_t grid_x_ = 0;
    uint32_t grid_y_ = 0;
    uint32_t core_w_ = 0;
    uint32_t core_h_ = 0;
    uint32_t channels_ = 1;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t pad_w_ = 0;
    uint32_t pad_h_ = 0;
    std::size_t floats_per_core_ = 0;
    L1MemoryMap memory_map_;
    std::vector<float> padded_;
    std::vector<uint8_t> sem_east_;
    std::vector<uint8_t> sem_west_;
    std::vector<uint8_t> sem_north_;
    std::vector<uint8_t> sem_south_;
    HaloRunStats stats_;
    uint64_t alignment_errors_ = 0;
};

} // namespace hyrender

