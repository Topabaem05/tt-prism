#pragma once

#include "hyrender/l1_memory_map.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace hyrender {

struct RenderProfile {
    uint32_t grid_x = 0;
    uint32_t grid_y = 0;
    uint32_t core_w = 0;
    uint32_t core_h = 0;
    uint32_t strip_h = 32;
    uint32_t num_conv_layers = 6;
    uint32_t l1_budget_bytes = kL1CbBudgetBytes;
    uint32_t l1_capacity_bytes = kWormholeL1Bytes;

    [[nodiscard]] constexpr uint32_t width() const noexcept { return grid_x * core_w; }
    [[nodiscard]] constexpr uint32_t height() const noexcept { return grid_y * core_h; }
};

enum class ExecutionBackend { Reference, TT_Metal };

[[nodiscard]] RenderProfile profile_sim_micro() noexcept;
[[nodiscard]] RenderProfile profile_wormhole_n150() noexcept;
[[nodiscard]] RenderProfile profile_blackhole_p150() noexcept;
[[nodiscard]] RenderProfile profile_blackhole_p150_full120() noexcept;

class HyRenderEngine {
public:
    explicit HyRenderEngine(const RenderProfile& profile,
                            int device_id = 0,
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

