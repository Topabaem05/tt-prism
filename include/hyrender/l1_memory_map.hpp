#pragma once

#include "hyrender/gbuffer_contract.hpp"
#include "hyrender/weight_packer.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace hyrender {

inline constexpr uint32_t kWormholeL1Bytes = 1464u * 1024u;
inline constexpr uint32_t kBlackholeL1Bytes = 1536u * 1024u;
inline constexpr uint32_t kL1CbBudgetBytes = 1260u * 1024u;
inline constexpr uint32_t kNoCStickBytes = 64u;
inline constexpr uint32_t kNoCAlignmentBytes = 64u;
inline constexpr uint32_t kL1CbWeights3DBytes = 180u * 1024u;

enum class CBIndex : uint32_t {
    c0 = 0,
    c1 = 1,
    c2 = 2,
    c8 = 8,
    c16 = 16,
    c17 = 17,
    c24 = 24,
    c25 = 25,
};

enum class SemaphoreId : uint32_t {
    north = 0,
    south = 1,
    east = 2,
    west = 3,
};

struct CircularBufferSpec {
    CBIndex index;
    const char* name;
    uint32_t bytes;
    uint32_t noc_alignment;
};

struct L1MemoryMap {
    uint32_t grid_x = 0;
    uint32_t grid_y = 0;
    uint32_t core_w = 0;
    uint32_t core_h = 0;
    uint32_t strip_h = 0;
    uint32_t num_conv_layers = 0;
    std::array<CircularBufferSpec, 8> buffers{};
    std::array<uint64_t, 8> offsets{};
    uint32_t total_cb_bytes = 0;
    uint32_t semaphore_bytes = 0;
};

[[nodiscard]] inline bool is_noc_aligned(uint64_t offset, uint32_t alignment = 32) {
    return alignment != 0 && (alignment & (alignment - 1u)) == 0u && (offset % alignment) == 0u;
}

[[nodiscard]] inline L1MemoryMap make_l1_memory_map(uint32_t grid_x,
                                                   uint32_t grid_y,
                                                   uint32_t core_w,
                                                   uint32_t core_h,
                                                   uint32_t strip_h = 32,
                                                   uint32_t num_conv_layers = 6) {
    L1MemoryMap map;
    map.grid_x = grid_x;
    map.grid_y = grid_y;
    map.core_w = core_w;
    map.core_h = core_h;
    map.strip_h = strip_h;
    map.num_conv_layers = num_conv_layers;

    const uint64_t w = core_w;
    const uint64_t h = strip_h;
    const uint64_t ch = core_h;
    const uint64_t layer_count = num_conv_layers == 0 ? 6u : num_conv_layers;
    (void)ch;
    (void)layer_count;

    map.buffers = {{
        {CBIndex::c0, "cb_in_gbuf_sticks", static_cast<uint32_t>(w * h * kGBufferStickBytes * 2u), kNoCAlignmentBytes},
        {CBIndex::c1, "cb_mat_latent_lut", static_cast<uint32_t>(64u * 64u * 2u), kNoCAlignmentBytes},
        {CBIndex::c2, "cb_weights_all", 280u * kBfp8TileBytes, kNoCAlignmentBytes},
        {CBIndex::c8, "cb_halo_padded_act", static_cast<uint32_t>((w + 2u) * (h + 2u) * kNoCStickBytes), kNoCAlignmentBytes},
        {CBIndex::c16, "cb_tilized_im2col", 32u * 2048u, kNoCAlignmentBytes},
        {CBIndex::c17, "cb_accum_pingpong", 32u * 2048u, kNoCAlignmentBytes},
        {CBIndex::c24, "cb_out_rgb_2x", static_cast<uint32_t>(w * h * 4u * 4u), kNoCAlignmentBytes},
        {CBIndex::c25, "cb_out_next_hidden", static_cast<uint32_t>(w * h * 16u), kNoCAlignmentBytes},
    }};

    uint64_t offset = 0;
    for (size_t i = 0; i < map.buffers.size(); ++i) {
        // Align each base to 64 bytes even for malformed test inputs so the
        // validator can report the actual misalignment instead of hiding it.
        const uint64_t alignment = map.buffers[i].noc_alignment == 0 ? 1u : map.buffers[i].noc_alignment;
        offset = ((offset + alignment - 1u) / alignment) * alignment;
        map.offsets[i] = offset;
        offset += map.buffers[i].bytes;
    }
    map.total_cb_bytes = static_cast<uint32_t>(offset);
    map.semaphore_bytes = 4u * sizeof(uint32_t);
    return map;
}

// Full120 P150 3D-game variant: the 48 B/px input contract (32 B shading stick
// plus 16 B motion/UI-mask auxiliary stick) grows the double-buffered c0 strip
// by 50% versus the 32 B/px layout, and c2 is reduced to 180 KiB because dense
// weights are sharded/L2/GDDR-resident.
[[nodiscard]] inline L1MemoryMap make_l1_memory_map_3d(uint32_t grid_x = 10u,
                                                      uint32_t grid_y = 12u,
                                                      uint32_t core_w = 192u,
                                                      uint32_t core_h = 96u,
                                                      uint32_t strip_h = 32u,
                                                      uint32_t num_conv_layers = 6u) {
    L1MemoryMap map;
    map.grid_x = grid_x;
    map.grid_y = grid_y;
    map.core_w = core_w;
    map.core_h = core_h;
    map.strip_h = strip_h;
    map.num_conv_layers = num_conv_layers;

    const uint64_t w = core_w;
    const uint64_t h = strip_h;
    const uint64_t input_bytes_per_px =
        kGBufferStickBytes + kMotionAuxStickBytes;
    static_assert(kGBufferStickBytes + kMotionAuxStickBytes ==
                      kInputBytesPerInputPixel3DGame &&
                  kInputBytesPerInputPixel3DGame == 48u,
                  "3D-game input contract must be 48 B/px");

    map.buffers = {{
        {CBIndex::c0, "cb_in_gbuf_sticks",
         static_cast<uint32_t>(w * h * input_bytes_per_px * 2u), kNoCAlignmentBytes},
        {CBIndex::c1, "cb_mat_latent_lut", 64u * 64u * 2u, kNoCAlignmentBytes},
        {CBIndex::c2, "cb_weights_all", kL1CbWeights3DBytes, kNoCAlignmentBytes},
        {CBIndex::c8, "cb_halo_padded_act",
         static_cast<uint32_t>((w + 2u) * (h + 2u) * kNoCStickBytes), kNoCAlignmentBytes},
        {CBIndex::c16, "cb_tilized_im2col", 32u * 2048u, kNoCAlignmentBytes},
        {CBIndex::c17, "cb_accum_pingpong", 32u * 2048u, kNoCAlignmentBytes},
        {CBIndex::c24, "cb_out_rgb_2x", static_cast<uint32_t>(w * h * 4u * 4u), kNoCAlignmentBytes},
        {CBIndex::c25, "cb_out_next_hidden", static_cast<uint32_t>(w * h * 16u), kNoCAlignmentBytes},
    }};

    uint64_t offset = 0;
    for (size_t i = 0; i < map.buffers.size(); ++i) {
        const uint64_t alignment = map.buffers[i].noc_alignment == 0 ? 1u : map.buffers[i].noc_alignment;
        offset = ((offset + alignment - 1u) / alignment) * alignment;
        map.offsets[i] = offset;
        offset += map.buffers[i].bytes;
    }
    map.total_cb_bytes = static_cast<uint32_t>(offset);
    map.semaphore_bytes = 4u * sizeof(uint32_t);
    return map;
}

struct LayoutValidation {
    bool ok = false;
    uint32_t total_bytes = 0;
    uint32_t budget_bytes = static_cast<uint32_t>(kL1CbBudgetBytes);
    uint32_t capacity_bytes = static_cast<uint32_t>(kWormholeL1Bytes);
    std::vector<std::string> errors;
};

[[nodiscard]] inline LayoutValidation validate_l1_layout(const L1MemoryMap& map,
                                                          uint32_t budget_bytes,
                                                          uint32_t capacity_bytes) {
    LayoutValidation result;
    result.total_bytes = map.total_cb_bytes;
    result.budget_bytes = budget_bytes;
    result.capacity_bytes = capacity_bytes;

    if (map.grid_x == 0 || map.grid_y == 0) {
        result.errors.emplace_back("grid dimensions must be non-zero");
    }
    if (map.core_w == 0 || map.core_h == 0 || map.strip_h == 0) {
        result.errors.emplace_back("core and strip dimensions must be non-zero");
    }
    if ((map.core_w % 32u) != 0u) {
        result.errors.emplace_back("core_w must be a multiple of 32");
    }
    if ((map.strip_h % 32u) != 0u) {
        result.errors.emplace_back("strip_h must be a multiple of 32");
    }
    if ((map.core_h % 32u) != 0u) {
        result.errors.emplace_back("core_h must be a multiple of 32 for full strip cover");
    }
    if (map.num_conv_layers == 0) {
        result.errors.emplace_back("num_conv_layers must be non-zero");
    }
    if (map.buffers.size() != map.offsets.size()) {
        result.errors.emplace_back("buffer and offset arrays must have equal size");
    }

    uint64_t expected_total = 0;
    uint64_t previous_end = 0;
    for (size_t i = 0; i < map.buffers.size(); ++i) {
        const auto& cb = map.buffers[i];
        const uint64_t base = map.offsets[i];
        if (!is_noc_aligned(base, kNoCAlignmentBytes)) {
            result.errors.emplace_back(std::string(cb.name) + " base offset is not 64-byte aligned");
        }
        if (!is_noc_aligned(cb.bytes, kNoCAlignmentBytes)) {
            result.errors.emplace_back(std::string(cb.name) + " size is not 64-byte aligned");
        }
        if (cb.noc_alignment != 0 && !is_noc_aligned(base, cb.noc_alignment)) {
            result.errors.emplace_back(std::string(cb.name) + " base violates its NoC alignment");
        }
        if (i > 0 && base < previous_end) {
            result.errors.emplace_back(std::string(cb.name) + " overlaps the previous circular buffer");
        }
        if (cb.bytes == 0) {
            result.errors.emplace_back(std::string(cb.name) + " has zero size");
        }
        expected_total = base + cb.bytes;
        previous_end = expected_total;
    }
    if (expected_total != map.total_cb_bytes) {
        result.errors.emplace_back("total_cb_bytes does not match the buffer list");
    }
    if (map.total_cb_bytes > budget_bytes) {
        if (budget_bytes == static_cast<uint32_t>(kL1CbBudgetBytes)) {
            result.errors.emplace_back("circular-buffer total exceeds the 1,260 KiB gate");
        } else {
            result.errors.emplace_back("circular-buffer total exceeds the configured L1 budget");
        }
    }
    if (budget_bytes > capacity_bytes) {
        if (capacity_bytes == static_cast<uint32_t>(kWormholeL1Bytes)) {
            result.errors.emplace_back("gate budget exceeds Wormhole L1");
        } else {
            result.errors.emplace_back("configured L1 budget exceeds L1 capacity");
        }
    }
    if (map.semaphore_bytes != 4u * sizeof(uint32_t)) {
        result.errors.emplace_back("expected four 32-bit semaphores");
    }

    result.ok = result.errors.empty();
    return result;
}

[[nodiscard]] inline LayoutValidation validate_l1_layout(const L1MemoryMap& map) {
    return validate_l1_layout(map,
                              static_cast<uint32_t>(kL1CbBudgetBytes),
                              static_cast<uint32_t>(kWormholeL1Bytes));
}

} // namespace hyrender

