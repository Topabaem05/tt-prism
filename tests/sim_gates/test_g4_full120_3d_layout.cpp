#include "hyrender/gbuffer_contract.hpp"
#include "hyrender/l1_memory_map.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>

namespace {

int g_failures = 0;

void check(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++g_failures;
    }
}

constexpr uint32_t kP150BudgetBytes = 1500u * 1024u;
constexpr uint32_t kP150CapacityBytes = 1536u * 1024u;

void check_full120_3d_layout() {
    static_assert(hyrender::kInputBytesPerInputPixel3DGame == 48u,
                  "3D-game input contract is 48 B/px");
    check(hyrender::kGBufferStickBytes + hyrender::kMotionAuxStickBytes == 48u,
          "32 B shading stick + 16 B motion/UI auxiliary stick = 48 B/px");

    const std::array<uint32_t, 8> expected_sizes{{
        589824u,  // c0: 192 * 32 * 48 * 2
        8192u,    // c1: 64 * 64 * 2
        184320u,  // c2: 180 KiB
        422144u,  // c8: (192 + 2) * (32 + 2) * 64
        65536u,   // c16: 32 * 2048
        65536u,   // c17: 32 * 2048
        98304u,   // c24: 192 * 32 * 4 * 4
        98304u,   // c25: 192 * 32 * 16
    }};
    const std::array<uint64_t, 8> expected_offsets{{
        0u, 589824u, 598016u, 782336u, 1204480u, 1270016u, 1335552u, 1433856u,
    }};
    const std::array<hyrender::CBIndex, 8> expected_indices{{
        hyrender::CBIndex::c0,
        hyrender::CBIndex::c1,
        hyrender::CBIndex::c2,
        hyrender::CBIndex::c8,
        hyrender::CBIndex::c16,
        hyrender::CBIndex::c17,
        hyrender::CBIndex::c24,
        hyrender::CBIndex::c25,
    }};

    const auto map = hyrender::make_l1_memory_map_3d();
    check(map.grid_x == 10u && map.grid_y == 12u, "Full120 3D grid 10x12");
    check(map.core_w == 192u && map.core_h == 96u, "Full120 3D core 192x96");
    check(map.strip_h == 32u, "Full120 3D strip_h 32");
    check(map.num_conv_layers == 6u, "Full120 3D num_conv_layers 6");
    check(map.buffers.size() == 8u, "Full120 3D has eight circular buffers");

    uint64_t cumulative_offset = 0;
    uint32_t misaligned = 0;
    for (size_t i = 0; i < map.buffers.size(); ++i) {
        const auto& cb = map.buffers[i];
        check(cb.index == expected_indices[i], std::string("Full120 3D ") + cb.name + " index");
        check(cb.bytes == expected_sizes[i], std::string("Full120 3D ") + cb.name + " size");
        check(map.offsets[i] == expected_offsets[i],
              std::string("Full120 3D ") + cb.name + " offset");
        check(map.offsets[i] == cumulative_offset,
              std::string("Full120 3D ") + cb.name + " cumulative offset");
        check(cb.noc_alignment == hyrender::kNoCAlignmentBytes,
              std::string("Full120 3D ") + cb.name + " NoC alignment spec");
        if (!hyrender::is_noc_aligned(map.offsets[i], 64u) ||
            !hyrender::is_noc_aligned(cb.bytes, 64u)) {
            ++misaligned;
        }
        cumulative_offset = map.offsets[i] + cb.bytes;
    }

    check(cumulative_offset == 1532160u,
          "Full120 3D cumulative offsets end at 1,532,160 B");
    check(cumulative_offset == map.total_cb_bytes,
          "Full120 3D cumulative total matches total_cb_bytes");
    check(map.total_cb_bytes == 1532160u,
          "Full120 3D total equals 1,532,160 B (1,496.25 KiB)");
    check(map.total_cb_bytes == 1496u * 1024u + 256u,
          "Full120 3D total equals 1,496.25 KiB");
    check((map.total_cb_bytes % 64u) == 0u,
          "Full120 3D total is 64-byte aligned");
    check(misaligned == 0u, "Full120 3D circular-buffer alignment");
    check(map.semaphore_bytes == 16u, "Full120 3D four 32-bit semaphores");

    const auto legacy_validation = hyrender::validate_l1_layout(map);
    check(!legacy_validation.ok, "Full120 3D rejected by legacy default validation");
    check(legacy_validation.total_bytes == 1532160u,
          "legacy validation reports Full120 3D total");
    check(legacy_validation.budget_bytes == hyrender::kL1CbBudgetBytes,
          "legacy validation reports 1,260 KiB gate budget");
    check(legacy_validation.capacity_bytes == hyrender::kWormholeL1Bytes,
          "legacy validation reports Wormhole L1 capacity");
    bool legacy_budget_reason = false;
    for (const auto& error : legacy_validation.errors) {
        if (error.find("1,260 KiB gate") != std::string::npos) {
            legacy_budget_reason = true;
        }
    }
    check(legacy_budget_reason, "legacy rejection comes from the 1,260 KiB gate");

    const auto p150_validation =
        hyrender::validate_l1_layout(map, kP150BudgetBytes, kP150CapacityBytes);
    check(p150_validation.ok, "Full120 3D validates under P150 1,500 KiB / 1,536 KiB");
    check(p150_validation.errors.empty(), "Full120 3D P150 validation has no errors");
    check(p150_validation.total_bytes == 1532160u,
          "P150 validation reports Full120 3D total");
    check(p150_validation.budget_bytes == kP150BudgetBytes,
          "P150 validation reports 1,500 KiB budget");
    check(p150_validation.capacity_bytes == kP150CapacityBytes,
          "P150 validation reports 1,536 KiB capacity");
    check(kP150CapacityBytes == hyrender::kBlackholeL1Bytes,
          "P150 capacity matches Blackhole L1 bytes");
    check(map.total_cb_bytes <= kP150BudgetBytes,
          "Full120 3D total <= 1,500 KiB P150 budget");
    check(map.total_cb_bytes <= kP150CapacityBytes,
          "Full120 3D total <= 1,536 KiB P150 capacity");
    check(kP150CapacityBytes - map.total_cb_bytes == 40704u,
          "Full120 3D leaves 39.75 KiB P150 headroom");
    check(kP150BudgetBytes - map.total_cb_bytes == 3840u,
          "Full120 3D leaves 3.75 KiB budget headroom");

    std::cout << "L1 BlackholeP150Full120 3D-game: " << map.total_cb_bytes
              << " B (" << (static_cast<double>(map.total_cb_bytes) / 1024.0)
              << " KiB), budget " << (kP150BudgetBytes / 1024u)
              << " KiB, capacity " << (kP150CapacityBytes / 1024u) << " KiB\n";
}

void check_existing_make_l1_memory_map_unchanged() {
    const auto legacy_map = hyrender::make_l1_memory_map(10u, 12u, 192u, 96u, 32u, 6u);
    check(legacy_map.total_cb_bytes == 1455872u,
          "existing 32 B/px make_l1_memory_map total remains 1,455,872 B");
    check(legacy_map.buffers[0].bytes == 393216u,
          "existing make_l1_memory_map c0 remains 393,216 B");
    check(legacy_map.buffers[2].bytes == 304640u,
          "existing make_l1_memory_map c2 remains 304,640 B");
}

} // namespace

int main() {
    std::cout << "=== Gate G4: Full120 3D-game 48 B/px L1 memory map ===\n";
    check_full120_3d_layout();
    check_existing_make_l1_memory_map_unchanged();
    if (g_failures == 0) {
        std::cout << "PASS: Gate G4\n";
        return 0;
    }
    std::cerr << "FAILED: Gate G4 with " << g_failures << " failure(s)\n";
    return 1;
}
