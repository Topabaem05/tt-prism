#include "hyrender/noc_halo_model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

int g_failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++g_failures;
    }
}

[[nodiscard]] float round_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t lsb = (bits >> 16u) & 1u;
    bits += 0x7fffu + lsb;
    bits &= 0xffff0000u;
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

} // namespace

int main() {
    using namespace hyrender;
    std::cout << "=== Gate G1: 4x4 NoC Halo, 100-frame deadlock and seam check ===\n";

    constexpr uint32_t kGrid = 4;
    constexpr uint32_t kCoreW = 64;
    constexpr uint32_t kCoreH = 64;
    constexpr uint32_t kFrames = 100;
    constexpr uint32_t kWidth = kGrid * kCoreW;
    constexpr uint32_t kHeight = kGrid * kCoreH;
    constexpr uint32_t kChannels = 1;

    NoCHaloModel model(kGrid, kGrid, kCoreW, kCoreH, kChannels);
    check(model.width() == kWidth && model.height() == kHeight, "SimMicro dimensions are 256x256");

    std::array<float, 9> weights{};
    const std::array<float, 9> raw_weights{{0.056f, -0.041f, 0.027f, 0.093f, 0.118f, -0.037f, -0.022f, 0.064f, 0.019f}};
    for (size_t i = 0; i < raw_weights.size(); ++i) {
        weights[i] = round_to_bf16(raw_weights[i]);
    }

    std::vector<float> input(static_cast<size_t>(kWidth) * kHeight);
    std::vector<float> tiled_output(input.size());
    std::vector<float> monolithic(input.size());

    float max_boundary_error = 0.0f;
    float max_all_error = 0.0f;
    float worst_frame_boundary = 0.0f;

    for (uint32_t frame = 0; frame < kFrames; ++frame) {
        for (uint32_t y = 0; y < kHeight; ++y) {
            for (uint32_t x = 0; x < kWidth; ++x) {
                const float phase = static_cast<float>(frame) * 0.031f;
                input[static_cast<size_t>(y) * kWidth + x] =
                    std::sin(0.011f * static_cast<float>(y * kWidth + x) + phase * 3.0f) +
                    0.17f * std::cos(0.023f * static_cast<float>(x) - 0.017f * static_cast<float>(y) + phase);
            }
        }

        if (!model.run_frame(input, weights, tiled_output)) {
            std::cerr << "FAIL: NoC Halo frame " << frame << " did not complete\n";
            ++g_failures;
            break;
        }

        // Independent single-core reference with clamp-to-edge global padding.
        for (uint32_t y = 0; y < kHeight; ++y) {
            for (uint32_t x = 0; x < kWidth; ++x) {
                float acc = 0.0f;
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    const int32_t yy = std::clamp(static_cast<int32_t>(y) + dy, 0, static_cast<int32_t>(kHeight) - 1);
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        const int32_t xx = std::clamp(static_cast<int32_t>(x) + dx, 0, static_cast<int32_t>(kWidth) - 1);
                        const uint32_t tap = static_cast<uint32_t>((dy + 1) * 3 + (dx + 1));
                        acc += input[static_cast<size_t>(yy) * kWidth + static_cast<size_t>(xx)] * weights[tap];
                    }
                }
                monolithic[static_cast<size_t>(y) * kWidth + x] = acc;
            }
        }

        float frame_boundary_error = 0.0f;
        for (uint32_t y = 0; y < kHeight; ++y) {
            for (uint32_t x = 0; x < kWidth; ++x) {
                const size_t idx = static_cast<size_t>(y) * kWidth + x;
                const float error = std::fabs(tiled_output[idx] - monolithic[idx]);
                max_all_error = std::max(max_all_error, error);
                const bool seam_or_edge = (x % kCoreW == 0u) || (x % kCoreW == kCoreW - 1u) ||
                                          (y % kCoreH == 0u) || (y % kCoreH == kCoreH - 1u);
                if (seam_or_edge) {
                    max_boundary_error = std::max(max_boundary_error, error);
                    frame_boundary_error = std::max(frame_boundary_error, error);
                }
            }
        }
        worst_frame_boundary = std::max(worst_frame_boundary, frame_boundary_error);
    }

    const auto stats = model.stats();
    const uint64_t expected_messages_per_frame =
        static_cast<uint64_t>(2u * (kGrid - 1u) * kGrid * kCoreH) + static_cast<uint64_t>(2u * kGrid * (kGrid - 1u));
    const uint64_t expected_waits_per_frame =
        static_cast<uint64_t>(2u * (kGrid - 1u) * kGrid) + static_cast<uint64_t>(2u * kGrid * (kGrid - 1u));
    const uint64_t expected_bytes_per_frame =
        static_cast<uint64_t>(2u * (kGrid - 1u) * kGrid * kCoreH) * 64u +
        static_cast<uint64_t>(2u * kGrid * (kGrid - 1u)) * (kCoreW + 2u) * 64u;

    check(stats.frames_completed == kFrames, "100 consecutive frames completed");
    check(stats.last_frame_completed, "last frame marked complete");
    check(stats.deadlock_timeouts == 0u, "zero deadlock/timeout events");
    check(stats.halo_messages == expected_messages_per_frame * kFrames, "all corner/edge/interior halo messages counted");
    check(stats.semaphore_waits == expected_waits_per_frame * kFrames, "all four-way semaphore waits consumed");
    check(stats.halo_bytes == expected_bytes_per_frame * kFrames, "all halo transfers use 64-byte aligned sticks");
    check(model.last_alignment_errors() == 0u, "zero misaligned NoC offsets");
    check(max_boundary_error <= 1.0e-3f, "max boundary pixel error <= 1e-3");
    check(max_all_error <= 1.0e-3f, "max full-image error <= 1e-3");

    std::cout << "frames=" << stats.frames_completed
              << " timeouts=" << stats.deadlock_timeouts
              << " halo_messages=" << stats.halo_messages
              << " semaphore_waits=" << stats.semaphore_waits
              << " halo_bytes=" << stats.halo_bytes << '\n';
    std::cout << "max_boundary_error=" << max_boundary_error
              << " worst_frame_boundary_error=" << worst_frame_boundary
              << " max_all_error=" << max_all_error
              << " alignment_errors=" << model.last_alignment_errors() << '\n';

    if (g_failures == 0) {
        std::cout << "PASS: Gate G1\n";
        return 0;
    }
    std::cerr << "FAILED: Gate G1 with " << g_failures << " failure(s)\n";
    return 1;
}

