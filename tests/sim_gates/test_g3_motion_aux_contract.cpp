#include "hyrender/gbuffer_contract.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

void check_contract_layout() {
    check(sizeof(hyrender::MotionAuxStick) == 16u, "MotionAuxStick is 16 bytes");
    check(sizeof(hyrender::MotionAuxStick) == hyrender::kMotionAuxStickBytes,
          "MotionAuxStick size matches kMotionAuxStickBytes");
    check(alignof(hyrender::MotionAuxStick) == 16u, "MotionAuxStick is 16-byte aligned");
    check(hyrender::kMotionAuxHalfChannels == 4u, "four FP16 motion-vector channels");
    check(hyrender::kMotionAuxMaskChannels == 3u, "three auxiliary mask channels");

    check(hyrender::kGBufferStickBytes == 32u, "shading stick is 32 bytes");
    check(hyrender::kInputBytesPerInputPixel3DGame == 48u,
          "3D-game input contract is 48 B/px");
    check(hyrender::kGBufferStickBytes + sizeof(hyrender::MotionAuxStick) == 48u,
          "32 B shading stick + 16 B auxiliary stick = 48 B/px");
    check(sizeof(hyrender::PackedPixelStick) + sizeof(hyrender::MotionAuxStick) == 48u,
          "packed shading and auxiliary sticks total 48 B/px");

    check(offsetof(hyrender::MotionAuxStick, camera_mv) == 0u, "camera_mv offset 0");
    check(offsetof(hyrender::MotionAuxStick, object_mv) == 4u, "object_mv offset 4");
    check(offsetof(hyrender::MotionAuxStick, linear_depth) == 8u, "linear_depth offset 8");
    check(offsetof(hyrender::MotionAuxStick, occlusion_mask) == 10u, "occlusion_mask offset 10");
    check(offsetof(hyrender::MotionAuxStick, ui_mask) == 12u, "ui_mask offset 12");
    check(offsetof(hyrender::MotionAuxStick, reactive_disocclusion_mask) == 14u,
          "reactive_disocclusion_mask offset 14");

    // Runtime alignment and stride of contiguous auxiliary sticks.
    std::array<hyrender::MotionAuxStick, 2> sticks{};
    const auto addr0 = reinterpret_cast<std::uintptr_t>(&sticks[0]);
    const auto addr1 = reinterpret_cast<std::uintptr_t>(&sticks[1]);
    check((addr0 % 16u) == 0u, "stack MotionAuxStick 16-byte aligned");
    check((addr1 % 16u) == 0u, "second MotionAuxStick 16-byte aligned");
    check((addr1 - addr0) == 16u, "contiguous MotionAuxStick stride is 16 bytes");
    check(sizeof(sticks) == 32u, "two auxiliary sticks occupy 32 bytes");

    // Field pointers land at the contract byte offsets.
    hyrender::MotionAuxStick stick{};
    const auto* base = reinterpret_cast<const std::uint8_t*>(&stick);
    check(reinterpret_cast<const std::uint8_t*>(&stick.camera_mv[0]) - base == 0,
          "camera_mv starts at byte 0");
    check(reinterpret_cast<const std::uint8_t*>(&stick.object_mv[0]) - base == 4,
          "object_mv starts at byte 4");
    check(reinterpret_cast<const std::uint8_t*>(&stick.linear_depth) - base == 8,
          "linear_depth starts at byte 8");
    check(reinterpret_cast<const std::uint8_t*>(&stick.occlusion_mask) - base == 10,
          "occlusion_mask starts at byte 10");
    check(reinterpret_cast<const std::uint8_t*>(&stick.ui_mask) - base == 12,
          "ui_mask starts at byte 12");
    check(reinterpret_cast<const std::uint8_t*>(&stick.reactive_disocclusion_mask) - base == 14,
          "reactive_disocclusion_mask starts at byte 14");

    // Byte-layout round trip independent of host endianness.
    std::array<std::uint8_t, 16> raw{};
    for (std::size_t i = 0; i < raw.size(); ++i) {
        raw[i] = static_cast<std::uint8_t>(0x80u + i);
    }
    hyrender::MotionAuxStick from_bytes{};
    std::memcpy(&from_bytes, raw.data(), raw.size());
    auto read_u16 = [&raw](std::size_t offset) {
        std::uint16_t value = 0;
        std::memcpy(&value, raw.data() + offset, sizeof(value));
        return value;
    };
    check(from_bytes.camera_mv[0] == read_u16(0) && from_bytes.camera_mv[1] == read_u16(2),
          "camera_mv occupies bytes 0..3");
    check(from_bytes.object_mv[0] == read_u16(4) && from_bytes.object_mv[1] == read_u16(6),
          "object_mv occupies bytes 4..7");
    check(from_bytes.linear_depth == read_u16(8), "linear_depth occupies bytes 8..9");
    check(from_bytes.occlusion_mask == read_u16(10), "occlusion_mask occupies bytes 10..11");
    check(from_bytes.ui_mask == read_u16(12), "ui_mask occupies bytes 12..13");
    check(from_bytes.reactive_disocclusion_mask == read_u16(14),
          "reactive_disocclusion_mask occupies bytes 14..15");
}

void check_motion_half_semantics() {
    hyrender::MotionAuxStick stick{};
    stick.camera_mv[0] = hyrender::float_to_half_bits(1.5f);
    stick.camera_mv[1] = hyrender::float_to_half_bits(-2.0f);
    stick.object_mv[0] = hyrender::float_to_half_bits(0.25f);
    stick.object_mv[1] = hyrender::float_to_half_bits(-0.5f);
    check(hyrender::half_bits_to_float(stick.camera_mv[0]) == 1.5f &&
              hyrender::half_bits_to_float(stick.camera_mv[1]) == -2.0f,
          "camera_mv FP16x2 round trip");
    check(hyrender::half_bits_to_float(stick.object_mv[0]) == 0.25f &&
              hyrender::half_bits_to_float(stick.object_mv[1]) == -0.5f,
          "object_mv FP16x2 round trip");
}

void check_mask_semantics() {
    hyrender::MotionAuxStick stick{};
    check(stick.occlusion_mask == hyrender::kOcclusionMaskNone &&
              stick.ui_mask == hyrender::kUiMaskNone &&
              stick.reactive_disocclusion_mask == hyrender::kReactiveDisocclusionMaskNone,
          "zero-initialized masks are inactive");

    stick.occlusion_mask |= hyrender::kOcclusionMaskOccluded;
    check((stick.occlusion_mask & hyrender::kOcclusionMaskOccluded) != 0u,
          "occlusion bit marks occluded pixel");
    check(stick.ui_mask == hyrender::kUiMaskNone &&
              stick.reactive_disocclusion_mask == hyrender::kReactiveDisocclusionMaskNone,
          "occlusion mask does not affect other mask fields");

    stick.ui_mask |= hyrender::kUiMaskHud;
    check((stick.ui_mask & hyrender::kUiMaskHud) != 0u &&
              (stick.ui_mask & hyrender::kUiMaskSubtitle) == 0u,
          "UI mask distinguishes HUD from subtitle");
    stick.ui_mask |= hyrender::kUiMaskSubtitle;
    check(stick.ui_mask == (hyrender::kUiMaskHud | hyrender::kUiMaskSubtitle),
          "UI mask combines HUD and subtitle bits");

    stick.reactive_disocclusion_mask |= hyrender::kReactiveDisocclusionMaskReactive;
    check((stick.reactive_disocclusion_mask & hyrender::kReactiveDisocclusionMaskReactive) != 0u &&
              (stick.reactive_disocclusion_mask & hyrender::kReactiveDisocclusionMaskDisoccluded) == 0u,
          "reactive disocclusion mask separates reactive and disoccluded bits");
    stick.reactive_disocclusion_mask |= hyrender::kReactiveDisocclusionMaskDisoccluded;
    check(stick.reactive_disocclusion_mask ==
              (hyrender::kReactiveDisocclusionMaskReactive |
               hyrender::kReactiveDisocclusionMaskDisoccluded),
          "reactive disocclusion mask combines both bits");
    check(stick.occlusion_mask == hyrender::kOcclusionMaskOccluded &&
              stick.ui_mask == (hyrender::kUiMaskHud | hyrender::kUiMaskSubtitle),
          "mask writes remain isolated per field");

    // Each mask field is a full 16-bit bitset.
    stick.ui_mask = 0x8000u;
    check((stick.ui_mask & 0x8000u) != 0u, "ui_mask carries all 16 bits");
    check(stick.occlusion_mask == hyrender::kOcclusionMaskOccluded,
          "high bit in ui_mask does not bleed into occlusion_mask");
}

} // namespace

int main() {
    std::cout << "=== Gate G3: 3D-game motion/mask auxiliary stream contract ===\n";
    check_contract_layout();
    check_motion_half_semantics();
    check_mask_semantics();
    if (g_failures == 0) {
        std::cout << "PASS: Gate G3\n";
        return 0;
    }
    std::cerr << "FAILED: Gate G3 with " << g_failures << " failure(s)\n";
    return 1;
}
