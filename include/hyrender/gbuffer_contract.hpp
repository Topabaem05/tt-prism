#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace hyrender {

inline constexpr uint32_t kGBufferStickBytes = 32;
inline constexpr uint32_t kGBufferHalfChannels = 16;
inline constexpr uint32_t kHiddenChannels = 8;
inline constexpr uint32_t kHiddenBytes = 16;
inline constexpr uint32_t kUpscaleFactor = 2;
inline constexpr uint32_t kOutputWordsPerInputPixel = 4;
inline constexpr uint32_t kOutputBytesPerInputPixel = 16;
// 3D-game input contract: 32 B shading stick + 16 B motion/visibility/UI
// auxiliary stick = 48 B per input pixel.
inline constexpr uint32_t kMotionAuxStickBytes = 16;
inline constexpr uint32_t kMotionAuxHalfChannels = 4;
inline constexpr uint32_t kMotionAuxMaskChannels = 3;
inline constexpr uint32_t kInputBytesPerInputPixel3DGame =
    kGBufferStickBytes + kMotionAuxStickBytes;

struct alignas(32) PackedPixelStick {
    uint16_t oct_normal_xy[2];             // bytes 0x00..0x03
    uint16_t log_depth;                    // bytes 0x04..0x05
    uint16_t roughness_edge_prior;         // bytes 0x06..0x07
    uint16_t mat_id;                       // bytes 0x08..0x09
    uint16_t uv_packed;                    // bytes 0x0a..0x0b
    uint16_t light_dir_env_code[2];        // bytes 0x0c..0x0f
    uint16_t warped_prev_hidden[8];        // bytes 0x10..0x1f
};

struct alignas(16) OutputStick2x {
    uint32_t rgb[4];                       // TL, TR, BL, BR
};

struct alignas(16) HiddenStick {
    uint16_t values[8];
};

// Auxiliary per-pixel stream paired with PackedPixelStick for 3D games. Masks
// are 16-bit bitsets where zero means inactive.
struct alignas(16) MotionAuxStick {
    uint16_t camera_mv[2];                 // bytes 0x00..0x03 FP16x2
    uint16_t object_mv[2];                 // bytes 0x04..0x07 FP16x2
    uint16_t linear_depth;                 // bytes 0x08..0x09
    uint16_t occlusion_mask;               // bytes 0x0a..0x0b
    uint16_t ui_mask;                      // bytes 0x0c..0x0d
    uint16_t reactive_disocclusion_mask;   // bytes 0x0e..0x0f
};

inline constexpr uint16_t kOcclusionMaskNone = 0;
inline constexpr uint16_t kOcclusionMaskOccluded = 1u << 0;
inline constexpr uint16_t kUiMaskNone = 0;
inline constexpr uint16_t kUiMaskHud = 1u << 0;
inline constexpr uint16_t kUiMaskSubtitle = 1u << 1;
inline constexpr uint16_t kReactiveDisocclusionMaskNone = 0;
inline constexpr uint16_t kReactiveDisocclusionMaskReactive = 1u << 0;
inline constexpr uint16_t kReactiveDisocclusionMaskDisoccluded = 1u << 1;

static_assert(sizeof(PackedPixelStick) == kGBufferStickBytes);
static_assert(sizeof(OutputStick2x) == kOutputWordsPerInputPixel * sizeof(uint32_t));
static_assert(sizeof(HiddenStick) == kHiddenChannels * sizeof(uint16_t));
static_assert(kOutputBytesPerInputPixel == sizeof(OutputStick2x));
static_assert(sizeof(MotionAuxStick) == kMotionAuxStickBytes);
static_assert(alignof(MotionAuxStick) == 16u);
static_assert(offsetof(MotionAuxStick, camera_mv) == 0u);
static_assert(offsetof(MotionAuxStick, object_mv) == 4u);
static_assert(offsetof(MotionAuxStick, linear_depth) == 8u);
static_assert(offsetof(MotionAuxStick, occlusion_mask) == 10u);
static_assert(offsetof(MotionAuxStick, ui_mask) == 12u);
static_assert(offsetof(MotionAuxStick, reactive_disocclusion_mask) == 14u);
static_assert(kMotionAuxStickBytes == 16u);
static_assert(kInputBytesPerInputPixel3DGame == 48u);
static_assert(kGBufferStickBytes + sizeof(MotionAuxStick) == 48u);

[[nodiscard]] inline uint16_t float_to_half_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t exp = (bits >> 23u) & 0xffu;
    const uint32_t mant = bits & 0x7fffffu;

    if (exp == 0xffu) {
        // The data contract transports finite values only. Keep infinities and
        // NaNs finite at the largest magnitude with the original sign.
        return static_cast<uint16_t>(sign | 0x7bffu);
    }
    const int32_t half_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (half_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7bffu);
    }
    if (half_exp <= 0) {
        if (half_exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t normalized = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - half_exp);
        uint32_t half_mant = normalized >> shift;
        const uint32_t remainder = normalized & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (remainder > halfway || (remainder == halfway && (half_mant & 1u) != 0u)) {
            ++half_mant;
        }
        if (half_mant == 0x400u) {
            return static_cast<uint16_t>(sign | (1u << 10u));
        }
        return static_cast<uint16_t>(sign | half_mant);
    }

    uint32_t half_mant = mant >> 13u;
    const uint32_t remainder = mant & 0x1fffu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (half_mant & 1u) != 0u)) {
        ++half_mant;
    }
    uint32_t out_exp = static_cast<uint32_t>(half_exp);
    if (half_mant >= 0x400u) {
        half_mant = 0;
        ++out_exp;
        if (out_exp >= 31u) {
            return static_cast<uint16_t>(sign | 0x7bffu);
        }
    }
    return static_cast<uint16_t>(sign | (out_exp << 10u) | half_mant);
}

[[nodiscard]] inline float half_bits_to_float(uint16_t half) {
    const uint32_t sign = (static_cast<uint32_t>(half) & 0x8000u) << 16u;
    const uint32_t exp = (static_cast<uint32_t>(half) >> 10u) & 0x1fu;
    uint32_t mant = static_cast<uint32_t>(half) & 0x3ffu;
    uint32_t out_exp = 0;

    if (exp == 0) {
        if (mant == 0) {
            const uint32_t zero = sign;
            float result = 0.0f;
            std::memcpy(&result, &zero, sizeof(result));
            return result;
        }
        int32_t e = 1 - 15 + 127;
        while ((mant & 0x400u) == 0u) {
            mant <<= 1u;
            --e;
        }
        mant &= 0x3ffu;
        out_exp = static_cast<uint32_t>(e);
    } else if (exp == 31u) {
        // Finite-only decode policy: saturate non-finite encodings.
        const uint32_t saturated = sign | 0x7f7fffffu;
        float result = 0.0f;
        std::memcpy(&result, &saturated, sizeof(result));
        return result;
    } else {
        out_exp = exp - 15u + 127u;
    }
    const uint32_t bits = sign | (out_exp << 23u) | (mant << 13u);
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

inline constexpr uint32_t kR11MantissaBits = 6;
inline constexpr uint32_t kG11MantissaBits = 6;
inline constexpr uint32_t kB10MantissaBits = 5;
inline constexpr int kUFloatExponentBias = 15;
inline constexpr int kUFloatMaxExponent = 30;

namespace detail {

[[nodiscard]] inline uint32_t quantize_round_to_even(double value) {
    if (!(value > 0.0)) {
        return 0;
    }
    const double floor_value = std::floor(value);
    const double fraction = value - floor_value;
    uint64_t rounded = static_cast<uint64_t>(floor_value);
    if (fraction > 0.5 || (fraction == 0.5 && (rounded & 1u) != 0u)) {
        ++rounded;
    }
    if (rounded > std::numeric_limits<uint32_t>::max()) {
        return std::numeric_limits<uint32_t>::max();
    }
    return static_cast<uint32_t>(rounded);
}

[[nodiscard]] inline uint32_t encode_ufloat(float input, uint32_t mantissa_bits) {
    if (!std::isfinite(input) || input <= 0.0f) {
        return 0;
    }
    const uint32_t mant_mask = (1u << mantissa_bits) - 1u;
    double value = static_cast<double>(input);
    const int exponent = static_cast<int>(std::floor(std::log2(value)));
    int biased = exponent + kUFloatExponentBias;
    if (biased > kUFloatMaxExponent) {
        // Finite saturation before the reserved all-ones exponent.
        return (static_cast<uint32_t>(kUFloatMaxExponent) << mantissa_bits) | mant_mask;
    }
    if (biased <= 0) {
        const int subnormal_exp = 1 - kUFloatExponentBias - static_cast<int>(mantissa_bits);
        const double scale = std::ldexp(1.0, -subnormal_exp);
        uint32_t mant = quantize_round_to_even(value * scale);
        if (mant >= (1u << mantissa_bits)) {
            // Rounded up into the smallest normal number.
            return 1u << mantissa_bits;
        }
        return mant;
    }

    const double scale = std::ldexp(1.0, static_cast<int>(mantissa_bits) - exponent);
    uint32_t mant = quantize_round_to_even(value * scale);
    // quantize_round_to_even returns the value scaled by 2^mantissa_bits.
    // Subtract the implicit leading bit for storage.
    if (mant >= (1u << mantissa_bits)) {
        mant -= (1u << mantissa_bits);
    }
    if (mant > mant_mask) {
        const uint32_t carry = mant >> mantissa_bits;
        biased += static_cast<int>(carry);
        mant &= mant_mask;
    }
    if (biased > kUFloatMaxExponent) {
        return (static_cast<uint32_t>(kUFloatMaxExponent) << mantissa_bits) | mant_mask;
    }
    return (static_cast<uint32_t>(biased) << mantissa_bits) | (mant & mant_mask);
}

[[nodiscard]] inline float decode_ufloat(uint32_t bits, uint32_t mantissa_bits) {
    const uint32_t mant_mask = (1u << mantissa_bits) - 1u;
    const uint32_t exp = (bits >> mantissa_bits) & 0x1fu;
    const uint32_t mant = bits & mant_mask;
    if (exp == 0) {
        const int shift = 1 - kUFloatExponentBias - static_cast<int>(mantissa_bits);
        return static_cast<float>(std::ldexp(static_cast<double>(mant), shift));
    }
    if (exp >= 31u) {
        return static_cast<float>(std::ldexp(1.0 + static_cast<double>(mant) / static_cast<double>(1u << mantissa_bits),
                                             kUFloatMaxExponent - kUFloatExponentBias));
    }
    const double value = 1.0 + static_cast<double>(mant) / static_cast<double>(1u << mantissa_bits);
    return static_cast<float>(std::ldexp(value, static_cast<int>(exp) - kUFloatExponentBias));
}

} // namespace detail

[[nodiscard]] inline uint32_t pack_r11g11b10(float r, float g, float b) {
    const uint32_t rb = detail::encode_ufloat(r, kR11MantissaBits);
    const uint32_t gb = detail::encode_ufloat(g, kG11MantissaBits);
    const uint32_t bb = detail::encode_ufloat(b, kB10MantissaBits);
    return (rb & 0x7ffu) | ((gb & 0x7ffu) << 11u) | ((bb & 0x3ffu) << 22u);
}

inline void unpack_r11g11b10(uint32_t packed, float& r, float& g, float& b) {
    r = detail::decode_ufloat(packed & 0x7ffu, kR11MantissaBits);
    g = detail::decode_ufloat((packed >> 11u) & 0x7ffu, kG11MantissaBits);
    b = detail::decode_ufloat((packed >> 22u) & 0x3ffu, kB10MantissaBits);
}

} // namespace hyrender

