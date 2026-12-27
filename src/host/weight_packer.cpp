#include "hyrender/weight_packer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace hyrender {

namespace {

[[nodiscard]] uint64_t hash_unit_index(uint64_t index) {
    return (index * 2654435761ull) % 1000ull;
}

[[nodiscard]] double unit_hash(uint64_t index) {
    return static_cast<double>(hash_unit_index(index)) / 1000.0 - 0.5;
}

[[nodiscard]] int32_t quantize_bfp8(float value, double scale) {
    const double scaled = static_cast<double>(value) / scale;
    const double rounded = std::nearbyint(scaled);
    if (rounded > 127.0) {
        return 127;
    }
    if (rounded < -127.0) {
        return -127;
    }
    return static_cast<int32_t>(rounded);
}

} // namespace

std::vector<uint8_t> pack_bfp8_b_tiles(std::span<const float> weights, uint32_t tile_count) {
    if (tile_count == 0) {
        throw std::invalid_argument("pack_bfp8_b_tiles requires at least one tile");
    }
    const size_t expected = static_cast<size_t>(tile_count) * kBfp8TileElements;
    if (weights.size() != expected) {
        throw std::invalid_argument("pack_bfp8_b_tiles: weight count does not match tile_count");
    }

    std::vector<uint8_t> packed(static_cast<size_t>(tile_count) * kBfp8TileBytes, 0u);
    for (uint32_t tile = 0; tile < tile_count; ++tile) {
        const float* tile_weights = weights.data() + static_cast<size_t>(tile) * kBfp8TileElements;
        uint8_t* tile_bytes = packed.data() + static_cast<size_t>(tile) * kBfp8TileBytes;

        for (uint32_t block = 0; block < kBfp8BlocksPerTile; ++block) {
            const float* values = tile_weights + static_cast<size_t>(block) * kBfp8BlockElements;
            double max_abs = 0.0;
            for (uint32_t i = 0; i < kBfp8BlockElements; ++i) {
                const float v = std::isfinite(values[i]) ? values[i] : 0.0f;
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(v)));
            }

            uint8_t* block_bytes = tile_bytes + static_cast<size_t>(block) * (kBfp8BlockElements + 1u);
            if (max_abs == 0.0) {
                block_bytes[kBfp8BlockElements] = 0u;
                continue;
            }

            // Signed int8 mantissas have no +128 code. Choose the next higher
            // shared exponent so every block maximum maps into [64,128)
            // instead of clipping at +127.
            int exponent = static_cast<int>(std::floor(std::log2(max_abs))) + 1;
            exponent = std::clamp(exponent, -126, 127);
            const uint8_t stored_exp = static_cast<uint8_t>(exponent + 127);
            const double scale = std::ldexp(1.0, exponent - 7);
            for (uint32_t i = 0; i < kBfp8BlockElements; ++i) {
                const float v = std::isfinite(values[i]) ? values[i] : 0.0f;
                const int32_t quantized = quantize_bfp8(v, scale);
                const int8_t signed_byte = static_cast<int8_t>(quantized);
                block_bytes[i] = std::bit_cast<uint8_t>(signed_byte);
            }
            block_bytes[kBfp8BlockElements] = stored_exp;
        }
    }
    return packed;
}

std::vector<float> unpack_bfp8_b_tiles(std::span<const uint8_t> packed, uint32_t tile_count) {
    if (tile_count == 0) {
        throw std::invalid_argument("unpack_bfp8_b_tiles requires at least one tile");
    }
    const size_t expected = static_cast<size_t>(tile_count) * kBfp8TileBytes;
    if (packed.size() != expected) {
        throw std::invalid_argument("unpack_bfp8_b_tiles: byte count does not match tile_count");
    }

    std::vector<float> weights(static_cast<size_t>(tile_count) * kBfp8TileElements, 0.0f);
    for (uint32_t tile = 0; tile < tile_count; ++tile) {
        const uint8_t* tile_bytes = packed.data() + static_cast<size_t>(tile) * kBfp8TileBytes;
        float* tile_weights = weights.data() + static_cast<size_t>(tile) * kBfp8TileElements;
        for (uint32_t block = 0; block < kBfp8BlocksPerTile; ++block) {
            const uint8_t* block_bytes = tile_bytes + static_cast<size_t>(block) * (kBfp8BlockElements + 1u);
            const uint8_t stored_exp = block_bytes[kBfp8BlockElements];
            if (stored_exp == 0u) {
                continue;
            }
            const int exponent = static_cast<int>(stored_exp) - 127;
            const double scale = std::ldexp(1.0, exponent - 7);
            float* values = tile_weights + static_cast<size_t>(block) * kBfp8BlockElements;
            for (uint32_t i = 0; i < kBfp8BlockElements; ++i) {
                const int8_t mantissa = std::bit_cast<int8_t>(block_bytes[i]);
                values[i] = static_cast<float>(static_cast<double>(mantissa) * scale);
            }
        }
    }
    return weights;
}

std::vector<float> make_reference_model_weights() {
    std::vector<float> weights(kReferenceModelWeightFloats, 0.0f);

    // Tile 0: 16x16 projection matrix, flattened as [out][in].
    for (uint32_t o = 0; o < 16; ++o) {
        for (uint32_t i = 0; i < 16; ++i) {
            const uint64_t idx = static_cast<uint64_t>(o) * 16ull + i;
            const double identity = (o == i) ? 0.4 : 0.0;
            weights[idx] = static_cast<float>(identity + 0.2 * unit_hash(idx));
        }
    }

    // Tiles 1+2, indices 0..1151: 3x3 convolution [out=8][in=16][tap=9].
    for (uint32_t oc = 0; oc < 8; ++oc) {
        for (uint32_t ic = 0; ic < 16; ++ic) {
            for (uint32_t tap = 0; tap < 9; ++tap) {
                const uint64_t conv_idx = (static_cast<uint64_t>(oc) * 16ull + ic) * 9ull + tap;
                weights[kBfp8TileElements + static_cast<size_t>(conv_idx)] =
                    static_cast<float>(0.10 * unit_hash(4096ull + conv_idx));
            }
        }
    }

    // Tile 2 offset 128: 12x8 output head [out][in].
    constexpr size_t kOutputHeadOffset = static_cast<size_t>(2u * kBfp8TileElements) + 128u;
    for (uint32_t o = 0; o < 12; ++o) {
        for (uint32_t i = 0; i < 8; ++i) {
            const uint64_t out_idx = static_cast<uint64_t>(o) * 8ull + i;
            const double diagonal = (o % 8u == i) ? 0.5 : 0.0;
            weights[kOutputHeadOffset + static_cast<size_t>(out_idx)] =
                static_cast<float>(diagonal + 0.25 * unit_hash(8192ull + out_idx));
        }
    }
    return weights;
}

std::vector<uint8_t> pack_reference_model_weights() {
    const auto weights = make_reference_model_weights();
    return pack_bfp8_b_tiles(weights, kReferenceModelTiles);
}

std::vector<float> make_full168_reference_weights() {
    std::vector<float> weights(static_cast<size_t>(kFullModelWeightFloats), 0.0f);
    for (uint32_t tile = 0; tile < kFullModelTiles; ++tile) {
        for (uint32_t o = 0; o < 32u; ++o) {
            for (uint32_t i = 0; i < 32u; ++i) {
                const uint64_t idx =
                    static_cast<uint64_t>(tile) * kBfp8TileElements +
                    static_cast<uint64_t>(o) * 32ull + i;
                double value = 0.0;
                if (tile < kStage0TileCount) {
                    // Stage 0: four 32x32 branch projections; the first branch
                    // carries the diagonal identity prior.
                    if (tile == 0u && o == i) {
                        value = 1.0;
                    }
                    value += 0.04 * unit_hash(idx);
                } else if (tile < kStage5TileBase) {
                    // Stage 1..4: 9 spatial taps x 4 branch matrices per layer.
                    // Center-tap branch 0 carries the identity-preserving prior.
                    const uint32_t rel = tile - kStage1TileBase;
                    const uint32_t tap = (rel % kTilesPerRepConvLayer) / 4u;
                    const uint32_t branch = rel % 4u;
                    if (tap == 4u && branch == 0u && o == i) {
                        value = 1.2;
                    }
                    value += 0.03 * unit_hash(idx);
                } else if (tile < kStage6RgbTileBase) {
                    // Stage 5: six two-tile branches over (current, history).
                    if (o == i) {
                        value = 0.1;
                    }
                    value += 0.06 * unit_hash(idx);
                } else if (tile < kStage6HiddenTileBase) {
                    // Stage 6 RGB head: one 32x32 tile per 2x2 subpixel.
                    const uint32_t subpixel = tile - kStage6RgbTileBase;
                    if (o < 3u && i == ((subpixel * 3u + o) % 32u)) {
                        value = 4.0;
                    }
                    value += 0.06 * unit_hash(idx);
                } else {
                    // Stage 6 hidden head: one 32x32 tile per hidden pair.
                    const uint32_t pair = tile - kStage6HiddenTileBase;
                    if (o < 2u && i == ((pair * 2u + o) % 32u)) {
                        value = 4.0;
                    }
                    value += 0.06 * unit_hash(idx);
                }
                weights[static_cast<size_t>(idx)] = static_cast<float>(value);
            }
        }
    }
    return weights;
}

std::vector<uint8_t> pack_full168_reference_weights() {
    const auto weights = make_full168_reference_weights();
    return pack_bfp8_b_tiles(weights, kFullModelTiles);
}

double cosine_similarity(std::span<const float> a, std::span<const float> b) {
    if (a.empty() || a.size() != b.size()) {
        return 0.0;
    }
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = std::isfinite(a[i]) ? static_cast<double>(a[i]) : 0.0;
        const double vb = std::isfinite(b[i]) ? static_cast<double>(b[i]) : 0.0;
        dot += va * vb;
        norm_a += va * va;
        norm_b += vb * vb;
    }
    if (norm_a == 0.0 || norm_b == 0.0) {
        return 0.0;
    }
    return std::clamp(dot / std::sqrt(norm_a * norm_b), -1.0, 1.0);
}

} // namespace hyrender

