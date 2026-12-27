#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hyrender {

inline constexpr uint32_t kBfp8TileSide = 32;
inline constexpr uint32_t kBfp8TileElements = 1024;
inline constexpr uint32_t kBfp8BlockElements = 16;
inline constexpr uint32_t kBfp8BlocksPerTile = kBfp8TileElements / kBfp8BlockElements;
inline constexpr uint32_t kBfp8TileBytes = kBfp8TileElements + kBfp8BlocksPerTile;
inline constexpr uint32_t kReferenceModelTiles = 3;
inline constexpr uint32_t kReferenceModelWeightFloats = kReferenceModelTiles * kBfp8TileElements;

std::vector<uint8_t> pack_bfp8_b_tiles(std::span<const float> weights, uint32_t tile_count);
std::vector<float> unpack_bfp8_b_tiles(std::span<const uint8_t> packed, uint32_t tile_count);
std::vector<float> make_reference_model_weights();
std::vector<uint8_t> pack_reference_model_weights();
double cosine_similarity(std::span<const float> a, std::span<const float> b);

} // namespace hyrender

