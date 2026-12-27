#pragma once

#include "hyrender/device_kernel_abi.hpp"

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
inline constexpr uint32_t kFullModelTiles = abi::kFullModelTiles;
inline constexpr uint32_t kFullModelWeightFloats = kFullModelTiles * kBfp8TileElements;
inline constexpr uint32_t kFullModelPackedBytes = kFullModelTiles * kBfp8TileBytes;
inline constexpr uint32_t kStage0TileBase = abi::kStage0ProjTileBase;
inline constexpr uint32_t kStage0TileCount = abi::kStage0ProjTileCount;
inline constexpr uint32_t kRepConvLayerCount = abi::kRepConvLayers;
inline constexpr uint32_t kTilesPerRepConvLayer = abi::kTilesPerRepConvLayer;
inline constexpr uint32_t kStage1TileBase = abi::kStage1RepConvTileBase;
inline constexpr uint32_t kStage5TileBase = abi::kStage5TemporalTileBase;
inline constexpr uint32_t kStage5TileCount = abi::kStage5TemporalTileCount;
inline constexpr uint32_t kStage6RgbTileBase = abi::kStage6RgbHeadTileBase;
inline constexpr uint32_t kStage6HiddenTileBase = abi::kStage6HiddenHeadTileBase;

std::vector<uint8_t> pack_bfp8_b_tiles(std::span<const float> weights, uint32_t tile_count);
std::vector<float> unpack_bfp8_b_tiles(std::span<const uint8_t> packed, uint32_t tile_count);
std::vector<float> make_reference_model_weights();
std::vector<uint8_t> pack_reference_model_weights();
std::vector<float> make_full168_reference_weights();
std::vector<uint8_t> pack_full168_reference_weights();
double cosine_similarity(std::span<const float> a, std::span<const float> b);

} // namespace hyrender

