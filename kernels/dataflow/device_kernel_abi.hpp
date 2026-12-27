// Kernel-local mirror of include/hyrender/device_kernel_abi.hpp.
// Keep these constants byte-for-byte identical: the host and all three RISC
// threads use this file because TT-Metal JIT compiles the kernel source from
// its own directory and does not propagate the host include path.
#pragma once

#include <cstdint>

namespace hyrender::abi {

inline constexpr uint32_t kSmokeModelTiles = 3u;
inline constexpr uint32_t kFullModelTiles = 168u;
inline constexpr uint32_t kStage0ProjTileBase = 0u;
inline constexpr uint32_t kStage0ProjTileCount = 4u;
inline constexpr uint32_t kRepConvLayers = 4u;
inline constexpr uint32_t kTilesPerRepConvLayer = 36u;
inline constexpr uint32_t kStage1RepConvTileBase = 4u;
inline constexpr uint32_t kStage5TemporalTileBase = 148u;
inline constexpr uint32_t kStage5TemporalTileCount = 12u;
inline constexpr uint32_t kStage6HeadTileBase = 160u;
inline constexpr uint32_t kStage6HeadTileCount = 8u;
inline constexpr uint32_t kStage6RgbHeadTileBase = 160u;
inline constexpr uint32_t kStage6HiddenHeadTileBase = 164u;

inline constexpr uint32_t kSemNorthSlot = 0u;
inline constexpr uint32_t kSemSouthSlot = 1u;
inline constexpr uint32_t kSemEastSlot = 2u;
inline constexpr uint32_t kSemWestSlot = 3u;
inline constexpr uint32_t kSemC8InteriorReadySlot = 4u;
inline constexpr uint32_t kSemC8HaloDoneSlot = 5u;
inline constexpr uint32_t kSemSeedArriveSlot = 6u;
inline constexpr uint32_t kSemSeedReleaseSlot = 7u;

inline constexpr uint32_t kNeighborNorth = 0x1u;
inline constexpr uint32_t kNeighborSouth = 0x2u;
inline constexpr uint32_t kNeighborEast = 0x4u;
inline constexpr uint32_t kNeighborWest = 0x8u;

constexpr uint32_t cyclic_strip_index(uint32_t step,
                                      uint32_t core_gy,
                                      uint32_t num_strips) noexcept {
    return (num_strips == 0u) ? 0u : ((step + core_gy) % num_strips);
}

constexpr uint32_t kStripHeight = 32u;
constexpr uint32_t kInputStride32 = 32u;
constexpr uint32_t kInputStride48 = 48u;
constexpr uint32_t kNumConvLayersFull = 4u;
constexpr uint32_t kNumC8Semaphores = 8u;

} // namespace hyrender::abi
