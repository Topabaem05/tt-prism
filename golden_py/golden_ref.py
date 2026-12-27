"""Bit-oriented NumPy reference for tt-hyrender's G2 numerical gate.

This module mirrors the reference C++ engine's equations and packed formats:

* 32-byte G-Buffer sticks (16 little-endian uint16 lanes, half fields mixed
  with uint16 material/UV fields),
* BFP8_b 32x32 face tiles (64 blocks x (16 int8 mantissas + 1 shared
  exponent) = 1,088 bytes per tile),
* SiLU projection, clamp-to-edge 3x3 convolution, 12-channel output head,
  light gate + energy clamp, and 2x PixelShuffle,
* R11G11B10 unsigned float packing with 5-bit exponent bias 15 and 6/6/5
  mantissa bits.

NumPy is the only required dependency. A Torch helper is provided lazily when
PyTorch is installed.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import numpy as np

kReferenceModelTiles = 3
kFullModelTiles = 168
kFullModelPackedBytes = kFullModelTiles * 1088
kStage0TileBase = 0
kStage0TileCount = 4
kRepConvLayers = 4
kTilesPerRepConvLayer = 36
kStage1TileBase = 4
kStage5TileBase = 148
kStage5TileCount = 12
kStage6RgbTileBase = 160
kStage6HiddenTileBase = 164
kTileElements = 1024
kTileBytes = 1088
kBlockElements = 16
kBlocksPerTile = 64
kStickBytes = 32
kHiddenChannels = 8


def _unit_hash(index: np.ndarray | int) -> np.ndarray:
    idx = np.asarray(index, dtype=np.uint64)
    return (((idx * np.uint64(2654435761)) % np.uint64(1000)).astype(np.float64) / 1000.0) - 0.5


def reference_model_weights() -> np.ndarray:
    """Return the deterministic 3,072-float reference model weights."""

    weights = np.zeros(kReferenceModelTiles * kTileElements, dtype=np.float32)
    for o in range(16):
        for i in range(16):
            idx = o * 16 + i
            value = (0.4 if o == i else 0.0) + 0.2 * float(_unit_hash(idx))
            weights[idx] = np.float32(value)
    for oc in range(8):
        for ic in range(16):
            for tap in range(9):
                idx = (oc * 16 + ic) * 9 + tap
                value = 0.10 * float(_unit_hash(4096 + idx))
                weights[kTileElements + idx] = np.float32(value)
    out_base = 2 * kTileElements + 128
    for o in range(12):
        for i in range(8):
            idx = o * 8 + i
            value = (0.5 if (o % 8) == i else 0.0) + 0.25 * float(_unit_hash(8192 + idx))
            weights[out_base + idx] = np.float32(value)
    return weights


def full168_reference_weights() -> np.ndarray:
    """Return the deterministic 168-tile (172,032-float) full-model weight bank.

    Layout matches include/hyrender/device_kernel_abi.hpp:

    * tiles 0..3: Stage 0 four 32x32 branch projections
    * tiles 4..147: four RepConv layers x 9 spatial taps x 4 branch tiles
    * tiles 148..159: Stage 5 six (current, history) branch pairs
    * tiles 160..163: Stage 6 four 2x2-subpixel RGB head matrices
    * tiles 164..167: Stage 6 four hidden-pair head matrices
    """

    weights = np.zeros(kFullModelTiles * kTileElements, dtype=np.float32)
    for tile in range(kFullModelTiles):
        for o in range(32):
            for i in range(32):
                idx = tile * kTileElements + o * 32 + i
                value = 0.0
                if tile < kStage0TileCount:
                    if tile == 0 and o == i:
                        value = 1.0
                    value += 0.04 * float(_unit_hash(idx))
                elif tile < kStage5TileBase:
                    rel = tile - kStage1TileBase
                    tap = (rel % kTilesPerRepConvLayer) // 4
                    branch = rel % 4
                    if tap == 4 and branch == 0 and o == i:
                        value = 1.2
                    value += 0.03 * float(_unit_hash(idx))
                elif tile < kStage6RgbTileBase:
                    if o == i:
                        value = 0.1
                    value += 0.06 * float(_unit_hash(idx))
                elif tile < kStage6HiddenTileBase:
                    subpixel = tile - kStage6RgbTileBase
                    if o < 3 and i == ((subpixel * 3 + o) % 32):
                        value = 4.0
                    value += 0.06 * float(_unit_hash(idx))
                else:
                    pair = tile - kStage6HiddenTileBase
                    if o < 2 and i == ((pair * 2 + o) % 32):
                        value = 4.0
                    value += 0.06 * float(_unit_hash(idx))
                weights[idx] = np.float32(value)
    return weights


def pack_full168_reference_weights() -> bytes:
    return pack_bfp8_b_tiles(full168_reference_weights(), kFullModelTiles)


def pack_bfp8_b_tiles(weights: np.ndarray, tile_count: int) -> bytes:
    """Quantize float weights into the canonical 1,088-byte BFP8_b tiles."""

    if tile_count <= 0:
        raise ValueError("tile_count must be positive")
    values = np.asarray(weights, dtype=np.float32).reshape(-1)
    expected = tile_count * kTileElements
    if values.size != expected:
        raise ValueError(f"expected {expected} weights, got {values.size}")
    values = values.reshape(tile_count, kBlocksPerTile, kBlockElements)
    clean = np.where(np.isfinite(values), values, np.float32(0.0)).astype(np.float64)
    max_abs = np.max(np.abs(clean), axis=-1)
    nonzero = max_abs > 0.0
    exponent = np.zeros_like(max_abs, dtype=np.int32)
    exponent[nonzero] = np.floor(np.log2(max_abs[nonzero])).astype(np.int32) + 1
    exponent = np.clip(exponent, -126, 127)
    stored_exp = np.where(nonzero, exponent + 127, 0).astype(np.uint8)
    scale = np.ldexp(1.0, exponent - 7)
    quantized = np.rint(clean / scale[..., None])
    quantized = np.clip(quantized, -127.0, 127.0).astype(np.int8)
    mantissa_bytes = quantized.view(np.uint8)
    block_bytes = np.concatenate((mantissa_bytes, stored_exp[..., None]), axis=-1)
    result = block_bytes.reshape(tile_count, kBlocksPerTile * (kBlockElements + 1))
    return result.astype(np.uint8, copy=False).tobytes(order="C")


def unpack_bfp8_b_tiles(packed: bytes | bytearray | memoryview, tile_count: int) -> np.ndarray:
    """Decode canonical BFP8_b tiles into float32 values."""

    if tile_count <= 0:
        raise ValueError("tile_count must be positive")
    raw = np.frombuffer(packed, dtype=np.uint8)
    expected = tile_count * kTileBytes
    if raw.size != expected:
        raise ValueError(f"expected {expected} packed bytes, got {raw.size}")
    blocks = raw.reshape(tile_count, kBlocksPerTile, kBlockElements + 1)
    mantissas = blocks[..., :kBlockElements].copy().view(np.int8).astype(np.float64)
    stored_exp = blocks[..., kBlockElements].astype(np.int32)
    exponent = stored_exp - 127
    scale = np.ldexp(1.0, exponent - 7)
    decoded = mantissas * scale[..., None]
    decoded[stored_exp == 0] = 0.0
    return decoded.reshape(tile_count * kTileElements).astype(np.float32)


def _mix32_base(x: np.ndarray, y: np.ndarray, frame: int) -> np.ndarray:
    base = (
        x.astype(np.uint64) * np.uint64(73856093)
        + y.astype(np.uint64) * np.uint64(19349663)
        + np.uint64(frame & 0xFFFFFFFF) * np.uint64(83492791)
    ) & np.uint64(0xFFFFFFFF)
    return base.astype(np.uint32)


def make_deterministic_input(
    width: int,
    height: int,
    frame: int = 0,
    zero_light: bool = False,
) -> bytes:
    """Create deterministic 32-byte input sticks for every pixel."""

    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    y, x = np.mgrid[0:height, 0:width]
    base = _mix32_base(x, y, frame)
    channel_hashes = np.empty((height, width, 16), dtype=np.uint32)
    for channel in range(16):
        offset = np.uint32((channel + 1) * 2654435761 & 0xFFFFFFFF)
        channel_hashes[..., channel] = (base + offset) & np.uint32(0xFFFFFFFF)
    unit = (channel_hashes % np.uint32(2001)).astype(np.float32) / 1000.0 - 1.0

    fields = np.zeros((height, width, 16), dtype=np.float64)
    fields[..., 0] = 0.9 * unit[..., 0]
    fields[..., 1] = 0.9 * unit[..., 1]
    fields[..., 2] = 2.0 * unit[..., 2]
    fields[..., 3] = 0.5 * unit[..., 3] + 0.5
    fields[..., 6] = 0.0 if zero_light else 0.35 + 0.15 * unit[..., 6]
    fields[..., 7] = 0.0 if zero_light else 0.20 + 0.10 * unit[..., 7]
    for hidden in range(8):
        fields[..., 8 + hidden] = 0.8 * unit[..., 8 + hidden]

    u16 = np.empty((height, width, 16), dtype=np.uint16)
    half_mask = np.ones(16, dtype=bool)
    half_mask[[4, 5]] = False
    half_values = np.asarray(fields[..., half_mask], dtype=np.float16)
    u16[..., half_mask] = half_values.view(np.uint16)
    u16[..., 4] = (channel_hashes[..., 4] % np.uint32(65536)).astype(np.uint16)
    u16[..., 5] = (channel_hashes[..., 5] % np.uint32(65535)).astype(np.uint16)
    return u16.astype("<u2", copy=False).tobytes(order="C")


def _silu(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    result = np.empty_like(array)
    positive = array >= 0.0
    result[positive] = array[positive] / (np.float32(1.0) + np.exp(-array[positive]))
    exp_negative = np.exp(array[~positive])
    result[~positive] = (array[~positive] * exp_negative) / (np.float32(1.0) + exp_negative)
    return result


def _decode_input(input_bytes: bytes | bytearray | memoryview, width: int, height: int) -> np.ndarray:
    raw = np.frombuffer(input_bytes, dtype=np.uint8)
    expected = width * height * kStickBytes
    if raw.size != expected:
        raise ValueError(f"expected {expected} input bytes for {width}x{height}, got {raw.size}")
    u16 = raw.view("<u2").reshape(height, width, 16)
    half_lanes = np.array([0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype=np.intp)
    half = u16[..., half_lanes].copy().view("<f2").astype(np.float32)
    half = np.nan_to_num(half, nan=65504.0, posinf=65504.0, neginf=-65504.0)
    channels = np.empty((height, width, 16), dtype=np.float32)
    channels[..., half_lanes] = half
    channels[..., 4] = u16[..., 4].astype(np.float32) / np.float32(65535.0)
    channels[..., 5] = u16[..., 5].astype(np.float32) / np.float32(65535.0)
    return channels


def shade_numpy(
    input_bytes: bytes | bytearray | memoryview,
    packed_weights: bytes | bytearray | memoryview,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the NumPy reference pipeline and return (rgb [2H,2W,3], hidden [H,W,8])."""

    if width is None and height is None:
        pixels = len(input_bytes) // kStickBytes
        if pixels == 256 * 256:
            width = height = 256
        else:
            raise ValueError("width and height are required for non-SimMicro inputs")
    elif width is None or height is None:
        raise ValueError("width and height must be provided together")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    weights = unpack_bfp8_b_tiles(packed_weights, kReferenceModelTiles)
    w_proj = weights[:256].reshape(16, 16)
    w_conv = weights[kTileElements : kTileElements + 1152].reshape(8, 16, 9)
    w_out = weights[2 * kTileElements + 128 : 2 * kTileElements + 128 + 96].reshape(12, 8)

    x = _decode_input(input_bytes, width, height)
    projection = _silu(x @ w_proj.T)

    padded = np.pad(projection, ((1, 1), (1, 1), (0, 0)), mode="edge")
    accumulator = np.zeros((height, width, 8), dtype=np.float32)
    for tap in range(9):
        dy, dx = divmod(tap, 3)
        patch = padded[dy : dy + height, dx : dx + width, :]
        accumulator += patch @ w_conv[:, :, tap].T
    hidden = _silu(accumulator)

    output_head = hidden @ w_out.T
    light_x = x[..., 6]
    light_y = x[..., 7]
    light_mag = np.sqrt(light_x * light_x + light_y * light_y)
    gate = np.clip(np.float32(1.5) * light_mag, np.float32(0.0), np.float32(1.0))
    gate = np.where((light_x == 0.0) & (light_y == 0.0), np.float32(0.0), gate)
    subpixels = np.clip(output_head, np.float32(0.0), np.float32(1.0)) * gate[..., None]

    rgb = np.empty((height * 2, width * 2, 3), dtype=np.float32)
    rgb[0::2, 0::2, :] = subpixels[..., 0:3]
    rgb[0::2, 1::2, :] = subpixels[..., 3:6]
    rgb[1::2, 0::2, :] = subpixels[..., 6:9]
    rgb[1::2, 1::2, :] = subpixels[..., 9:12]
    return rgb, hidden


def _decode_aux16(aux_bytes: bytes | bytearray | memoryview, width: int, height: int) -> np.ndarray:
    raw = np.frombuffer(aux_bytes, dtype=np.uint8)
    expected = width * height * 16
    if raw.size != expected:
        raise ValueError(f"expected {expected} aux16 bytes for {width}x{height}, got {raw.size}")
    lanes = raw.view("<u2").reshape(height, width, 8)
    half = lanes[..., :5].copy().view("<f2").astype(np.float32)
    half = np.nan_to_num(half, nan=65504.0, posinf=65504.0, neginf=-65504.0)
    aux = np.zeros((height, width, 8), dtype=np.float32)
    aux[..., :5] = half
    aux[..., 5:8] = lanes[..., 5:8].astype(np.float32)
    return aux


def _full168_input32(
    shade32_bytes: bytes | bytearray | memoryview,
    aux16_bytes_or_none: bytes | bytearray | memoryview | None,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    base = _decode_input(shade32_bytes, width, height)
    x = np.zeros((height, width, 32), dtype=np.float32)
    x[..., :16] = base
    if aux16_bytes_or_none is not None:
        aux = _decode_aux16(aux16_bytes_or_none, width, height)
        x[..., 16:24] = aux
        cam_x = aux[..., 0]
        cam_y = aux[..., 1]
        obj_x = aux[..., 2]
        obj_y = aux[..., 3]
        x[..., 24] = np.abs(cam_x)
        x[..., 25] = np.abs(obj_x)
        x[..., 26] = np.abs(cam_y)
        x[..., 27] = np.abs(obj_y)
        x[..., 28] = ((aux[..., 5].astype(np.int32) & 1) != 0).astype(np.float32)
        x[..., 29] = (aux[..., 6] != 0).astype(np.float32)
        x[..., 30] = (aux[..., 7] != 0).astype(np.float32)
        x[..., 31] = np.sqrt(cam_x * cam_x + cam_y * cam_y + obj_x * obj_x + obj_y * obj_y)
    return base, x


def shade_numpy_full168(
    shade32_bytes: bytes | bytearray | memoryview,
    aux16_bytes_or_none: bytes | bytearray | memoryview | None,
    packed_168_bytes: bytes | bytearray | memoryview,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """NumPy golden for the 168-tile full model (48 B/px aware).

    Returns (rgb [2H,2W,3] float32, hidden [H,W,8] float32).  The deterministic
    architecture is documented in docs/milestone_status.md and
    include/hyrender/device_kernel_abi.hpp; both C++ and the TT-Metal kernels
    use the same 32-channel feature layout.
    """

    if len(packed_168_bytes) != kFullModelPackedBytes:
        raise ValueError(
            f"expected {kFullModelPackedBytes} packed full168 bytes, got {len(packed_168_bytes)}"
        )
    if width is None and height is None:
        pixels = len(shade32_bytes) // kStickBytes
        if pixels == 256 * 256:
            width = height = 256
        else:
            raise ValueError("width and height are required for non-SimMicro inputs")
    elif width is None or height is None:
        raise ValueError("width and height must be provided together")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    tiles = unpack_bfp8_b_tiles(packed_168_bytes, kFullModelTiles).reshape(kFullModelTiles, 32, 32)
    base, x = _full168_input32(shade32_bytes, aux16_bytes_or_none, width, height)
    light_x = x[..., 6]
    light_y = x[..., 7]
    gate = np.clip(np.float32(1.5) * np.sqrt(light_x * light_x + light_y * light_y),
                   np.float32(0.0), np.float32(1.0))
    gate = np.where((light_x == 0.0) & (light_y == 0.0), np.float32(0.0), gate)

    # Stage 0: four branch projections combined deterministically.
    beta0 = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float32)
    acc0 = np.zeros((height, width, 32), dtype=np.float32)
    for branch in range(4):
        acc0 += beta0[branch] * (x @ tiles[branch].T)
    h = _silu(acc0)

    # Stage 1..4: 4 layers x 9 taps x 4 branch matrices, fold branches equally.
    gamma = np.array([0.5, 0.25, 0.15, 0.10], dtype=np.float32)
    for layer in range(kRepConvLayers):
        padded = np.pad(h, ((1, 1), (1, 1), (0, 0)), mode="edge")
        acc = np.zeros((height, width, 32), dtype=np.float32)
        for tap in range(9):
            dy, dx = divmod(tap, 3)
            patch = padded[dy : dy + height, dx : dx + width, :]
            base_tile = kStage1TileBase + layer * kTilesPerRepConvLayer + tap * 4
            for branch in range(4):
                acc += gamma[branch] * (patch @ tiles[base_tile + branch].T)
        h = _silu(np.float32(0.9) * h + acc)

    # Stage 5: temporal confidence fusion (12 tiles = 6 current/history pairs).
    # Match the C++ reference and kernel layout: tile the eight hidden
    # channels four times ([h0..h7, h0..h7, ...]) rather than repeating
    # each scalar four times.
    hist = np.tile(x[..., 8:16], 4)
    if aux16_bytes_or_none is not None:
        aux = _decode_aux16(aux16_bytes_or_none, width, height)
        invalid = (((aux[..., 5].astype(np.int32) & 1) != 0) |
                   (aux[..., 6] != 0) |
                   (aux[..., 7] != 0))
        alpha = np.where(invalid, np.float32(0.0), np.float32(0.35)).astype(np.float32)
    else:
        alpha = np.full((height, width), np.float32(0.35), dtype=np.float32)
    delta = np.array([0.4, 0.25, 0.15, 0.10, 0.07, 0.03], dtype=np.float32)
    tacc = np.zeros((height, width, 32), dtype=np.float32)
    for branch in range(6):
        w_cur = tiles[kStage5TileBase + branch * 2]
        w_hist = tiles[kStage5TileBase + branch * 2 + 1]
        tacc += delta[branch] * ((h @ w_cur.T) + alpha[..., None] * (hist @ w_hist.T))
    fused = _silu(np.float32(0.85) * h + tacc)

    # Stage 6: four RGB subpixel head tiles and four hidden-pair head tiles.
    rgb = np.empty((height * 2, width * 2, 3), dtype=np.float32)
    for subpixel in range(4):
        z = fused @ tiles[kStage6RgbTileBase + subpixel].T
        color = np.clip(z[..., :3], np.float32(0.0), np.float32(1.0)) * gate[..., None]
        if subpixel == 0:
            rgb[0::2, 0::2, :] = color
        elif subpixel == 1:
            rgb[0::2, 1::2, :] = color
        elif subpixel == 2:
            rgb[1::2, 0::2, :] = color
        else:
            rgb[1::2, 1::2, :] = color

    hidden = np.empty((height, width, 8), dtype=np.float32)
    for pair in range(4):
        z = fused @ tiles[kStage6HiddenTileBase + pair].T
        hidden[..., 2 * pair] = _silu(z[..., 0])
        hidden[..., 2 * pair + 1] = _silu(z[..., 1])
    _ = base
    return rgb, hidden


def _encode_ufloat(values: np.ndarray, mantissa_bits: int) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    result = np.zeros(v.shape, dtype=np.uint32)
    mant_mask = (1 << mantissa_bits) - 1
    valid = np.isfinite(v) & (v > 0.0)
    if not np.any(valid):
        return result

    working = v[valid]
    mantissa, exp_plus_one = np.frexp(working)
    exponent = exp_plus_one.astype(np.int32) - 1
    biased = exponent + 15
    out = np.zeros(working.shape, dtype=np.uint32)

    high = biased > 30
    out[high] = np.uint32((30 << mantissa_bits) | mant_mask)

    subnormal = (biased <= 0) & ~high
    if np.any(subnormal):
        sub_exp = 1 - 15 - mantissa_bits
        scale = np.ldexp(np.ones(np.count_nonzero(subnormal), dtype=np.float64), -sub_exp)
        smant = np.rint(working[subnormal] * scale).astype(np.int64)
        smant = np.clip(smant, 0, (1 << mantissa_bits))
        out[subnormal] = np.where(
            smant >= (1 << mantissa_bits),
            np.uint32(1 << mantissa_bits),
            smant.astype(np.uint32),
        )

    normal = ~high & ~subnormal
    if np.any(normal):
        nworking = working[normal]
        nexp = exponent[normal]
        nbiased = biased[normal].astype(np.int32)
        scale = np.ldexp(np.ones(nworking.size, dtype=np.float64), mantissa_bits - nexp)
        nmant = np.rint(nworking * scale).astype(np.int64)
        nmant -= (1 << mantissa_bits)
        carry = nmant >> mantissa_bits
        nbiased += carry.astype(np.int32)
        nmant &= mant_mask
        sat = nbiased > 30
        encoded = ((nbiased.astype(np.uint32) << mantissa_bits) & np.uint32(0xFFFFFFFF)) | nmant.astype(np.uint32)
        encoded = np.where(sat, np.uint32((30 << mantissa_bits) | mant_mask), encoded)
        out[normal] = encoded

    result[valid] = out
    return result


def _decode_ufloat(bits: np.ndarray, mantissa_bits: int) -> np.ndarray:
    b = np.asarray(bits, dtype=np.uint32)
    mant_mask = (1 << mantissa_bits) - 1
    exponent = ((b >> mantissa_bits) & np.uint32(31)).astype(np.int32)
    mantissa = (b & np.uint32(mant_mask)).astype(np.float64)
    values = np.empty(b.shape, dtype=np.float64)
    zero_exp = exponent == 0
    values[zero_exp] = np.ldexp(mantissa[zero_exp], 1 - 15 - mantissa_bits)
    normal = ~zero_exp
    frac = mantissa[normal] / float(1 << mantissa_bits)
    biased = np.where(exponent[normal] >= 31, 30, exponent[normal])
    values[normal] = np.ldexp(1.0 + frac, biased - 15)
    return values.astype(np.float32)


def pack_r11g11b10(rgb: np.ndarray) -> np.ndarray:
    """Pack an array of shape (..., 3) into uint32 R11G11B10 words."""

    array = np.asarray(rgb, dtype=np.float32)
    if array.shape[-1] != 3:
        raise ValueError(f"rgb must have last dimension 3, got {array.shape}")
    r = _encode_ufloat(array[..., 0], 6)
    g = _encode_ufloat(array[..., 1], 6)
    b = _encode_ufloat(array[..., 2], 5)
    return ((b & np.uint32(0x3FF)) << np.uint32(22)) | ((g & np.uint32(0x7FF)) << np.uint32(11)) | (r & np.uint32(0x7FF))


def decode_r11g11b10(words: np.ndarray) -> np.ndarray:
    """Decode uint32 R11G11B10 words into float32 RGB in [0, 65024]."""

    packed = np.asarray(words, dtype=np.uint32)
    r = _decode_ufloat(packed & np.uint32(0x7FF), 6)
    g = _decode_ufloat((packed >> np.uint32(11)) & np.uint32(0x7FF), 6)
    b = _decode_ufloat((packed >> np.uint32(22)) & np.uint32(0x3FF), 5)
    return np.stack((r, g, b), axis=-1).astype(np.float32)


def pcc(reference: np.ndarray, prediction: np.ndarray) -> float:
    """Pearson correlation coefficient over flattened arrays."""

    a = np.asarray(reference, dtype=np.float64).reshape(-1)
    b = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError(f"array sizes differ: {a.size} vs {b.size}")
    if a.size == 0:
        return 0.0
    norm_a = np.linalg.norm(a - a.mean())
    norm_b = np.linalg.norm(b - b.mean())
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.dot(a - a.mean(), b - b.mean()) / (norm_a * norm_b))


def psnr(reference: np.ndarray, prediction: np.ndarray, peak: float = 1.0) -> float:
    """PSNR in dB for [0, peak] values; returns inf for identical arrays."""

    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(prediction, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"array shapes differ: {a.shape} vs {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return math.inf
    return 10.0 * math.log10((peak * peak) / mse)


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def shade_torch(
    input_bytes: bytes | bytearray | memoryview,
    packed_weights: bytes | bytearray | memoryview,
    width: int,
    height: int,
    device: str = "cpu",
) -> Tuple[Any, Any]:
    """Optional PyTorch mirror of :func:`shade_numpy` (lazy torch import)."""

    try:
        import torch
        import torch.nn.functional as functional
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("shade_torch requires PyTorch") from exc

    weights = torch.from_numpy(unpack_bfp8_b_tiles(packed_weights, kReferenceModelTiles)).to(device)
    w_proj = weights[:256].reshape(16, 16)
    w_conv = weights[kTileElements : kTileElements + 1152].reshape(8, 16, 9)
    w_out = weights[2 * kTileElements + 128 : 2 * kTileElements + 128 + 96].reshape(12, 8)

    x_np = _decode_input(input_bytes, width, height)
    x = torch.from_numpy(x_np).to(device)

    def silu(tensor: Any) -> Any:
        return functional.silu(tensor)

    projection = silu(torch.matmul(x, w_proj.T))
    padded = functional.pad(projection.permute(2, 0, 1).unsqueeze(0), (1, 1, 1, 1), mode="replicate")
    padded = padded.squeeze(0).permute(1, 2, 0)
    accumulator = torch.zeros((height, width, 8), dtype=torch.float32, device=device)
    for tap in range(9):
        dy, dx = divmod(tap, 3)
        patch = padded[dy : dy + height, dx : dx + width, :]
        accumulator = accumulator + torch.matmul(patch, w_conv[:, :, tap].T)
    hidden = silu(accumulator)
    output_head = torch.matmul(hidden, w_out.T)

    light_x = x[..., 6]
    light_y = x[..., 7]
    gate = torch.clamp(1.5 * torch.sqrt(light_x * light_x + light_y * light_y), 0.0, 1.0)
    gate = torch.where((light_x == 0.0) & (light_y == 0.0), torch.zeros_like(gate), gate)
    subpixels = torch.clamp(output_head, 0.0, 1.0) * gate[..., None]

    rgb = torch.empty((height * 2, width * 2, 3), dtype=torch.float32, device=device)
    rgb[0::2, 0::2, :] = subpixels[..., 0:3]
    rgb[0::2, 1::2, :] = subpixels[..., 3:6]
    rgb[1::2, 0::2, :] = subpixels[..., 6:9]
    rgb[1::2, 1::2, :] = subpixels[..., 9:12]
    return rgb, hidden


if __name__ == "__main__":
    # Small standalone self-check; the real gate is test_g2_ttsim_numerical.py.
    weights = reference_model_weights()
    packed = pack_bfp8_b_tiles(weights, kReferenceModelTiles)
    restored = unpack_bfp8_b_tiles(packed, kReferenceModelTiles)
    cosine = float(np.dot(weights.astype(np.float64), restored.astype(np.float64)) /
                   (np.linalg.norm(weights.astype(np.float64)) * np.linalg.norm(restored.astype(np.float64))))
    print(f"packed_bytes={len(packed)} bfp8_cosine={cosine:.6f}")
    assert len(packed) == 3 * kTileBytes and cosine >= 0.999
    sample = np.array([[0.0, 0.0, 0.0], [0.5, 1.0, 2.0], [0.1, 65000.0, 0.25]], dtype=np.float32)
    decoded = decode_r11g11b10(pack_r11g11b10(sample))
    print("r11_roundtrip", decoded.tolist())
    full_packed = pack_full168_reference_weights()
    assert len(full_packed) == kFullModelPackedBytes
    restored_full = unpack_bfp8_b_tiles(full_packed, kFullModelTiles)
    full_ref = full168_reference_weights()
    cosine_full = float(np.dot(full_ref.astype(np.float64), restored_full.astype(np.float64)) /
                        (np.linalg.norm(full_ref.astype(np.float64)) *
                         np.linalg.norm(restored_full.astype(np.float64))))
    print(f"full168 packed_bytes={len(full_packed)} bfp8_cosine={cosine_full:.6f}")
    assert cosine_full >= 0.999

