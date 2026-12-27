"""Deterministic NumPy reference for 3D-game temporal SR/frame generation.

The 16-byte MotionAuxStick contract defines camera/object backward motion
vectors in pixels, linear depth, occlusion, UI and reactive/disocclusion mask
bits. A backward vector means: to reconstruct target pixel (x, y), sample the
previous frame at (x + camera_mv + object_mv).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


OCCLUDED = np.uint16(1 << 0)
UI_HUD = np.uint16(1 << 0)
UI_SUBTITLE = np.uint16(1 << 1)
REACTIVE = np.uint16(1 << 0)
DISOCLUDED = np.uint16(1 << 1)


def _half_bits(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float16).view(np.uint16)


def _bits_half(bits: np.ndarray) -> np.ndarray:
    return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float32)


def pack_motion_aux(camera_mv: np.ndarray,
                    object_mv: np.ndarray,
                    linear_depth: np.ndarray,
                    occlusion_mask: np.ndarray,
                    ui_mask: np.ndarray,
                    reactive_disocclusion_mask: np.ndarray) -> bytes:
    """Pack per-pixel arrays into the 16-byte MotionAuxStick stream."""

    cam = np.asarray(camera_mv, dtype=np.float32)
    if cam.ndim != 3 or cam.shape[-1] != 2:
        raise ValueError("camera_mv must have shape [H,W,2]")
    h, w, _ = cam.shape
    obj = np.asarray(object_mv, dtype=np.float32)
    if obj.shape != (h, w, 2):
        raise ValueError("object_mv must have shape [H,W,2]")
    if np.asarray(linear_depth).shape != (h, w):
        raise ValueError("linear_depth must have shape [H,W]")
    for name, values in (
        ("occlusion_mask", occlusion_mask), ("ui_mask", ui_mask),
        ("reactive_disocclusion_mask", reactive_disocclusion_mask),
    ):
        if np.asarray(values).shape != (h, w):
            raise ValueError(f"{name} must have shape [H,W]")

    u16 = np.empty((h, w, 8), dtype="<u2")
    u16[..., 0:2] = _half_bits(cam)
    u16[..., 2:4] = _half_bits(obj)
    u16[..., 4] = _half_bits(linear_depth)
    u16[..., 5] = np.asarray(occlusion_mask, dtype=np.uint16)
    u16[..., 6] = np.asarray(ui_mask, dtype=np.uint16)
    u16[..., 7] = np.asarray(reactive_disocclusion_mask, dtype=np.uint16)
    return u16.astype("<u2", copy=False).tobytes(order="C")


def unpack_motion_aux(data: bytes, width: int, height: int) -> Dict[str, np.ndarray]:
    expected = width * height * 16
    if len(data) != expected:
        raise ValueError(f"expected {expected} auxiliary bytes for {width}x{height}, got {len(data)}")
    u16 = np.frombuffer(data, dtype="<u2", count=width * height * 8).reshape(height, width, 8)
    return {
        "camera_mv": _bits_half(u16[..., 0:2]),
        "object_mv": _bits_half(u16[..., 2:4]),
        "linear_depth": _bits_half(u16[..., 4]),
        "occlusion_mask": u16[..., 5].copy(),
        "ui_mask": u16[..., 6].copy(),
        "reactive_disocclusion_mask": u16[..., 7].copy(),
    }


def _bilinear_sample(image: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    """Edge-clamped bilinear sample of [H,W,C] or [H,W] image at float coords."""

    squeeze = image.ndim == 2
    img = image[..., None] if squeeze else image
    h, w, channels = img.shape
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    fx = (sx - x0).astype(np.float32)[..., None]
    fy = (sy - y0).astype(np.float32)[..., None]
    x0 = np.clip(x0, 0, w - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    top = img[y0, x0] * (1.0 - fx) + img[y0, x1] * fx
    bottom = img[y1, x0] * (1.0 - fx) + img[y1, x1] * fx
    out = (top * (1.0 - fy) + bottom * fy).astype(np.float32)
    return out[..., 0] if squeeze else out


def warp_previous(prev_rgb: np.ndarray,
                  prev_hidden: np.ndarray,
                  aux: Dict[str, np.ndarray],
                  width: int,
                  height: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp previous RGB/hidden using camera+object backward motion vectors."""

    rgb = np.asarray(prev_rgb, dtype=np.float32)
    hidden = np.asarray(prev_hidden, dtype=np.float32)
    if rgb.shape[:2] != (height, width) or hidden.shape[:2] != (height, width):
        raise ValueError("previous frame dimensions do not match width/height")
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    mv = aux["camera_mv"] + aux["object_mv"]
    sx = xx + mv[..., 0]
    sy = yy + mv[..., 1]
    in_bounds = (sx >= 0.0) & (sx <= width - 1) & (sy >= 0.0) & (sy <= height - 1)
    occluded = (aux["occlusion_mask"] & OCCLUDED) != 0
    bad_history = (aux["reactive_disocclusion_mask"] & (REACTIVE | DISOCLUDED)) != 0
    valid = in_bounds & ~occluded & ~bad_history
    return (
        _bilinear_sample(rgb, sx, sy),
        _bilinear_sample(hidden, sx, sy),
        valid,
    )


def temporal_sr(prev_rgb: np.ndarray,
                prev_hidden: np.ndarray,
                current_rgb: np.ndarray,
                current_hidden: np.ndarray,
                aux: Dict[str, np.ndarray],
                width: int,
                height: int,
                history_weight: float = 0.35) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Reference temporal SR blend with mask-aware history rejection."""

    cur_rgb = np.asarray(current_rgb, dtype=np.float32)
    cur_hidden = np.asarray(current_hidden, dtype=np.float32)
    warped_rgb, warped_hidden, valid = warp_previous(prev_rgb, prev_hidden, aux, width, height)
    ui = (aux["ui_mask"] & (UI_HUD | UI_SUBTITLE)) != 0
    use_history = (valid & ~ui)[..., None]
    w = np.float32(history_weight)
    out_rgb = np.where(
        use_history,
        w * warped_rgb + (1.0 - w) * cur_rgb,
        cur_rgb,
    ).astype(np.float32)
    out_hidden = np.where(
        use_history,
        w * warped_hidden + (1.0 - w) * cur_hidden,
        cur_hidden,
    ).astype(np.float32)
    stats = {
        "history_valid_fraction": float(np.mean(valid)),
        "history_used_fraction": float(np.mean(valid & ~ui)),
        "ui_fraction": float(np.mean(ui)),
    }
    return out_rgb, out_hidden, stats


def frame_generate(prev_rgb: np.ndarray,
                   next_rgb: np.ndarray,
                   aux_next: Dict[str, np.ndarray],
                   width: int,
                   height: int,
                   alpha: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Generate an intermediate frame between prev/next using next-frame MVs.

    `alpha=0` returns prev and `alpha=1` returns next. UI pixels are forced to
    the next frame; disoccluded/reactive history falls back to next.
    """

    prev = np.asarray(prev_rgb, dtype=np.float32)
    nxt = np.asarray(next_rgb, dtype=np.float32)
    if prev.shape[:2] != (height, width) or nxt.shape[:2] != (height, width):
        raise ValueError("frame dimensions do not match width/height")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0,1]")
    a = np.float32(alpha)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    mv = aux_next["camera_mv"] + aux_next["object_mv"]
    # Sample prev at x + alpha*mv and next at x + (alpha-1)*mv.
    prev_warp = _bilinear_sample(prev, xx + a * mv[..., 0], yy + a * mv[..., 1])
    next_warp = _bilinear_sample(nxt, xx + (a - 1.0) * mv[..., 0], yy + (a - 1.0) * mv[..., 1])
    out = (1.0 - a) * prev_warp + a * next_warp
    fallback = (
        ((aux_next["reactive_disocclusion_mask"] & (REACTIVE | DISOCLUDED)) != 0)
        | ((aux_next["occlusion_mask"] & OCCLUDED) != 0)
        | ((aux_next["ui_mask"] & (UI_HUD | UI_SUBTITLE)) != 0)
    )
    out = np.where(fallback[..., None], nxt, out).astype(np.float32)
    return out, fallback


def pcc(reference: np.ndarray, candidate: np.ndarray) -> float:
    a = np.asarray(reference, dtype=np.float64).ravel()
    b = np.asarray(candidate, dtype=np.float64).ravel()
    if a.size != b.size or a.size == 0:
        raise ValueError("inputs must have equal non-zero size")
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def psnr(reference: np.ndarray, candidate: np.ndarray) -> float:
    diff = np.asarray(candidate, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    mse = float(np.mean(diff * diff))
    if mse < 1e-30:
        return float("inf")
    return float(-10.0 * np.log10(mse))
