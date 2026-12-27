"""Golden Python reference package for tt-hyrender.

NumPy-only reference math lives in ``golden_py.golden_ref``; the optional
PyTorch RepVGG reparameterization helpers live in ``golden_py.model_reparam``
and remain importable without PyTorch installed.
"""

from __future__ import annotations

import importlib
from typing import Any

from . import model_reparam
from .model_reparam import (
    TORCH_AVAILABLE,
    RepVGGBlock,
    fuse_conv_bn,
    fuse_conv_bn_module,
    pad_1x1_to_3x3,
    reparameterize,
    torch_available,
)

__all__ = [
    "TORCH_AVAILABLE",
    "RepVGGBlock",
    "fuse_conv_bn",
    "fuse_conv_bn_module",
    "model_reparam",
    "pad_1x1_to_3x3",
    "reparameterize",
    "torch_available",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve attributes from ``golden_py.golden_ref`` when available."""

    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    golden_ref_name = f"{__name__}.golden_ref"
    try:
        golden_ref = importlib.import_module(".golden_ref", __name__)
    except ModuleNotFoundError as exc:
        if exc.name == golden_ref_name:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
        raise
    if name == "golden_ref":
        return golden_ref
    try:
        return getattr(golden_ref, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
