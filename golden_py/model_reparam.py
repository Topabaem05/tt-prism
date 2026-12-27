"""PyTorch RepVGG block reparameterization for :mod:`golden_py`.

``RepVGGBlock`` models the training-time structure from *RepVGG: Making VGG-style
ConvNets Great Again*: a 3x3 conv + BatchNorm branch, a 1x1 conv + BatchNorm
branch, and (when ``in_channels == out_channels`` and stride is 1) an identity
branch backed by a BatchNorm.  In deploy mode all branches are folded into a
single 3x3 ``torch.nn.Conv2d`` with merged weight and bias.

PyTorch is an optional dependency.  Importing this module without PyTorch
succeeds; calling a Torch-dependent helper or constructing ``RepVGGBlock``
raises an informative :class:`RuntimeError`.  The module never imports NumPy.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional, Tuple

try:  # pragma: no cover - exercised on installations without PyTorch
    import torch
    from torch import nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
    _TORCH_IMPORT_ERROR: Optional[BaseException] = None
except Exception as _import_error:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False
    _TORCH_IMPORT_ERROR = _import_error


def torch_available() -> bool:
    """Return ``True`` when PyTorch was imported successfully."""

    return TORCH_AVAILABLE


def _require_torch(feature: str) -> None:
    if TORCH_AVAILABLE:
        return
    detail = ""
    if _TORCH_IMPORT_ERROR is not None:
        detail = f" ({type(_TORCH_IMPORT_ERROR).__name__}: {_TORCH_IMPORT_ERROR})"
    raise RuntimeError(
        f"{feature} requires PyTorch, but importing torch failed{detail}. "
        "Install PyTorch (for example, `pip install torch`) to use "
        "golden_py.model_reparam's RepVGG helpers."
    )


def _pair(value: Any, name: str) -> Tuple[int, int]:
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"{name} must be an int or a pair of ints, got {value!r}")
        first, second = value
    else:
        first = second = value
    if isinstance(first, bool) or isinstance(second, bool):
        raise TypeError(f"{name} entries must be integers, got {value!r}")
    try:
        first_int = int(first)
        second_int = int(second)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} entries must be integers, got {value!r}") from exc
    if first_int != first or second_int != second:
        raise TypeError(f"{name} entries must be integers, got {value!r}")
    return first_int, second_int


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer, got {value!r}")
    try:
        value_int = int(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a positive integer, got {value!r}") from exc
    if value_int != value or value_int <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value_int


def _extract_bn_params(bn: Any) -> Tuple[Any, Any, Any, Any, float]:
    """Read ``(gamma, beta, running_mean, running_var, eps)`` from a BN module or mapping."""

    if isinstance(bn, Mapping):
        gamma = bn["weight"] if "weight" in bn else bn.get("gamma")
        beta = bn["bias"] if "bias" in bn else bn.get("beta")
        running_mean = bn.get("running_mean")
        running_var = bn.get("running_var")
        eps = bn.get("eps", 1e-5)
    else:
        gamma = getattr(bn, "weight", None)
        beta = getattr(bn, "bias", None)
        running_mean = getattr(bn, "running_mean", None)
        running_var = getattr(bn, "running_var", None)
        eps = getattr(bn, "eps", 1e-5)
    if running_mean is None or running_var is None:
        raise ValueError(
            "BatchNorm parameters must provide running_mean and running_var; "
            "BatchNorm layers with track_running_stats=False cannot be folded."
        )
    if eps is None:
        eps = 1e-5
    return gamma, beta, running_mean, running_var, float(eps)


def _to_bn_vector(
    value: Any,
    name: str,
    out_channels: int,
    *,
    device: "torch.device",
    dtype: "torch.dtype",
) -> "torch.Tensor":
    if not isinstance(value, torch.Tensor):
        try:
            value = torch.as_tensor(value, device=device, dtype=dtype)
        except Exception as exc:
            raise TypeError(f"BatchNorm {name} must be a tensor or array-like, got {type(value).__name__}") from exc
    value = value.detach().to(device=device, dtype=dtype)
    if value.ndim != 1 or value.shape[0] != out_channels:
        raise ValueError(
            f"BatchNorm {name} must be a 1D tensor of length {out_channels} "
            f"(the conv output channel count), got shape {tuple(value.shape)}"
        )
    return value


def fuse_conv_bn(
    conv_weight: "torch.Tensor",
    conv_bias: Optional["torch.Tensor"],
    bn: Any,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Fold BatchNorm statistics into a 4D convolution weight and its bias.

    Parameters
    ----------
    conv_weight:
        Conv weight with shape ``[out_channels, in_channels / groups, kH, kW]``.
    conv_bias:
        Optional conv bias of shape ``[out_channels]``; pass ``None`` for
        bias-free convolutions.
    bn:
        A ``torch.nn.BatchNorm2d`` (or compatible module exposing ``weight``,
        ``bias``, ``running_mean``, ``running_var`` and ``eps``), or a mapping
        with the same keys (``gamma``/``beta`` aliases are accepted for
        ``weight``/``bias``).  ``weight=None`` / ``bias=None`` behave like
        ``affine=False``.

    Returns
    -------
    ``(fused_weight, fused_bias)`` with the same shape/device/dtype as the
    conv parameters.  The fused weight is ``W * gamma / sqrt(var + eps)`` and
    the fused bias is ``beta - mean * gamma / sqrt(var + eps) + bias * scale``
    (with the bias term omitted when ``conv_bias`` is ``None``).
    """

    _require_torch("fuse_conv_bn")
    if not isinstance(conv_weight, torch.Tensor):
        raise TypeError(f"conv_weight must be a torch.Tensor, got {type(conv_weight).__name__}")
    if conv_weight.ndim != 4:
        raise ValueError(
            "conv_weight must be a 4D tensor [out_channels, in_channels/groups, kH, kW], "
            f"got shape {tuple(conv_weight.shape)}"
        )

    device = conv_weight.device
    dtype = conv_weight.dtype
    out_channels = int(conv_weight.shape[0])
    gamma, beta, running_mean, running_var_raw, eps = _extract_bn_params(bn)

    running_mean = _to_bn_vector(running_mean, "running_mean", out_channels, device=device, dtype=dtype)
    running_var = _to_bn_vector(running_var_raw, "running_var", out_channels, device=device, dtype=dtype)
    if gamma is None:
        gamma = torch.ones(out_channels, device=device, dtype=dtype)
    else:
        gamma = _to_bn_vector(gamma, "weight/gamma", out_channels, device=device, dtype=dtype)
    if beta is None:
        beta = torch.zeros(out_channels, device=device, dtype=dtype)
    else:
        beta = _to_bn_vector(beta, "bias/beta", out_channels, device=device, dtype=dtype)

    with torch.no_grad():
        denom = running_var + eps
        if bool(torch.any(denom <= 0)):
            raise ValueError("BatchNorm running_var + eps must be strictly positive in every channel")
        scale = gamma / torch.sqrt(denom)
        fused_weight = conv_weight.detach() * scale.reshape(-1, 1, 1, 1)
        fused_bias = beta - running_mean * scale
        if conv_bias is not None:
            if not isinstance(conv_bias, torch.Tensor):
                conv_bias = torch.as_tensor(conv_bias, device=device, dtype=dtype)
            conv_bias = conv_bias.detach().to(device=device, dtype=dtype)
            if conv_bias.ndim != 1 or conv_bias.shape[0] != out_channels:
                raise ValueError(
                    f"conv_bias must have shape ({out_channels},), got {tuple(conv_bias.shape)}"
                )
            fused_bias = fused_bias + conv_bias * scale
    return fused_weight, fused_bias


def fuse_conv_bn_module(conv: "nn.Module", bn: Any) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Convenience wrapper around :func:`fuse_conv_bn` for a Conv2d module."""

    _require_torch("fuse_conv_bn_module")
    weight = getattr(conv, "weight", None)
    if weight is None:
        raise TypeError("conv must expose a 4D `weight` parameter")
    return fuse_conv_bn(weight, getattr(conv, "bias", None), bn)


def pad_1x1_to_3x3(kernel_1x1: Optional["torch.Tensor"]) -> Optional["torch.Tensor"]:
    """Zero-pad a 1x1 kernel to 3x3 by placing it at the center tap."""

    _require_torch("pad_1x1_to_3x3")
    if kernel_1x1 is None:
        return None
    if not isinstance(kernel_1x1, torch.Tensor):
        raise TypeError(f"kernel_1x1 must be a torch.Tensor or None, got {type(kernel_1x1).__name__}")
    if kernel_1x1.ndim != 4 or tuple(kernel_1x1.shape[2:]) != (1, 1):
        raise ValueError(
            "kernel_1x1 must have shape [out_channels, in_channels/groups, 1, 1], "
            f"got {tuple(kernel_1x1.shape)}"
        )
    return F.pad(kernel_1x1, (1, 1, 1, 1))


if TORCH_AVAILABLE:

    class RepVGGBlock(nn.Module):
        """Training-time RepVGG block that folds into one 3x3 ``Conv2d``.

        Branches (all with padding 1 for the 3x3 branch and padding 0 for the
        1x1 branch, so spatial sizes agree for every stride):

        * ``rbr_dense``: 3x3 Conv2d + BatchNorm2d
        * ``rbr_1x1``: 1x1 Conv2d + BatchNorm2d
        * ``rbr_identity``: BatchNorm2d only, present iff
          ``in_channels == out_channels`` and stride is 1 in both axes.

        In deploy mode (``deploy=True`` or after :meth:`reparameterize`) the
        block owns only ``rbr_reparam``, a single 3x3 Conv2d with bias.
        """

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: Any = 3,
            stride: Any = 1,
            padding: Any = 1,
            dilation: Any = 1,
            groups: int = 1,
            padding_mode: str = "zeros",
            deploy: bool = False,
            bn_eps: float = 1e-5,
        ) -> None:
            super().__init__()
            in_channels = _positive_int(in_channels, "in_channels")
            out_channels = _positive_int(out_channels, "out_channels")
            groups = _positive_int(groups, "groups")
            if in_channels % groups != 0 or out_channels % groups != 0:
                raise ValueError(
                    f"in_channels ({in_channels}) and out_channels ({out_channels}) "
                    f"must be divisible by groups ({groups})"
                )

            kernel_size_pair = _pair(kernel_size, "kernel_size")
            if kernel_size_pair != (3, 3):
                raise ValueError(
                    f"RepVGGBlock implements 3x3 RepVGG branches; got kernel_size={kernel_size!r}"
                )
            stride_pair = _pair(stride, "stride")
            if stride_pair[0] <= 0 or stride_pair[1] <= 0:
                raise ValueError(f"stride must be positive, got {stride!r}")
            if _pair(dilation, "dilation") != (1, 1):
                raise ValueError(
                    f"RepVGGBlock only supports dilation=1 for 3x3 reparameterization, got {dilation!r}"
                )
            padding_pair = _pair(padding, "padding")
            # RepVGG uses padding 1 on the 3x3 branch and 0 on the 1x1 branch so
            # every stride-preserving branch keeps the input spatial size and
            # the identity BatchNorm branch remains aligned.  Other paddings
            # would break the identity branch whenever Cin == Cout and stride 1.
            if padding_pair != (1, 1):
                raise ValueError(
                    "RepVGGBlock requires padding=1 for the 3x3 branch (the 1x1 branch "
                    f"uses padding=0), got padding={padding!r}"
                )
            if padding_mode != "zeros":
                raise ValueError(
                    f"RepVGGBlock branch fusion requires padding_mode='zeros', got {padding_mode!r}"
                )
            if not isinstance(bn_eps, (int, float)) or isinstance(bn_eps, bool) or bn_eps <= 0:
                raise ValueError(f"bn_eps must be a positive float, got {bn_eps!r}")

            self.in_channels = in_channels
            self.out_channels = out_channels
            self.groups = groups
            self.kernel_size = kernel_size
            self.stride = stride
            self.padding = padding
            self.dilation = dilation
            self.padding_mode = padding_mode
            self.deploy = bool(deploy)
            self._stride_pair = stride_pair
            self._padding_pair = padding_pair
            self._padding_1x1_pair = (0, 0)
            self.nonlinearity = nn.ReLU(inplace=True)

            if self.deploy:
                self.rbr_reparam = self._make_conv(
                    in_channels, out_channels, (3, 3), stride, padding_pair, groups, bias=True
                )
                self.rbr_dense = None
                self.rbr_1x1 = None
                self.rbr_identity = None
            else:
                self.rbr_reparam = None
                self.rbr_dense = self._make_conv_bn(
                    in_channels, out_channels, (3, 3), stride, padding_pair, groups, bn_eps
                )
                self.rbr_1x1 = self._make_conv_bn(
                    in_channels,
                    out_channels,
                    (1, 1),
                    stride,
                    self._padding_1x1_pair,
                    groups,
                    bn_eps,
                )
                self.rbr_identity = (
                    nn.BatchNorm2d(in_channels, eps=bn_eps) if self._has_identity() else None
                )

        def _has_identity(self) -> bool:
            return self.in_channels == self.out_channels and self._stride_pair == (1, 1)

        def _make_conv(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: Tuple[int, int],
            stride: Any,
            padding: Tuple[int, int],
            groups: int,
            *,
            bias: bool,
        ) -> "nn.Conv2d":
            return nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=1,
                groups=groups,
                bias=bias,
                padding_mode=self.padding_mode,
            )

        def _make_conv_bn(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: Tuple[int, int],
            stride: Any,
            padding: Tuple[int, int],
            groups: int,
            bn_eps: float,
        ) -> "nn.Sequential":
            branch = nn.Sequential()
            branch.add_module(
                "conv",
                self._make_conv(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride,
                    padding,
                    groups,
                    bias=False,
                ),
            )
            branch.add_module("bn", nn.BatchNorm2d(out_channels, eps=bn_eps))
            return branch

        def forward(self, inputs: "torch.Tensor") -> "torch.Tensor":
            if self.deploy:
                if self.rbr_reparam is None:
                    raise RuntimeError("RepVGGBlock is in deploy mode but has no rbr_reparam Conv2d")
                return self.nonlinearity(self.rbr_reparam(inputs))

            if self.rbr_dense is None or self.rbr_1x1 is None:
                raise RuntimeError(
                    "RepVGGBlock training branches are missing; construct a new block or call reparameterize()"
                )
            out = self.rbr_dense(inputs) + self.rbr_1x1(inputs)
            if self.rbr_identity is not None:
                out = out + self.rbr_identity(inputs)
            return self.nonlinearity(out)

        def _identity_kernel(self, bn: "nn.BatchNorm2d") -> "torch.Tensor":
            reference = bn.weight if bn.weight is not None else bn.running_mean
            if reference is None:
                raise ValueError(
                    "Identity BatchNorm2d must expose parameters or running statistics to fold"
                )
            device = reference.device
            dtype = reference.dtype
            in_per_group = self.in_channels // self.groups
            kernel = torch.zeros(
                (self.in_channels, in_per_group, 3, 3), device=device, dtype=dtype
            )
            channel_idx = torch.arange(self.in_channels, device=device)
            kernel[channel_idx, channel_idx % in_per_group, 1, 1] = 1.0
            return kernel

        def _fuse_bn_tensor(self, branch: Any) -> Tuple[Optional["torch.Tensor"], Optional["torch.Tensor"]]:
            """Return the 3x3-equivalent ``(kernel, bias)`` contributed by ``branch``."""

            if branch is None:
                return None, None
            if isinstance(branch, (nn.Sequential, tuple, list)):
                if isinstance(branch, nn.Sequential):
                    conv = branch.conv if hasattr(branch, "conv") else branch[0]
                    bn = branch.bn if hasattr(branch, "bn") else branch[1]
                else:
                    conv, bn = branch[0], branch[1]
                return fuse_conv_bn(conv.weight, conv.bias, bn)
            if isinstance(branch, nn.BatchNorm2d) or hasattr(branch, "running_mean"):
                if getattr(branch, "running_mean", None) is None or getattr(branch, "running_var", None) is None:
                    raise ValueError(
                        "Identity BatchNorm2d must track running_mean/running_var to be folded"
                    )
                kernel = self._identity_kernel(branch)
                return fuse_conv_bn(kernel, None, branch)
            raise TypeError(
                "Unsupported RepVGG branch for fusion: expected a Conv2d+BatchNorm2d "
                f"Sequential or an identity BatchNorm2d, got {type(branch).__name__}"
            )

        def get_equivalent_kernel_bias(self) -> Tuple["torch.Tensor", "torch.Tensor"]:
            """Compute the merged 3x3 weight and bias without mutating the block."""

            if self.deploy:
                if self.rbr_reparam is None:
                    raise RuntimeError("RepVGGBlock is in deploy mode but has no rbr_reparam Conv2d")
                bias = self.rbr_reparam.bias
                if bias is None:
                    bias = torch.zeros(
                        self.rbr_reparam.out_channels,
                        device=self.rbr_reparam.weight.device,
                        dtype=self.rbr_reparam.weight.dtype,
                    )
                return self.rbr_reparam.weight.detach().clone(), bias.detach().clone()

            with torch.no_grad():
                kernel, bias = self._fuse_bn_tensor(self.rbr_dense)
                if kernel is None:
                    raise RuntimeError("RepVGGBlock is missing its 3x3 conv+BN branch")

                kernel_1x1, bias_1x1 = self._fuse_bn_tensor(self.rbr_1x1)
                if kernel_1x1 is not None:
                    padded = F.pad(kernel_1x1, (1, 1, 1, 1))
                    kernel = kernel + padded
                    bias = bias + bias_1x1

                kernel_id, bias_id = self._fuse_bn_tensor(self.rbr_identity)
                if kernel_id is not None:
                    kernel = kernel + kernel_id
                    bias = bias + bias_id
            return kernel, bias

        def reparameterize(self) -> "nn.Conv2d":
            """Fold all branches into one 3x3 Conv2d, switch to deploy mode, and return it."""

            if self.deploy:
                if self.rbr_reparam is None:
                    raise RuntimeError("RepVGGBlock is in deploy mode but has no rbr_reparam Conv2d")
                return self.rbr_reparam
            kernel, bias = self.get_equivalent_kernel_bias()
            fused = nn.Conv2d(
                self.in_channels,
                self.out_channels,
                kernel_size=(3, 3),
                stride=self.stride,
                padding=self.padding,
                dilation=1,
                groups=self.groups,
                bias=True,
                padding_mode=self.padding_mode,
                device=kernel.device,
                dtype=kernel.dtype,
            )
            with torch.no_grad():
                fused.weight.copy_(kernel)
                if fused.bias is not None:
                    fused.bias.copy_(bias)
            self.rbr_reparam = fused
            self.deploy = True
            self.rbr_dense = None
            self.rbr_1x1 = None
            self.rbr_identity = None
            return fused

        def switch_to_deploy(self) -> "nn.Conv2d":
            """Alias for :meth:`reparameterize`, matching the reference RepVGG API."""

            return self.reparameterize()

        def fuse(self) -> "nn.Conv2d":
            """Alias for :meth:`reparameterize`."""

            return self.reparameterize()

else:  # pragma: no cover - exercised only without PyTorch

    class RepVGGBlock:  # type: ignore[no-redef]
        """Placeholder that explains the missing PyTorch dependency on construction."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch("RepVGGBlock")


def reparameterize(block: Any) -> "nn.Conv2d":
    """Functional wrapper: fold ``block``'s branches and return its fused Conv2d."""

    _require_torch("reparameterize")
    if not isinstance(block, RepVGGBlock):
        raise TypeError(f"reparameterize() expects a RepVGGBlock, got {type(block).__name__}")
    return block.reparameterize()


def _full168_default_array():
    from . import golden_ref
    return golden_ref.full168_reference_weights().reshape(golden_ref.kFullModelTiles, 1024)


def _merged_repconv_kernel(block: Any):
    """Return a [32,32,3,3] kernel for a RepVGGBlock/Conv2d/array-like block."""

    if TORCH_AVAILABLE and isinstance(block, RepVGGBlock):
        kernel, _bias = block.get_equivalent_kernel_bias()
        return kernel.detach().cpu()
    if TORCH_AVAILABLE and isinstance(block, nn.Conv2d):
        return block.weight.detach().cpu()
    if isinstance(block, Mapping):
        for key in ("rbr_reparam.weight", "weight", "kernel"):
            if key in block:
                block = block[key]
                break
    if TORCH_AVAILABLE and isinstance(block, torch.Tensor):
        return block.detach().cpu()
    return block


def export_reparam_full168_bfp8(state_dict_or_module: Any, out_path: Any) -> bytes:
    """Export four merged RepVGG 3x3 layers plus Stage 0/5/6 into 168 BFP8 tiles.

    The exported layout is frozen by include/hyrender/device_kernel_abi.hpp:
    tiles 0..3 Stage 0, 4..147 four RepConv layers (9 taps x 4 branches),
    148..159 Stage 5 temporal fusion, 160..163 RGB head, 164..167 hidden head.
    A merged 3x3 RepVGG kernel is written into branch 0 of each tap and scaled
    by 1/gamma0 (2x) so the fixed golden branch coefficient gamma0=0.5 yields
    exactly the merged kernel.  Stage 0/5/6 packets may be supplied directly as
    arrays with shapes [4,32,32], [12,32,32], [4,32,32], [4,32,32]; omitted
    packets keep the deterministic reference initialization.
    """

    import numpy as _np
    from pathlib import Path as _Path
    from . import golden_ref

    weights = _full168_default_array().astype(_np.float32).copy()
    source = state_dict_or_module
    blocks = None
    packets: Mapping[str, Any] = {}
    if isinstance(source, Mapping):
        packets = source
        for key in ("repconv_layers", "blocks", "repvgg_layers"):
            if key in source:
                blocks = source[key]
                break
        if blocks is None:
            candidate = []
            for idx in range(4):
                for key in (f"repconv_{idx}", f"repconv.{idx}", f"block{idx}", f"blocks.{idx}"):
                    if key in source:
                        candidate.append(source[key])
                        break
            if len(candidate) == 4:
                blocks = candidate
    else:
        for attr in ("repconv_layers", "blocks", "repvgg_layers"):
            if hasattr(source, attr):
                blocks = getattr(source, attr)
                break
        for attr, key in (("stage0", "stage0"), ("stage5", "stage5"),
                          ("stage6_rgb", "stage6_rgb"), ("stage6_hidden", "stage6_hidden")):
            if hasattr(source, attr):
                packets[key] = getattr(source, attr)

    if blocks is not None:
        if len(blocks) != 4:
            raise ValueError(f"expected 4 RepConv layers, got {len(blocks)}")
        for layer, block in enumerate(blocks):
            kernel = _merged_repconv_kernel(block)
            if TORCH_AVAILABLE and isinstance(kernel, torch.Tensor):
                array = kernel.detach().float().cpu().numpy()
            else:
                array = _np.asarray(kernel, dtype=_np.float32)
            if array.shape != (32, 32, 3, 3):
                raise ValueError(f"RepConv layer {layer} kernel must be [32,32,3,3], got {array.shape}")
            for tap in range(9):
                dy, dx = divmod(tap, 3)
                tile = golden_ref.kStage1TileBase + layer * golden_ref.kTilesPerRepConvLayer + tap * 4
                # Fixed gamma[0] = 0.5 in golden/device fusion; scale by 2.
                weights[tile] = (array[:, :, dy, dx] * 2.0).reshape(-1)

    for key, tile_base, tile_count in (
        ("stage0", golden_ref.kStage0TileBase, 4),
        ("stage5", golden_ref.kStage5TileBase, 12),
        ("stage6_rgb", golden_ref.kStage6RgbTileBase, 4),
        ("stage6_hidden", golden_ref.kStage6HiddenTileBase, 4),
    ):
        if key not in packets:
            continue
        value = packets[key]
        if TORCH_AVAILABLE and isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy()
        array = _np.asarray(value, dtype=_np.float32)
        if array.size != tile_count * 1024:
            raise ValueError(f"{key} must contain {tile_count * 1024} weights, got {array.size}")
        weights[tile_base : tile_base + tile_count] = array.reshape(tile_count, 1024)

    packed = golden_ref.pack_bfp8_b_tiles(weights.reshape(-1), golden_ref.kFullModelTiles)
    path = _Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(packed)
    return packed


def _cli() -> None:
    import sys
    if len(sys.argv) >= 4 and sys.argv[1] == "--export-npz":
        import numpy as _np
        with _np.load(sys.argv[2], allow_pickle=False) as data:
            state = {key: data[key] for key in data.files}
        packed = export_reparam_full168_bfp8(state, sys.argv[3])
        print(f"exported full168 RepVGG weights: {len(packed)} bytes -> {sys.argv[3]}")
        return
    if not TORCH_AVAILABLE:
        print(
            "golden_py.model_reparam self-test skipped: PyTorch is not installed "
            f"({type(_TORCH_IMPORT_ERROR).__name__}: {_TORCH_IMPORT_ERROR})."
        )
        return
    _self_test()


def _self_test() -> None:
    import torch as _torch

    _torch.manual_seed(20261227)

    def randomize_bn(bn: "nn.BatchNorm2d") -> None:
        with _torch.no_grad():
            bn.running_mean.copy_(_torch.randn_like(bn.running_mean) * 0.3)
            bn.running_var.copy_(0.5 + _torch.rand_like(bn.running_var))
            if bn.weight is not None:
                bn.weight.copy_(1.0 + 0.2 * _torch.randn_like(bn.weight))
            if bn.bias is not None:
                bn.bias.copy_(0.2 * _torch.randn_like(bn.bias))

    configs = [
        {"name": "8->8 stride 1 (identity)", "in_channels": 8, "out_channels": 8},
        {"name": "8->8 stride 2 (no identity)", "in_channels": 8, "out_channels": 8, "stride": 2},
        {"name": "8->16 stride 1 (Cin != Cout)", "in_channels": 8, "out_channels": 16},
        {"name": "8->8 stride 1 groups=2", "in_channels": 8, "out_channels": 8, "groups": 2},
        {"name": "8->8 stride (1,2) (no identity)", "in_channels": 8, "out_channels": 8, "stride": (1, 2)},
    ]

    for config in configs:
        name = config.pop("name")
        block = RepVGGBlock(**config)
        for branch in (block.rbr_dense, block.rbr_1x1):
            randomize_bn(branch.bn)
        if block.rbr_identity is not None:
            randomize_bn(block.rbr_identity)

        expected_identity = (
            block.in_channels == block.out_channels and _pair(block.stride, "stride") == (1, 1)
        )
        assert (block.rbr_identity is not None) == expected_identity, name

        inputs = _torch.randn(2, block.in_channels, 9, 11)
        stride_h, stride_w = _pair(block.stride, "stride")
        pad_h, pad_w = _pair(block.padding, "padding")
        expected_h = (9 + 2 * pad_h - 3) // stride_h + 1
        expected_w = (11 + 2 * pad_w - 3) // stride_w + 1
        expected_shape = (2, block.out_channels, expected_h, expected_w)
        # Training-mode forward must work (uses batch statistics for BN).
        block.train()
        train_out = block(inputs)
        assert train_out.shape == expected_shape, (name, train_out.shape, expected_shape)
        assert _torch.isfinite(train_out).all(), name

        block.eval()
        with _torch.no_grad():
            ref_out = block(inputs)
            kernel, bias = block.get_equivalent_kernel_bias()
            assert kernel.shape == (block.out_channels, block.in_channels // block.groups, 3, 3), name
            assert bias.shape == (block.out_channels,), name
            assert kernel.requires_grad is False and bias.requires_grad is False, name

            fused_eager = _torch.relu(
                _torch.nn.functional.conv2d(
                    inputs,
                    kernel,
                    bias,
                    stride=block.stride,
                    padding=_pair(block.padding, "padding"),
                    groups=block.groups,
                )
            )
            max_err = float((ref_out - fused_eager).abs().max())
            assert max_err < 1e-4, f"{name}: manual fusion mismatch {max_err}"

            fused = block.reparameterize()
            assert isinstance(fused, nn.Conv2d), name
            assert block.deploy is True, name
            assert fused.kernel_size == (3, 3), name
            assert fused.bias is not None and tuple(fused.bias.shape) == (block.out_channels,), name
            assert tuple(fused.padding) == _pair(block.padding, "padding"), name
            assert block.rbr_dense is None and block.rbr_1x1 is None and block.rbr_identity is None, name
            assert not any(isinstance(m, nn.BatchNorm2d) for m in block.modules()), name
            assert sum(p.numel() for p in block.parameters()) == fused.weight.numel() + fused.bias.numel(), name

            deploy_out = block(inputs)
            deploy_err = float((ref_out - deploy_out).abs().max())
            assert deploy_err < 1e-4, f"{name}: deploy mismatch {deploy_err}"
            assert _torch.allclose(block.reparameterize().weight, fused.weight), name

        print(f"[ok] {name}: max abs error vs fused Conv2d = {deploy_err:.3e}")

    # Direct 4D conv+BN helper check against the closed-form formula.
    conv = nn.Conv2d(4, 6, 3, padding=1, bias=True)
    bn = nn.BatchNorm2d(6)
    randomize_bn(bn)
    with _torch.no_grad():
        bn.running_var.copy_(0.5 + _torch.rand_like(bn.running_var))
        fused_w, fused_b = fuse_conv_bn(conv.weight, conv.bias, bn)
    assert fused_w.shape == conv.weight.shape and fused_b.shape == (6,)
    assert _torch.allclose(
        fused_w, conv.weight * (bn.weight / _torch.sqrt(bn.running_var + bn.eps)).reshape(-1, 1, 1, 1)
    )
    assert _torch.allclose(
        fused_b,
        bn.bias - bn.running_mean * bn.weight / _torch.sqrt(bn.running_var + bn.eps)
        + conv.bias * bn.weight / _torch.sqrt(bn.running_var + bn.eps),
    )
    print("[ok] fuse_conv_bn 4D weight/bias closed form")

    # Deploy-mode construction and padding/stride sanity.
    deploy_block = RepVGGBlock(4, 8, stride=2, deploy=True)
    deploy_block.eval()
    out = deploy_block(_torch.randn(1, 4, 8, 8))
    assert out.shape == (1, 8, 4, 4)
    print("[ok] deploy-mode construction")
    print("all golden_py.model_reparam self-tests passed")


if __name__ == "__main__":  # pragma: no cover - manual self-test entry point
    _cli()
