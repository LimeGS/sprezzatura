"""Training simulation and byte export for engine/src/nn/quant/gpu.cuh.

Use one activation peak for the entire inference batch. Simulate the packed
product before restoring scales. Dequantizing before the convolution moves
the first BF16 rounding point. Summation order still depends on the backend.
"""

import torch
from torch import Tensor
from torch.nn import functional as F


def schedule(step: int, steps: int, warm: float = 0.7, ramp: float = 0.1) -> float:
    """Return QAT strength for a one-based optimizer update, or zero at step 0."""
    if (
        steps < 1
        or not 0 <= step <= steps
        or not (0 <= warm <= 1 and 0 <= ramp and warm + ramp <= 1)
    ):
        raise ValueError("invalid QAT update or schedule fractions")
    if step <= warm * steps:
        return 0.0
    if not ramp or step >= (warm + ramp) * steps:
        return 1.0
    return min(1.0, (step - warm * steps) / (ramp * steps))


def _policy(w: Tensor, spec: dict) -> tuple[str, float, float]:
    fmt = spec.get("weights", "bf16")
    if (
        fmt not in ("fp32", "bf16", "fp8", "nvfp4")
        or spec.get("activations", fmt) != fmt
    ):
        raise ValueError("use a matched precision pair")
    if spec.get("activation_scale", "tensor") != "tensor" or spec.get(
        "protected_channels"
    ):
        raise ValueError("packed kernels need tensor scaling and whole-layer selection")
    wc = float(spec.get("weight_clip", 1.0))
    ac = float(spec.get("activation_clip", 1.0))
    if not all(2.0**-126 <= f <= 1 for f in (wc, ac)):
        raise ValueError("invalid clip fraction")
    smooth = spec.get("smoothquant_alpha") is not None
    if spec.get("smoothquant_pow2") and not smooth:
        raise ValueError("power-of-two smoothing needs alpha")
    if w.ndim not in (2, 5) or w.numel() == 0:
        raise ValueError("expected a nonempty matrix or 3D convolution weight")
    if fmt in ("fp8", "nvfp4"):
        k = w.numel() // w.size(0)
        if (
            w.size(0) % 8
            or k % (32 if fmt == "nvfp4" else 16)
            or (fmt == "nvfp4" and k != w.size(1))
        ):
            raise ValueError("unsupported packed kernel dimensions")
    elif wc != 1 or ac != 1 or smooth:
        raise ValueError("clipping and smoothing require a packed layer")
    return fmt, wc, ac


def _smooth(w: Tensor, spec: dict) -> Tensor:
    alpha = spec.get("smoothquant_alpha")
    if alpha is None:
        return w.new_ones(w.size(1))
    if not 0 <= alpha <= 1 or spec.get("input_max") is None:
        raise ValueError("SmoothQuant requires alpha in [0,1] and input_max")
    maxima = torch.as_tensor(spec["input_max"], dtype=torch.float64)
    if (
        maxima.shape != (w.size(1),)
        or not ((maxima >= 0) & (maxima <= torch.finfo(torch.float32).max)).all()
    ):
        raise ValueError("invalid SmoothQuant input maxima")
    # Match quant::parse. C++ uses double and rounds half away from zero.
    m = maxima.detach().to(w.device, non_blocking=True)
    wm = w.detach().abs().amax(dim=(0, *range(2, w.ndim))).double()
    ratio = torch.where((m > 0) & (wm > 0), m.pow(alpha) / wm.pow(1 - alpha), 1.0)
    s = ratio.clamp(1 / 4096, 4096)
    if spec.get("smoothquant_pow2"):
        v = s.log2()
        s = torch.exp2(v.trunc() + v.sign() * (v.frac().abs() >= 0.5))
    return s.float()


def _finite(x: Tensor) -> Tensor:
    # CPU checks include export. On CUDA preserve NaN/Inf through the factors
    # and output for the trainer's loss guard. Never sync each layer to host.
    if not x.is_cuda and not torch.isfinite(x).all():
        raise ValueError("nonfinite convolution operand or result")
    return x


def _e4(v: Tensor) -> Tensor:
    # PyTorch E4M3FN casts use nearest-even but may emit NaN on overflow.
    return v.clamp(-448, 448).to(torch.float8_e4m3fn)


def _e2(v: Tensor) -> Tensor:
    # Binary lattice spacing is 1/2 below 2, 1 below 4 and 2 thereafter.
    a = v.abs().clamp_max(6)
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    q = (a / step).round() * step
    # gpu::e2 tests x < 0 before rounding. A literal -0 has no sign bit.
    return torch.where(v < 0, -q, q)


def _encode(v: Tensor, limit: Tensor, fmt: str) -> tuple[Tensor, Tensor, Tensor | None]:
    """Return rounded values, restoration factor and optional group scales.

    For NVFP4 the final axis enumerates reduction channels. A weight limit
    is per output row, while the activation limit is scalar.
    """
    _finite(limit)
    if fmt == "fp8":
        # A tensor divisor avoids reciprocal multiplication by a scalar on CUDA.
        scale = limit / limit.new_full((), 448)
        return _e4(torch.where(scale > 0, v / scale, 0.0)), scale, None
    scale = limit.amax() / limit.new_full((), 2688)
    groups = v.clamp(-limit, limit).unflatten(-1, (-1, 16))
    peak = groups.abs().amax(-1, keepdim=True)
    sf = _e4(torch.where(scale > 0, peak / (6 * scale), 0.0))
    d = scale * sf.float()
    return _e2(torch.where(d > 0, groups / d, 0.0)), scale, sf


def _weight(w: Tensor, fmt: str, wc: float) -> tuple[Tensor, Tensor, Tensor | None]:
    rows = w.detach().flatten(1)
    return _encode(rows, rows.abs().amax(1, keepdim=True) * wc, fmt)


def pack_weight(weight: Tensor, spec: dict) -> dict[str, Tensor]:
    """Pack FP32 master weights. Return CPU tensors in the native CUDA layout."""
    fmt, wc, _ = _policy(weight, spec)
    if fmt not in ("fp8", "nvfp4"):
        raise ValueError("only FP8 and NVFP4 weights are packed")
    w = _finite(weight.detach().cpu().float())
    smooth = _smooth(w, spec)
    w = w * smooth.view(1, -1, *([1] * (w.ndim - 2)))
    q, factor, sf = _weight(w, fmt, wc)
    m = w.size(0)
    result = {"smooth": smooth, "factor": factor.reshape(-1).expand(m)}
    if sf is None:
        result["codes"] = q.view(torch.uint8)
    else:
        # Lower nibble first. Each 128 x 4 scale tile has 32 lanes of 16 bytes.
        levels = q.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        code = torch.bucketize(q.abs(), levels).byte() | (q.signbit().byte() << 3)
        result["codes"] = (code[..., ::2] | (code[..., 1::2] << 4)).flatten(1)
        rows = sf.view(torch.uint8).reshape(m, -1)
        padded = F.pad(rows, (0, -rows.size(1) % 4, 0, -m % 128))
        tiles = padded.view(padded.size(0) // 128, 4, 32, -1, 4)
        result["sf"] = tiles.permute(0, 3, 2, 1, 4).flatten()
    return {k: t.contiguous() for k, t in result.items()}


class _STE(torch.autograd.Function):
    """Use the exact forward value and the derivative of the scaled identity."""

    @staticmethod
    def forward(ctx, master, rounded, scale):
        ctx.save_for_backward(scale)
        return rounded

    @staticmethod
    def backward(ctx, grad):
        (scale,) = ctx.saved_tensors
        return grad if scale is None else grad.float() / scale, None, None


def _bf16(x: Tensor) -> Tensor:
    return _STE.apply(x, x.detach().bfloat16().float(), None)


def _operands(
    x: Tensor, w: Tensor, spec: dict, fmt: str, wc: float, ac: float
) -> tuple[Tensor, Tensor, Tensor]:
    if spec.get("smoothquant_alpha") is not None:
        s = _smooth(w, spec).view(1, -1, 1, 1, 1)
        x, w = x / s, w * s
    qw, sw, sfw = _weight(w, fmt, wc)
    v = x.detach().movedim(1, -1) if fmt == "nvfp4" else x.detach()
    qx, sx, sfx = _encode(v, v.abs().amax() * ac, fmt)
    if sfw is not None:
        qw = qw * sfw.float()
        qx = (qx * sfx.float()).reshape_as(v).movedim(-1, 1)
    # Zero scales have all-zero codes. Unit restoration leaves their product
    # zero and gives a trainable STE even for a freshly initialized zero row.
    sx = torch.where(sx == 0, 1.0, sx)
    sw = torch.where(sw == 0, 1.0, sw).reshape(-1)
    # Keep only a BF16 copy of each rounded operand for cuDNN backward.
    dtype = torch.bfloat16 if x.is_cuda else torch.float32
    a = _STE.apply(x, qx.to(dtype), sx)
    b = _STE.apply(w, qw.to(dtype).reshape_as(w), sw[:, None, None, None, None])
    return a, b, (sx * sw).view(1, -1, 1, 1, 1)


def conv(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    spec: dict,
    stride: int | tuple = 1,
    padding: int | tuple = 0,
) -> Tensor:
    """Run a matched precision pair with FP32 accumulation and NCDHW output."""
    fmt, wc, ac = _policy(weight, spec)
    if x.ndim != 5 or weight.ndim != 5 or x.size(1) != weight.size(1) or not x.numel():
        raise ValueError("expected NCDHW input and matching OIDHW weights")
    if fmt == "nvfp4" and (
        stride not in (1, (1, 1, 1)) or padding not in (0, (0, 0, 0))
    ):
        raise ValueError("NVFP4 requires unpadded, unit-stride pointwise convolution")
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, w = x.float(), weight.float()
        bias = None if bias is None else bias.float()
        if fmt == "fp32":
            return _finite(F.conv3d(x, w, bias, stride, padding))
        restore = None
        if fmt == "bf16":
            if not x.is_cuda:
                x, w = _bf16(x), _bf16(w)
        else:
            x, w, restore = _operands(_bf16(x), w, spec, fmt, wc, ac)
        if x.is_cuda:
            # E4M3 and each E2M1 x E4M3 product fit exactly in BF16.
            # cuDNN accumulates in FP32 and writes the first BF16 product.
            y = F.conv3d(x.bfloat16(), w.bfloat16(), None, stride, padding).float()
        else:
            y = _bf16(F.conv3d(x, w, None, stride, padding))
        if restore is not None:
            y = y * restore
        if bias is not None:
            y = y + bias.view(1, -1, 1, 1, 1)
        return _finite(_bf16(y) if restore is not None or bias is not None else y)
