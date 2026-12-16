"""A single graph for shadow BF16, QAT, calibration and the native interpreter."""

import ctypes
import math
from collections import Counter
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from . import quant

DEFAULT = {
    "widths": [32, 64, 128, 192],
    "depths": [1, 2, 3, 3],
    "expansion": 2,
    "protect": ["stem", "refine"],
}
TINY = {
    "widths": [8, 32],
    "depths": [0, 1],
    "expansion": 2,
    "protect": ["stem", "refine"],
}


def low(fmt):
    return {"weights": fmt, "activations": fmt}


def graph(widths, depths, expansion, protect):
    """Project before upsampling. Skip paths are read-only until the last sum."""
    if (
        not 1 <= len(widths) <= 4
        or len(widths) != len(depths)
        or type(expansion) is not int
        or not 1 <= expansion <= 4
        or any(
            type(w) is not int or w < 8 or w % 8 or w * expansion > 512 for w in widths
        )
        or any(type(d) is not int or not 0 <= d <= 8 for d in depths)
    ):
        raise ValueError("invalid architecture")
    ops = []

    def emit(name, kind, src, **kw):
        ops.append(dict(id=name, op=kind, src=src, precision="bf16", **kw))
        return name

    def layer(name, src, c, out, k=3, s=1, act="silu"):
        emit(
            name,
            "conv",
            src,
            **{"in": c, "out": out},
            kernel=k,
            stride=s,
            padding=k // 2,
        )
        return emit(
            name + "_n",
            "norm",
            name,
            groups=math.gcd(out // 8, 16),
            eps=1e-5,
            act=act,
            channels=out,
        )

    def residual(name, x, c):
        y = layer(name + "_spatial", x, c, c)
        y = layer(name + "_expand", y, c, c * expansion, 1)
        y = layer(name + "_reduce", y, c * expansion, c, 1, act="none")
        return emit(name + "_sum", "add", y, skip=x)

    x = layer("stem", "input", 1, widths[0])
    skips = []
    for i, (c, depth) in enumerate(zip(widths, depths, strict=True)):
        if i:
            x = layer(f"down{i}", x, widths[i - 1], c, s=2)
        for j in range(depth):
            x = residual(f"enc{i}_{j}", x, c)
        skips.append(x)
    for i in reversed(range(len(widths) - 1)):
        c = widths[i]
        x = layer(f"proj{i}", x, widths[i + 1], c, 1, act="none")
        x = emit(f"up{i}", "resize", x)
        x = emit(f"skip{i}", "add", x, skip=skips[i])
        if depths[i]:
            x = residual(f"dec{i}", x, c)
    x = layer("refine", x, widths[0], widths[0])
    ops.append(
        {
            "id": "head",
            "op": "head",
            "src": x,
            "in": widths[0],
            "out": 16,
            "precision": "fp32",
        }
    )
    if not isinstance(protect, list) or set(protect) - {
        o["id"] for o in ops if o["op"] == "conv"
    }:
        raise ValueError("unknown protected convolution")
    return ops


def bf(x):
    return x.bfloat16().float()


class _Normalize(torch.autograd.Function):
    """Native FP64 moments, FP32 affine, without retaining FP64 volumes for backward."""

    @staticmethod
    def forward(ctx, x, weight, bias, groups, eps):
        z = x.reshape(x.size(0), groups, -1)
        u = z.double()
        mean = u.mean(-1, keepdim=True)
        inv = (
            (
                (u.square().mean(-1, keepdim=True) - mean.square()).clamp_min_(0)
                + ctypes.c_float(eps).value
            )
            .rsqrt_()
            .float()
        )
        y = ((z - mean.float()) * inv).view_as(x)
        ctx.save_for_backward(y, inv, weight)
        return y * weight[None, :, None, None, None] + bias[None, :, None, None, None]

    @staticmethod
    def backward(ctx, dy):
        y, inv, weight = ctx.saved_tensors
        z = y.reshape(*inv.shape[:2], -1)
        g = (dy * weight[None, :, None, None, None]).reshape_as(z)
        dx = inv * (g - g.mean(-1, keepdim=True) - z * (g * z).mean(-1, keepdim=True))
        dims = (0, 2, 3, 4)
        return dx.view_as(y), (dy * y).sum(dims), dy.sum(dims), None, None


class Fiber9Q(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = deepcopy(DEFAULT if config is None else config)
        self.ops = graph(**self.config)
        self.affines = nn.ModuleDict()
        self.norms = nn.ModuleDict()
        self.uses = Counter()
        for o in self.ops:
            name = o["id"]
            self.uses[o["src"]] += 1
            if "skip" in o:
                self.uses[o["skip"]] += 1
            if o["op"] == "conv":
                self.affines[name] = nn.Conv3d(
                    o["in"],
                    o["out"],
                    o["kernel"],
                    o["stride"],
                    o["padding"],
                    bias=False,
                )
            elif o["op"] == "norm":
                n = nn.GroupNorm(o["groups"], o["channels"], o["eps"])
                if name.endswith("_reduce_n"):
                    nn.init.constant_(n.weight, 0.25)
                self.norms[name] = n
        self.head = nn.Conv3d(self.ops[-1]["in"], 16, 1)
        nn.init.zeros_(self.head.bias)

    def check_side(self, side):
        widths = self.config["widths"]
        if not 8 <= side <= 192 or side % (2 ** (len(widths) - 1)):
            raise ValueError("invalid side")
        for i, (width, depth) in enumerate(
            zip(widths, self.config["depths"], strict=True)
        ):
            channels = width * (self.config["expansion"] if depth else 1)
            if channels * (side >> i) ** 3 > 2**31 - 1:
                raise ValueError("tensor stride exceeds cuDNN limit")

    def eligible(self):
        result = {}
        for name, m in self.affines.items():
            k = m.weight[0].numel()
            if name in self.config["protect"] or k % 16 or m.out_channels % 8:
                continue
            result[name] = (
                ("fp8", "nvfp4")
                if k % 32 == 0 and m.kernel_size == (1, 1, 1) and m.stride == (1, 1, 1)
                else ("fp8",)
            )
        return result

    def program(self, layers=None):
        layers = {} if layers is None else layers
        allowed = self.eligible()
        if set(layers) - {o["id"] for o in self.ops}:
            raise ValueError("unknown operation")
        result = []
        for o in self.ops:
            name = o["id"]
            spec = layers.get(name, {})
            if o["op"] == "conv":
                p = spec.get("weights", "bf16")
                if (
                    p != spec.get("activations", "bf16")
                    or (p != "bf16" and p not in allowed.get(name, ()))
                    or set(spec)
                    - {
                        "weights",
                        "activations",
                        "weight_clip",
                        "activation_clip",
                        "smoothquant_alpha",
                        "smoothquant_pow2",
                        "input_max",
                    }
                    or (p == "bf16" and set(spec) - {"weights", "activations"})
                ):
                    raise ValueError(f"unsupported precision for {name}")
            else:
                p = spec.get("precision", o["precision"])
                if p not in ("bf16", "fp32") or set(spec) - {"precision"}:
                    raise ValueError(f"unsupported precision for {name}")
            result.append({**o, "precision": p})
        return result

    def _affine(self, o, x, spec, mix):
        w = self.affines[o["id"]].weight
        s, p = o["stride"], o["padding"]
        if mix > 0 and o["precision"] != "bf16":
            q = quant.conv(x, w, None, spec, stride=s, padding=p)
            if mix == 1:
                return q
        # BF16 operands, FP32 accumulation, BF16 output. Keep FP32 master tensors.
        if x.is_cuda:
            y = F.conv3d(x.bfloat16(), w.bfloat16(), stride=s, padding=p).float()
        else:
            y = bf(F.conv3d(bf(x), bf(w), stride=s, padding=p))
        return torch.lerp(y, q, mix) if mix > 0 and o["precision"] != "bf16" else y

    def forward(self, x, layers=None, *, mix=1.0, observe=None, ranges=None):
        side = x.shape[-1]
        if (
            x.ndim != 5
            or x.shape[1] != 1
            or x.shape[-3:] != (side,) * 3
            or not 0 <= mix <= 1
        ):
            raise ValueError("expected aligned, cubic N1ZYX and mix in [0,1]")
        layers = {} if layers is None else layers
        self.check_side(side)
        acts = {"input": bf(x)}
        uses = self.uses.copy()

        def take(name):
            uses[name] -= 1
            return acts[name] if uses[name] else acts.pop(name)

        for o in self.program(layers):
            x = take(o["src"])
            name, kind = o["id"], o["op"]
            if kind == "conv":
                if ranges is not None and name not in self.config["protect"]:
                    from .losses import range_penalty

                    ranges.append(range_penalty(x))

                def operation(o=o, x=x, name=name):
                    return self._affine(o, x, layers.get(name, {}), mix)

                y = operation() if observe is None else observe(name, x, operation)
                del operation
            elif kind == "norm":
                norm = self.norms[name]
                y = _Normalize.apply(
                    x.float(), norm.weight, norm.bias, norm.num_groups, norm.eps
                )
                if o["act"] == "silu":
                    y = F.silu(y)
            elif kind == "add":
                y = x + take(o["skip"])
            elif kind == "resize":
                y = F.interpolate(
                    x, scale_factor=2, mode="trilinear", align_corners=False
                )
            elif o["precision"] == "fp32":
                y = self.head(x)
            else:
                y = F.conv3d(bf(x), bf(self.head.weight), bf(self.head.bias))
            acts[name] = bf(y) if kind != "conv" and o["precision"] == "bf16" else y
        return acts["head"]
