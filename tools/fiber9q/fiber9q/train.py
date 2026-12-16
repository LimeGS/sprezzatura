"""Deterministic crop stream and restartable FP32 master training."""

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from fiber9.data import _load
from torch.utils.data import DataLoader

from .data import collate
from .export import load, save
from .losses import DEFAULTS, objective
from .model import Fiber9Q
from .quant import schedule


@dataclass(frozen=True)
class Artifact:
    path: Path
    pin: str
    seconds: float
    step: int


def configure(seed):
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def lr_at(peak, step, steps):
    warm = max(1, round(0.05 * steps))
    if step <= warm:
        return peak * step / warm
    return peak * (0.55 + 0.45 * math.cos(math.pi * (step - warm) / (steps - warm)))


def transfer(batch, device):
    return {
        k: v.to(device, non_blocking=True)
        for k, v in batch.items()
        if torch.is_tensor(v)
    }


def fit(
    cohort,
    cfg,
    out,
    device,
    *,
    layers=None,
    parent=None,
    teacher=None,
    until=None,
    warm=None,
    ramp=None,
    loss=None,
    branch=False,
    milestones=(),
):
    """Continue a run, or fork a BF16 prefix before the first nonzero QAT update."""
    steps = cfg["steps"]
    end = steps if until is None else until
    warm = cfg["warm"] if warm is None else warm
    ramp = cfg["ramp"] if ramp is None else ramp
    schedule(end, steps, warm, ramp)
    seed = cfg["seed"]
    configure(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    first = 0
    elapsed = 0.0
    frozen = None
    if parent:
        m, state = load(parent.path, parent.pin, device)
        first = state["step"]
        elapsed = state["seconds"]
        if (
            state["cohort"] != cohort.fingerprint
            or state["training"] != cfg
            or first != parent.step
            or (branch and (state["layers"] or schedule(first, steps, warm, ramp) > 0))
        ):
            raise ValueError("invalid training lineage")
        if not branch:
            if layers is None:
                layers = state["layers"]
            if loss is None:
                loss = state["loss"]
            if (
                state["layers"] != layers
                or state["schedule"] != [warm, ramp]
                or state["teacher"] != (teacher.pin if teacher else None)
            ):
                raise ValueError("incompatible resume policy")
    else:
        m = Fiber9Q(cfg["model"]).to(device)
    layers = {} if layers is None else layers
    m.program(layers)
    weights = {**DEFAULTS, **cfg["loss"], **(loss or {})}
    if not weights["pu_weight"] and not any(
        _load(cohort.manifest.parent, r, cfg["side"])["bg"] is not None
        for r in cohort.splits["train"]
        if r.get("background")
    ):
        raise ValueError("reviewed-only mode needs effective training negatives")
    if parent and not branch and state["loss"] != weights:
        raise ValueError("incompatible loss")
    if teacher:
        frozen, t = load(teacher.path, teacher.pin, device)
        if (
            t["cohort"] != cohort.fingerprint
            or t["layers"]
            or t["step"] != steps
            or t["training"] != cfg
        ):
            raise ValueError("teacher must be the completed independent BF16 control")
        frozen.eval().requires_grad_(False)
        del t
    if (weights["distill_weight"] > 0) != (frozen is not None):
        raise ValueError("teacher and distillation weight must be enabled together")
    if not 0 <= first < end <= steps or cfg["lr"] <= 0 or cfg["clip"] <= 0:
        raise ValueError("invalid training interval or optimization settings")
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in m.parameters() if p.ndim > 1],
                "weight_decay": cfg["decay"],
            },
            {"params": [p for p in m.parameters() if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=cfg["lr"],
        fused=device.startswith("cuda"),
    )
    if parent:
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if device.startswith("cuda") and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
    accum = cfg["accumulate"]
    # A single 3-D window per forward preserves the native tensor scale.
    dataset = cohort.train(
        (end - first) * accum, cfg["side"], seed=seed, start=first * accum
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
        num_workers=cfg["workers"],
        pin_memory=device.startswith("cuda"),
    )
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    it = iter(loader)
    m.train()
    artifacts = {}
    for step in range(first + 1, end + 1):
        lr = lr_at(cfg["lr"], step, steps)
        for group in opt.param_groups:
            group["lr"] = lr
        strength = schedule(step, steps, warm, ramp) if layers else 0.0
        opt.zero_grad(set_to_none=True)
        finite = torch.ones((), device=device, dtype=torch.bool)
        for _ in range(accum):
            batch = transfer(next(it), device)
            x = batch["ct"]
            with torch.no_grad():
                ref = m(x) if strength and weights["consistency_weight"] else None
                target = frozen(x) if strength and frozen is not None else None
            ranges = [] if weights["range_weight"] else None
            y = m(x, layers, mix=strength, ranges=ranges)
            value, stats = objective(
                y, batch, weights, reference=ref, teacher=target, activations=ranges
            )
            finite.logical_and_(torch.isfinite(value.detach()))
            (value / accum).backward()
            del ref, target, y, ranges, batch
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), cfg["clip"], error_if_nonfinite=True
        )
        if not finite:
            raise FloatingPointError("nonfinite training loss")
        opt.step()
        if step % cfg["log_interval"] == 0 or step == end:
            print(
                f"{out.name} {step}/{steps} lr={lr:.5g} mix={strength:.2f} loss={value.item():.5f} grad={norm.item():.4g}",
                flush=True,
            )
        if (
            step in milestones
            or step == end
            or (cfg["checkpoint_interval"] and step % cfg["checkpoint_interval"] == 0)
        ):
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            elapsed += time.perf_counter() - started
            path = out / f"{step:06}.pt"
            pin = save(
                path,
                {
                    "step": step,
                    "seconds": elapsed,
                    "model": m.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device)
                    if device.startswith("cuda")
                    else None,
                    "cohort": cohort.fingerprint,
                    "config": m.config,
                    "training": cfg,
                    "layers": layers,
                    "parent": parent.pin if parent else None,
                    "teacher": teacher.pin if teacher else None,
                    "loss": weights,
                    "schedule": [warm, ramp],
                    "mix": strength,
                    "last_microbatch": {k: v.item() for k, v in stats.items()},
                },
            )
            artifacts[step] = Artifact(path, pin, elapsed, step)
            started = time.perf_counter()
    return artifacts
