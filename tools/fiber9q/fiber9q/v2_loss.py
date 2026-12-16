"""Fiber9Q V2 losses for the BF16 graph. All reductions average patches equally."""

import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F
from fiber9.losses import count, masked, presence, segmentation
from torch import Tensor

from . import losses as base

DEFAULTS = {
    **base.DEFAULTS,
    "consistency_weight": 0.0,
    "family_confidence_weight": 0.2,
    "hard_negative_weight": 0.15,
    "direction_weight": 0.35,
    "connectivity_weight": 0.5,
    "offset_transverse_weight": 0.45,
    "offset_radial_weight": 0.15,
}


def _angle(raw: Tensor, axis: Tensor) -> Tensor:
    """Acute axis angle in radians with a smooth linear loss above eight degrees."""
    # Select a canonical annotation sign for the subgradient at a right angle.
    dominant = axis.gather(1, axis.abs().argmax(dim=1, keepdim=True))
    axis = torch.where(dominant < 0, -axis, axis)
    dot = (raw * axis).sum(1)
    along = torch.where(dot < 0, -dot, dot)
    across = torch.linalg.vector_norm(raw - axis * dot[:, None], dim=1)
    # A collapsed output has a right-angle error and a finite recovery gradient.
    # Outside the tiny ball this is exactly the sign-invariant angular metric.
    missing = (0.05 - torch.linalg.vector_norm(raw, dim=1)).relu()
    angle = torch.atan2(across + missing, along)
    return F.smooth_l1_loss(
        angle, torch.zeros_like(angle), beta=math.radians(8), reduction="none"
    )


def _centres(z: Tensor, batch: base.Batch) -> tuple[Tensor, Tensor]:
    index, valid = base._sites(batch, "centre")
    axis = F.normalize(base._xyz(batch["direction"], index).float(), dim=1)
    known = valid & base._gather(batch["direction_valid"], index).bool()
    direction = masked(_angle(base._xyz(z[:, 4:7], index), axis), known).mean()

    # Penalize low absolute family confidence even when the other family loses.
    family = base._gather(batch["semantic"], index).long()
    v, h = valid & (family == 1), valid & (family == 2)
    logp = base._xyz(z[:, :3], index).log_softmax(1)
    nll = -logp.gather(1, family.clamp(0, 2)[:, None]).squeeze(1)
    focal = nll * torch.expm1(-nll).square()
    active = v.any(1).float() + h.any(1)
    confidence = (masked(focal, v) + masked(focal, h)) / active.clamp_min(1)
    return direction, confidence.mean()


def _offsets(
    z: Tensor, probs: Tensor, batch: base.Batch, use_ridge: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    index, valid = base._sites(batch, "offset")
    valid = valid & base._gather(batch["direction_valid"], index).bool()
    axis = F.normalize(base._xyz(batch["direction"], index).float(), dim=1)
    target = base._xyz(batch["offset"], index).float()
    pred = 0.5 * base._xyz(z[:, 7:10], index).tanh()
    xyz = F.smooth_l1_loss(pred, target, beta=0.1, reduction="none").mean(1)

    # Match the closest displacement to the annotated line in the normal plane.
    # The signed vector term disambiguates points at the same radius.
    def transverse(x: Tensor) -> Tensor:
        return x - (x * axis).sum(1, keepdim=True) * axis

    p, t = transverse(pred), transverse(target)
    radius = F.smooth_l1_loss(
        torch.linalg.vector_norm(p, dim=1),
        torch.linalg.vector_norm(t, dim=1),
        beta=0.1,
        reduction="none",
    )
    distance = torch.linalg.vector_norm(p - t, dim=1)
    cross = F.smooth_l1_loss(
        distance, torch.zeros_like(distance), beta=0.1, reduction="none"
    )
    ridge = (
        base._ridge(probs, batch, index, valid, target)
        if use_ridge
        else z.new_zeros(())
    )
    return (
        masked(xyz, valid).mean(),
        masked(cross, valid).mean(),
        masked(radius, valid).mean(),
        ridge,
    )


def objective(
    logits: Tensor,
    batch: base.Batch,
    cfg: Mapping[str, float],
    *,
    activations: Sequence[Tensor] | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Combine human labels and positive-unlabeled risk. Use sparse edges from collate."""
    if logits.ndim != 5 or logits.shape[1] != 16:
        raise ValueError("Expected [N,16,Z,Y,X] logits")
    if any(a.ndim for a in (activations or ())):
        raise ValueError("Expected scalar range penalties")
    if unknown := set(cfg) - DEFAULTS.keys():
        raise ValueError(f"Unknown loss options: {sorted(unknown)}")
    cfg = {**DEFAULTS, **cfg}
    if (
        not all(
            isinstance(x, (float, int)) and math.isfinite(x) and x >= 0
            for x in cfg.values()
        )
        or not 0 < cfg["coverage"] <= 1
    ):
        raise ValueError("Expected finite nonnegative weights and coverage in (0,1]")
    if cfg["distill_weight"] or cfg["consistency_weight"]:
        raise ValueError("V2 BF16 training has no teacher or quantized branch")
    with torch.autocast(device_type=logits.device.type, enabled=False):
        z = logits.float()
        sem, core = batch["semantic"], batch["centre"].bool()
        bg, exclude = sem == 0, batch.get("pu_exclude")
        semantic = segmentation(
            z[:, :3], core, bg, sem == 1, sem == 2, cfg, exclude
        ).mean()
        centre = presence(z[:, 3], core, bg, cfg, exclude).mean()
        direction, confidence = _centres(z, batch)

        # Focal emphasis applies only to labeled negative edges. Both endpoints
        # can be real centres. A negative edge cannot suppress their presence.
        link = base._gather(z[:, 10:], batch["edge_index"])
        pos, neg = batch["edge_sign"] == 1, batch["edge_sign"] == -1
        cost = F.softplus(link)
        affinity = 0.5 * (masked(F.softplus(-link), pos) + masked(cost, neg)).mean()
        hard = masked(cost * link.sigmoid().square(), neg).mean()
        task = (
            semantic
            + cfg["family_confidence_weight"] * confidence
            + cfg["centre_weight"] * centre
            + cfg["affinity_weight"] * affinity
            + cfg["hard_negative_weight"] * hard
            + cfg["direction_weight"] * direction
        )

        probs = z[:, :3].softmax(1)
        offset, cross, radial, ridge = _offsets(
            z, probs, batch, bool(cfg["pu_weight"] and cfg["ridge_weight"])
        )
        continuity = base._continuity(probs, z, batch)
        nodes = base._node_deficit(probs, sem)
        geometry = (
            cfg["offset_weight"] * offset
            + cfg["offset_transverse_weight"] * cross
            + cfg["offset_radial_weight"] * radial
            + cfg["ridge_weight"] * ridge
            + cfg["connectivity_weight"] * continuity
            + cfg["node_weight"] * nodes
        )
        zero = z.new_zeros(())
        ranges = torch.stack(activations).float().mean() if activations else zero
        total = task + cfg["geometry_weight"] * geometry + cfg["range_weight"] * ranges
        stats = {
            "loss": total,
            "semantic": semantic,
            "deep": zero,
            "centre_loss": centre,
            "affinity": affinity,
            "direction": direction,
            "family_confidence": confidence,
            "hard_negative": hard,
            "geometry": geometry,
            "positive_edges": count(pos).mean(),
            "negative_edges": count(neg).mean(),
            "background": count(bg).mean(),
            "centres": count(core).mean(),
            "task": task,
            "offset": offset,
            "offset_transverse": cross,
            "offset_radial": radial,
            "ridge": ridge,
            "connectivity": continuity,
            "nodes": nodes,
            "consistency": zero,
            "distill": zero,
            "range": ranges,
        }
        return total, {name: value.detach() for name, value in stats.items()}
