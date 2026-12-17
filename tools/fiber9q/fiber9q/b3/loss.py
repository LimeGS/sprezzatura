"""Sparse B3 supervision for ranking and geometry on the 9 µm lattice."""

import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F
from fiber9.losses import masked
from torch import Tensor

from .. import losses as base
from .. import v2_loss

DEFAULTS = {
    **v2_loss.DEFAULTS,
    # Initial balance against the added positive rank and weak-link pressures.
    "pu_weight": 1.25,
    "offset_weight": 0.25,
    "offset_transverse_weight": 0.10,
    "offset_radial_weight": 0.05,
    "density_rank_weight": 0.25,
    "reviewed_rank_weight": 0.25,
    "crest_weight": 0.35,
    "weak_link_weight": 0.25,
    "density_share": 0.10,
    "rank_margin": 0.50,
    "crest_margin": 0.50,
}
Config = Mapping[str, float]


def _hinge(gap: Tensor) -> Tensor:
    """Smooth the margin for errors below a quarter of a natural log unit."""
    return F.smooth_l1_loss(
        gap.relu(), torch.zeros_like(gap), beta=0.25, reduction="none"
    )


def _ranking(
    score: Tensor, batch: base.Batch, cfg: Config
) -> tuple[Tensor, Tensor, Tensor]:
    """Compare confirmed centres to a detached crop threshold and reviewed sites."""
    index, valid = base._sites(batch, "centre")
    flat = score.flatten(1)
    positive = flat.gather(1, index)
    with torch.no_grad():
        eligible = (
            batch["centre"].bool() | ~batch["pu_exclude"].bool()
            if "pu_exclude" in batch
            else torch.ones_like(batch["centre"], dtype=torch.bool)
        ).flatten(1)
        # The rank depends on the eligible volume. Use a fixed maximum k so
        # the GPU never has to return a dynamic shape to the training loop.
        k = math.ceil(flat.shape[1] * cfg["density_share"])
        rank = (eligible.sum(1, keepdim=True) * cfg["density_share"]).ceil().long()
        top = flat.masked_fill(~eligible, -torch.inf).topk(k, dim=1).values
        ref = top.gather(1, (rank - 1).clamp(0, k - 1))
        ref = torch.where(rank > 0, ref, 0.0)
        # A negative edge gives no information about reviewed background.
        reviewed = (batch["semantic"].flatten(1) == 0) & eligible
        hard = (
            flat.masked_fill(~reviewed, -torch.inf)
            .topk(min(16, flat.shape[1]), dim=1, sorted=False)
            .indices
        )
        known = reviewed.gather(1, hard)
    density = masked(_hinge(ref + cfg["rank_margin"] - positive), valid)
    negative = flat.gather(1, hard)
    pairs = valid[:, :, None] & known[:, None, :]
    gap = negative[:, None, :] + cfg["rank_margin"] - positive[:, :, None]
    supervised = masked(F.softplus(gap), pairs)
    support = pairs.sum((1, 2), dtype=torch.float32)
    return density.mean(), supervised.mean(), support.mean()


def _crest(logp: Tensor, batch: base.Batch, cfg: Config) -> Tensor:
    """Apply a local contrast margin along axes transverse to the human tangent.

    For the unit tangent t and observed displacement d in the normal plane,
    the squared distance to the line increases by 1 - t_i² ∓ 2d_i at ±e_i.
    Enforce a relative profile only where the centre is closer. Both sides
    must be free of other annotations and rejected geometry.
    """
    index, valid = base._sites(batch, "offset")
    family = base._gather(batch["semantic"], index).long()
    valid = (
        valid
        & base._gather(batch["direction_valid"], index).bool()
        & ((family == 1) | (family == 2))
    )
    tangent = F.normalize(base._xyz(batch["direction"], index).float(), dim=1)
    disp = base._xyz(batch["offset"], index).float()
    disp = disp - (disp * tangent).sum(1, keepdim=True) * tangent
    normal = (1 - tangent.square()).clamp_min(0)
    depth, height, width = logp.shape[-3:]
    delta = []
    for stride, size in ((1, width), (width, height), (width * height, depth)):
        coord = (index // stride) % size
        inside = valid & (coord > 0) & (coord < size - 1)
        delta.append(stride * inside.long())
    shift = torch.stack(delta, dim=1)
    sites = torch.cat(
        (index[:, None], index[:, None] - shift, index[:, None] + shift), 1
    )
    free = ~batch["centre"].bool() & (batch["semantic"] == 255)
    if "pu_exclude" in batch:
        free &= ~batch["pu_exclude"].bool()
    left, right = (
        base._gather(free, sites[:, 1:].flatten(1))
        .view_as(sites[:, 1:])
        .chunk(2, dim=1)
    )
    support = left & right & (shift > 0)
    offset = family.clamp_max(2)[:, None] * (depth * height * width)
    values = base._gather(logp, (sites + offset).flatten(1)).view_as(sites)
    difference = values[:, :1] - values[:, 1:]
    increase = torch.cat((normal + 2 * disp, normal - 2 * disp), 1)
    weights = (support * normal).repeat(1, 2, 1) * (increase > 0)
    margin = cfg["crest_margin"] * increase.clamp(0, 2)
    return masked(_hinge(margin - difference), weights).mean()


def _weak_link(logp: Tensor, batch: base.Batch) -> Tensor:
    """Minimize the larger family NLL of each positive same-run endpoint pair."""
    d, h, w = logp.shape[-3:]
    volume = d * h * w
    edge = batch["edge_index"]
    positive = batch["edge_sign"] == 1
    channel = edge // volume
    stride = torch.where(channel % 3 == 0, h * w, torch.where(channel % 3 == 1, w, 1))
    left = edge % volume
    right = left + stride * (1 + 3 * (channel // 3)) * positive
    endpoints = torch.cat((left, right), 1)
    family = base._gather(batch["semantic"], endpoints).long()
    a, b = family.chunk(2, 1)
    valid = positive & (a == b) & ((a == 1) | (a == 2))
    log_a, log_b = base._gather(logp, endpoints + family.clamp_max(2) * volume).chunk(
        2, 1
    )
    return masked(-torch.minimum(log_a, log_b), valid).mean()


def objective(
    logits: Tensor,
    batch: base.Batch,
    cfg: Config,
    *,
    activations: Sequence[Tensor] | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Keep per-patch weighting and FP32 reductions for all B3 terms."""
    if unknown := set(cfg) - DEFAULTS.keys():
        raise ValueError(f"Unknown loss options: {sorted(unknown)}")
    cfg = {**DEFAULTS, **cfg}
    if (
        not all(
            isinstance(v, (int, float)) and math.isfinite(v) and v >= 0
            for v in cfg.values()
        )
        or not 0 < cfg["density_share"] <= 1
    ):
        raise ValueError("Expected finite nonnegative weights and density in (0,1]")
    with torch.autocast(device_type=logits.device.type, enabled=False):
        z = logits.float()
        total, stats = v2_loss.objective(
            z, batch, {k: cfg[k] for k in v2_loss.DEFAULTS}, activations=activations
        )
        score = torch.logaddexp(z[:, 1], z[:, 2]) - z[:, 0]
        density, reviewed, pairs = _ranking(score, batch, cfg)
        logp = z[:, :3].log_softmax(1)
        if cfg["pu_weight"]:
            crest = _crest(logp, batch, cfg)
        else:
            # Pure supervised ablations must ignore all unreviewed sites.
            density = crest = z.new_zeros(())
        weak = _weak_link(logp, batch)
        task = (
            cfg["density_rank_weight"] * density
            + cfg["reviewed_rank_weight"] * reviewed
        )
        geometry = cfg["crest_weight"] * crest + cfg["weak_link_weight"] * weak
        total = total + task + cfg["geometry_weight"] * geometry
        stats.update(
            loss=total.detach(),
            task=stats["task"] + task.detach(),
            geometry=stats["geometry"] + geometry.detach(),
            density_rank=density.detach(),
            reviewed_rank=reviewed.detach(),
            rank_pairs=pairs.detach(),
            crest=crest.detach(),
            weak_link=weak.detach(),
        )
        return total, stats
