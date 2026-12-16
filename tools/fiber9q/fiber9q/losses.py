"""Sparse supervision for the 16-channel fibre model, in FP32 and voxel units.

All terms reduce within each patch first. Unknown voxels are never hard negatives.
Teacher and high-precision reference are stop-gradient tensors on the same grid.
"""

import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F
from fiber9 import losses as supervised
from torch import Tensor

Batch = Mapping[str, Tensor]
Sites = tuple[Tensor, Tensor]

DEFAULTS = {
    "pu_weight": 1.0,
    "coverage": 0.8,
    "centre_weight": 1.0,
    "affinity_weight": 0.5,
    "direction_weight": 0.2,
    "geometry_weight": 1.0,
    "offset_weight": 1.0,
    "ridge_weight": 0.25,
    "connectivity_weight": 0.25,
    "node_weight": 0.1,
    "consistency_weight": 0.25,
    "distill_weight": 0.0,
    "range_weight": 0.001,
}


def range_penalty(x: Tensor) -> Tensor:
    """Penalize extreme peaks and channel imbalance without a dense FP32 copy."""
    # Indexed reductions store just one spatial index per channel for backward.
    spatial = x.flatten(2)
    peaks = torch.maximum(spatial.max(2).values, -spatial.min(2).values).float()
    # A detached reference prevents shrinking the ratio by inflating all channels.
    typical = peaks.detach().mean(1, keepdim=True).clamp_min(1)
    absolute = (peaks / 12 - 1).relu().log1p().square()
    relative = (peaks / (4 * typical) - 1).relu().log1p().square()
    return (absolute + relative).mean()


def _gather(x: Tensor, index: Tensor) -> Tensor:
    """Gather a padded list of linear voxel or (affinity channel, voxel) indices."""
    return x.flatten(1).gather(1, index)


def _xyz(x: Tensor, index: Tensor) -> Tensor:
    return x.flatten(2).gather(2, index[:, None].expand(-1, 3, -1))


def _sites(batch: Batch, name: str) -> Sites:
    if name + "_index" in batch:
        return batch[name + "_index"], batch[name + "_sign"].bool()
    # Compatibility with fiber9.sparse.collate. The training loader constructs
    # this list on CPU to avoid a GPU shape synchronization on every step.
    mask = batch["centre" if name == "centre" else "offset_valid"]
    rows = [torch.where(row)[0] + 1 for row in mask.flatten(1)]
    padded = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    return (padded - 1).clamp_min(0), padded > 0


def _ridge(
    probs: Tensor, batch: Batch, index: Tensor, valid: Tensor, target: Tensor
) -> Tensor:
    """Locate a crest by a three-sample soft argmax normal to the human trace.

    The family channel stays fixed across all three positions. Do not borrow
    support from another centreline, a reviewed negative or a censored region.
    """
    _, _, d, h, w = probs.shape
    volume = d * h * w
    family = _gather(batch["semantic"], index).long()
    valid = (
        valid
        & ((family == 1) | (family == 2))
        & _gather(batch["direction_valid"], index)
    )
    location = index + family.clamp_max(2) * volume
    tangent = _xyz(batch["direction"], index)
    eligible = ~batch["centre"].bool() & (batch["semantic"] == 255)
    if "pu_exclude" in batch:
        eligible = eligible & ~batch["pu_exclude"].bool()
    shifts = []
    for step, size in ((1, w), (w, h), (h * w, d)):
        coord = (index // step) % size
        inside = valid & (coord > 0) & (coord < size - 1)
        shifts.append(inside.long() * step)
    shift = torch.stack(shifts, dim=1)
    # One differentiable gather for all seven sites, avoiding a full-volume
    # gradient allocation per neighbour during the backward pass.
    neighbors = torch.cat((location[:, None] - shift, location[:, None] + shift), dim=1)
    coords = torch.cat((location[:, None], neighbors), dim=1)
    samples = _gather(probs, coords.flatten(1)).view_as(coords).square()
    central, minus, plus = samples.split([1, 3, 3], dim=1)
    support = _gather(eligible, neighbors.flatten(1) % volume).view_as(neighbors)
    support = support[:, :3] & support[:, 3:] & (shift != 0)
    # Soft argmax of log probability with temperature 0.5.
    position = (plus - minus) / (central + plus + minus).clamp_min(1e-8)
    weight = (1 - tangent.square()).clamp_min(0) * support
    error = F.smooth_l1_loss(position, target, beta=0.1, reduction="none")
    return supervised.masked(error, weight).mean()


def _continuity(probs: Tensor, z: Tensor, batch: Batch) -> Tensor:
    """Soft survival of a labelled edge, including both endpoint detections."""
    index = batch["edge_index"]
    positive = batch["edge_sign"] == 1
    d, h, w = probs.shape[-3:]
    volume = d * h * w
    channel = index // volume
    # Sparse collate emits +Z,+Y,+X at one and four samples. Padding may
    # reference voxel zero even for patches too short to contain a valid edge.
    stride = torch.where(channel % 3 == 0, h * w, torch.where(channel % 3 == 1, w, 1))
    left = index % volume
    right = left + stride * (1 + 3 * (channel // 3)) * positive
    presence = 0.5 * (1 - probs[:, 0] + z[:, 3].sigmoid())
    link = _gather(z[:, 10:16], index).sigmoid()
    p, q = _gather(presence, torch.cat((left, right), dim=1)).chunk(2, dim=1)
    survival = link * p * q
    # A negative link can join two genuine centres. Only L_task's affinity
    # head should be penalized in that case, never either endpoint.
    return supervised.masked(1 - survival, positive).mean()


def _node_deficit(probs: Tensor, semantic: Tensor) -> Tensor:
    """Family-wise expected missing count divided by known nodes, plus false alarms."""
    v, h = semantic == 1, semantic == 2
    active = (v.flatten(1).any(1).float() + h.flatten(1).any(1)).clamp_min(1)
    missed = supervised.masked(1 - probs[:, 1], v) + supervised.masked(
        1 - probs[:, 2], h
    )
    spurious = supervised.masked(1 - probs[:, 0], semantic == 0)
    return (missed / active + spurious).mean()


def _binary_match(
    student: Tensor, other: Tensor, positive: Tensor, negative: Tensor
) -> Tensor:
    """Match only predictions on the right side and no worse than the student."""
    use = (positive & (other >= 0.5) & (other >= student)) | (
        negative & (other <= 0.5) & (other <= student)
    )
    diff = F.smooth_l1_loss(student, other, reduction="none", beta=0.01)
    return supervised.masked(diff, use)


def _direction_match(
    student: Tensor, other: Tensor, batch: Batch, sites: Sites
) -> Tensor:
    index, valid = sites
    target = _xyz(batch["direction"], index).float()
    student = _xyz(student, index)
    other = _xyz(other, index)
    s, t = [F.normalize(x, dim=1, eps=1e-5) for x in (student, other)]
    # Orient both axes to the annotation. The tangent-plane projection of
    # the update toward the teacher must not decrease alignment with GT.
    sg, tg = [(x * target).sum(1) for x in (s, t)]
    s = torch.where(sg[:, None] < 0, -s, s)
    t = torch.where(tg[:, None] < 0, -t, t)
    valid = (
        valid
        & _gather(batch["direction_valid"], index).bool()
        & (tg.abs() >= sg.abs())
        & (tg.abs() >= math.sqrt(0.5))
    )
    return supervised.masked((s - t).square().sum(1) * 0.5, valid)


def _match(
    z: Tensor,
    probs: Tensor,
    other: Tensor,
    batch: Batch,
    centres: Sites,
    offsets: Sites,
    target: Tensor,
    offset: Tensor,
    *,
    match_unknown: bool,
) -> Tensor:
    """Conservative geometric transfer. Unlabelled voxels do not supply labels."""
    if other.shape != z.shape:
        raise ValueError("Reference and teacher must match student shape")
    t = other.detach().float()
    sem, core = batch["semantic"], batch["centre"].bool()
    other_probs = t[:, :3].softmax(1)

    def detection(p: Tensor) -> Tensor:
        # High confidence in the wrong family must not earn a transfer
        # gradient on a classified voxel. Mixed centres only supervise presence.
        return torch.where(
            sem == 1, p[:, 1], torch.where(sem == 2, p[:, 2], 1 - p[:, 0])
        )

    fg = _binary_match(detection(probs), detection(other_probs), core, sem == 0)
    if match_unknown:
        # Only the same weights on the same input can supply a soft numerical
        # reference outside the labels. Never use a teacher for these voxels.
        mask = ~core & (sem == 255)
        if "pu_exclude" in batch:
            mask &= ~batch["pu_exclude"].bool()
        error = F.smooth_l1_loss(
            probs[:, 1:], other_probs[:, 1:], reduction="none", beta=0.01
        )
        fg = fg + supervised.masked(error.mean(1), mask) * core.flatten(1).any(1)
    centre = _binary_match(z[:, 3].sigmoid(), t[:, 3].sigmoid(), core, sem == 0)
    where, known = centres
    label = _gather(sem, where)

    def conditional(raw: Tensor) -> Tensor:
        return (_gather(raw[:, 1], where) - _gather(raw[:, 2], where)).sigmoid()

    family = _binary_match(
        conditional(z), conditional(t), known & (label == 1), known & (label == 2)
    )
    edges, sign = batch["edge_index"], batch["edge_sign"]
    affinity = _binary_match(
        _gather(z[:, 10:16], edges).sigmoid(),
        _gather(t[:, 10:16], edges).sigmoid(),
        sign == 1,
        sign == -1,
    )
    direction = _direction_match(z[:, 4:7], t[:, 4:7], batch, centres)
    index, valid = offsets
    teacher_offset = 0.5 * _xyz(t[:, 7:10], index).tanh()
    reliable = (teacher_offset - target).abs() <= (offset - target).abs()
    distance = F.smooth_l1_loss(offset, teacher_offset, beta=0.1, reduction="none")
    displacement = supervised.masked(distance, valid[:, None] & reliable)
    return (fg + centre + family + affinity + direction + displacement).mean()


def objective(
    logits: Tensor,
    batch: Batch,
    cfg: Mapping[str, float],
    *,
    reference: Tensor | None = None,
    teacher: Tensor | None = None,
    activations: Sequence[Tensor] | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return scalar loss and detached diagnostics. Activations are range_penalty scalars."""
    if logits.ndim != 5 or logits.shape[1] != 16:
        raise ValueError("Expected [N,16,Z,Y,X] logits")
    if any(x.ndim != 0 for x in (activations or ())):
        raise ValueError("Provide scalar range_penalty values for activations")
    if unknown := set(cfg).difference(DEFAULTS):
        raise ValueError(f"Unknown loss options: {sorted(unknown)}")
    cfg = {**DEFAULTS, **cfg}
    if (
        not all(
            isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
            for x in cfg.values()
        )
        or not 0 < cfg["coverage"] <= 1
    ):
        raise ValueError(
            "Loss weights must be finite and nonnegative, coverage in (0,1]"
        )
    with torch.autocast(device_type=logits.device.type, enabled=False):
        z = logits.float()
        heads = {
            "seg": z[:, :3],
            "centre": z[:, 3:4],
            "direction": z[:, 4:7],
            "affinity": z[:, 10:16],
            "deep": [],
        }
        task, stats = supervised.objective(
            heads, batch, {**cfg, "geometry_weight": 0.0}
        )
        zero = task * 0
        probs = z[:, :3].softmax(1)
        index, valid = _sites(batch, "offset")
        target = _xyz(batch["offset"].float(), index)
        offset = 0.5 * _xyz(z[:, 7:10], index).tanh()
        distance = F.smooth_l1_loss(offset, target, beta=0.1, reduction="none")
        displacement = supervised.masked(distance.mean(1), valid).mean()
        ridge = (
            _ridge(probs, batch, index, valid, target)
            if cfg["pu_weight"] and cfg["ridge_weight"]
            else zero
        )
        connectivity = _continuity(probs, z, batch)
        nodes = _node_deficit(probs, batch["semantic"])
        geometry = (
            cfg["offset_weight"] * displacement
            + cfg["ridge_weight"] * ridge
            + cfg["connectivity_weight"] * connectivity
            + cfg["node_weight"] * nodes
        )

        transfer = (reference is not None and cfg["consistency_weight"]) or (
            teacher is not None and cfg["distill_weight"]
        )
        centres = _sites(batch, "centre") if transfer else None

        def match(
            output: Tensor | None, weight: float, match_unknown: bool = False
        ) -> Tensor:
            if output is None or not weight or centres is None:
                return zero
            return _match(
                z,
                probs,
                output,
                batch,
                centres,
                (index, valid),
                target,
                offset,
                match_unknown=match_unknown,
            )

        consistency = match(
            reference, cfg["consistency_weight"], bool(cfg["pu_weight"])
        )
        distill = match(teacher, cfg["distill_weight"])
        ranges = (
            torch.stack(activations).float().mean()
            if activations and cfg["range_weight"]
            else zero
        )
        total = (
            task
            + cfg["geometry_weight"] * geometry
            + cfg["consistency_weight"] * consistency
            + cfg["distill_weight"] * distill
            + cfg["range_weight"] * ranges
        )
        stats.update(
            loss=total,
            task=task,
            geometry=geometry,
            offset=displacement,
            ridge=ridge,
            connectivity=connectivity,
            nodes=nodes,
            consistency=consistency,
            distill=distill,
            range=ranges,
        )
        return total, {name: value.detach() for name, value in stats.items()}
