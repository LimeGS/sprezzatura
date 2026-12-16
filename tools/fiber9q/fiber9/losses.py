"""Sparse human supervision. Adapted from Qualzz AFV v2 (Apache-2.0).

Every reduction first accounts for the evidence in one patch, then averages
patches. Splitting a batch into microbatches preserves its gradient.
"""

import torch
import torch.nn.functional as F


def count(x):
    return x.flatten(1).sum(1, dtype=torch.float32)


def masked(x, valid):
    return count(x * valid) / count(valid).clamp_min(1)


def presence(logit, positive, negative, cfg, exclude=None):
    """Class-balanced positive + reviewed negative + optional PU risk.

    For PU, estimate prevalence from labelled fraction / assumed coverage.
    U is the eligible crop, including positives. Avoid claiming that
    a low-density annotation certifies an empty patch. The clamp is per crop.
    """
    p = count(positive)
    n = count(negative)
    neg_cost = F.softplus(logit)
    yes = masked(F.softplus(-logit), positive)
    verified = masked(neg_cost, negative)
    if cfg["pu_weight"] == 0:
        return yes + verified
    # The marginal U includes positives but omits rejected geometry.
    marginal = (
        (positive | ~exclude) if exclude is not None else torch.ones_like(positive)
    )
    prior = (p / (count(marginal).clamp_min(1) * cfg["coverage"])).clamp(max=0.95)
    unknown_risk = masked(neg_cost, marginal) - prior * masked(neg_cost, positive)
    pu = unknown_risk.relu() / (1 - prior)
    # Keep the explicit negative branch. Downweight the prior-based term
    # when reviewed background exists in the same crop.
    weight = cfg["pu_weight"] * (p > 0) * torch.where(n > 0, 0.25, 1.0)
    return yes + verified + weight * pu


def segmentation(logits, core, bg, v, h, cfg, exclude=None, *, auxiliary=False):
    logits = logits.float()
    score = torch.logaddexp(logits[:, 1], logits[:, 2]) - logits[:, 0]
    loss = presence(score, core, bg, cfg, exclude)
    # One reviewed slice rarely fills a coarse cell. With PU off, do
    # not teach a coarse decoder universal presence on positive-only cells.
    if auxiliary and not cfg["pu_weight"]:
        loss = loss * (count(bg) > 0)
    # Conditional family classification. An unknown family is still a
    # confirmed centre. It does not vote for either orientation.
    delta = logits[:, 1] - logits[:, 2]
    active = ((count(v) > 0).float() + (count(h) > 0)).clamp_min(1)
    family = (masked(F.softplus(-delta), v) + masked(F.softplus(delta), h)) / active
    return loss + family


def coarse(core, bg, v, h, factor):
    pool = lambda x: F.max_pool3d(x[:, None].float(), factor, stride=factor)[
        :, 0
    ].bool()
    # OR for presence, unanimity for family and for reviewed empty cells.
    mixed = pool(core & ~(v | h))
    pv, ph = pool(v), pool(h)
    return pool(core), ~pool(~bg), pv & ~ph & ~mixed, ph & ~pv & ~mixed


def edge_masks(instance, parent, bg, step, axis, *, semantic=None, valid=None):
    left = [slice(None)] * 4
    right = left.copy()
    left[axis] = slice(0, -step)
    right[axis] = slice(step, None)
    a, b = tuple(left), tuple(right)
    x, y = instance[a], instance[b]
    u, v = parent[a], parent[b]
    ix = (x > 0) & (u > 0)
    iy = (y > 0) & (v > 0)
    # A split along a damaged human trace is NOT evidence of disconnection.
    same = ix & iy & (x == y) & (u == v)
    different = ix & iy & (u != v) & (x != y)
    if semantic is not None:
        # Distinct NML trees may be fragments of the same real fibre.
        # Only use interior sites with opposing confident families.
        different &= ((semantic[a] == 1) & (semantic[b] == 2)) | (
            (semantic[a] == 2) & (semantic[b] == 1)
        )
        different &= valid[a] & valid[b]
    negative = different | (ix & bg[b]) | (iy & bg[a])
    return a, same, negative


def affinity(logits, batch):
    if "edge_index" in batch:
        x = logits.flatten(1).gather(1, batch["edge_index"]).float()
        pos = batch["edge_sign"] == 1
        neg = batch["edge_sign"] == -1
        return (
            0.5 * (masked(F.softplus(-x), pos) + masked(F.softplus(x), neg)),
            count(pos),
            count(neg),
        )
    # Stream one axial offset at a time. Never roll across patch boundaries.
    ids = batch["instances"]
    parent = batch["parent"]
    bg = batch["semantic"] == 0
    pos = neg = npairs = nn = 0
    for i in range(6):
        sl, yes, no = edge_masks(
            ids,
            parent,
            bg,
            (1, 4)[i // 3],
            i % 3 + 1,
            semantic=batch["semantic"],
            valid=batch["direction_valid"],
        )
        x = logits[:, i][sl].float()
        pos = pos + count(F.softplus(-x) * yes)
        neg = neg + count(F.softplus(x) * no)
        npairs = npairs + count(yes)
        nn = nn + count(no)
    cost = (pos / npairs.clamp_min(1) + neg / nn.clamp_min(1)) * 0.5
    return cost, npairs, nn


def objective(out, batch, cfg):
    sem = batch["semantic"]
    core = batch["centre"].bool()
    bg = sem == 0
    v, h = sem == 1, sem == 2
    exclude = batch.get("pu_exclude")
    s = segmentation(out["seg"], core, bg, v, h, cfg, exclude)
    deep = torch.zeros_like(s)
    for i, x in enumerate(out["deep"]):
        masks = coarse(core, bg, v, h, sem.shape[-1] // x.shape[-1])
        ex = (
            F.max_pool3d(exclude[:, None].float(), sem.shape[-1] // x.shape[-1])[
                :, 0
            ].bool()
            if exclude is not None
            else None
        )
        deep = deep + (0.25 / (2**i)) * segmentation(x, *masks, cfg, ex, auxiliary=True)
    c = presence(out["centre"][:, 0].float(), core, bg, cfg, exclude)
    a, p, n = affinity(out["affinity"], batch)
    dot = (
        F.normalize(out["direction"].float(), dim=1, eps=1.0e-5) * batch["direction"]
    ).sum(1)
    d = masked(1 - dot.square().clamp(max=1), batch["direction_valid"])
    total = (
        s
        + deep
        + cfg["centre_weight"] * c
        + cfg["affinity_weight"] * a
        + cfg["direction_weight"] * d
    )
    geo = total.new_zeros(())
    if cfg["geometry_weight"]:
        from .geometry_loss import loss

        # Equal weight per sample, including a zero if no reliable direction.
        geo = torch.stack(
            [
                loss(
                    out["seg"][i : i + 1],
                    {k: v[i : i + 1] for k, v in batch.items()},
                    [1.0],
                )
                for i in range(len(sem))
            ]
        ).mean()
    value = total.mean() + cfg["geometry_weight"] * geo
    info = {
        "loss": value,
        "semantic": s.mean(),
        "deep": deep.mean(),
        "centre_loss": c.mean(),
        "affinity": a.mean(),
        "direction": d.mean(),
        "geometry": geo,
        "positive_edges": p.mean(),
        "negative_edges": n.mean(),
        "background": count(bg).mean(),
        "centres": count(core).mean(),
    }
    return value, {k: v.detach() for k, v in info.items()}
