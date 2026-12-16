"""Measurements against hand-traced reference fibres.

Three measurements follow the fiber-continuity evaluator contract v1 (blucca/fiber-continuity,
``contract.md``): reference length coverage, sustained switches between reference fibres and
same-chain continuity. One follows Hendrik Schilling's trace-to-annotation check (Discord
#fiber tracing, 2026-07-18): a tracer is re-seeded each time it leaves the annotation by more
than 10 voxels, and the re-seeds are its errors.

Distances use nearest resampled points (step ``step`` voxels), not exact point-to-segment
projection, so a reported distance can be up to ``step / 2`` too large.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .curves import Curve, resample, tree_of


@dataclass
class RefParams:
    radius: float = 2.0  # match radius, voxels (fiber-continuity primary)
    margin: float = 1.0  # different-reference ambiguity margin, voxels
    support: float = 8.0  # sustained-run minimum, voxels
    restart: float = 10.0  # Hendrik's re-seed distance, voxels
    step: float = 0.5  # resampling step, voxels


class _Samples:
    """All resampled points of a curve set, with owning curve index and segment weight."""

    def __init__(self, curves: list[Curve], step: float):
        pts, owner, weight, arcs = [], [], [], []
        self.starts = [0]
        for k, c in enumerate(curves):
            p, s = resample(c.xyz, step)
            w = np.gradient(s) if len(s) > 1 else np.zeros(1)
            pts.append(p)
            owner.append(np.full(len(p), k))
            weight.append(w)
            arcs.append(s)
            self.starts.append(self.starts[-1] + len(p))
        self.xyz = np.concatenate(pts) if pts else np.zeros((0, 3))
        self.owner = np.concatenate(owner) if owner else np.zeros(0, int)
        self.weight = np.concatenate(weight) if weight else np.zeros(0)
        self.arc = np.concatenate(arcs) if arcs else np.zeros(0)
        self.tree = cKDTree(self.xyz) if len(self.xyz) else None

    def of(self, k):
        return slice(self.starts[k], self.starts[k + 1])


def _nearest_two_trees(ref: _Samples, ref_tree_ids, pts, reach):
    """Distance to the nearest reference tree and to the nearest different tree."""
    d1 = np.full(len(pts), np.inf)
    t1 = np.full(len(pts), -1)
    d2 = np.full(len(pts), np.inf)
    if ref.tree is None or not len(pts):
        return d1, t1, d2
    hits = ref.tree.query_ball_point(pts, reach)
    for i, idx in enumerate(hits):
        if not idx:
            continue
        idx = np.asarray(idx)
        d = np.linalg.norm(ref.xyz[idx] - pts[i], axis=1)
        trees = ref_tree_ids[ref.owner[idx]]
        best = {}
        for t, dist in zip(trees, d):
            if dist < best.get(t, np.inf):
                best[t] = dist
        order = sorted(best.items(), key=lambda kv: kv[1])
        t1[i], d1[i] = order[0]
        if len(order) > 1:
            d2[i] = order[1][1]
    return d1, t1, d2


def _merge_duplicate_trees(ref: _Samples, tree_ids, radius, share=0.5):
    """One id for reference trees that trace one fibre twice: at least ``share`` of the samples of
    either tree lie within ``radius`` of the other. Paris 4 holds such duplicate annotations."""
    sample_tree = tree_ids[ref.owner]
    trees = np.unique(tree_ids)
    parent = {t: t for t in trees}

    def find(t):
        while parent[t] != t:
            t = parent[t]
        return t

    kd = {t: cKDTree(ref.xyz[sample_tree == t]) for t in trees}
    for a, b in itertools.combinations(trees, 2):
        pa, pb = ref.xyz[sample_tree == a], ref.xyz[sample_tree == b]
        if not len(pa) or not len(pb):
            continue
        near_a = np.mean(
            kd[b].query(pa, distance_upper_bound=radius + 1e-9)[0] <= radius
        )
        near_b = np.mean(
            kd[a].query(pb, distance_upper_bound=radius + 1e-9)[0] <= radius
        )
        if max(near_a, near_b) >= share:
            parent[find(a)] = find(b)
    return np.array([find(t) for t in tree_ids])


def coverage(ref_curves, pred_curves, p: RefParams) -> float:
    """Share of reference length within ``radius`` of any predicted point."""
    ref = _Samples(ref_curves, p.step)
    pred = _Samples(pred_curves, p.step)
    if pred.tree is None or not ref.weight.sum():
        return 0.0
    d, _ = pred.tree.query(ref.xyz, distance_upper_bound=p.radius + 1e-9)
    return float(ref.weight[np.isfinite(d)].sum() / ref.weight.sum())


def score(ref_curves: list[Curve], pred_curves: list[Curve], p: RefParams) -> dict:
    """All reference measurements for one prediction."""
    ref = _Samples(ref_curves, p.step)
    pred = _Samples(pred_curves, p.step)
    total_ref = float(ref.weight.sum())
    out: dict = {"reference_length_vox": total_ref, "reference_fibres": len(ref_curves)}
    if pred.tree is None or total_ref == 0:
        return out | {"coverage": 0.0}

    # Coverage and precision.
    d_ref, _ = pred.tree.query(ref.xyz, distance_upper_bound=p.radius + 1e-9)
    covered = np.isfinite(d_ref)
    out["coverage"] = float(ref.weight[covered].sum() / total_ref)

    # Classify every predicted point: known reference tree, ambiguous or unannotated.
    tree_names = np.array([tree_of(c) for c in ref_curves])
    _, tree_ids = np.unique(tree_names, return_inverse=True)
    tree_ids = _merge_duplicate_trees(ref, tree_ids, p.radius)
    d1, t1, d2 = _nearest_two_trees(
        ref, tree_ids, pred.xyz, p.radius + p.margin + p.step
    )
    with np.errstate(invalid="ignore"):
        close_second = np.isfinite(d2) & (d2 - d1 < p.margin)
    known = (d1 <= p.radius) & ~close_second
    ambiguous = (d1 <= p.radius) & close_second
    on_ref = float(pred.weight[d1 <= p.radius].sum())
    out["on_reference_length_vox"] = on_ref
    out["ambiguous_length_vox"] = float(pred.weight[ambiguous].sum())

    # Sustained switches between reference fibres along each predicted chain.
    switches, support_len = 0, 0.0
    for k in range(len(pred_curves)):
        sl = pred.of(k)
        lab = np.where(known[sl], t1[sl], -1)
        w = pred.weight[sl]
        runs = []  # (tree, length) of contiguous known runs
        cur, length = -2, 0.0
        for t, wi in zip(lab, w):
            if t != cur:
                if cur >= 0:
                    runs.append((cur, length))
                cur, length = t, 0.0
            length += wi
        if cur >= 0:
            runs.append((cur, length))
        sustained = [r for r in runs if r[1] >= p.support]
        support_len += sum(r[1] for r in sustained)
        for a, b in itertools.pairwise(sustained):
            if a[0] != b[0]:
                switches += 1
    out["reference_switches"] = switches
    out["sustained_support_vox"] = support_len
    out["reference_switches_per_1000_vox"] = (
        1000.0 * switches / support_len if support_len else None
    )

    # Same-chain continuity: longest run of one predicted chain along each reference path.
    near = pred.tree.query_ball_point(ref.xyz, p.radius)
    best_sum, ceiling, fragments = 0.0, 0.0, []
    restarts = 0
    trees: dict = {}

    def chain_tree(c):
        if c not in trees:
            trees[c] = cKDTree(pred.xyz[pred.of(c)])
        return trees[c]

    for r in range(len(ref_curves)):
        sl = ref.of(r)
        w = ref.weight[sl]
        ceiling += w.sum()
        chains = [
            set(pred.owner[np.asarray(near[i], int)]) for i in range(sl.start, sl.stop)
        ]
        best, runs = 0.0, {}
        for wi, cs in zip(w, chains):
            runs = {c: runs.get(c, 0.0) + wi for c in cs}
            if runs:
                best = max(best, max(runs.values()))
        best_sum += best
        fragments.append(len(set().union(*chains)) if chains else 0)

        # Hendrik's re-seed count: follow one chain; re-seed when it is farther than `restart`.
        pts = ref.xyz[sl]
        active = None
        for i in range(len(pts)):
            if active is not None:
                if chain_tree(active).query(pts[i])[0] <= p.restart:
                    continue
                restarts += 1
                active = None
            if chains[i]:
                active = min(chains[i], key=lambda c: chain_tree(c).query(pts[i])[0])
    out["same_chain_continuity"] = best_sum / total_ref
    out["mean_chains_per_reference_fibre"] = (
        float(np.mean(fragments)) if fragments else 0.0
    )
    out["restarts"] = restarts
    out["restarts_per_1000_vox_reference"] = 1000.0 * restarts / total_ref
    return out


def matched_prefix(ref_curves, pred_curves, target, p: RefParams) -> list[Curve]:
    """Longest-first whole curves of a prediction, the fewest that reach ``target`` coverage
    (fiber-continuity matched-coverage comparison). Returns all curves if it never reaches it."""
    order = sorted(pred_curves, key=lambda c: c.length(), reverse=True)
    lo, hi = 1, len(order)
    if not order or coverage(ref_curves, order, p) < target:
        return order
    while lo < hi:
        mid = (lo + hi) // 2
        if coverage(ref_curves, order[:mid], p) >= target:
            hi = mid
        else:
            lo = mid + 1
    return order[:lo]
