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
    dist, nn_idx = ref.tree.query(pts, distance_upper_bound=reach + 1e-9)
    valid = np.flatnonzero(np.isfinite(dist))
    if not len(valid):
        return d1, t1, d2
    d1[valid] = dist[valid]
    t1[valid] = ref_tree_ids[ref.owner[nn_idx[valid]]]
    hits = ref.tree.query_ball_point(pts[valid], reach)
    for i, idx in zip(valid, hits):
        if not idx:
            continue
        idx_arr = np.asarray(idx, dtype=np.intp)
        other = idx_arr[ref_tree_ids[ref.owner[idx_arr]] != t1[i]]
        if len(other):
            diff = ref.xyz[other] - pts[i]
            d2[i] = float(np.sqrt(np.min(np.einsum("ij,ij->i", diff, diff))))
    return d1, t1, d2


def _merge_duplicate_trees(ref: _Samples, tree_ids, radius, share=0.5):
    """One id for reference trees that trace one fibre twice: at least ``share`` of the samples of
    either tree lie within ``radius`` of the other. Paris 4 holds such duplicate annotations."""
    sample_tree = tree_ids[ref.owner]
    trees = np.unique(tree_ids)
    if len(trees) < 2:
        return tree_ids.copy()
    parent = {t: t for t in trees}

    def find(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    pts_by_t = {}
    los = []
    his = []
    valid_trees = []
    for t in trees:
        pts_t = ref.xyz[sample_tree == t]
        if len(pts_t):
            pts_by_t[t] = pts_t
            valid_trees.append(t)
            los.append(pts_t.min(axis=0))
            his.append(pts_t.max(axis=0))
    if len(valid_trees) < 2:
        return tree_ids.copy()
    lo_arr = np.asarray(los)
    hi_arr = np.asarray(his)
    overlap = np.all(
        (lo_arr[:, None, :] <= hi_arr[None, :, :] + radius)
        & (lo_arr[None, :, :] <= hi_arr[:, None, :] + radius),
        axis=2,
    )
    ii, jj = np.nonzero(np.triu(overlap, k=1))
    kd = {}

    def get_tree(t):
        tree = kd.get(t)
        if tree is None:
            tree = cKDTree(pts_by_t[t])
            kd[t] = tree
        return tree

    for u, v in zip(ii, jj):
        a, b = valid_trees[int(u)], valid_trees[int(v)]
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        pa, pb = pts_by_t[a], pts_by_t[b]
        near_a = np.mean(
            get_tree(b).query(pa, distance_upper_bound=radius + 1e-9)[0] <= radius
        )
        near_b = np.mean(
            get_tree(a).query(pb, distance_upper_bound=radius + 1e-9)[0] <= radius
        )
        if max(near_a, near_b) >= share:
            parent[ra] = rb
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
        return out | {
            "coverage": 0.0,
            "on_reference_length_vox": 0.0,
            "ambiguous_length_vox": 0.0,
            "reference_switches": 0,
            "sustained_support_vox": 0.0,
            "reference_switches_per_1000_vox": None,
            "same_chain_continuity": 0.0,
            "mean_chains_per_reference_fibre": 0.0,
            "restarts": 0,
            "restarts_per_1000_vox_reference": None,
        }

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
    pred_pts = [pred.xyz[pred.of(c)] for c in range(len(pred_curves))]
    restart_sq = p.restart * p.restart

    for r in range(len(ref_curves)):
        sl = ref.of(r)
        w = ref.weight[sl]
        ceiling += w.sum()
        chains = [
            set(pred.owner[np.asarray(near[i], dtype=np.intp)])
            for i in range(sl.start, sl.stop)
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
            pt = pts[i]
            if active is not None:
                if active in chains[i] and p.radius <= p.restart:
                    continue
                diff = pred_pts[active] - pt
                if float(np.min(np.einsum("ij,ij->i", diff, diff))) <= restart_sq:
                    continue
                restarts += 1
                active = None
            if chains[i]:
                hits = np.asarray(near[sl.start + i], dtype=np.intp)
                diff = pred.xyz[hits] - pt
                d2_hits = np.einsum("ij,ij->i", diff, diff)
                best_d2 = d2_hits.min()
                active = int(pred.owner[hits[d2_hits == best_d2]].min())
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
    if not order:
        return order
    ref = _Samples(ref_curves, p.step)
    total_ref = float(ref.weight.sum())
    if not total_ref:
        return order
    pred = _Samples(order, p.step)
    if pred.tree is None:
        return order
    n_pred = len(order)
    hits = pred.tree.query_ball_point(ref.xyz, p.radius + 1e-9)
    first_rank = np.full(len(ref.xyz), n_pred, dtype=np.intp)
    for i, idx in enumerate(hits):
        if idx:
            first_rank[i] = int(pred.owner[np.asarray(idx, dtype=np.intp)].min())
    covered_weight = np.bincount(first_rank, weights=ref.weight, minlength=n_pred + 1)[
        :n_pred
    ]
    cum_cov = np.cumsum(covered_weight) / total_ref
    reached = int(np.searchsorted(cum_cov, target, side="left"))
    if reached >= n_pred:
        return order
    return order[: reached + 1]
