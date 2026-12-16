"""Sheet jumps along predicted fibres, from a winding labelling or from neighbour consensus.

A fibre stays on one papyrus sheet, so the winding coordinate ``w`` (in wraps) must stay
constant along it. A sheet jump is a change of more than half a wrap between the median of ``w``
over ``window`` voxels before a point and over ``window`` voxels after it. This follows
spiralfiteval H2 / windbench ``switch_rate`` (jumps of more than half a wrap not undone within
10 voxels); the medians make it ignore excursions shorter than half the window and slow drift. Slow change of ``w`` along a jump-free
piece is drift, reported separately.

Labellings: synthetic truth, a winding-field volume (W divided by the sheet step), or a
spiral fit read through spiralfiteval. Without any labelling, ``consensus_shift`` measures the
same thing from the other traces (Qual, Discord 2026-11-10: use the other fibres' consensus
to find a divergent fibre): when a trace jumps one sheet, every neighbouring trace moves by
one sheet spacing along the sheet normal relative to it.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .curves import Curve, resample


@dataclass
class SheetParams:
    step: float = 1.0  # trace sampling, voxels (spiralfiteval: <= 1 voxel steps)
    window: float = (
        30.0  # median window on each side; excursions under half of it are undone
    )
    threshold: float = 0.5  # wraps
    drift_min_length: float = 100.0  # shortest jump-free piece used for drift, voxels


def _window_medians(w, half):
    """Median of ``w`` over the ``half`` samples before and the ``half`` samples after each point."""
    n = len(w)
    pad = np.r_[np.full(half, np.nan), w, np.full(half, np.nan)]
    win = np.lib.stride_tricks.sliding_window_view(pad, half + 1)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        before = np.nanmedian(win[:n], axis=1)
        after = np.nanmedian(win[half : half + n], axis=1)
    return before, after


def step_events(w: np.ndarray, arc: np.ndarray, p: SheetParams) -> list[int]:
    """Indices where the median of ``w`` over the ``window`` after a point differs from the
    median over the ``window`` before it by more than ``threshold``. An excursion shorter than
    half the window moves neither median, so it is not counted (it is undone)."""
    n = len(w)
    if n < 3:
        return []
    step = float(np.median(np.diff(arc))) or 1.0
    half = max(round(p.window / step), 1)
    before, after = _window_medians(np.asarray(w, np.float64), half)
    flag = np.abs(after - before) > p.threshold
    flag &= np.isfinite(before) & np.isfinite(after)
    events, i = [], 0
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            events.append(int(np.argmax(np.abs(after - before)[i : j + 1]) + i))
            i = j + 1
        else:
            i += 1
    return events


def _drift(w, arc, events, p: SheetParams):
    """Length-weighted |dw/ds| (wraps per voxel) over jump-free pieces."""
    cuts = [0] + list(events) + [len(w)]
    slopes, weights = [], []
    for a, b in itertools.pairwise(cuts):
        s, v = arc[a:b], w[a:b]
        if not len(s):
            continue
        s_lo = arc[a] + p.window if a > 0 else arc[0]
        s_hi = arc[b] - p.window if b < len(w) else arc[-1]
        ok = np.isfinite(v) & (s >= s_lo) & (s <= s_hi)
        if ok.sum() < 3 or s[ok][-1] - s[ok][0] < p.drift_min_length:
            continue
        slope = np.polyfit(s[ok], v[ok], 1)[0]
        slopes.append(abs(slope))
        weights.append(s[ok][-1] - s[ok][0])
    return slopes, weights


def score_labelled(
    curves: list[Curve], label: Callable[[np.ndarray], np.ndarray], p: SheetParams
):
    """Jumps and drift of every curve under a winding labelling ``label(xyz) -> wraps``."""
    jumps, labelled_len, slopes, weights, worst = 0, 0.0, [], [], []
    for c in curves:
        xyz, arc = resample(c.xyz, p.step)
        w = np.asarray(label(xyz), np.float64)
        ok = np.isfinite(w)
        if ok.sum() < 2:
            continue
        labelled_len += float(np.sum(np.diff(arc)[ok[1:] & ok[:-1]]))
        ev = step_events(w, arc, p)
        jumps += len(ev)
        if ev:
            worst.append((len(ev), c.id))
        s, wt = _drift(w, arc, ev, p)
        slopes += s
        weights += wt
    drift = float(np.average(slopes, weights=weights)) if weights else None
    return {
        "sheet_jumps": jumps,
        "labelled_length_vox": labelled_len,
        "sheet_jumps_per_1000_vox": 1000.0 * jumps / labelled_len
        if labelled_len
        else None,
        "drift_wraps_per_1000_vox": 1000.0 * drift if drift is not None else None,
        "curves_with_most_jumps": [cid for _, cid in sorted(worst, reverse=True)[:10]],
    }


# --- labellings ---------------------------------------------------------------------------


def field_label(volume, sheet_step: float, scale=1.0, offset=(0.0, 0.0, 0.0)):
    """Winding field ``W`` (ZYX array, any array-like with numpy indexing) to wraps.
    Trace XYZ maps to field XYZ as ``xyz * scale + offset``; outside the volume gives NaN."""
    from scipy.ndimage import map_coordinates

    offset = np.asarray(offset, np.float64)

    def label(xyz):
        f = np.asarray(xyz, np.float64) * scale + offset
        lo = np.maximum(np.floor(f.min(0)).astype(int) - 1, 0)
        hi = np.minimum(np.ceil(f.max(0)).astype(int) + 2, np.array(volume.shape[::-1]))
        if np.any(hi <= lo):
            return np.full(len(f), np.nan)
        block = np.asarray(
            volume[lo[2] : hi[2], lo[1] : hi[1], lo[0] : hi[0]], np.float64
        )
        local = (f - lo)[:, ::-1].T
        out = map_coordinates(block, local, order=1, mode="constant", cval=np.nan)
        return out / sheet_step

    return label


def spiral_label(fit_path, tol_n=10.0):
    """Spiral time of a spiralfiteval-readable fit (tifxyz folder or ``.npz`` grids)."""
    from spiralfiteval.fit import load_fit  # optional: pip install spiralfiteval

    fit = load_fit(fit_path)

    def label(xyz):
        f, dist = fit.project(np.asarray(xyz, np.float64), tol_n=tol_n)
        f = np.asarray(f, np.float64)
        f[~np.isfinite(np.asarray(dist, np.float64))] = np.nan
        return f

    return label


# --- consensus ----------------------------------------------------------------------------


@dataclass
class ConsensusParams:
    sheet_spacing: float = 14.0  # voxels between neighbouring sheets
    radius: float = 0.0  # neighbour search radius; 0 means 2.5 sheet spacings
    window: float = 0.0  # compare positions this far apart; 0 means 3 sheet spacings
    step: float = 2.0  # sampling of the scored trace, voxels
    min_common: int = 3  # neighbour traces seen at both ends of the window
    cross_angle: float = (
        45.0  # a neighbour this far from parallel gives the sheet direction
    )


def _tangents(xyz):
    t = np.gradient(xyz, axis=0)
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)


def _canonical(xyz):
    """The curve from its lexicographically smaller end point (X, then Y, then Z)."""
    return xyz[::-1] if tuple(xyz[-1]) < tuple(xyz[0]) else xyz


def consensus_shift(curves: list[Curve], cp: ConsensusParams, workers: int = 1):
    """Per-curve shift (in sheets) of each trace relative to its neighbours across ``window``,
    and the jump count where that shift exceeds half a sheet. ``workers`` processes share the
    curves; the result does not depend on their number."""
    empty_out = {
        "consensus_jumps": 0,
        "consensus_scored_length_vox": 0.0,
        "consensus_unscored_length_vox": 0.0,
        "consensus_jumps_per_1000_vox": None,
        "curves_with_most_consensus_jumps": [],
    }
    nonempty = [(orig_k, c) for orig_k, c in enumerate(curves) if len(c.xyz)]
    if not nonempty:
        return empty_out
    if workers > 1 and len(nonempty) > 1:
        n_parts = min(workers, len(nonempty))
        with ProcessPoolExecutor(n_parts) as pool:
            parts = list(
                pool.map(
                    _consensus_part, [(curves, cp, n_parts, w) for w in range(n_parts)]
                )
            )
    else:
        parts = [_consensus_part((curves, cp, 1, 0))]
    jumps = sum(p[0] for p in parts)
    scored_len = sum(p[1] for p in parts)
    no_normal_len = sum(p[2] for p in parts)
    worst = [w for p in parts for w in p[3]]
    return {
        "consensus_jumps": jumps,
        "consensus_scored_length_vox": scored_len,
        "consensus_unscored_length_vox": no_normal_len,
        "consensus_jumps_per_1000_vox": 1000.0 * jumps / scored_len
        if scored_len
        else None,
        "curves_with_most_consensus_jumps": [
            cid for _, cid in sorted(worst, reverse=True)[:10]
        ],
    }


def _consensus_part(job):
    """Consensus tallies of the curves ``k`` with ``k % parts == part``."""
    curves, cp, parts, part = job
    nonempty = [(orig_k, c) for orig_k, c in enumerate(curves) if len(c.xyz)]
    radius = cp.radius or 2.5 * cp.sheet_spacing
    window = cp.window or 3.0 * cp.sheet_spacing
    slab_half = max(1.5 * cp.step, 0.25 * cp.sheet_spacing)
    # Canonical direction ensures identical resampling and results regardless of stored curve direction.
    samples = [resample(_canonical(c.xyz), cp.step) for _, c in nonempty]
    pts = np.concatenate([s[0] for s in samples])
    if not len(pts):
        return 0, 0.0, 0.0, []
    tan = np.concatenate(
        [_tangents(s[0]) if len(s[0]) > 2 else np.zeros_like(s[0]) for s in samples]
    )
    owner = np.concatenate([np.full(len(s[0]), k) for k, s in enumerate(samples)])
    tree = cKDTree(pts)
    cos_cross = np.cos(np.radians(cp.cross_angle))
    sp = SheetParams(step=cp.step, window=cp.sheet_spacing, threshold=0.5)

    def ortho_unit(v: np.ndarray, t: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        u = v - float(v @ t) * t
        nu = float(np.sqrt(u @ u))
        return u / nu if nu > 1e-9 else fallback

    jumps, scored_len, no_normal_len, worst = 0, 0.0, 0.0, []
    start = 0
    for k, (xyz, arc) in enumerate(samples):
        n = len(xyz)
        idx = slice(start, start + n)
        start += n
        if k % parts != part:
            continue
        if n < 3:
            if len(arc) > 1:
                no_normal_len += float(arc[-1])
            continue
        own_t = tan[idx]
        hits_all = tree.query_ball_point(xyz, radius)
        m_mats = []
        valid_cross_idx = []
        slab_hits: list[np.ndarray] = []
        slab_at_list: list[np.ndarray] = []
        slab_dvec_list: list[np.ndarray] = []
        empty_arr = np.zeros(0, dtype=np.intp)
        empty_f1 = np.zeros(0, dtype=np.float64)
        empty_f3 = np.zeros((0, 3), dtype=np.float64)
        for i in range(n):
            h_arr = np.asarray(hits_all[i], dtype=np.intp)
            h_arr = h_arr[owner[h_arr] != k]
            if not len(h_arr):
                slab_hits.append(empty_arr)
                slab_at_list.append(empty_f1)
                slab_dvec_list.append(empty_f3)
                continue
            ti = own_t[i]
            d_vec = pts[h_arr] - xyz[i]
            along_t = d_vec @ ti
            keep = np.abs(along_t) <= slab_half
            slab_hits.append(h_arr[keep])
            slab_at_list.append(along_t[keep])
            slab_dvec_list.append(d_vec[keep])
            cross = h_arr[np.abs(tan[h_arr] @ ti) < cos_cross]
            if len(cross):
                ct = tan[cross]
                m_mats.append(ct.T @ ct)
                valid_cross_idx.append(i)

        if not valid_cross_idx:
            no_normal_len += float(arc[-1])
            continue

        _, eigvecs = np.linalg.eigh(np.asarray(m_mats))
        axes = eigvecs[:, :, -1]
        raw_vecs = np.cross(own_t[valid_cross_idx], axes)
        raw_norms = np.linalg.norm(raw_vecs, axis=1)
        has = np.zeros(n, dtype=bool)
        raw_nrm = np.zeros((n, 3), dtype=np.float64)
        for j, i in enumerate(valid_cross_idx):
            nn = float(raw_norms[j])
            if nn >= 1e-6:
                raw_nrm[i] = raw_vecs[j] / nn
                has[i] = True
        if not np.any(has):
            no_normal_len += float(arc[-1])
            continue

        # Continuous parallel-transported frame, gap interpolation, and 5-tap Gaussian smoothing.
        valid_pos = np.flatnonzero(has)
        first = int(valid_pos[0])
        last = int(valid_pos[-1])
        fwd = np.zeros((n, 3), dtype=np.float64)
        fwd[first] = raw_nrm[first]
        for i in range(first - 1, -1, -1):
            fwd[i] = ortho_unit(fwd[i + 1], own_t[i], fwd[i + 1])
        for i in range(first + 1, n):
            tr = ortho_unit(fwd[i - 1], own_t[i], fwd[i - 1])
            if has[i]:
                cur = raw_nrm[i]
                fwd[i] = -cur if float(cur @ tr) < 0.0 else cur
            else:
                fwd[i] = tr
        bwd = fwd.copy()
        for i in range(last - 1, -1, -1):
            if not has[i]:
                bwd[i] = ortho_unit(bwd[i + 1], own_t[i], bwd[i + 1])
        base = fwd.copy()
        i = first
        while i <= last:
            if has[i]:
                i += 1
                continue
            gs = i - 1
            while i <= last and not has[i]:
                i += 1
            ge = i
            span = arc[ge] - arc[gs]
            for m in range(gs + 1, ge):
                u = (arc[m] - arc[gs]) / span if span > 0.0 else 0.5
                base[m] = ortho_unit((1.0 - u) * fwd[m] + u * bwd[m], own_t[m], fwd[m])
        pad = np.pad(base, ((2, 2), (0, 0)), mode="edge")
        sm = (
            0.15 * pad[:-4]
            + 0.25 * pad[1:-3]
            + 0.20 * pad[2:-2]
            + 0.25 * pad[3:-1]
            + 0.15 * pad[4:]
        )
        sm = sm - np.einsum("ij,ij->i", sm, own_t)[:, None] * own_t
        norms = np.linalg.norm(sm, axis=1, keepdims=True)
        normals = np.where(norms > 1e-9, sm / np.maximum(norms, 1e-9), base)

        # Cross-sectional slab neighbour offsets in the smoothed frame.
        offsets: list[dict[int, float]] = []
        for i in range(n):
            sh = slab_hits[i]
            if not len(sh):
                offsets.append({})
                continue
            at = slab_at_list[i]
            dv = slab_dvec_list[i]
            d2 = np.einsum("ij,ij->i", dv, dv)
            scores = at * at + 0.25 * d2
            projs = dv @ normals[i]
            owners_h = owner[sh]
            best: dict[int, tuple[float, float]] = {}
            for o_id, sc, pr in zip(owners_h.tolist(), scores.tolist(), projs.tolist()):
                prev = best.get(o_id)
                if prev is None or sc < prev[0]:
                    best[o_id] = (sc, pr)
            offsets.append({o_id: pr for o_id, (_, pr) in best.items()})

        def compute_shift(
            a: int,
            b: int,
            pair_offsets: list[dict[int, float]] = offsets,
        ) -> float:
            if a == b:
                return np.nan
            oa, ob = pair_offsets[a], pair_offsets[b]
            common = oa.keys() & ob.keys()
            if len(common) < cp.min_common:
                return np.nan
            return -float(np.median([ob[o] - oa[o] for o in common])) / cp.sheet_spacing

        # Bidirectional windows across `window` along the curve so jumps near either end are caught identically.
        back = np.searchsorted(arc, arc - window, side="left")
        ahead = np.maximum(np.searchsorted(arc, arc + window, side="right") - 1, 0)
        shift_b = np.array(
            [compute_shift(int(back[i]), i) for i in range(n)], dtype=np.float64
        )
        shift_a = np.array(
            [compute_shift(i, int(ahead[i])) for i in range(n)], dtype=np.float64
        )
        seg = np.diff(arc)
        ok_sample = np.isfinite(shift_b) | np.isfinite(shift_a)
        scored_seg = ok_sample[:-1] & ok_sample[1:]
        scored_len += float(seg[scored_seg].sum())
        no_normal_len += float(seg[~scored_seg].sum())

        locs: list[int] = []
        i = 0
        while i < n:
            if not (abs(shift_b[i]) > sp.threshold):
                i += 1
                continue
            j = i
            while j + 1 < n and abs(shift_b[j + 1]) > sp.threshold:
                j += 1
            if arc[j] - arc[i] >= sp.window:
                where = (int(back[i]) + i) // 2
                most = -1.0
                for p_idx in range(int(back[i]), i + 1):
                    if p_idx >= 2 and p_idx + 2 < n:
                        v = compute_shift(p_idx - 2, p_idx + 2)
                        if np.isfinite(v) and abs(v) > most:
                            most = abs(v)
                            where = p_idx
                locs.append(where)
            i = j + 1

        i = 0
        while i < n:
            if not (abs(shift_a[i]) > sp.threshold):
                i += 1
                continue
            j = i
            while j + 1 < n and abs(shift_a[j + 1]) > sp.threshold:
                j += 1
            if arc[j] - arc[i] >= sp.window:
                where = (j + int(ahead[j])) // 2
                most = -1.0
                for p_idx in range(int(ahead[j]), j - 1, -1):
                    if p_idx >= 2 and p_idx + 2 < n:
                        v = compute_shift(p_idx - 2, p_idx + 2)
                        if np.isfinite(v) and abs(v) > most:
                            most = abs(v)
                            where = p_idx
                locs.append(where)
            i = j + 1

        locs.sort()
        merge_arc = max(2.0 * cp.step, sp.window)
        ev: list[int] = []
        for p_idx in locs:
            if not ev or arc[p_idx] - arc[ev[-1]] > merge_arc:
                ev.append(p_idx)
        jumps += len(ev)
        if ev:
            worst.append((len(ev), curves[nonempty[k][0]].id))
    return jumps, scored_len, no_normal_len, worst


def _shift_events(shift, arc, p: SheetParams):
    """Count runs where the windowed shift exceeds half a sheet for at least ``window`` voxels."""
    flag = np.isfinite(shift) & (np.abs(shift) > p.threshold)
    events, i, n = [], 0, len(shift)
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            if arc[j] - arc[i] >= p.window:
                events.append(i)
            i = j + 1
        else:
            i += 1
    return events
