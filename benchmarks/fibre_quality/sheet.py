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
        ok = np.isfinite(v)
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
    if workers > 1 and len(curves) > 1:
        with ProcessPoolExecutor(min(workers, len(curves))) as pool:
            n = min(workers, len(curves))
            parts = list(
                pool.map(_consensus_part, [(curves, cp, n, w) for w in range(n)])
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
    radius = cp.radius or 2.5 * cp.sheet_spacing
    window = cp.window or 3.0 * cp.sheet_spacing
    # The windows look back along a curve, so each curve runs in one canonical direction:
    # the stored direction of a curve does not change its count.
    samples = [resample(_canonical(c.xyz), cp.step) for c in curves]
    pts = np.concatenate([s[0] for s in samples]) if samples else np.zeros((0, 3))
    tan = np.concatenate(
        [_tangents(s[0]) if len(s[0]) > 2 else np.zeros_like(s[0]) for s in samples]
    )
    owner = np.concatenate([np.full(len(s[0]), k) for k, s in enumerate(samples)])
    tree = cKDTree(pts)
    cos_cross = np.cos(np.radians(cp.cross_angle))
    sp = SheetParams(step=cp.step, window=cp.sheet_spacing, threshold=0.5)

    jumps, scored_len, no_normal_len, worst = 0, 0.0, 0.0, []
    start = 0
    for k, (xyz, arc) in enumerate(samples):
        n = len(xyz)
        idx = slice(start, start + n)
        start += n
        if n < 3 or k % parts != part:
            continue
        own_t = tan[idx]
        offsets: list[dict] = []
        normals = np.full((n, 3), np.nan)
        for i, hits in enumerate(tree.query_ball_point(xyz, radius)):
            hits = np.asarray([h for h in hits if owner[h] != k], int)
            if not len(hits):
                offsets.append({})
                continue
            cross = hits[np.abs(tan[hits] @ own_t[i]) < cos_cross]
            if not len(cross):
                offsets.append({})
                continue
            # The main axis of the crossing directions does not depend on their order or signs.
            ct = tan[cross]
            axis = np.linalg.eigh(ct.T @ ct)[1][:, -1]
            nrm = np.cross(own_t[i], axis)
            nn = np.linalg.norm(nrm)
            if nn < 1e-6:
                offsets.append({})
                continue
            nrm /= nn
            if i and np.all(np.isfinite(normals[i - 1])) and nrm @ normals[i - 1] < 0:
                nrm = -nrm
            normals[i] = nrm
            d = (pts[hits] - xyz[i]) @ nrm
            dist = np.linalg.norm(pts[hits] - xyz[i], axis=1)
            best: dict = {}
            for o, dd, di in zip(owner[hits], d, dist):
                if di < best.get(o, (np.inf, 0))[0]:
                    best[o] = (di, dd)
            offsets.append({o: v[1] for o, v in best.items()})

        # Shift of this trace relative to the neighbours seen at both ends of the window.
        back = np.searchsorted(arc, arc - window, side="left")
        shift = np.full(n, np.nan)
        for i in range(n):
            a, b = offsets[back[i]], offsets[i]
            common = a.keys() & b.keys()
            if back[i] == i or len(common) < cp.min_common:
                continue
            sign = 1.0
            if (
                np.all(np.isfinite(normals[[back[i], i]]))
                and normals[back[i]] @ normals[i] < 0
            ):
                sign = -1.0
            delta = np.median([sign * b[o] - a[o] for o in common])
            shift[i] = -delta / cp.sheet_spacing
        seg = np.diff(arc)
        ok = np.isfinite(shift)
        scored_len += float(seg[ok[1:]].sum())
        no_normal_len += float(seg[~ok[1:]].sum())
        # The shift already compares across the window, so integrate it as a level.
        level = np.where(ok, shift, np.nan)
        ev = _shift_events(level, arc, sp)
        jumps += len(ev)
        if ev:
            worst.append((len(ev), curves[k].id))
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
