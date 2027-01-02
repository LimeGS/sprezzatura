"""One-pass evidence on registered 3D paths. All distances below are CT voxels."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import wsm
from dataset import UM
from detector import BAND, INNER, KEEP, REVIEW, UNKNOWN, clusters
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree

FLANK = 6
R = 12
REACH = 250.0 / UM
NEIGHBOURS, CONTINUITY, SURFACES = 1, 2, 4
MODES = {
    "guards": 0,
    "neighbours": NEIGHBOURS,
    "continuity": CONTINUITY,
    "surfaces": SURFACES,
    "combined": 7,
}


def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...i->...", a, b)


def unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(1e-8, np.linalg.norm(a, axis=-1, keepdims=True))


def interior(offsets: np.ndarray, margin: int) -> np.ndarray:
    """Indices with symmetric support on a single open chain."""
    return np.concatenate(
        [
            np.arange(a + margin, b - margin, dtype=int)
            for a, b in itertools.pairwise(offsets)
        ]
    )


@dataclass
class Neighbours:
    index: cKDTree
    trees: np.ndarray
    paths: np.ndarray

    @classmethod
    def build(
        cls,
        points: np.ndarray,
        offsets: np.ndarray,
        trees: np.ndarray,
        ct_z: np.ndarray,
    ) -> Neighbours:
        # Sample each chain symmetrically so input order cannot set the stride.
        centres = np.concatenate(
            [
                np.unique(
                    np.r_[
                        np.arange(a + FLANK, b - FLANK, 10),
                        np.arange(b - 1 - FLANK, a + FLANK - 1, -10),
                    ]
                )
                for a, b in itertools.pairwise(offsets)
            ]
        )
        indices = centres[:, None] + np.array([-FLANK, 0, FLANK])
        indices = indices[np.all(ct_z[indices] > 0, axis=1)]
        paths = points[indices]
        ids = trees[np.searchsorted(offsets[1:], indices[:, 1], side="right")]
        return cls(cKDTree(paths[:, 1]), ids, paths)

    def follows(
        self, triplets: np.ndarray, n: np.ndarray, exclude: np.ndarray
    ) -> np.ndarray:
        """Match both ends of each external path. Count tree IDs, not samples."""
        if len(self.paths) < 2 or not len(triplets):
            return np.zeros(len(triplets), bool)
        _, ix = self.index.query(
            triplets[:, 1], k=min(48, len(self.paths)), distance_upper_bound=REACH
        )
        use = ix < len(self.paths)
        rows, cols = np.nonzero(use)
        valid = ix[rows, cols]
        ids = self.trees[valid]
        external = (ids != exclude[rows, 0]) & (ids != exclude[rows, 1])
        rows, valid, ids = rows[external], valid[external], ids[external]
        other = self.paths[valid]
        trace = triplets[rows]
        cosine = dot(unit(other[:, 2] - other[:, 0]), unit(trace[:, 2] - trace[:, 0]))
        other[cosine < 0] = other[cosine < 0, ::-1]
        delta = other - trace
        offset = dot(delta, n[rows, None, :])
        agree = (
            (abs(cosine) >= 0.8)
            & (np.max(dot(delta, delta), axis=1) <= REACH**2)
            & (np.max(abs(offset), axis=1) <= 3.0)
            & (np.ptp(offset, axis=1) <= 1.5)
        )
        # Two distinct IDs exist exactly when the smallest is below the largest.
        low = np.full(len(triplets), np.iinfo(np.int64).max)
        high = np.full(len(triplets), np.iinfo(np.int64).min)
        np.minimum.at(low, rows[agree], ids[agree])
        np.maximum.at(high, rows[agree], ids[agree])
        return low < high


def profiles(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return central ridge location and signed neighbours separated by a trough."""
    radius = samples.shape[-1] // 2
    centre = samples[..., radius - 2 : radius + 3]
    left = samples[..., radius - 3 : radius + 2]
    right = samples[..., radius - 1 : radius + 4]
    peak = (centre >= left) & (centre >= right) & np.isfinite(left) & np.isfinite(right)
    centre = np.where(peak, centre, -np.inf)
    index = np.argmax(centre, axis=-1)
    height = centre.max(axis=-1)
    target = index.astype(float) - 2

    def side(y: np.ndarray, sign: int) -> np.ndarray:
        # The nearest prominent local maximum, excluding the truncated outer edge.
        peaks = y[..., 6:-1]
        valley = np.minimum.accumulate(y[..., 3:-1], axis=-1)[..., 3:]
        good = (
            (peaks > y[..., 5:-2])
            & (peaks >= y[..., 7:])
            & (peaks > 0.15)
            & (height[..., None] > 0.15)
            & (np.minimum(height[..., None], peaks) >= valley + 0.45)
            & np.isfinite(valley)
            & np.isfinite(y[..., 7:])
        )
        dist = (np.argmax(good, axis=-1) + 6) * sign
        return np.where(good.any(axis=-1) & (abs(dist - target) >= 6), dist, np.nan)

    return target, side(samples[..., radius::-1], -1), side(samples[..., radius:], 1)


def track_surfaces(
    ct: np.ndarray,
    mean: float,
    sd: float,
    path: np.ndarray,
    n: np.ndarray,
    step: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Follow the target and one ordered adjacent CT peak at three stations."""
    radii = np.arange(-19, 20, dtype=np.float32)
    coords = (
        path.astype("f")[:, :, None, :]
        + n[:, None, None, :] * radii[None, None, :, None]
    )
    # No edge padding. Missing parts of the transverse profile cannot vote.
    outside = ((coords < 0) | (coords > np.array(ct.shape) - 1)).any(axis=-1)
    ct_line = (
        wsm.sample(ct, coords.reshape(-1, 3)).reshape(coords.shape[:-1]) - mean
    ) / sd
    ct_line[outside] = np.nan
    smooth = (ct_line[..., 2:] + 2 * ct_line[..., 1:-1] + ct_line[..., :-2]) / 4
    target, lo, hi = profiles(np.where(np.isfinite(smooth), smooth, -np.inf))
    shift = dot(path - path[:, 1:2], n[:, None])
    # Compare ridge positions in one physical frame, not offsets from a moving trace.
    retained = np.zeros(len(path), bool)
    for other in (lo, hi):
        retained |= (
            (np.ptp(shift + other, axis=1) <= 3.0)
            & (np.ptp(other - target, axis=1) <= 3.0)
            & (np.ptp(shift + target, axis=1) <= 3.0)
        )
    # The path can move from the lower to the upper ridge, or conversely.
    # At both flanks the same two absolute peak positions must match.
    exchange = np.zeros(len(path), bool)
    for before, after in ((hi, lo), (lo, hi)):
        lower = abs(shift[:, 0] + target[:, 0] - shift[:, 2] - after[:, 2])
        upper = abs(shift[:, 0] + before[:, 0] - shift[:, 2] - target[:, 2])
        exchange |= (lower <= 2.5) & (upper <= 2.5)
    exchange &= (abs(shift[:, 2] - shift[:, 0]) >= 5) & (step >= 0.5) & (step <= 1.5)
    return retained, exchange


def bends(points: np.ndarray, ix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Check the shoulders of a possible shortcut, even when its middle is straight."""
    spans = points[ix[:, None] + np.arange(-R, R + 1, 4)]
    directions = unit(np.diff(spans, axis=1))
    tangent = unit(points[ix + 3] - points[ix - 3])
    alignment = dot(directions, tangent[:, None])
    # A transverse detour between aligned arms warrants abstention, even for
    # previously retained points. A single ordinary corner is insufficient.
    detour = (dot(directions[:, 0], directions[:, -1]) >= 0.75) & (
        alignment[:, [0, -1]] < 0.75
    ).all(axis=1)
    return (alignment > 0.75).all(axis=1), detour


def evidence(
    ix: np.ndarray,
    points: np.ndarray,
    excluded: np.ndarray,
    neighbours: Neighbours,
    ct: np.ndarray,
    ct_z: np.ndarray,
    mean: float,
    sd: float,
    band: np.ndarray,
    phase: np.ndarray,
    normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score windows with support already sampled in a single tile."""
    window = ix[:, None] + np.arange(-R, R + 1)
    tr = ix[:, None] + np.array([-FLANK, 0, FLANK])
    path = points[tr]
    axes = normal[tr]
    n = unit(axes.sum(axis=1))
    consistent = (dot(axes, n[:, None]).min(axis=1) > 0.85) & np.isfinite(
        phase[window]
    ).all(axis=1)
    window = window[:, R - INNER : R + INNER + 1]
    ph = phase[window]
    change = abs(ph[:, :5].mean(1) - ph[:, -5:].mean(1))
    prob = band[window]
    left = prob[:, :INNER].max(1) >= BAND
    right = prob[:, INNER + 1 :].max(1) >= BAND
    raw = ct_z[window]
    smoothed = (raw[:, 2:] + 2 * raw[:, 1:-1] + raw[:, :-2]) / 4
    a, b = path[:, 1] - path[:, 0], path[:, 2] - path[:, 1]
    cosine = dot(unit(a), unit(b))
    lateral = np.maximum(abs(dot(a, n)), abs(dot(b, n)))
    # A bend, a gap, unstable phase or lack of any band anchor blocks every promotion.
    smooth, detour = bends(points, ix)
    safe = (
        consistent
        & smooth
        & (left | right)
        & (change < 0.24)
        & (np.ptp(ph, axis=1) < 0.40)
        & (cosine > 0.72)
        & (lateral < 2.4)
        & (raw[:, INNER] > -0.3)
        & (smoothed.min(1) > -0.6)
        & (raw.mean(1) > 0.15)
    )
    ct_ok = (
        safe
        & left
        & right
        & (cosine > 0.90)
        & (lateral < 1.6)
        & (smoothed.min(1) > -0.18)
        & (raw.mean(1) > 0.4)
    )
    # An exchange is a separate veto. It can occur even if the central CT is weak.
    inspect = safe | (consistent & (change >= 0.5) & (change <= 1.5) & left & right)
    paired = np.zeros(len(ix), bool)
    exchange = np.zeros(len(ix), bool)
    if inspect.any():
        paired[inspect], exchange[inspect] = track_surfaces(
            ct, mean, sd, path[inspect], n[inspect], change[inspect]
        )
    votes = np.zeros(len(ix), np.uint8)
    votes[ct_ok] |= CONTINUITY
    votes[paired & safe] |= SURFACES
    votes[safe] |= neighbours.follows(path[safe], n[safe], excluded[ix[safe]]).astype(
        np.uint8
    )
    return votes, exchange, detour


def sample_normals(
    points: np.ndarray, origin: tuple[int, ...], width: int, phase: np.ndarray
) -> np.ndarray:
    coords = (points - np.array(origin) + 0.5) * (len(phase) / width) - 0.5
    ok = ((coords >= 1) & (coords <= len(phase) - 2)).all(axis=1)
    grad = np.stack(
        [
            wsm.sample(phase, coords + axis) - wsm.sample(phase, coords - axis)
            for axis in np.eye(3)
        ],
        axis=1,
    )
    grad[~ok] = 0.0
    return unit(grad)


def apply(
    original: np.ndarray,
    votes: np.ndarray,
    exchange: np.ndarray,
    detour: np.ndarray,
    mode: int = 7,
) -> np.ndarray:
    """Apply only to one chain at a time. No recursion through recovered samples."""
    result = original.copy()
    passed = (votes & mode) != 0
    if mode == 7:
        passed = np.isin(votes, (3, 5, 6, 7))
    result[(original == UNKNOWN) & passed] = KEEP
    result[(original != REVIEW) & detour] = UNKNOWN
    result[maximum_filter1d(exchange.astype("u1"), 2 * INNER + 1) > 0] = REVIEW
    return result


def additions(original: np.ndarray, exchange: np.ndarray) -> list[int]:
    """Represent new exchange clusters outside existing review intervals."""
    return [
        int(run[len(run) // 2])
        for run in clusters(exchange)
        if not np.any(original[run] == REVIEW)
    ]
