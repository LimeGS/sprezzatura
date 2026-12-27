"""CT forecasts from multiple arm distances, with a shared local phase gauge."""

from __future__ import annotations

from dataclasses import dataclass, fields
from itertools import combinations

import numpy as np

import controls
from detector import BAND, KEEP, UNKNOWN
import recover
from recovery import dot, unit
from tracking import advance, fibre_axis

# (distance to the seed, distance to the outermost annotation)
SCALES = ((12, 20), (16, 24), (20, 28), (24, 36), (32, 48))
LIMIT = max(h for _, h in SCALES)


def extend(
    points: np.ndarray, offsets: np.ndarray, i: int, j: int, sign: int, kind: str
) -> tuple[np.ndarray, int]:
    """Preserve the baseline curve. Continue on actual outer source arms only."""
    curve, mid = segment(points, offsets, i, j, sign, kind, limit=LIMIT)
    radius = min(mid, len(curve) - mid - 1)
    return curve[mid - radius : mid + radius + 1], radius


def segment(
    points: np.ndarray,
    offsets: np.ndarray,
    i: int,
    j: int,
    sign: int,
    kind: str,
    *,
    limit: int | None = None,
) -> tuple[np.ndarray, int]:
    """Return the directed path and centre with independent arm lengths."""
    half = controls.HALF
    a, b = np.searchsorted(offsets[1:], [i, j], side="right")
    # Use the whole available arm. Compressed bends can require more than
    # LIMIT source bins to reach LIMIT resampled positions.
    left = points[offsets[a] : i + 1][::-1]
    right = (
        points[j : offsets[b + 1]] if sign == 1 else points[offsets[b] : j + 1][::-1]
    )
    if kind == "original":
        lo, hi = offsets[a], offsets[a + 1]
        if limit is not None:
            lo, hi = max(lo, i - limit), min(hi, i + limit + 1)
        return points[lo:hi], int(i - lo)
    if kind == "switched":
        core, _ = controls.trial(points, i, j, sign)
        distance = np.linalg.norm(points[j] - points[i]) / 2
        stop = limit or int(max(len(left), len(right)) + distance)
        at = np.arange(half + 1, stop + 1) - distance

        def tail(arm: np.ndarray) -> np.ndarray:
            pos = at[at <= len(arm) - 1]
            return np.column_stack(
                [np.interp(pos, np.arange(len(arm)), v) for v in arm.T]
            )

        before, after = tail(left), tail(right)
    else:
        span = {"gradual": 24, "extended": 36}[kind]
        path, s, step = recover.blend(points, i, j, sign, span=span)
        if step <= 0:
            raise ValueError("collapsed control")

        # Keep the original step even if only one side has more context.
        def side(arm: np.ndarray, start: float) -> np.ndarray:
            knots = start + np.cumsum(
                np.linalg.norm(np.diff(arm[half:], axis=0), axis=1)
            )
            return knots

        sl = side(left, s[half])
        sr = side(right, s[-1] - s[half])
        arc = np.r_[-sl[::-1], s - s[half], sr]
        all_points = np.vstack((left[half + 1 :][::-1], path, right[half + 1 :]))
        stop = limit or int(np.ceil(max(-arc[0], arc[-1]) / step))
        at = np.arange(half + 1, stop + 1) * step

        def sample(pos: np.ndarray) -> np.ndarray:
            return np.column_stack([np.interp(pos, arc, v) for v in all_points.T])

        before = sample(-at[-at >= arc[0]])
        after = sample(at[at <= arc[-1]])
        core = recover.gradual(points, i, j, sign, span=span)
    return np.vstack((before[::-1], core, after)), half + len(before)


def separate(i: int, j: int) -> bool:
    """Seed intervals can share an endpoint but never an arc segment."""
    return SCALES[min(i, j)][1] <= SCALES[max(i, j)][0]


def repeated(bits: np.ndarray) -> np.ndarray:
    yes = np.zeros(len(bits), bool)
    for i, j in combinations(range(len(SCALES)), 2):
        if separate(i, j):
            pair = (1 << i) | (1 << j)
            yes |= (bits & pair) == pair
    return yes


@dataclass
class Evidence:
    """One bit per scale in ascending order of seed distance."""

    context: np.ndarray
    field: np.ndarray
    bilateral: np.ndarray
    material: np.ndarray
    separated: np.ndarray
    drift: np.ndarray
    meeting: np.ndarray
    boundary: np.ndarray
    candidate: np.ndarray
    conflict: np.ndarray

    @classmethod
    def empty(cls, n: int) -> Evidence:
        return cls(*(np.zeros(n, np.uint8) for _ in fields(cls)))

    def select(self, ix) -> Evidence:
        return Evidence(*(v[ix] for v in vars(self).values()))

    def assign(self, ix: np.ndarray, group: Evidence) -> None:
        for k, v in vars(group).items():
            getattr(self, k)[ix] = v

    def decide(
        self, prior: np.ndarray, eligible: np.ndarray, prior_conflict: np.ndarray
    ) -> np.ndarray:
        result = prior.copy()
        agree = repeated(self.meeting)
        # The earlier tracker can flag a centre that was already unknown.
        # The previous status alone cannot distinguish it from a lack of evidence.
        restore = (prior == UNKNOWN) & eligible & ~prior_conflict
        result[restore & agree & (self.separated == 0)] = KEEP
        result[(prior == KEEP) & (self.conflict != 0)] = UNKNOWN
        return result


@dataclass
class Forecast:
    level: int
    start: np.ndarray
    finish: np.ndarray


def corroborate(out: Evidence, forecasts: list[Forecast]) -> None:
    """The same two ordered positions must recur at separate arm distances."""
    for f, g in combinations(forecasts, 2):
        pair = (1 << f.level) | (1 << g.level)
        match = (out.separated & out.drift & pair) == pair
        anchored = ((out.bilateral & pair) != 0) | ((out.boundary & pair) == pair)
        for a, b in ((f.start, g.start), (f.finish, g.finish)):
            match &= dot(a - b, a - b) <= 4**2
        out.candidate[match & anchored] |= pair
        if separate(f.level, g.level):
            out.conflict[match & anchored] |= pair


def evaluate(
    ct: np.ndarray,
    mean: float,
    sd: float,
    points: np.ndarray,
    centres: np.ndarray,
    margin: np.ndarray,
    normal: np.ndarray,
    band: np.ndarray,
    phase: np.ndarray,
    z: np.ndarray,
) -> Evidence:
    """Compare a batch of centres. Input margins stop at the nearest chain end."""
    count = len(centres)
    out = Evidence.empty(count)
    stations = points[centres[:, None] + np.array([-4, 0, 4])]
    fibre, resolved = fibre_axis(ct, stations.reshape(-1, 3))
    fibre, resolved = fibre.reshape(-1, 3, 3), resolved.reshape(-1, 3)
    central = unit(points[centres + 6] - points[centres - 6])
    fit = abs(dot(fibre, central[:, None]))
    aligned = (resolved & (fit >= 0.92)).sum(1) >= 2
    forecasts = []
    for level, (distance, half) in enumerate(SCALES):
        bit = 1 << level
        rows = np.flatnonzero(margin >= half)
        if not len(rows):
            continue
        out.context[rows] |= bit
        ix = centres[rows]
        n = normal[ix[:, None] + np.array([-distance, distance])]
        window = ix[:, None] + np.arange(-half, half + 1)
        valid = np.isfinite(phase[window]).all(1) & (dot(n[:, 0], n[:, 1]) > 0.7)
        arm = ix[:, None, None] + np.array([-1, 1])[None, :, None] * np.arange(
            distance, half + 1
        )
        anchors = band[arm].max(2) >= BAND
        valid &= anchors.any(1) & (z[arm].mean(2) > 0).all(1)
        if not valid.any():
            continue
        rows = rows[valid]
        ix = ix[valid]
        n = n[valid]
        arm = arm[valid]
        both = anchors[valid].all(1)
        out.field[rows] |= bit
        out.bilateral[rows[both]] |= bit
        paths = points[arm]
        seeds = paths[:, :, 0]
        heading = unit(seeds - paths[:, :, -1])
        steps = np.linalg.norm(np.diff(paths, axis=2), axis=3).mean(2)
        x, ok = advance(
            ct,
            mean,
            sd,
            seeds.reshape(-1, 3),
            heading.reshape(-1, 3),
            n.reshape(-1, 3),
            steps.ravel(),
            distance=distance,
        )
        x, y = x[::2], x[1::2]
        support = ok.reshape(-1, 2).all(1)
        out.material[rows[support]] |= bit
        axis = unit(heading[:, 0] - heading[:, 1])
        parallel = -dot(heading[:, 0], heading[:, 1])
        delta = y - x
        transverse = delta - dot(delta, axis)[:, None] * axis
        crossing = unit(transverse)
        mid = points[ix]
        separated = (
            support
            & (dot(transverse, transverse) >= 36)
            & (dot(mid - x, crossing) >= 1.5)
            & (dot(y - mid, crossing) >= 1.5)
        )
        out.separated[rows[separated]] |= bit
        # A continuous bend with coherent CT texture can legitimately change direction.
        projected = abs(dot(fibre[rows], axis[:, None]))
        follows = (
            resolved[rows] & (fit[rows] >= 0.9) & (fit[rows] > projected + 0.05)
        ).sum(1) >= 2
        drift = (parallel >= 0.7) & (dot(central[rows], crossing) >= 0.30) & ~follows
        out.drift[rows[drift]] |= bit
        phase_step = np.diff(np.median(phase[arm], axis=2), axis=1).ravel()
        shift = dot(delta, unit(n.sum(axis=1)))
        # One-sided band support alone is insufficient. Require consistent normal drift.
        boundary = (
            (abs(phase_step) >= 0.35)
            & (abs(phase_step) <= 1.5)
            & (abs(shift) >= 4)
            & (phase_step * shift > 0)
        )
        out.boundary[rows[boundary]] |= bit
        start = np.zeros((count, 3))
        finish = np.zeros_like(start)
        start[rows], finish[rows] = x, y
        forecasts.append(Forecast(level, start, finish))
        meet = (
            support
            & both
            & (parallel >= 0.85)
            & aligned[rows]
            & (dot(central[rows], axis) >= 0.95)
            & (np.ptp(phase[window[valid]], axis=1) < 0.40)
            & (np.linalg.norm(delta, axis=1) <= 2.5)
            & (
                np.maximum(
                    np.linalg.norm(x - mid, axis=1), np.linalg.norm(y - mid, axis=1)
                )
                <= 2.5
            )
        )
        out.meeting[rows[meet]] |= bit
    corroborate(out, forecasts)
    return out
