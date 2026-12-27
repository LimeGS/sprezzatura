"""Track the same external fibres through a contact in one local CT/WSM frame."""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from scipy.spatial import cKDTree

from detector import BAND, KEEP, UNKNOWN
from recovery import dot, unit

STATIONS = np.array([-32, -16, 0, 16, 32])
RADIUS = 48.0
STRIDE = 8
KNOTS = np.arange(-56, 57, STRIDE)


@dataclass
class Evidence:
    neighbours: np.ndarray
    agree: np.ndarray
    votes: np.ndarray
    shift: np.ndarray
    flank: np.ndarray
    balance: np.ndarray
    local_neighbours: np.ndarray
    local_assessed: np.ndarray
    local_conflict: np.ndarray
    wide_conflict: np.ndarray
    strict_conflict: np.ndarray

    @classmethod
    def empty(cls, n: int) -> Evidence:
        return cls(
            *(
                np.full(n, np.nan, "f")
                if f.name in ("shift", "flank", "balance")
                else np.zeros(n, "i4")
                for f in fields(cls)
            )
        )

    def assign(self, ix, part: Evidence) -> None:
        for k, v in vars(part).items():
            getattr(self, k)[ix] = v

    def select(self, ix) -> Evidence:
        return Evidence(*(v[ix] for v in vars(self).values()))

    def assessed(self, minimum: int | np.ndarray | None = None) -> np.ndarray:
        if minimum is None:
            minimum = np.where(self.local_neighbours >= 2, 2, 3)
        return (self.agree >= minimum) & (2 * self.agree > self.neighbours)

    def conflict(self, minimum: int | None = None) -> np.ndarray:
        if minimum is None:
            minimum = np.where(self.local_neighbours >= 2, 2, 3)
        return (
            self.assessed(minimum)
            & (self.votes >= minimum)
            & (self.votes * 2 > self.agree)
            & (self.shift >= 6)
            & (self.balance >= 0.2)
            & (self.flank <= 0.30 * self.shift)
        )

    def decide(self, previous: np.ndarray) -> np.ndarray:
        after = previous.copy()
        after[(previous == KEEP) & self.conflict()] = UNKNOWN
        return after


def norm(x: np.ndarray) -> np.ndarray:
    return np.sqrt(dot(x, x))


def canonical(paths: np.ndarray) -> np.ndarray:
    """Order by the dominant chord component before any reductions."""
    chord = paths[:, -1] - paths[:, 0]
    dim = np.argmax(abs(chord), axis=1)
    reverse = chord[np.arange(len(chord)), dim] < 0
    return np.where(reverse[:, None, None], paths[:, ::-1], paths)


def consensus(
    n: int, rows: np.ndarray, trees: np.ndarray, relative: np.ndarray
) -> Evidence:
    """Each row contains five transverse offsets to the same neighbour."""
    out = Evidence.empty(n)
    if not len(rows):
        return out
    # Resolve duplicates by geometry before looking for any exchange.
    distance2 = dot(relative[:, 2], relative[:, 2])
    order = np.lexsort((distance2, trees, rows))
    first = np.r_[True, (np.diff(rows[order]) != 0) | (np.diff(trees[order]) != 0)]
    # Two equally close branches cannot identify a unique neighbour. Omit
    # that tree, even when it also has a more distant third branch.
    tied = np.r_[~first[1:] & (np.diff(distance2[order]) <= 1e-8), False]
    use = order[first & ~tied]
    rows = rows[use]
    rel = relative[use]
    count = np.bincount(rows, minlength=n)
    out.neighbours[:] = count
    starts = np.cumsum(count) - count
    # Group by exact neighbourhood size. Missing neighbours get no votes.
    for size in np.unique(count[count >= 2]):
        ix = np.flatnonzero(count == size)
        estimates = rel[starts[ix, None] + np.arange(size)]
        # Remove each neighbour's constant offset at the central section.
        motion = estimates - estimates[:, :, 2:3]
        group = np.median(motion, axis=1)
        error = norm(motion - group[:, None])
        coherent = (error.max(2) <= 5) & (error[:, :, 1:4].max(2) <= 3)
        out.agree[ix] = coherent.sum(axis=1)
        change = group[:, 3] - group[:, 1]
        shift = norm(change)
        out.shift[ix] = shift
        # Compare the contact displacement with movement on both outer arms.
        out.flank[ix] = np.maximum(
            norm(group[:, 1] - group[:, 0]), norm(group[:, 4] - group[:, 3])
        )
        out.balance[ix] = np.minimum(
            -dot(group[:, 1], change), dot(group[:, 3], change)
        ) / np.maximum(shift**2, 1e-12)
        # A median displacement alone can combine incompatible arm motions.
        # Require individual witnesses to reproduce it on both sides.
        heading = unit(change)[:, None]
        left = -dot(motion[:, :, 1], heading)
        right = dot(motion[:, :, 3], heading)
        advance = left + right
        flank = np.maximum(
            norm(motion[:, :, 1] - motion[:, :, 0]),
            norm(motion[:, :, 4] - motion[:, :, 3]),
        )
        out.votes[ix] = (
            coherent
            & (advance >= 5)
            & (np.minimum(left, right) >= 0.1 * advance)
            & (flank <= 0.4 * advance)
        ).sum(1)
    return out


@dataclass
class Bank:
    """Static index of original chain segments. No trial or status enters it."""

    points: np.ndarray
    trees: np.ndarray
    knots: np.ndarray
    central: np.ndarray
    index: cKDTree

    @classmethod
    def build(cls, points: np.ndarray, offsets: np.ndarray, trees: np.ndarray) -> Bank:
        windows = []
        source = []
        for a, b, tree in zip(offsets[:-1], offsets[1:], trees):
            if b - a < 49:
                continue
            chain = np.arange(a, b)
            # A broken cycle can have coincident endpoints.
            different = np.flatnonzero((points[a:b] != points[a:b][::-1]).any(1))
            if not different.size:
                continue
            k = different[0]
            if tuple(points[a + k]) > tuple(points[b - 1 - k]):
                chain = chain[::-1]
            centres = np.arange(24, len(chain) - 24, STRIDE)
            ids = chain[(centres[:, None] + KNOTS).clip(0, len(chain) - 1)]
            windows.append(ids)
            source.append(np.full(len(ids), tree, dtype=np.int64))
        if not windows:
            windows = [np.empty((0, len(KNOTS)), int)]
            source = [np.empty(0, np.int64)]
        knots = np.concatenate(windows)
        mid = len(KNOTS) // 2
        anchors = knots[:, mid]
        step = np.sign(knots[:, mid + 1] - anchors)
        central = points[anchors[:, None] + step[:, None] * np.array([-4, 4])]
        return cls(
            points, np.concatenate(source), knots, central, cKDTree(points[anchors])
        )

    def crossings(self, paths: np.ndarray, axis: np.ndarray, exclude: np.ndarray):
        nearby = self.index.query_ball_point(
            paths[:, 2], RADIUS + 4, return_sorted=True
        )
        rows = np.repeat(np.arange(len(paths)), [len(x) for x in nearby])
        idx = np.concatenate(nearby).astype(int)
        external = (self.trees[idx, None] != exclude[rows]).all(1)
        rows, idx = rows[external], idx[external]
        p = self.central[idx]
        direction = axis[rows]
        left = dot(p[:, 0] - paths[rows, 2], direction)
        right = dot(p[:, 1] - paths[rows, 2], direction)
        # One crossing of the centre plane per continuous aligned track.
        mask = ((left <= 0) != (right <= 0)) & (abs(right - left) >= 5.6)
        rows, idx = rows[mask], idx[mask]
        knots = self.knots[idx]
        flip = right[mask] < left[mask]
        knots[flip] = knots[flip, ::-1]
        return rows, idx, knots

    def match(self, paths: np.ndarray, axis: np.ndarray, exclude: np.ndarray):
        rows, idx, knots = self.crossings(paths, axis, exclude)
        reference = paths[rows]
        d = axis[rows]
        sections = dot(reference, d[:, None])
        along = dot(self.points[knots], d[:, None])
        # Locate the external trace in each of the five target cross sections.
        dif = np.diff(along, axis=1)
        active = (along[:, 1:] > sections[:, :1]) & (along[:, :-1] < sections[:, -1:])
        valid = (along[:, 0] <= sections[:, 0]) & (along[:, -1] >= sections[:, -1])
        valid &= (
            (dif >= 0) & (~active | (dif > 0.5 * abs(np.diff(knots, axis=1))))
        ).all(1)
        along, sections, knots = along[valid], sections[valid], knots[valid]
        rows, idx = rows[valid], idx[valid]
        station = (
            (along[:, None, :] < sections[:, :, None]).sum(2).clip(1, len(KNOTS) - 1)
        )
        batch = np.arange(len(rows))[:, None]
        lo, hi = along[batch, station - 1], along[batch, station]
        amount = (sections - lo) / np.maximum(hi - lo, 1e-10)
        # Round local increments. At a half-bin tie the parity of the global
        # array index must not decide which CT station supplies evidence.
        start = knots[batch, station - 1]
        ids = start + np.rint(amount * (knots[batch, station] - start)).astype(int)
        offset = paths[rows] - self.points[ids]
        axial = dot(offset, axis[rows, None])
        relative = offset - axial[:, :, None] * axis[rows, None]
        ok = (abs(axial).max(1) <= 1.5) & (norm(relative).max(1) <= RADIUS)
        return rows[ok], self.trees[idx[ok]], ids[ok], relative[ok]


@dataclass
class Samples:
    z: np.ndarray
    band: np.ndarray
    phase: np.ndarray


def follow(
    bank: Bank,
    paths: np.ndarray,
    exclude: np.ndarray,
    field: Samples,
    local_phase: np.ndarray,
) -> Evidence:
    """One batch of complete target paths. All phase samples use the owner's tile."""
    out = Evidence.empty(len(paths))
    paths = canonical(paths)
    a = unit(paths[:, 1] - paths[:, 0])
    b = unit(paths[:, 4] - paths[:, 3])
    axis = unit(a + b)
    valid = (
        (dot(a, b) > 0)
        & (dot(np.diff(paths, axis=1), axis[:, None]).min(1) > 8)
        & np.isfinite(local_phase)
    )
    ix = np.flatnonzero(valid)
    if not len(ix):
        return out
    rows, trees, ids, offset = bank.match(paths[ix], axis[ix], exclude[ix])
    rows = ix[rows]
    z, band, phase = field.z[ids], field.band[ids], field.phase[ids]
    supported = (
        (z[:, :2].mean(1) > 0)
        & (z[:, 3:].mean(1) > 0)
        & (z[:, 2] > -0.6)
        & (band.max(1) >= BAND)
        & (np.ptp(phase, axis=1) < 0.5)
        & (abs(phase[:, 2] - local_phase[rows]) < 1.0)
    )
    full = consensus(len(paths), rows[supported], trees[supported], offset[supported])
    close = supported & (abs(phase - local_phase[rows, None]).max(1) < 0.45)
    local = consensus(len(paths), rows[close], trees[close], offset[close])
    # A well-populated local group takes precedence even when it disagrees.
    # A wider neighbourhood estimates shared motion, not sheet membership.
    wide, strict = full.conflict(2), full.conflict(3)
    take = local.neighbours >= 2
    full.assign(take, local.select(take))
    full.local_neighbours[:] = local.neighbours
    full.local_assessed[:] = local.assessed(2)
    full.local_conflict[:] = local.conflict(2)
    full.wide_conflict[:] = wide
    full.strict_conflict[:] = strict
    return full
