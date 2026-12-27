"""Bidirectional CT texture tracking on complete unbranched fibre segments."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.signal import lfilter

from detector import KEEP, UNKNOWN
from recovery import dot, unit
import wsm

DISTAL = 36
MIN_ARM = 12
REACH = DISTAL + MIN_ARM - 1
# One sample each side of the centre along each CT axis.
GRID = np.array(list(product((-1.0, 0.0, 1.0), repeat=3)))


@dataclass
class Evidence:
    gap: np.ndarray
    parallel: np.ndarray
    appearance: np.ndarray
    alignment: np.ndarray
    direction: np.ndarray

    @classmethod
    def empty(cls, size: int) -> Evidence:
        return cls(*(np.full(size, np.nan, "f") for _ in cls.__annotations__))

    def select(self, ix) -> Evidence:
        return Evidence(*(x[ix] for x in vars(self).values()))

    def assign(self, ix, other: Evidence) -> None:
        for key, x in vars(self).items():
            x[ix] = getattr(other, key)

    def assessed(self) -> np.ndarray:
        return np.isfinite(self.gap)

    def spatial(self) -> np.ndarray:
        return (self.parallel >= 0.7) & (self.gap >= 6)

    def texture(self) -> np.ndarray:
        # Brightness or local contrast changes alone are common on intact fibres.
        return (self.alignment >= 0.1) & (self.direction >= 0.06)

    def conflict(self) -> np.ndarray:
        return self.spatial() & self.texture()

    def decide(self, previous: np.ndarray) -> np.ndarray:
        result = previous.copy()
        result[(previous == KEEP) & self.conflict()] = UNKNOWN
        return result


@dataclass
class Volume:
    ct: np.ndarray
    mean: float
    sd: float
    radius: float = 2.5

    @classmethod
    def from_ct(cls, ct: np.ndarray, radius: float = 2.5) -> Volume:
        sample = ct[::8, ::8, ::8]
        return cls(ct, float(sample.mean()), float(sample.std()), radius)

    def patches(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Measure 3D contrast and structure at every station in one segment."""
        sites = points[:, None] + self.radius * GRID
        raw = wsm.sample(self.ct, sites.reshape(-1, 3)).reshape(-1, 3, 3, 3)
        raw = np.clip((raw - self.mean) / self.sd, -3.0, 3.0)
        gradients = []
        for axis in (1, 2, 3):
            # Gradients of the eight trilinear cells at their respective centres.
            g = np.diff(raw, axis=axis)
            for j in (1, 2, 3):
                if j != axis:
                    g = (np.take(g, [0, 1], axis=j) + np.take(g, [1, 2], axis=j)) * 0.5
            gradients.append(g.reshape(len(points), 8))
        grad = np.stack(gradients, axis=-1)
        tensor = grad.transpose(0, 2, 1) @ grad / 8
        energy = np.trace(tensor, axis1=1, axis2=2)
        shape = tensor / np.maximum(energy[:, None, None], 1e-8)
        mean = raw.mean(axis=(1, 2, 3))
        features = np.column_stack(
            (
                0.5 * mean,
                raw[:, 1, 1, 1] - mean,
                raw.std(axis=(1, 2, 3)),
                np.sqrt(energy),
                np.linalg.norm(shape, axis=(1, 2)),
            )
        )
        return features, shape


def projection(tensor: np.ndarray, axis: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...ij,...j->...", axis, tensor, axis)


def arm(features: np.ndarray, centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Track from the first endpoint. Withhold a disjoint near arm for validation."""
    # Combine the complete history with a fading estimate for local changes.
    decay = np.exp(-1.0 / 64)
    past = centres - DISTAL
    history = np.cumsum(features, axis=0, dtype=float)[past] / (past[:, None] + 1)
    recent = lfilter([1.0 - decay], [1.0, -decay], features, axis=0)[past]
    recent /= 1.0 - decay ** (past[:, None] + 1)
    near = features[centres[:, None] - np.arange(16, 29)].mean(axis=1)
    return (recent + history) * 0.5, near


def compare(volume: Volume, points: np.ndarray, ix: np.ndarray) -> Evidence:
    """Score a continuous run with valid 3D neighbourhoods and complete arms."""
    f, tensor = volume.patches(points)
    i = np.arange(len(points))
    tangent = unit(points[np.minimum(i + 3, len(i) - 1)] - points[np.maximum(i - 3, 0)])
    axial = projection(tensor, tangent)
    # A flat patch or undefined tangent must not count as perfect alignment.
    observed = (f[:, 3] > 0.04) & (dot(tangent, tangent) > 0.99)
    axial[~observed] = 1 / 3
    texture = np.column_stack((f, axial))
    left, near_left = arm(texture, ix)
    right, near_right = arm(texture[::-1], len(points) - 1 - ix)

    def dist(x, y):
        return np.linalg.norm(x - y, axis=1)

    # Both withheld arms must prefer their own history.
    preference = np.minimum(
        dist(near_left, right) - dist(near_left, left),
        dist(near_right, left) - dist(near_right, right),
    )
    # An isotropic texture has one third of its gradient energy along any axis.
    alignment = 1 / 3 - np.maximum.reduce(
        [v[:, -1] for v in (left, right, near_left, near_right)]
    )
    a = unit(points[ix - 16] - points[ix - 32])
    b = unit(points[ix + 32] - points[ix + 16])
    direction = unit(a + b)
    delta = points[ix + 16] - points[ix - 16]
    length = dot(direction, delta)
    gap = np.linalg.norm(delta - direction * length[:, None], axis=1)
    # At a crossing, a path joining the arms can cut across aligned CT texture.
    window = ix[:, None] + np.arange(-6, 7)
    loss = axial[window] - projection(tensor[window], direction[:, None, :])
    # Pair symmetric samples before reduction for exact traversal invariance.
    drift = ((loss[:, :6] + loss[:, :6:-1]).sum(1) + loss[:, 6]) / 13
    material = np.minimum.reduce(
        [v[:, 3] for v in (left, right, near_left, near_right)]
    )
    valid = (material >= 0.12) & (length >= 20) & observed[window].all(1)
    return Evidence(
        *(
            np.where(valid, x, np.nan).astype("f")
            for x in (gap, dot(a, b), preference, alignment, drift)
        )
    )


def follow(volume: Volume, points: np.ndarray, centres: np.ndarray) -> Evidence:
    """Return one result for each requested centre on this chain only."""
    out = Evidence.empty(len(centres))
    if not len(centres) or len(points) <= 2 * REACH or not (volume.sd > 0):
        return out
    inside = (
        (points >= volume.radius)
        & (points <= np.array(volume.ct.shape) - 1 - volume.radius)
    ).all(1)
    # Do not bridge a clipped neighbourhood or continue from another chain.
    edges = np.flatnonzero(np.diff(np.r_[False, inside, False])).reshape(-1, 2)
    for start, stop in edges:
        take = np.flatnonzero((centres >= start + REACH) & (centres < stop - REACH))
        if len(take):
            out.assign(take, compare(volume, points[start:stop], centres[take] - start))
    return out
