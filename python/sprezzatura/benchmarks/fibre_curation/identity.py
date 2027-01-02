"""Compare one continuous fibre with two ordered continuations through a contact."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import wsm
from detector import BAND, KEEP, UNKNOWN
from recovery import dot, unit

RADII = (12, 16, 20)
ARM = 8
STEP = 4
OFFSET = 1.5
# Plane coordinates. Swapping the flanks changes only the sign of the first axis.
STATES = OFFSET * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype="f")
JUMPS = STATES[None, :, :] - STATES[:, None, :]
MARGIN = 0.10
IMAGE_MARGIN = 0.02


@dataclass
class Evidence:
    # Positive gaps favour BOTH alternatives. NaN denotes an unassessed comparison.
    margin: np.ndarray
    image: np.ndarray

    @classmethod
    def empty(cls, n: int) -> Evidence:
        return cls(*(np.full((n, len(RADII)), np.nan, "f") for _ in range(2)))

    def select(self, ix) -> Evidence:
        return Evidence(self.margin[ix], self.image[ix])

    def wins(self) -> np.ndarray:
        return (self.margin >= MARGIN) & (self.image >= IMAGE_MARGIN)

    def conflict(self) -> np.ndarray:
        return self.wins().sum(axis=1) >= 2

    def decide(self, previous: np.ndarray) -> np.ndarray:
        result = previous.copy()
        result[(previous == KEEP) & self.conflict()] = UNKNOWN
        return result


@dataclass
class Field:
    ct: np.ndarray
    mean: float
    sd: float
    origin: np.ndarray
    width: int
    band: np.ndarray
    phase: np.ndarray

    def sample(
        self, sites: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p = sites.reshape(-1, 3)
        q = (p - self.origin + 0.5) * (len(self.phase) / self.width) - 0.5
        inside = (
            (p >= 0)
            & (p <= np.array(self.ct.shape) - 1)
            & (q >= 0)
            & (q <= len(self.phase) - 1)
        ).all(1)
        z = (wsm.sample(self.ct, p) - self.mean) / self.sd
        b = wsm.sample(self.band, q)
        ph = wsm.sample(self.phase, q)
        shape = sites.shape[:-1]
        return (
            z.reshape(shape),
            b.reshape(shape),
            ph.reshape(shape),
            inside.reshape(shape),
        )


def minimum(cost: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Viterbi cost per station. Retain every offset until the last station."""
    n, families, steps, states = cost.shape
    if edge.shape != (n, families, steps - 1, states, states):
        raise ValueError("invalid transition shape")
    state = cost[:, :, 0]
    for j in range(1, cost.shape[2]):
        state = cost[:, :, j] + (state[:, :, :, None] + edge[:, :, j - 1]).min(2)
    return state.min(2) / cost.shape[2]


def compare(
    field: Field,
    trace: np.ndarray,
    axis: np.ndarray,
    across: np.ndarray,
    side: np.ndarray,
    bow: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Score three path families on the same 3D transverse stencil."""
    n, steps, _ = trace.shape
    u = np.linspace(0.0, 1.0, steps)[None, :, None]
    left, right = trace[:, 0:1], trace[:, -1:]
    translation = dot(right - left, axis[:, None])[:, :, None] * axis[:, None]
    displacement = u * translation + u * (1 - u) * bow[:, None]
    # The alternative tracks share curvature but cannot exchange order.
    starts = np.stack(
        (trace, left + displacement, right - translation + displacement), axis=1
    )
    basis = np.stack((across, side), axis=1)
    stencil = STATES @ basis
    sites = starts[:, :, :, None] + stencil[:, None, None]
    z, band, phase, valid = field.sample(sites)
    # One endpoint for each competing continuation, both for the through path.
    valid[:, [0, 1], 0, 1:] = False
    valid[:, [0, 2], -1, 1:] = False
    valid &= z > -0.6
    anchors = (band[:, 0, 0, 0] >= BAND) | (band[:, 0, -1, 0] >= BAND)
    # Bright CT response saturates. Penalize changes in contrast and local phase.
    unary = 0.5 * np.maximum(0.75 - z, 0) + 0.18 * (1 - band)
    unary[~valid] = np.inf

    def diff(v: np.ndarray) -> np.ndarray:
        return abs(v[:, :, 1:, None, :] - v[:, :, :-1, :, None])

    appearance = 0.12 * diff(z) + diff(phase)
    # Integrate the squared departure from the shared flank motion.
    residual = np.diff(starts, axis=2) - np.diff(displacement, axis=1)[:, None]
    projected = residual @ basis.transpose(0, 2, 1)[:, None]
    motion = (
        dot(residual, residual)[..., None, None]
        + dot(JUMPS, JUMPS)
        + 2 * np.einsum("nhti,abi->nhtab", projected, JUMPS)
    ) / STEP**2
    # Also solve without the heading prior. Geometry alone cannot veto a keep.
    data = minimum(unary, appearance)
    full = minimum(unary, appearance + motion)
    complete = anchors & np.isfinite(full).all(1) & np.isfinite(data).all(1)

    def gap(scores: np.ndarray) -> np.ndarray:
        values = np.full(n, np.nan, "f")
        values[complete] = scores[complete, 0] - scores[complete, 1:].max(1)
        return values

    return gap(full), gap(data)


def solve(
    field: Field, points: np.ndarray, ix: np.ndarray, margin: np.ndarray
) -> Evidence:
    """Each query is an ordered trace. No neighbouring annotation enters scoring."""
    result = Evidence.empty(len(ix))
    for j, r in enumerate(RADII):
        rows = np.flatnonzero(margin >= r + ARM)
        if not len(rows):
            continue
        ids = ix[rows]
        # Use the same summation order in both directions, including at a
        # threshold. The largest component is nonzero on every feasible arm.
        chord = points[ids + r] - points[ids - r]
        component = np.argmax(abs(chord), axis=1)
        direction = np.where(chord[np.arange(len(ids)), component] < 0, -1, 1)
        left, right = points[ids - direction * r], points[ids + direction * r]
        a = unit(left - points[ids - direction * (r + ARM)])
        b = unit(points[ids + direction * (r + ARM)] - right)
        axis = unit(a + b)
        delta = right - left
        along = dot(delta, axis)
        offset = delta - along[:, None] * axis
        transverse = np.linalg.norm(offset, axis=1)
        across = unit(offset)
        # At least three voxels of clearance even with both tracks at their limits.
        feasible = (
            (dot(a, b) > 0.5)
            & (along > 1.5 * r)
            & (transverse >= 6)
            & (transverse <= r)
        )
        if not feasible.any():
            continue
        use = rows[feasible]
        trace = points[
            ix[use, None] + direction[feasible, None] * np.arange(-r, r + 1, STEP)
        ]
        side = np.cross(axis, across)
        result.margin[use, j], result.image[use, j] = compare(
            field,
            trace,
            axis[feasible],
            across[feasible],
            side[feasible],
            r * (a - b)[feasible],
        )
    return result
