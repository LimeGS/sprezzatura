"""Local 3D fibre identity checks in CT voxel coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from detector import BAND, KEEP, UNKNOWN
from recovery import dot, unit
import wsm

HALF = 24
ARM = 16


def fibre_axis(ct: np.ndarray, centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-gradient axis of a local 3D structure tensor, with an eigengap."""
    offsets = np.array(list(product((-2, 0, 2), repeat=3)))
    sites = np.rint(centres).astype(int)
    inside = ((sites >= 3) & (sites < np.array(ct.shape) - 3)).all(axis=1)
    ix = sites.clip(3, np.array(ct.shape) - 4)[:, None, :] + offsets
    components = []
    for e in np.eye(3, dtype=int):
        left = ct[tuple((ix - e).transpose(2, 0, 1))]
        right = ct[tuple((ix + e).transpose(2, 0, 1))]
        components.append(right.astype(np.float32) - left)
    grad = np.stack(components, axis=2)
    values, vectors = np.linalg.eigh(grad.transpose(0, 2, 1) @ grad)
    # A sheet with no in-plane texture leaves both small eigenvalues unresolved.
    gap = (values[:, 1] - values[:, 0]) / np.maximum(values[:, 1], 1e-6)
    resolved = inside & (gap >= 0.30) & (values[:, 1] >= len(offsets) * 4)
    return vectors[:, :, 0], resolved


def advance(
    ct: np.ndarray,
    mean: float,
    sd: float,
    seed: np.ndarray,
    tangent: np.ndarray,
    normal: np.ndarray,
    step: np.ndarray,
    *,
    distance: int = ARM,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance one arm without access to the centre or opposite arm."""
    if distance <= 0 or distance % 4:
        raise ValueError("expected a positive multiple of four")
    p = seed.copy()
    axis = unit(np.cross(tangent, normal))
    up = unit(np.cross(axis, tangent))
    valid = dot(axis, axis) > 0.99
    d = tangent
    # Recenter on local material with a bounded transverse correction.
    stencil = np.stack((np.zeros_like(axis), axis, -axis, up, -up), axis=1) * 1.5
    contrast = []
    for _ in range(distance // 4):
        predicted = p + 4 * step[:, None] * d
        sites = predicted[:, None] + stencil
        valid &= ((sites >= 0) & (sites <= np.array(ct.shape) - 1)).all(axis=(1, 2))
        raw = (wsm.sample(ct, sites.reshape(-1, 3)).reshape(-1, 5) - mean) / sd
        w = np.maximum(raw + 0.6, 0) ** 2
        w[:, 0] *= 2
        move = np.einsum("ij,ijk->ik", w, stencil) / np.maximum(
            w.sum(1, keepdims=True), 1e-8
        )
        q = predicted + move
        contrast.append((wsm.sample(ct, q) - mean) / sd)
        d = unit(d + unit(q - p))
        p = q
    valid &= (np.min(contrast, axis=0) > -0.6) & (np.mean(contrast, axis=0) > 0.15)
    return p, valid


@dataclass
class Evidence:
    assessed: np.ndarray
    supported: np.ndarray
    separated: np.ndarray
    bend: np.ndarray
    meeting: np.ndarray
    aligned: np.ndarray

    @classmethod
    def empty(cls, n: int) -> Evidence:
        return cls(*(np.zeros(n, bool) for _ in range(6)))

    def assign(self, ix: np.ndarray, other: Evidence) -> None:
        for key, value in vars(self).items():
            value[ix] = getattr(other, key)

    def select(self, ix: np.ndarray | slice) -> Evidence:
        return Evidence(*(v[ix] for v in vars(self).values()))

    def conflict(self, mode: str) -> np.ndarray:
        if mode == "tracks":
            return self.separated
        if mode == "orientation":
            return self.bend
        if mode == "joint":
            return self.separated & self.bend
        raise ValueError(mode)

    def decide(
        self, previous: np.ndarray, eligible: np.ndarray, mode: str
    ) -> np.ndarray:
        status = previous.copy()
        status[(previous == KEEP) & self.conflict(mode)] = UNKNOWN
        if mode == "joint":
            status[(previous == UNKNOWN) & eligible & self.meeting & self.aligned] = (
                KEEP
            )
        return status


def measure(
    ct: np.ndarray,
    mean: float,
    sd: float,
    points: np.ndarray,
    centres: np.ndarray,
    normal: np.ndarray,
    band: np.ndarray,
    phase: np.ndarray,
    z: np.ndarray,
) -> Evidence:
    """Assess centres with complete chain context and one phase gauge."""
    out = Evidence.empty(len(centres))
    window = centres[:, None] + np.arange(-HALF, HALF + 1)
    arms = centres[:, None] + np.array([-ARM, ARM])
    normals = normal[arms]
    ok = np.isfinite(phase[window]).all(1) & (dot(normals[:, 0], normals[:, 1]) > 0.7)
    for side in (-1, 1):
        anchor = centres[:, None] + side * np.arange(ARM, HALF + 1)
        ok &= (band[anchor].max(1) >= BAND) & (z[anchor].mean(1) > 0)
    if not ok.any():
        return out
    i = centres[ok]
    mid = points[i]
    left, right = points[i - ARM], points[i + ARM]
    a, b = unit(left - points[i - HALF]), unit(points[i + HALF] - right)
    t = unit(points[i + 5] - points[i - 5])
    axis = unit(a + b)
    # Estimate each arm's own arc spacing. Neither forecast sees the other arm.
    forecasts = []
    for side, d, n in ((-1, a, normals[ok, 0]), (1, -b, normals[ok, 1])):
        arm = points[i[:, None] + side * np.arange(ARM, HALF + 1)]
        step = np.linalg.norm(np.diff(arm, axis=1), axis=2).mean(1)
        forecasts.append(advance(ct, mean, sd, arm[:, 0], d, n, step))
    (x, xok), (y, yok) = forecasts
    material = xok & yok
    delta = x - y
    separation = np.linalg.norm(np.cross(delta, axis), axis=1)
    dx, dy = np.linalg.norm(x - mid, axis=1), np.linalg.norm(y - mid, axis=1)
    # Both predictions must pass on opposite sides of the proposed transfer.
    displacement = right - left
    transverse = displacement - dot(displacement, axis)[:, None] * axis
    crossing = unit(transverse)
    opposite = (dot(mid - x, crossing) >= 1.5) & (dot(y - mid, crossing) >= 1.5)
    # Axial agreement tolerates reversed CT eigenvectors, but the chain must advance.
    stations = points[i[:, None] + np.array([-4, 0, 4])]
    fibre, resolved = fibre_axis(ct, stations.reshape(-1, 3))
    fibre, resolved = fibre.reshape(-1, 3, 3), resolved.reshape(-1, 3)
    local = abs(dot(fibre, t[:, None]))
    projected = abs(dot(fibre, axis[:, None]))
    follows = (resolved & (local >= 0.90) & (local >= projected)).sum(1) >= 2
    disagrees = (resolved & (local < 0.80)).sum(1) >= 2
    consistent = (resolved & (local >= 0.92)).sum(1) >= 2
    parallel = dot(a, b) >= 0.85
    offset = np.linalg.norm(transverse, axis=1)
    # Reversing the chain flips both vectors. A local reversal flips only t.
    turn = dot(t, axis)
    out.assessed[ok] = True
    out.supported[ok] = material
    out.separated[ok] = (
        material & opposite & (separation >= 6) & (np.minimum(dx, dy) >= 2)
    )
    out.bend[ok] = (
        parallel
        & (offset >= 5)
        & (turn < 0.88)
        & ~(follows & (turn > 0))
        & ((np.maximum(dot(a, t), dot(b, t)) < 0.90) | disagrees)
    )
    stable = np.ptp(phase[window[ok]], axis=1) < 0.4
    out.meeting[ok] = (
        material
        & (np.linalg.norm(delta, axis=1) <= 2.5)
        & (np.maximum(dx, dy) <= 2.5)
        & stable
    )
    out.aligned[ok] = parallel & consistent & (turn >= 0.95)
    return out
