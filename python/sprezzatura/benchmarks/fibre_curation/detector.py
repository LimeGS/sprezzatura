"""Local contrast tests on equal-arc samples. No global winding number."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

RADIUS = 16
INNER = 8
BAND = 0.30
STEP = 0.50
KEEP, REVIEW, UNKNOWN = 1, 2, 0


@dataclass
class Scores:
    delta: np.ndarray
    spread: np.ndarray
    support: np.ndarray
    contrast: np.ndarray
    trough: np.ndarray
    valid: np.ndarray
    supported: np.ndarray
    tile: np.ndarray

    @classmethod
    def empty(cls, n: int) -> Scores:
        return cls(
            *(np.zeros(n, dtype=np.float32) for _ in range(5)),
            np.zeros(n, bool),
            np.zeros(n, bool),
            np.full(n, -1, dtype=np.int16),
        )

    def evaluate(
        self,
        centres: np.ndarray,
        phase: np.ndarray,
        band: np.ndarray,
        ct_z: np.ndarray,
        tile: int,
    ) -> None:
        """All samples in each comparison come from the same WSM prediction."""
        if not len(centres):
            return
        lag = np.arange(INNER, RADIUS + 1)
        before, after = centres[:, None] - lag, centres[:, None] + lag
        left, right = phase[before], phase[after]

        def med(x: np.ndarray) -> np.ndarray:
            return np.median(x, axis=1)

        self.delta[centres] = abs(med(left) - med(right))
        self.spread[centres] = np.maximum(np.ptp(left, axis=1), np.ptp(right, axis=1))
        self.support[centres] = np.minimum(med(band[before]), med(band[after]))
        material = np.minimum(med(ct_z[before]), med(ct_z[after]))
        valley = minimum_filter1d(uniform_filter1d(ct_z, size=3), size=2 * INNER - 1)[
            centres
        ]
        self.trough[centres] = valley
        self.contrast[centres] = material - valley
        complete = (
            minimum_filter1d(np.isfinite(phase).astype("u1"), size=2 * RADIUS + 1)[
                centres
            ]
            > 0
        )
        self.valid[centres] = (
            complete & (material > 0) & (self.support[centres] >= BAND)
        )
        self.supported[centres] = (band[centres] >= BAND) & (ct_z[centres] > 0)
        self.tile[centres] = tile

    def priority(self) -> np.ndarray:
        return (
            self.valid
            & (self.delta >= 0.7)
            & (self.delta <= 1.3)
            & (self.spread <= 0.25)
            & (self.contrast >= 1)
            & (self.trough <= -0.4)
        )


def clusters(mask: np.ndarray) -> list[np.ndarray]:
    """Join nearby hits on one continuous chain. Do not count every voxel."""
    hit = np.flatnonzero(mask)
    return np.split(hit, np.flatnonzero(np.diff(hit) > INNER) + 1) if len(hit) else []


def classify(
    scores: Scores, threshold: float = STEP
) -> tuple[np.ndarray, list[tuple[int, bool]]]:
    mask = scores.valid & (scores.delta >= threshold)
    strong = scores.priority()
    status = np.where(scores.valid & scores.supported, KEEP, UNKNOWN).astype(np.uint8)
    status[maximum_filter1d(mask.astype("u1"), 2 * INNER + 1) > 0] = REVIEW
    hits = []
    for run in clusters(mask):
        best = run[strong[run]] if strong[run].any() else run
        i = best[np.argmin(abs(best - (run[0] + run[-1]) / 2))]
        hits.append((int(i), bool(strong[i])))
    return status, hits


def score_window(phase: np.ndarray, band: np.ndarray, ct_z: np.ndarray) -> Scores:
    """Single-tile reference for tests and controlled switches."""
    sc = Scores.empty(len(phase))
    sc.evaluate(np.arange(RADIUS, len(phase) - RADIUS), phase, band, ct_z, 0)
    return sc
