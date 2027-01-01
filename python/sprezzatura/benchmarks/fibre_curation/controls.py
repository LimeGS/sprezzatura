"""Inject changes of annotation identity without looking at WSM."""

from __future__ import annotations

import itertools

import numpy as np
from detector import classify, score_window
from scipy.spatial import cKDTree
from wsm import sample, sample_local

HALF = 24


def pairs(
    points: np.ndarray, offsets: np.ndarray, trees: np.ndarray
) -> list[tuple[int, int, int]]:
    """At most one nearby, nearly parallel other tree per eligible source chain."""
    index = np.concatenate(
        [
            np.arange(a + HALF, b - HALF, 8, dtype=int)
            for a, b in itertools.pairwise(offsets)
        ]
    )
    if not index.size:
        return []
    p = points[index]
    tree = trees[np.searchsorted(offsets[1:], index, side="right")]
    t = points[index + 6] - points[index - 6]
    t /= np.maximum(1e-8, np.linalg.norm(t, axis=1, keepdims=True))
    spatial = cKDTree(p)
    trials = []
    for a, b in itertools.pairwise(offsets):
        if b - a < 2 * HALF + 1:
            continue
        centre = (a + b) // 2
        i = np.searchsorted(index, centre)
        if i == len(index) or index[i] >= b:
            i -= 1
        if i < 0 or index[i] < a:
            continue
        for j in sorted(
            spatial.query_ball_point(p[i], 18),
            key=lambda j: (np.linalg.norm(p[j] - p[i]), j),
        ):
            if tree[i] == tree[j]:
                continue
            d = p[j] - p[i]
            gap = np.linalg.norm(d)
            dot = t[i] @ t[j]
            if (
                gap >= 8
                and abs(dot) >= 0.85
                and max(abs(t[i] @ d), abs(t[j] @ d)) <= 0.5 * gap
            ):
                trials.append((int(index[i]), int(index[j]), 1 if dot >= 0 else -1))
                break
    return trials


def trial(
    points: np.ndarray, i: int, j: int, sign: int
) -> tuple[np.ndarray, np.ndarray]:
    """The artificial midpoint is halfway along a straight bridge."""
    length = np.linalg.norm(points[j] - points[i])
    u = np.arange(-HALF, HALF + 1)
    w = np.clip(0.5 + u / length, 0.0, 1.0)[:, None]
    joined = points[i] * (1 - w) + points[j] * w
    for direction, node, step in [(-1, i, -1), (1, j, sign)]:
        loc = direction * u - length / 2
        select = loc > 0
        r = loc[select]
        k = r.astype(int)
        v = (r - k)[:, None]
        joined[select] = (
            points[node + k * step] * (1 - v) + points[node + (k + 1) * step] * v
        )
    return joined, points[i + u]


def measure(
    path: np.ndarray,
    ct: np.ndarray,
    mean: float,
    sd: float,
    origin: tuple[int, ...],
    width: int,
    band: np.ndarray,
    phase: np.ndarray,
) -> tuple[bool, bool, bool]:
    b, p = sample_local(path, origin, width, band, phase)
    scores = score_window(p, b, (sample(ct, path) - mean) / sd)
    _, hits = classify(scores)
    return bool(scores.valid.any()), bool(hits), any(high for _, high in hits)


def paired(trials: list[dict]) -> dict:
    """Compare directed trials only where both windows share support and a tile."""
    keys = ("cube", "first_index", "second_index")
    grouped = {}
    for trial in trials:
        key = tuple(trial[k] for k in keys)
        pair = grouped.setdefault(key, {})
        if trial["kind"] in pair:
            raise ValueError("duplicate control")
        pair[trial["kind"]] = trial
    counts = {"n": 0, "different_tile": 0, "unsupported": 0, "unique_pairs": 0}
    for kind in ("original", "switched"):
        counts[kind] = {name: 0 for name in ("alert", "priority")}
    seen = set()
    for (cube, i, j), pair in grouped.items():
        if pair.keys() != {"switched", "original"}:
            raise ValueError("missing partner")
        if pair["switched"]["tile"] != pair["original"]["tile"]:
            counts["different_tile"] += 1
        elif not all(t["assessed"] for t in pair.values()):
            counts["unsupported"] += 1
        else:
            counts["n"] += 1
            seen.add((cube, min(i, j), max(i, j)))
            for kind, trial in pair.items():
                for name in counts[kind]:
                    counts[kind][name] += trial[name]
    counts["unique_pairs"] = len(seen)
    return counts
