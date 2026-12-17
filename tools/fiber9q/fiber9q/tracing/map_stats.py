"""Measure temperature effects on total presence on the S1A 9 µm lattice.

p is the FP32 sum of the two stored probability maps. The transform
q = sigmoid(logit(p)/T) preserves the ordering of p and the V/H vote.
Use the original rank and invert thresholds analytically so saturation
in a sharpened image cannot reorder human hits. Each cube owns its budget.
"""

import math
from pathlib import Path

import numpy as np

from . import refine_maps as ref

TEMPERATURES = (1.0, 0.75, 0.5, 0.35, 0.25)
_BINS = 100
# Float64 work arrays stay bounded even on the 450³ validation tiles.
_CHUNK = 1 << 17


def temper(p: np.ndarray, t: float) -> np.ndarray:
    """Transform total presence in float64. Preserve zero, one and the midpoint."""
    if not math.isfinite(t) or t <= 0:
        raise ValueError("Expected a positive finite temperature")
    x = np.clip(np.asarray(p, dtype=np.float64), 0, 1)
    if t == 1.0:
        return x
    # Algebraically identical to the logit transform, including boundary limits.
    a = x ** (1.0 / t)
    return a / (a + (1 - x) ** (1.0 / t))


def _distribution(p: np.ndarray, t: float, prefix: str) -> dict:
    """Histogram counts for equal-width bins and exact pointwise entropy in bits."""
    hist = np.zeros(_BINS, dtype=np.int64)
    total = entropy = 0.0
    intermediate = 0
    for lo in range(0, p.size, _CHUNK):
        q = temper(p[lo : lo + _CHUNK], t)
        index = (q * _BINS).astype(np.intp)
        np.minimum(index, _BINS - 1, out=index)
        hist += np.bincount(index, minlength=_BINS)
        total += float(q.sum())
        intermediate += int(np.count_nonzero((q > 0.1) & (q < 0.9)))
        # x log x tends to zero at zero. Clipping the logarithm argument only
        # keeps exact endpoints at zero entropy.
        for x in (q, 1 - q):
            entropy -= float((x * np.log2(np.maximum(x, 1e-300))).sum())
    return {
        prefix + "histogram": hist.tolist(),
        prefix + "mean_presence": total / p.size if p.size else None,
        prefix + "intermediate_share": intermediate / p.size if p.size else None,
        prefix + "entropy_bits": entropy / p.size if p.size else None,
    }


def _row(counts: dict) -> dict:
    support, n = counts["support"], counts["voxels"]
    hit = counts["recall_count"]
    nearby = counts["recall_1vx_count"]
    return {
        **counts,
        "density": counts["positive"] / n,
        "tie_share": counts["tied"] / n,
        **{
            key: counts[key + "_count"] / support if support else None
            for key in ref._METRICS
        },
        "family_given_hit": counts["family_recall_count"] / hit if hit else None,
        "family_given_hit_1vx": counts["family_recall_1vx_count"] / nearby
        if nearby
        else None,
    }


def _scores(mode, value, n, selected, tied, hits, correct, family):
    fields = ref._paired_fields(hits, correct, None)
    for j, name in enumerate(ref._FAMILIES):
        group = fields if not j else fields[family == j]
        counts = dict(zip(ref._METRICS, group.sum(0).tolist(), strict=True))
        yield _row(
            {
                "mode": mode,
                "value": value,
                "family": name,
                "voxels": n,
                "positive": selected,
                "tied": tied,
                "support": len(group),
                **{key + "_count": count for key, count in counts.items()},
            }
        )


def measure(row: dict, truth: Path, maps: np.ndarray) -> dict:
    """Measure one [V,H] cube. Only known-family human cells supply denominators."""
    shape = row["shape"]
    if maps.shape != (2, *shape) or maps.dtype != np.dtype("<f4"):
        raise ValueError("Expected float32 V/H maps on the given human lattice")
    if not (maps.min() >= 0 and maps.max() <= 1):
        raise ValueError("Invalid presence channels")
    zyx, family = ref.annotated_cells(row, truth)
    near = ref._neighbours(zyx, shape)
    v, h = maps.reshape(2, -1)
    p = v + h
    if p.max() > 1.00001:
        raise ValueError("Inconsistent presence channels")
    correct = np.where(
        family[:, None] == 1,
        v[near] > h[near],
        h[near] > v[near],
    )
    human = p[near[:, 0]]
    n = p.size

    # Use exactly the same tied-voxel rule as the previous paired benchmark.
    sizes = [max(1, n * k // 100) for k in ref._BUDGETS]
    work = p.copy()
    work.partition(sorted({n - size for size in sizes}))
    cutoffs = [float(work[n - size]) for size in sizes]
    del work
    fixed = []
    for k, size, cutoff in zip(ref._BUDGETS, sizes, cutoffs, strict=True):
        mask, tied = ref._mask(p, cutoff, size)
        fixed.extend(
            _scores("density", k / 100, n, size, int(tied), mask[near], correct, family)
        )
        del mask

    distributions, scores = [], []
    neighbourhood = p[near]
    for t in TEMPERATURES:
        distributions.append(
            {
                "temperature": t,
                **_distribution(p, t, ""),
                **_distribution(human, t, "human_"),
            }
        )
        for value in ref._THRESHOLDS:
            # Smallest representable FP32 score at or above the inverse threshold.
            raw = value if t == 1 else 1 / (1 + ((1 - value) / value) ** t)
            threshold = np.float32(raw)
            if float(threshold) < raw:
                threshold = np.nextafter(threshold, np.float32(np.inf))
            selected = int(np.count_nonzero(p >= threshold))
            counts = _scores(
                "threshold",
                value,
                n,
                selected,
                0,
                neighbourhood >= threshold,
                correct,
                family,
            )
            scores.extend({"temperature": t, **r} for r in counts)
        scores.extend({"temperature": t, **r} for r in fixed)
    return {
        "id": row["id"],
        "voxels": n,
        "support": len(zyx),
        "temperatures": distributions,
        "scores": scores,
    }


def aggregate(stats: list[dict]) -> dict:
    """Pool counts over distinct cubes. Keep annotated and whole-volume weights separate."""
    if not stats or len({r["id"] for r in stats}) != len(stats):
        raise ValueError("Expected distinct S1A cubes")
    n = sum(r["voxels"] for r in stats)
    support = sum(r["support"] for r in stats)
    distributions, scores = [], []
    for i, t in enumerate(TEMPERATURES):
        pooled = {"temperature": t}
        for prefix, key, count in (("", "voxels", n), ("human_", "support", support)):
            hist = np.zeros(_BINS, dtype=np.int64)
            for cube in stats:
                item = cube["temperatures"][i]
                bins = item[prefix + "histogram"]
                if (
                    item["temperature"] != t
                    or len(bins) != _BINS
                    or sum(bins) != cube[key]
                    or any(type(x) is not int or x < 0 for x in bins)
                ):
                    raise ValueError("Mismatched temperature histogram")
                hist += bins
            pooled[prefix + "histogram"] = hist.tolist()
            for metric in ("mean_presence", "entropy_bits", "intermediate_share"):
                name = prefix + metric
                total = math.fsum(
                    c["temperatures"][i][name] * c[key] for c in stats if c[key]
                )
                pooled[name] = total / count if count else None
        distributions.append(pooled)
    counts = (
        "voxels",
        "positive",
        "support",
        "tied",
        *(k + "_count" for k in ref._METRICS),
    )
    expected = [
        (t, m, v, f)
        for t in TEMPERATURES
        for m, v in ref._SETTINGS
        for f in ref._FAMILIES
    ]
    for spec, *group in zip(expected, *(c["scores"] for c in stats), strict=True):
        names = ("temperature", "mode", "value", "family")
        for cube, r in zip(stats, group, strict=True):
            if (
                tuple(r[k] for k in names) != spec
                or r["voxels"] != cube["voxels"]
                or (r["family"] == "all" and r["support"] != cube["support"])
                or any(type(r[k]) is not int or r[k] < 0 for k in counts)
                or r["positive"] > r["voxels"]
                or r["tied"] > r["voxels"]
                or not r["family_recall_count"]
                <= r["recall_count"]
                <= r["recall_1vx_count"]
                <= r["support"]
                or not r["family_recall_count"]
                <= r["family_recall_1vx_count"]
                <= r["recall_1vx_count"]
            ):
                raise ValueError("Mismatched map score counts")
        sums = {k: sum(r[k] for r in group) for k in counts}
        scores.append(_row({**dict(zip(names, spec, strict=True)), **sums}))
    return {
        "id": "S1A",
        "voxels": n,
        "support": support,
        "temperatures": distributions,
        "scores": scores,
    }
