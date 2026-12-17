"""Pair equal-density map hits with each actual trace on the S1A human lattice."""

from pathlib import Path

import numpy as np

from . import refine_maps as ref
from .map_profiles import TEMPERATURES


def _hits(maps: np.ndarray, near: np.ndarray, family: np.ndarray) -> np.ndarray:
    """Top 10% on the untempered sum. Preserve order through saturation and ties."""
    v, h = maps.reshape(2, -1)
    if not (maps.min() >= 0 and maps.max() <= 1):
        raise ValueError("Invalid presence channels")
    p = v + h
    if p.max() > 1.00001:
        raise ValueError("Inconsistent V/H probabilities")
    n = max(1, p.size // 10)
    # Reuse the scratch buffer after selection. Keep the paired input unchanged.
    p.partition(-n)
    cutoff = float(p[-n])
    np.add(v, h, out=p)
    mask, _ = ref._mask(p, cutoff, n)
    selected = mask[near]
    del p, mask
    vn, hn = v[near], h[near]
    selected &= np.where(family[:, None] == 1, vn > hn, hn > vn)
    return np.column_stack((selected[:, 0], selected.any(1)))


def lattice(row: dict, truth: Path, maps: np.ndarray, paths: list[Path]) -> list[dict]:
    """Count same-family hits at the exact voxel and within one axial step.

    Paths follow TEMPERATURES order. The tracer sees the full field. Each
    comparison uses the same top-decile map and the same human sites.
    A map-only hit need not represent a tracing error.
    """
    shape = row["shape"]
    if len(paths) != len(TEMPERATURES):
        raise ValueError("Expected one SPZFIBR1 path per temperature")
    if maps.shape != (2, *shape) or maps.dtype != np.dtype("<f4"):
        raise ValueError("Expected float32 V/H maps on the given human lattice")
    zyx, family = ref.annotated_cells(row, truth)
    near = ref._neighbours(zyx, shape)
    before = _hits(maps, near, family)
    out = []
    for t, path in zip(TEMPERATURES, paths, strict=True):
        after = ref._trace_hits(path, shape, near, family)
        counts = {"temperature": t, "support": len(family)}
        for j, suffix in enumerate(("", "_1vx")):
            # State bits are (map, trace). Count each occupied human cell once.
            code = 2 * before[:, j].astype(np.uint8) + after[:, j]
            totals = np.bincount(code, minlength=4)
            for i, key in enumerate(("neither", "trace_only", "map_only", "both")):
                counts[key + suffix] = int(totals[i])
        out.append(counts)
    return out
