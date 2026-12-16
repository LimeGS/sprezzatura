"""Deterministic BF16 patch curriculum on the verified S5 training cubes.

Sampling changes the crop origin only. The original rasterizer, augmentation
and sparse edge labelling still determine all supervision.
"""

import numpy as np
import torch
from scipy.spatial import cKDTree

from .data import Cohort, _check_patch, _region, _sample, _Train


def _pools(reg: dict, side: int) -> dict[str, np.ndarray]:
    """Index valid opposite-family neighbours without a dense volume mask."""
    cells, shape = reg["cells"], reg["ct"].shape
    v, run, parent, family = (cells[k] for k in ("v", "ids", "parent", "family"))
    known = cells["valid"] & (run > 0) & (parent > 0) & ((family == 1) | (family == 2))
    # _skeleton emits one cell per occupied voxel, in flattened ZYX order.
    eligible = np.flatnonzero(known)
    points = v[eligible]
    flat = np.ravel_multi_index(points.T, shape)
    links = []
    for axis, stride in enumerate((shape[1] * shape[2], shape[2], 1)):
        for step in (1, 4):
            a = np.flatnonzero(points[:, axis] + step < shape[axis])
            target = flat[a] + step * stride
            b = np.searchsorted(flat, target)
            found = b < len(flat)
            found[found] = flat[b[found]] == target[found]
            left, right = eligible[a[found]], eligible[b[found]]
            # Same conservative rule as fiber9.sparse.edges. A break in one
            # parent never supplies a negative. Both endpoints stay in the crop.
            keep = (
                (family[left] != family[right])
                & (run[left] != run[right])
                & (parent[left] != parent[right])
            )
            links.append((v[left[keep]] + v[right[keep]]) // 2)

    # Both a collision and an uncertain-family trace can mark a difficult
    # site. Require a known nearby tangent even at the maximum crop jitter.
    difficult = np.flatnonzero((run == 0) | (family == 255))
    if len(difficult):
        d, _ = cKDTree(points).query(v[difficult], p=np.inf)
        difficult = difficult[d <= side // 4]
    return {
        "link": np.concatenate(links),
        "cross": v[difficult[run[difficult] == 0]],
        "uncertain": v[difficult[run[difficult] != 0]],
    }


def _kind(index: int) -> int:
    """Assign one ordinary and one directed slot to each physical pair."""
    group, position = divmod(index, 8)
    repeat, slot = divmod(position, 2)
    # Each cube in a group gets two consecutive ordinary repeats, one V
    # and one H, then one link and one difficult draw. Rotate the order.
    return (0, 0, 1, 2)[(repeat - group + 2 * slot) % 4]


def _draw(reg: dict, side: int, kind: int, rng: np.random.Generator) -> dict | None:
    if "pools" not in reg:
        reg["pools"] = _pools(reg, side)
    keys = ("link",) if kind == 1 else ("cross", "uncertain")
    options = [reg["pools"][k] for k in keys if len(reg["pools"][k])]
    if not options:
        return None
    pool = options[rng.integers(len(options))]
    centre = pool[rng.integers(len(pool))]
    radius = side // 4 - 1
    jitter = rng.integers(-radius, radius + 1, size=3)
    origin = np.clip(centre - side // 2 + jitter, 0, np.asarray(reg["ct"].shape) - side)
    row = _sample(reg, origin, side, rng, augment=True)
    if row is None:
        raise RuntimeError("Directed crop lost its labelled anchor")
    return row


class _Directed(_Train):
    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= self.count:
            raise IndexError(index)
        absolute = self.start + int(index)
        kind = _kind(absolute)
        if kind:
            i, _, review = self.descriptor(absolute)
            if i not in self.cache:
                self.cache[i] = _region(self.root, self.records[i], self.patch)
            reg = self.cache[i]
            # A reviewed background draw has priority over both curricula.
            if not (review and reg["bg"] is not None):
                rng = np.random.default_rng([self.seed, absolute, 2])
                row = _draw(reg, self.patch, kind, rng)
                if row is not None:
                    return {**row, "sample_kind": torch.tensor(kind)}
        # Missing pools fall back to the exact V1 draw at this absolute index.
        return {**super().__getitem__(index), "sample_kind": torch.tensor(0)}


def train_dataset(
    cohort: Cohort, count: int, side: int, *, seed: int, start: int = 0
) -> _Train:
    """Use patch units for both count and start. Report the actual draw kind.

    The scalar sample_kind is 0 for ordinary draws, 1 for negative-link
    anchors and 2 for nearby collisions or ambiguous human traces.
    """
    rows = cohort.splits["train"]
    if not rows or any(r["scroll"] != "s5" or r["split"] != "train" for r in rows):
        raise ValueError("Expected S5 training records")
    _check_patch(rows, side)
    return _Directed(
        cohort.manifest, rows, count, patch=side, seed=seed, start=start, augment=True
    )
