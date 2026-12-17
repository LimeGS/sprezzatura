"""B3 crop selection on S5. Only the crop origin depends on crowding."""

import numpy as np
import torch
from scipy.spatial import cKDTree

from .. import v2_data
from ..data import Cohort, _check_patch, _region, _sample


def _kind(index: int) -> int:
    """Keep the ordinary and link draws. Alternate the crowded V/H slot."""
    group, position = divmod(index, 8)
    kind = v2_data._kind(index)
    return 3 if kind == 2 and position % 2 == group % 2 else kind


def _parallel_centres(cells: dict, family: int) -> np.ndarray:
    """Find nearby, side-by-side human traces with reliable tangents.

    The radius matches the four-voxel affinity stencil. Both tangents must
    be within 30 degrees of perpendicular to the displacement and within
    30 degrees of one another, ignoring sign. A pair only proposes a crop.
    """
    v, run, parent = (cells[k] for k in ("v", "ids", "parent"))
    ix = np.flatnonzero(
        cells["valid"] & (run > 0) & (parent > 0) & (cells["family"] == family)
    )
    pairs = cKDTree(v[ix]).query_pairs(4, output_type="ndarray")
    i, j = ix[pairs].T
    different = (parent[i] != parent[j]) & (run[i] != run[j])
    i, j = i[different], j[different]
    a, b = cells["tangent"][i], cells["tangent"][j]
    delta_xyz = (v[i] - v[j])[:, ::-1]
    limit = 0.5 * np.linalg.norm(delta_xyz, axis=1)
    keep = (
        (np.abs((a * b).sum(1)) >= np.cos(np.pi / 6))
        & (np.abs((delta_xyz * a).sum(1)) <= limit)
        & (np.abs((delta_xyz * b).sum(1)) <= limit)
    )
    # Sort unique locations to remove duplicate placements and tree order.
    return np.unique((v[i[keep]] + v[j[keep]]) // 2, axis=0)


class _Crowded(v2_data._Directed):
    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= self.count:
            raise IndexError(index)
        absolute = self.start + int(index)
        if _kind(absolute) != 3:
            return super().__getitem__(index)
        i, family, review = self.descriptor(absolute)
        if i not in self.cache:
            self.cache[i] = _region(self.root, self.records[i], self.patch)
        reg = self.cache[i]
        if review and reg["bg"] is not None:
            return super().__getitem__(index)
        pools = reg.setdefault("parallel", {})
        if family not in pools:
            pools[family] = _parallel_centres(reg["cells"], family)
        pool = pools[family]
        if not len(pool):
            return super().__getitem__(index)
        rng = np.random.default_rng([self.seed, absolute, 3])
        centre = pool[rng.integers(len(pool))]
        # A half-separation of at most two voxels fits even in an 8³ crop.
        side = self.patch
        radius = side // 4 - 1
        jitter = rng.integers(-radius, radius + 1, size=3)
        origin = np.clip(
            centre - side // 2 + jitter, 0, np.asarray(reg["ct"].shape) - side
        )
        row = _sample(reg, origin, side, rng, augment=True)
        if row is None:
            raise RuntimeError("Crowded crop lost its labelled anchors")
        return {**row, "sample_kind": torch.tensor(3)}


def train_dataset(
    cohort: Cohort, count: int, side: int, *, seed: int, start: int = 0
) -> _Crowded:
    """Draw four ordinary, two link, one difficult and one crowded crop per eight.

    Each unavailable crowded draw falls back to the original V2 difficult
    slot. Reviewed background takes precedence. Counts use patch units.
    """
    rows = cohort.splits["train"]
    if not rows or any(r["scroll"] != "s5" or r["split"] != "train" for r in rows):
        raise ValueError("Expected S5 training records")
    _check_patch(rows, side)
    return _Crowded(
        cohort.manifest, rows, count, patch=side, seed=seed, start=start, augment=True
    )
