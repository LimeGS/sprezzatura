"""A paired displacement contrast only. It never changes a face or a canonical result."""

import sys
from pathlib import Path

import numpy as np

from baseline import require, save
from validate import summary


def contrast(xyz, aligned, tile):
    require(np.array_equal(aligned[:, 0], aligned[:, 1]), "canonical correspondence")
    center, group = np.unique(aligned.reshape(-1, 3), axis=0, return_inverse=True)
    group = group.ravel()
    label = np.repeat(tile.ravel(), 2)
    points = xyz.reshape(-1, 3)
    _, index, inv = np.unique(group * 8 + label, return_index=True, return_inverse=True)
    require(
        np.array_equal(points[index][inv.ravel()], points),
        "inconsistent endpoint in the same tile",
    )
    q = points[index]
    i = group[index]
    total = np.zeros_like(center)
    np.add.at(total, i, q - center[i])
    symmetric = center + total / np.bincount(i)[:, None]
    proposed = summary(np.linalg.norm(q - symmetric[i], axis=1))
    canonical = summary(np.linalg.norm(q - center[i], axis=1))
    return {
        "classes": len(center),
        "canonical_vox": canonical,
        "symmetric_vox": proposed,
    }


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        z = np.load(f"curves-{tag}.npz")
        result = contrast(z["original"], z["aligned"], z["tile"])
        save(Path(f"symmetric-{tag}.json"), result)
        print(tag, result)
