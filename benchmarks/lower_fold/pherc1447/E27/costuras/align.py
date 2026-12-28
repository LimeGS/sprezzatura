"""Reconcile only one-ULP coordinate differences before exact half-edge matching."""

import numpy as np
from scipy.spatial import cKDTree

from baseline import require


def numerical(points: np.ndarray, index: np.ndarray) -> int:
    keys = np.unique(index)
    x = points[keys]
    if not len(x):
        return 0
    # Positive global CT coordinates. Require every member to lie within 1 ULP of all others.
    require(np.isfinite(x).all() and (x > 0).all(), "coordinates")
    unique, labels = np.unique(x, axis=0, return_inverse=True)
    labels = labels.ravel()
    pairs = cKDTree(unique).query_pairs(
        np.spacing(unique).max(), p=np.inf, output_type="ndarray"
    )
    ids = np.arange(len(unique))
    for a, b in pairs:
        if np.all(np.abs(unique[a].view("i8") - unique[b].view("i8")) <= 1):
            require(ids[a] == a and ids[b] == b, "ambiguous numerical chain")
            ids[b] = a
    change = ids[labels] != labels
    points[keys[change]] = unique[ids[labels[change]]]
    return int(change.sum())
