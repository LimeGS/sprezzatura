"""Classify the cross-level contacts at the mixed-margin Z boundary."""

import tempfile
from pathlib import Path

import numpy as np

from campaign import block, require, save
from metrics import compile_kernel, intersect, mesh
from overlap import b, root
from seam_check import independent

with tempfile.TemporaryDirectory() as temp:
    lib = compile_kernel(Path(temp))
    p, t = mesh(root / "h14CD" / block((168, 9, 5)), 91)[:2]
    q, f = mesh(root / "run/pilot" / b / "CD" / b, 90)[:2]
    ids, x = intersect(lib, p, t, q, f)
    i, j = ids.T
    points = independent(p[t[i]], q[f[j]])
    require(np.isfinite(points).all() and len(ids) == 733, "crossings")
    length = np.linalg.norm(q[f[j]] - np.roll(q[f[j]], 1, 1), axis=2).max(1)
    result = {
        "pairs": len(ids),
        "distinct_90": len(np.unique(j)),
        "pairs_over_16": int((length > 16).sum()),
        "z_min": float(points[:, 2].min()),
        "z_max": float(points[:, 2].max()),
    }
    np.savez_compressed(
        root / "boundary_pairs.npz", ids=ids, xyz_vox=points, max_edge90=length
    )
    with np.load(root / "lift-90.npz") as data:
        result["after_lift"] = len(
            intersect(lib, p, t, data["xyz_vox"], data["tri"])[0]
        )
    save(root / "boundary_pairs.json", result)
    print(result)
