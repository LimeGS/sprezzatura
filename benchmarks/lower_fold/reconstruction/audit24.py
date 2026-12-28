"""Robustness to within-face sampling, brightness threshold and cell membership."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from experiment24 import ORIGIN, Scan, roi
from surface24 import contour, topology


def support(scan, p, t):
    # Seven point degree-five triangle quadrature. A thresholded signal need
    # not be polynomial. This provides a sensitivity check, not an exact area.
    q = p[t]
    q = q[roi(q.mean(1))]
    area = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) * 0.5
    uvw = [[1 / 3] * 3]
    weights = [0.225]
    for a, w in [
        (0.470142064105115, 0.132394152788506),
        (0.101286507323456, 0.125939180544827),
    ]:
        uvw.extend(np.roll([a, a, 1 - 2 * a], k) for k in range(3))
        weights.extend([w] * 3)
    levels = np.array([70, 80, 90, 100])
    count = np.zeros(len(levels))
    for i in range(0, len(q), 4096):
        loc = np.asarray(uvw) @ q[i : i + 4096]
        vals = scan.intensity(loc, 1)
        if not np.isfinite(vals).all():
            raise ValueError("Invalid CT sample")
        count += area[i : i + 4096] @ (
            (vals[:, :, None] >= levels) * np.array(weights)[None, :, None]
        ).sum(1)
    return dict(zip(map(str, levels), (count / area.sum()).tolist()))


def bracket(scan, p):
    p = np.unique(p.reshape(-1, 3), axis=0)
    corners = (
        2
        * (
            np.floor((p - scan.fo) / 2)[:, None, :]
            + np.array(list(itertools.product([0, 1], repeat=3)))[None]
        )
        + scan.fo
    )
    v = scan.level(corners)

    def within(i):
        return int(((v.min(1) <= i) & (v.max(1) >= i)).sum())

    level = scan.level(p) - 90
    return {
        "vertices": len(p),
        "brackets90": within(0),
        "brackets91": within(-1),
        "phase_range": [float(level.min()), float(level.max())],
    }


def run(scan, root, dest):
    ref = np.load(root / "verify/core/after.npz")
    data = {
        "crossing_vertices": {str(n): bracket(scan, ref[f"xyz{n}"]) for n in (90, 91)}
    }
    data["odd_quadrature"] = {}
    for prefix in ("E23", "raw", "smooth", "joint"):
        row = {}
        for n in [90, 91]:
            with np.load(dest / f"{prefix}{n}.npz") as z:
                row[str(n)] = support(scan, z["p"], z["t"])
        data["odd_quadrature"][prefix] = row
    _, v = scan.lattice()
    data["scale_sweep"] = {}
    for sigma in [0, 0.4, 0.6, 0.8, 1.0]:
        sm = gaussian_filter(v, sigma)
        data["scale_sweep"][str(sigma)] = {
            str(n): topology(*contour(sm, ORIGIN, 2, 90 - n))[1] for n in [90, 91]
        }
    (dest / "audit.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    print(data["crossing_vertices"], data["odd_quadrature"])


if __name__ == "__main__":
    run(
        Scan(Path(sys.argv[1]), Path(sys.argv[2])), Path(sys.argv[3]), Path(sys.argv[4])
    )
