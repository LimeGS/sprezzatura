"""Independently confirm native seam crossings using double precision segment solves."""

import sys
import tempfile
from pathlib import Path

import numpy as np

from campaign import block, require, save
from metrics import compile_kernel, intersect


def owned_grid(path, n):
    folder = path / f"turn_{-n:04d}"
    xyz = np.load(folder / "sheet/xyz.npy").reshape(-1, 3).astype("f8") / 8.64
    grid = np.load(folder / "owned.npy").astype(bool)
    y, x = np.nonzero(grid)
    a = y * (grid.shape[1] + 1) + x
    b = a + 1
    c = a + grid.shape[1] + 1
    t = np.vstack((np.column_stack((a, b, c)), np.column_stack((c + 1, c, b))))
    idx, inv = np.unique(t.ravel(), return_inverse=True)
    return np.ascontiguousarray(xyz[idx]), np.ascontiguousarray(
        inv.reshape(-1, 3), dtype=np.int32
    )


def independent(a, b):
    out = np.full((len(a), 3), np.nan)
    for s, t in ((a, b), (b, a)):
        for k in range(3):
            p = s[:, k]
            e = s[:, (k + 1) % 3] - p
            system = np.stack((e, t[:, 0] - t[:, 1], t[:, 0] - t[:, 2]), axis=-1)
            ok = np.abs(np.linalg.det(system)) > 1e-12
            r = np.zeros((len(a), 3))
            r[ok] = np.linalg.solve(system[ok], (t[ok, 0] - p[ok])[..., None])[..., 0]
            u, v, w = r.T
            hit = (
                ok
                & (u > 1e-7)
                & (u < 1 - 1e-7)
                & (v > 1e-7)
                & (w > 1e-7)
                & (v + w < 1 - 1e-7)
            )
            out[hit] = p[hit] + u[hit, None] * e[hit]
    return out


def check(root):
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_kernel(Path(tmp))
        for g in ("AB", "CD"):
            for n in (90, 91):
                grids = []
                for x in (5, 6):
                    name = block((168, 8, x))
                    grids.append(owned_grid(root / "pilot" / name / g / name, n))
                (p, t), (q, f) = grids
                ids, _ = intersect(lib, p, t, q, f)
                points = independent(p[t[ids[:, 0]]], q[f[ids[:, 1]]])
                require(np.isfinite(points).all(), "unconfirmed witness")
                delta = np.abs(points[:, 0] - 3072.0)
                key = g + str(n)
                np.savez_compressed(
                    root / f"seam-{key}.npz", face_pairs=ids, xyz_voxels=points
                )
                results[key] = {
                    "confirmed": len(points),
                    "distinct_voxels": len(np.unique(np.floor(points), axis=0)),
                    "abs_dx_median": float(np.median(delta)) if len(delta) else None,
                    "abs_dx_max": float(delta.max()) if len(delta) else None,
                }
    save(root / "seam.json", results)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
