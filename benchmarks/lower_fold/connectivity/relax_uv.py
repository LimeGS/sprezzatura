"""Local symmetric singular scale fit, with the surrounding UV boundary frozen."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.optimize import minimize

from assemble import svd_metric, triangles


def fit(x, uv, changed, faces):
    pos = x.reshape(-1, 3)[faces].astype(float)
    e = pos[:, 1:] - pos[:, :1]
    a = np.linalg.norm(e[:, 0], axis=1)
    b = (e[:, 0] * e[:, 1]).sum(1) / a
    c = np.linalg.norm(np.cross(e[:, 0], e[:, 1]), axis=1) / a
    u = uv.copy().reshape(-1, 2)
    k = np.flatnonzero(changed)
    original = u[k].copy()

    def accum(z, j):
        return np.stack(
            [np.bincount(faces[:, j], s, minlength=len(u)) for s in z.T], axis=1
        )

    def fn(v):
        u[k] = v.reshape(-1, 2)
        q = u[faces]
        m = (q[:, 1] - q[:, 0]) / a[:, None]
        n = (q[:, 2] - q[:, 0] - m * b[:, None]) / c[:, None]
        nr = np.stack([n[:, 1], -n[:, 0]], axis=1)
        d = (m + nr) * 0.5
        h = (m - nr) * 0.5
        r = np.sqrt((d * d).sum(1) + 1.0e-12)
        s = np.sqrt((h * h).sum(1) + 1.0e-12)
        if np.any(r - s < 1.0e-5):
            return 1.0e25, np.zeros_like(v)
        # Exact quadratic principal-scale error with a soft upper-tail penalty.
        plus, minus = r + s - 1, r - s - 1

        def loss(z):
            return z * z + 0.45 * z**4 + 2000 * np.maximum(z - 0.89, 0) ** 2

        def deriv(z):
            return 2 * z + 1.8 * z**3 + 4000 * np.maximum(z - 0.89, 0)

        val = (loss(plus) + loss(minus)).sum()
        dp, dm = deriv(plus), deriv(minus)
        dr = d * ((dp + dm) / r)[:, None]
        ds = h * ((dp - dm) / s)[:, None]
        dn = 0.5 * np.stack([ds[:, 1] - dr[:, 1], dr[:, 0] - ds[:, 0]], axis=1)
        yy = dn / c[:, None]
        xx = ((dr + ds) * 0.5 - yy * b[:, None]) / a[:, None]
        grad = accum(xx, 1) + accum(yy, 2) - accum(xx + yy, 0)
        return val, grad[k].ravel()

    result = minimize(
        fn,
        original.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 700, "maxcor": 7, "ftol": 1.0e-11},
    )
    u[k] = result.x.reshape(-1, 2)
    new = u.reshape(uv.shape)
    svd_metric(x, new, faces)
    return new


def run(folder):
    vals = [[], [], []]
    report = {}
    for code in ["contact90", "pair90", "pair91", "edge90"]:
        path = folder / f"{code}.npz"
        z = dict(np.load(path))
        uv = z["uv"]
        faces = triangles(z["mask"], z["changed"])
        interior = z["changed"] & binary_erosion(
            z["mask"], structure=np.ones((3, 3), bool)
        )
        new = fit(z["new_xyz"], uv, interior, faces)
        stats = {}
        ps = [z["old_xyz"], z["new_xyz"]]
        for j, (a, b) in enumerate([(ps[0], uv), (ps[1], uv), (ps[1], new)]):
            v = svd_metric(a, b, faces)
            vals[j].append(v)
            stats[["before", "fixed_uv", "after"][j]] = np.percentile(
                v, [50, 95, 100]
            ).tolist()
        normals = []
        for x in ps:
            p = x.reshape(-1, 3)[faces].astype(float)
            normals.append(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
        stats["area_before_after"] = [
            np.linalg.norm(v, axis=1).sum() * 0.5 for v in normals
        ]
        stats["face_rotations_above_90_deg"] = int(
            ((normals[0] * normals[1]).sum(1) < 0).sum()
        )
        stats["max_uv_movement"] = float(np.linalg.norm(new - uv, axis=2).max())
        report[code] = stats
        z["adjusted_uv"] = new
        np.savez_compressed(path, **z)
    report["all"] = [
        np.percentile(np.concatenate(v), [50, 95, 100]).tolist() for v in vals
    ]
    (folder / "uv.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["all"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
