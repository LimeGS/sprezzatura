"""Recheck the E16 to E20 crop series on the same rays, including cell interiors."""

import argparse
import json
from pathlib import Path

import numpy as np
from fan_bound import grid
from free_uv import differential
from recto_centroid import centers
from recto_gate import audit, intersect, library
from recto_peak import score

NAMES = ("real4400", "real5550", "p0ct", "p1ct", "p2ct", "p3ct", "real4750", "real5100")


def crop(base, certified, folder, lib):
    receipt, arrays = audit(base, folder, lib)
    x = np.load(base / "xyz.npy")
    m = np.load(base / "mask.npy").astype(bool)
    n = np.load(base / "normals.npy")[m]
    idx = m.ravel().cumsum() - 1
    t = idx[grid(x, m)[1]]
    y = np.load(folder / "xyz.npy")
    t2 = idx[np.load(folder / "tri.npy")]
    h = receipt["voxel_um"]
    p, dr = centers(x[m] / h, n, t)
    before = intersect(lib, p, dr, x[m] / h, t)[0]
    after = intersect(lib, p, dr, y[m] / h, t2)[0]
    a, b = np.isfinite(before), np.isfinite(after)
    receipt["centroids"] = {
        "n": len(p),
        "orig": int(a.sum()),
        "lost": int((a & ~b).sum()),
        "gained": int((~a & b).sum()),
    }
    receipt["pass"] = bool(receipt["pass"] and a.any() and not (a & ~b).any())
    row = {}
    for tag, points, faces, path in [("orig", x, t, certified), ("new", y, t2, folder)]:
        u = np.load(path / "uv_um.npy")[m].copy().view(complex).ravel()
        row[tag] = score(u, faces, differential(points[m], faces))
    valid = np.isfinite(arrays["edge"])
    row["pre"] = abs(arrays["edge"][valid])
    row["post"] = arrays["vertex_error"][valid]
    return receipt, row


def pool(rows):
    out = {}
    for key in rows[0]:
        v = np.hstack([row[key] for row in rows])
        out[key] = {
            "n": len(v),
            "mean": v.mean(),
            "p95": np.quantile(v, 0.95),
            "max": v.max(),
        }
        if key in ("orig", "new"):
            out[key]["over"] = int((v > 0.01).sum())
    return out


def run(base, certified, results, rays, output):
    lib = library(rays)
    rows = []
    checks = {}
    for name in NAMES:
        checks[name], row = crop(base / name, certified / name, results / name, lib)
        rows.append(row)
    passed = all(check["pass"] for check in checks.values())
    report = {
        "checks": checks,
        "coverage_and_proxy_pass": passed,
        "pooled2": pool(rows[:2]),
        "pooled8": pool(rows),
    }
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "certified", "results", "rays", "output"):
        parser.add_argument(field, type=Path)
    run(**vars(parser.parse_args()))
