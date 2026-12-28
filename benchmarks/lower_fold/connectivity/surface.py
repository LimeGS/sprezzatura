"""Validate long traces against continuous triangle interiors and edges."""

import json
import sys
from pathlib import Path

import numpy as np

from audit_crossings import load, topo


def dot(a, b):
    return (a * b).sum(-1)


def minimum(tri, p):
    a, b, c = tri.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    den = dot(n, n)
    d = p - a
    u = dot(np.cross(d, c - a), n)
    v = dot(np.cross(b - a, d), n)
    inside = (den > 0) & (u >= 0) & (v >= 0) & (u + v <= den)
    hits = dot(d[inside], n[inside]) ** 2 / den[inside]
    best = hits.min(initial=np.inf)
    for f, g in ((a, b), (b, c), (c, a)):
        edge = g - f
        d = p - f
        s = np.clip(dot(d, edge) / np.maximum(dot(edge, edge), 1.0e-24), 0, 1)
        diff = d - edge * s[:, None]
        best = min(best, dot(diff, diff).min(initial=np.inf))
    return float(np.sqrt(best))


def closest(mesh, faces, pts, halo=20):
    low, high = pts.min(0) - halo, pts.max(0) + halo
    p = mesh["p"]
    tri = []
    for start in range(0, len(faces), 50000):
        v = p[faces[start : start + 50000]]
        ix = (v.max(1) >= low).all(1) & (v.min(1) <= high).all(1)
        if ix.any():
            tri.append(v[ix])
    tri = np.concatenate(tri)
    low, high = tri.min(1), tri.max(1)
    center = (low + high) * 0.5
    # Bound nearest distance by a vertex of a nearby triangle.
    from scipy.spatial import cKDTree

    bound = cKDTree(tri[:, 0]).query(pts)[0] + 1.0e-6
    tree = cKDTree(center)
    radius = np.linalg.norm(high - center, axis=1).max()
    out = []
    for pt, limit in zip(pts, bound):
        ix = tree.query_ball_point(pt, radius + limit)
        out.append(minimum(tri[ix], pt))
    if max(out) >= halo:
        raise ValueError("Nearest triangle search may be incomplete")
    return np.array(out)


def main(work):
    dest = work / "delivery"
    folder = work / "aligned/union"
    result = {}
    for site in ("D", "B"):
        z = np.load(dest / f"witness_{site}.npz")
        good = z["valid"].all(1)
        paths = z["paths"][good]
        result[site] = {}
        evidence = {"paths": paths}
        for label, patches in [("before", []), ("after", [folder])]:
            values = []
            for n in (90, 91):
                mesh = load(folder / "refs", patches, n)
                d = closest(mesh, topo(mesh), paths.reshape(-1, 3)).reshape(-1, 13)
                evidence[f"{label}{n}"] = d
                values.append(d[:, [0, -1]])
                del mesh
            a, b = values
            dist = a - b
            stats = {
                str(margin): [
                    int((dist > margin).all(1).sum()),
                    int((dist < -margin).all(1).sum()),
                    int(((dist.max(1) > margin) & (dist.min(1) < -margin)).sum()),
                ]
                for margin in [1, 2, 3]
            }
            stats["paths"] = len(paths)
            stats["endpoint_medians"] = [float(np.median(v)) for v in values]
            stats["voxel_bins"] = len(
                np.unique(np.floor(paths[:, 6]).astype(int), axis=0)
            )
            result[site][label] = stats
            print(site, label, stats, flush=True)
            if site == "D":
                break
        np.savez_compressed(dest / f"surface_{site}.npz", **evidence)
    (dest / "surface.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
