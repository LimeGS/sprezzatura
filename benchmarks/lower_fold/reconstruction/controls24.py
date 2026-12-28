"""Evaluate paired coverage and old CT trajectories independently of the scalar fit."""

import json
from pathlib import Path

import numpy as np
from paths import trace, unit

from distance import closest
from experiment24 import Scan, roi


def distance_summary(d):
    return {
        "n": len(d),
        "within": [int((d <= r).sum()) for r in (1, 2, 3, 4)],
        "percentiles": np.percentile(d, [50, 95, 99, 100]).tolist(),
    }


def evaluate(scan, root, dest):
    old = []
    for n in [90, 91]:
        z = dict(np.load(dest / f"E23{n}.npz"))
        p = z["p"]
        use = roi(p) & (z["ct"] >= 80)
        a = p[use]
        nominal = abs(scan.level(a) + n - 90) <= 0.25
        old.append((a, nominal))
    # Distinct old spatial cells keep oversampled regions from dominating.
    q = np.vstack([a[0] for a in old])
    _, i = np.unique(np.floor(q).astype(int), axis=0, return_index=True)
    unique = q[i]
    points = np.load(root / "verify/core/after.npz")["xyz"]
    if not roi(points).all():
        raise ValueError("D outside the test box")
    paths = []
    for stride in [1, 2]:
        _, curves, good = trace(scan.ct, points - scan.co, stride)
        paths.append((curves[good.all(1)] + scan.co, np.flatnonzero(good.all(1))))
    # Tangent agreement at identical confident E23 anchors within the nominal
    # quarter-turn window. CT selection precedes all geometry comparisons.
    tangent = []
    for a, nominal in old:
        p = a[nominal]
        d, _, alive = trace(scan.ct, p - scan.co)
        keep = alive[:, 4:9].all(1)
        tangent.append((p[keep], d[keep]))
    result = {}
    for label in ["E23", "raw", "smooth", "joint"]:
        row = {}
        meshes = []
        for n in [90, 91]:
            z = np.load(dest / f"{label}{n}.npz")
            p, t = z["p"], z["t"]
            meshes.append((p, t))
            a, nominal = old[n - 90]
            d, _ = closest(p, t, a)
            q, tan = tangent[n - 90]
            gap, i = closest(p, t, q)
            faces = p[t[i]]
            normal = unit(
                np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
            )
            angle = np.rad2deg(np.arcsin(abs((normal * tan).sum(1)).clip(0, 1)))
            row[str(n)] = {
                "anchors": distance_summary(d),
                "nominal": distance_summary(d[nominal]),
                "tangent": {
                    "n": len(q),
                    "remote": int((gap > 2).sum()),
                    "conflicts": int((angle >= 30).sum()),
                    "near_and_agree": int(((gap <= 2) & (angle < 30)).sum()),
                    "median": float(np.median(angle)),
                },
            }
        d = np.minimum(*[closest(p, t, unique)[0] for p, t in meshes])
        row["deduplicated_union"] = distance_summary(d)
        row["fixed_witness"] = [
            distance_summary(closest(p, t, points)[0]) for p, t in meshes
        ]
        switched = []
        for stride, (curves, ids) in enumerate(paths, 1):
            d0, d1 = [
                closest(p, t, curves[:, [0, -1]].reshape(-1, 3))[0].reshape(-1, 2)
                for p, t in meshes
            ]
            diff = d0 - d1
            ends = (diff.min(1) < -2) & (diff.max(1) > 2)
            switched.append(ids[ends])
            row[f"step{stride}"] = {
                "tracks": len(ids),
                "switch": int(ends.sum()),
                "favor91": int((diff.min(1) > 2).sum()),
                "favor90": int((diff.max(1) < -2).sum()),
                "both_near_either": int((np.minimum(d0, d1).max(1) <= 2).sum()),
            }
        row["switched_both"] = len(np.intersect1d(*switched))
        print(
            label,
            row["deduplicated_union"],
            [row[n]["nominal"]["within"] for n in ("90", "91")],
            [row[n]["tangent"] for n in ("90", "91")],
            row["step1"],
            row["step2"],
            flush=True,
        )
        result[label] = row
    (dest / "coverage.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    import sys

    evaluate(
        Scan(Path(sys.argv[1]), Path(sys.argv[2])), Path(sys.argv[3]), Path(sys.argv[4])
    )
