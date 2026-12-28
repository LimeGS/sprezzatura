"""Locate strict interlevel intersections on historical E23. Use E27 ROI cuts."""

import tempfile
from pathlib import Path

import numpy as np
from local27 import R, save
from metrics import compile_kernel, intersect, roi
from scipy.spatial import cKDTree

from audit import FOLDER
from extract import membership


def comparison(anchors):
    grids = []
    for n in (90, 91):
        f = np.load(R / f"code/refs/E23{n}.npz")
        grids.extend((np.ascontiguousarray(f["p"]), np.ascontiguousarray(f["t"])))
    with tempfile.TemporaryDirectory() as tmp:
        ids, pts = intersect(compile_kernel(Path(tmp)), *grids)
    valid = roi(pts) & (pts[:, 2] > 21634)
    d = anchors
    stats = {
        "all_pairs": len(ids),
        "in_D": int(roi(pts).sum()),
        "in_scope": int(valid.sum()),
    }
    tree = cKDTree(pts[valid])
    dist = tree.query(d["xyz"])[0]
    for n in (90, 91):
        category = membership(d["A"], n)
        rows = stats[str(n)] = {}
        triangles = grids[2 * (n - 90) + 1][ids[valid, n - 90]]
        touches = np.isin(d["index"], triangles)
        for i, name in enumerate(("same", "other", "both", "none")):
            ind = (d["origin"] == n) & (category == i)
            if not ind.any():
                continue
            row = {
                "count": int(ind.sum()),
                "within_2vox": int((dist[ind] <= 2).sum()),
                "within_4vox": int((dist[ind] <= 4).sum()),
                "incident": int(touches[ind].sum()),
                "witness_median_distance": float(np.median(dist[ind])),
            }
            if name == "other":
                concord = np.logical_and.reduce(
                    [membership(d[k], n) == 1 for k in ("raw", "smooth", "joint")]
                )
                row["old_other_and_prior_other"] = int(
                    (concord & ind & (d["E23"][:, 91 - n] <= 2)).sum()
                )
                row["min_dist_same"] = float(d["A"][ind, n - 90].min())
            rows[name] = row
    return ids[valid], pts[valid], stats


if __name__ == "__main__":
    d = dict(np.load(FOLDER / "anchors.npz"))
    ids, q, stats = comparison(d)
    np.savez_compressed(FOLDER / "witness.npz", pair=ids, xyz=q)
    save(FOLDER / "witness.json", stats)
    print(stats)
