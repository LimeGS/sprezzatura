"""Tabulate cases by source level, membership, disconnected patch, threshold and location."""

import os
from pathlib import Path

import numpy as np
from local27 import R, digest, read, require, save
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from extract import LEVELS, NAMES, membership

FOLDER = Path(os.environ.get("ID_OUT", "."))
LABELS = ["same", "other", "both", "none"]


def extent(p):
    return {
        "lo": p.min(0).tolist(),
        "hi": p.max(0).tolist(),
        "median": np.median(p, axis=0).tolist(),
    }


def separate(t, selected, size):
    """Connected components of selected bright vertices in the source mesh."""
    invert = np.full(size, -1, int)
    invert[selected] = np.arange(len(selected))
    e = invert[t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)]
    e = e[(e >= 0).all(1)]
    edges = coo_matrix((np.ones(len(e)), e.T), shape=(len(selected), len(selected)))
    n, labels = connected_components(edges, directed=False)
    require(labels.min() == 0 and labels.max() == n - 1, "components")
    return labels


def tally(points, n):
    if not len(points):
        return {"count": 0}
    return {
        "count": len(points),
        "at1": np.bincount(membership(points, n, 1.0), minlength=4).tolist(),
        "at2": np.bincount(membership(points, n), minlength=4).tolist(),
        "at3": np.bincount(membership(points, n, 3.0), minlength=4).tolist(),
        "distance_p05_p50_p95": np.percentile(points, [5, 50, 95], axis=0).tolist(),
    }


def run(d):
    summaries = {}
    p = d["xyz"]
    margin = np.min(
        np.minimum(p - [2891, 5106, 21634], [3019, 5186, 21679] - p), axis=1
    )
    require((margin > 0).all(), "region")
    for n in LEVELS:
        valid = d["origin"] == n
        r = np.load(R / "code/refs" / f"E23{n}.npz")
        require(np.array_equal(p[valid], r["p"][d["index"][valid]]), "E23 IDs")
        k = membership(d["A"], n)
        m = membership(d["C"], n)
        entry = summaries[str(n)] = {
            "threshold": {name: tally(d[name][valid], n) for name in ("A", "C", *NAMES)}
        }
        entry["theta"] = extent(d["theta"][valid])
        entry["ct_max_error"] = float(abs(d["ct"][valid] - d["live_ct"][valid]).max())
        for group, idx in [
            ("all", valid),
            *[(name, valid & (k == i)) for i, name in enumerate(LABELS)],
        ]:
            if not idx.any():
                continue
            item = entry[group] = {}
            xyz = p[idx]
            old = d["index"][idx]
            parts = separate(r["t"], old, len(r["p"]))
            sizes = np.bincount(parts)
            order = np.argsort(-sizes, kind="stable")
            item["count"] = len(old)
            item["components"] = len(sizes)
            item["largest"] = sizes[order[:10]].tolist()
            item["largest_xyz"] = extent(xyz[parts == order[0]])
            item["xyz"] = extent(xyz)
            item["uv"] = extent(np.column_stack((d["col"][idx], d["row"][idx])))
            item["field_percentiles"] = np.percentile(
                d["level"][idx], [0, 5, 50, 95, 100]
            ).tolist()
            value, num = np.unique(
                np.rint(d["level"][idx]).astype(int), return_counts=True
            )
            item["field_counts"] = dict(zip(value.astype(str).tolist(), num.tolist()))
            item["ct_above80"] = int((d["live_ct"][idx] >= 80).sum())
            item["ct_percentiles"] = np.percentile(
                d["live_ct"][idx], [5, 50, 95]
            ).tolist()
            item["boundary_4"] = int((margin[idx] <= 4.0).sum())
            item["seam_4"] = int(d["A_seam4"][idx].sum())
            item["interior_4"] = int(((margin[idx] > 4.0) & ~d["A_seam4"][idx]).sum())
            item["distances"] = {
                name: tally(d[name][idx], n)
                for name in ("A", "C", "A_before", "C_before", *NAMES)
            }
            item["A_assembly_changes"] = int(
                np.sum(k[idx] != membership(d["A_before"][idx], n))
            )
            item["C_assembly_changes"] = int(
                np.sum(m[idx] != membership(d["C_before"][idx], n))
            )
            item["A_max_distance_change_by_level"] = np.max(
                abs(d["A_before"][idx] - d["A"][idx]), axis=0
            ).tolist()
            item["other_in_all_prior"] = int(
                np.logical_and.reduce(
                    [membership(d[name][idx], n) == 1 for name in NAMES[:3]]
                ).sum()
            )
            item["other_in_prior_plus_field"] = int(
                np.logical_and.reduce(
                    [
                        *[membership(d[name][idx], n) == 1 for name in NAMES[:3]],
                        np.rint(d["level"][idx]) == -(181 - n),
                    ]
                ).sum()
            )
            item["far_from_old_same"] = int((d["A"][idx, n - 90] > 4).sum())
            item["near_historical_other"] = int((d["E23"][idx, 91 - n] <= 2).sum())
            item["historical_other_subvoxel"] = int(
                (d["E23"][idx, 91 - n] <= 0.5).sum()
            )
            item["peak_8vox_cube"] = int(
                np.unique(np.floor(xyz / 8), axis=0, return_counts=True)[1].max()
            )
    return summaries


if __name__ == "__main__":
    require(
        digest(FOLDER / "anchors.npz") == read(FOLDER / "sources.json")["anchors"],
        "anchor integrity",
    )
    d = dict(np.load(FOLDER / "anchors.npz"))
    report = run(d)
    save(FOLDER / "audit.json", report)
    for group in ("all", "same", "other", "none"):
        r = report["90"][group]
        print(
            group,
            {
                k: r[k]
                for k in (
                    "count",
                    "components",
                    "largest",
                    "xyz",
                    "field_counts",
                    "boundary_4",
                    "seam_4",
                    "A_assembly_changes",
                    "C_assembly_changes",
                    "other_in_all_prior",
                    "near_historical_other",
                )
            },
        )
        print({name: a["at2"] for name, a in r["distances"].items()})
