"""Reconcile all four historical grid arms with their complete native receipts."""

from collections import defaultdict
from math import sqrt

import numpy as np

from local27 import BASE, block, parent, read, require, save, tag, tasks
from verify27 import table


def compare():
    totals = defaultdict(list)
    rows = []
    for c, g, n in tasks():
        key = tag(c, g, n)
        out = BASE / "replay" / key
        rec = read(out / "check.json")["result"]
        ref = read(parent(c, g) / "done.json")
        require(rec == ref["levels"][str(-n)], f"{key} measurements")
        if rec["status"] != "atlas":
            continue
        a = rec["audit"]
        require(
            a["triangles"] == 2 * int(np.load(out / "owned.npy").sum())
            and a["triangles"] > 0,
            "owned cells",
        )
        for i, arm in enumerate(g):
            fit = a["after" if i else "before"]
            row = {
                "coord": block(c),
                "turn": -n,
                "arm": arm,
                "receipt_key": key,
                "origin": "E21" if i else "native_grid",
                "triangles": a["triangles"],
                "area_um2": a["area_um2"],
                "rms": fit["area_rms_error"],
                "area_squared_error": fit["area_squared_error"],
                "worst": fit["max_error"],
                "over_limit": fit["over_limit"],
                "pass": fit["passed"],
                "E21_charts": a["charts"] if i else None,
                "E21_cut_edges": a["broken_edges"] if i else None,
                "E21_cut_um": a["cut_length_um"] if i else None,
                "normals_disagree_grid_with_halo": rec["normals_disagree_with_halo"],
                "orphans_grid_with_halo": rec["orphan_vertices_with_halo"],
            }
            rows.append(row)
            totals[arm].append(row)
    require(len(rows) == 64 and set(totals) == set("ABCD"), "scope")
    table("ABCD.csv", rows)
    summary = {}
    for arm, group in totals.items():
        require(len(group) == 16, arm)
        sums = {
            k: sum(r[k] for r in group)
            for k in group[0]
            if k
            in (
                "triangles",
                "area_um2",
                "area_squared_error",
                "over_limit",
                "pass",
                "E21_charts",
                "E21_cut_edges",
                "E21_cut_um",
                "normals_disagree_grid_with_halo",
                "orphans_grid_with_halo",
            )
            and group[0][k] is not None
        }
        sums["rms"] = sqrt(sums["area_squared_error"] / sums["area_um2"])
        sums["worst"] = max(r["worst"] for r in group)
        summary[arm] = sums
    save(BASE / "ABCD.json", summary)
    print(summary)


if __name__ == "__main__":
    compare()
