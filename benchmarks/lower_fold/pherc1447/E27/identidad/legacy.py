"""Supplementary exact-location match to the archived 2,217 unresolved anchors."""

import numpy as np
from local27 import R, digest, require, save
from scipy.spatial import cKDTree

from audit import FOLDER, LABELS
from extract import membership


def match(d, u):
    require(
        len(np.unique(u["xyz"], axis=0)) == len(u["xyz"]) == 2217, "historical archive"
    )
    dist, ix = cKDTree(u["xyz"]).query(d["xyz"])
    exact = dist == 0
    shared = (u["old_turn"][ix] == -d["origin"]) & exact
    delta = abs(d["level"][exact] - u["level"][ix[exact]])
    require(delta.max() < 1e-10, "archived level")
    result = {
        "level_difference_max": float(delta.max()),
        "xyz_match": int(exact.sum()),
        "xyz_turn_match": int(shared.sum()),
    }
    for n in (90, 91):
        rows = result[str(n)] = {}
        label = membership(d["A"], n)
        for i, name in enumerate(LABELS):
            selected = (d["origin"] == n) & (label == i)
            if not selected.any():
                continue
            use = selected & shared
            old = u["distance_89_90_91_92"][ix[use]]
            alternative = old[:, [0, 3]].min(axis=1) <= 2
            r = {"total": int(selected.sum()), "exact": len(old), "by_winding": {}}
            for h in (89, 90, 91, 92):
                k = np.rint(-d["level"][use]) == h
                r["by_winding"][str(h)] = {
                    "total": int(k.sum()),
                    "historical_near_89_or_92": int(alternative[k].sum()),
                    "distance_min_p50": float(np.median(old[k].min(1)))
                    if k.any()
                    else None,
                }
            rows[name] = r
    return result


if __name__ == "__main__":
    source = R / "code/refs/unresolved.npz"
    out = match(dict(np.load(FOLDER / "anchors.npz")), dict(np.load(source)))
    out["sha256"] = digest(source)
    save(FOLDER / "legacy.json", out)
    print(out)
