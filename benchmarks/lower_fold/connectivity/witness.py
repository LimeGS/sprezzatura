"""Measure both meshes against fixed, bidirectional CT traces at each proper crossing."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from audit_crossings import load
from paths import trace


def run(work, src, extra):
    folder = work / "aligned/union"
    trees = {
        (stage, n): cKDTree(load(folder / "refs", patches, n)["p"])
        for stage, patches in [("before", []), ("after", [folder])]
        for n in (90, 91)
    }
    result = {}
    for scope, vol in [("core", src), ("outer", extra)]:
        origin = np.array(
            json.loads((vol / "frame.json").read_text())["ct_origin_xyz"], "f4"
        )
        ct = np.load(vol / "ct.npy", "r")
        data = np.load(work / f"verify/{scope}/before.npz")
        x, _y, z = data["xyz"].T
        sites = (
            {
                "A": (x > 3100) & (x < 3300),
                "C": (x < 3100) & (z < 21400),
                "D": (x < 3100) & (z > 21400),
            }
            if scope == "core"
            else {"B": x < 3500, "E": x >= 3500}
        )
        for name, sel in sites.items():
            p = data["xyz"][sel] - origin
            if not (np.minimum(p, np.array(ct.shape[::-1]) - 1 - p) >= 18).all():
                raise ValueError("Insufficient halo")
            _, curves, ok = trace(ct, p)
            curves += origin
            row = {
                "seeds": len(p),
                "CT80": int((data["ct"][sel] >= 80).sum()),
                "nearest_level_91": int((np.rint(data["level"][sel]) == -91).sum()),
            }
            for i in [2, 4, 6]:
                good = ok[:, 6 - i : 7 + i].all(1)
                pts = curves[good][:, [6 - i, 6 + i]].reshape(-1, 3)
                stats = {"count": int(good.sum())}
                for stage in ["before", "after"]:
                    d0, d1 = [
                        trees[stage, n].query(pts)[0].reshape(-1, 2) for n in (90, 91)
                    ]
                    diff = d0 - d1
                    stats[stage] = {
                        "both_nearer_91": int((diff > 2).all(1).sum()),
                        "both_nearer_90": int((diff < -2).all(1).sum()),
                        "different_ends": int(
                            ((diff.max(1) > 2) & (diff.min(1) < -2)).sum()
                        ),
                        "median_distance_90_91": [float(np.median(d)) for d in (d0, d1)]
                        if len(pts)
                        else [],
                    }
                row[str(i * 4)] = stats
            np.savez_compressed(
                work / "delivery" / f"witness_{name}.npz",
                paths=curves,
                valid=ok,
                source_idx=np.flatnonzero(sel),
            )
            result[name] = row
            print(
                name,
                row["seeds"],
                row["nearest_level_91"],
                [row[str(m)]["count"] for m in [8, 16, 24]],
                row["16"],
                flush=True,
            )
    assert (
        sum(r["seeds"] for r in result.values())
        == json.loads((work / "union.json").read_text())["proper_crossings"][0]
    )
    (work / "delivery/witness.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]))
