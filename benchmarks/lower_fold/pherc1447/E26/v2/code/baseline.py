"""Read archived distances and edge reports independently of the historical scripts."""

import sys
from pathlib import Path

import numpy as np

from campaign import read, require, save


def audit(root):
    folder = root / "evidencia/CT-E25/comparacion"
    geo = root / "geometria/PHerc1447-CT-E25/comparacion"
    a, b = [np.load(geo / f"{k}-anchors.npz") for k in ("Dbase", "D")]
    for k in ("xyz", "source", "unresolved_xyz"):
        require(np.array_equal(a[k], b[k]), k)
    near, stats = [], {}
    for name, d in zip(("base", "E24"), (a, b)):
        x = d["unresolved_distance_90_91"]
        same = x.argmin(1) == -90 - d["source"]
        m = x.min(1) <= 2
        near.append(d["distance_90_91"].min(1) <= 2)
        stats[name] = {
            "close": int(near[-1].sum()),
            "same": int((same & m).sum()),
            "other": int((~same & m).sum()),
        }
    stats["lost"] = int((near[0] & ~near[1]).sum())
    stats["gained"] = int((near[1] & ~near[0]).sum())
    for k in ("D90", "D91", "10090", "10091"):
        data = read(folder / f"rayos/full/{k}.json")
        r = data["R2"]
        stats[k] = {
            "n": data["n"],
            "valid": r["edges"],
            "fraction": r["edges"] / data["n"],
            "p95_vox": [r[v]["edge_p95"] for v in ("base", "corrected")],
        }
    return stats


if __name__ == "__main__":
    save(Path(sys.argv[2]), audit(Path(sys.argv[1])))
