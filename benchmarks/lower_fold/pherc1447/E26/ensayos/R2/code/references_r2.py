"""E23 and prior mesh anchors inside D with z > 21634, two voxels clear of the failed block."""

import numpy as np

from campaign import read, require, save
from metrics import closest, mesh, roi
from overlap import b, root


def archive(file):
    with np.load(file) as z:
        return z["xyz_vox"], z["tri"]


def compare():
    old = read(root.parent / "merged/d-stratum.json")
    out = {}
    for g in ("AB", "CD", "lift", "layers-AB", "layers-CD", "refined-AB", "refined-CD"):
        if g in ("AB", "CD"):
            grids = [mesh(root / "run/pilot" / b / g / b, n)[:2] for n in (90, 91)]
        elif g == "lift":
            grids = [archive(root / f"lift-{n}.npz") for n in (90, 91)]
        else:
            grids = [archive(root / f"{g}{n}.npz") for n in (90, 91)]
        current = out[g] = {}
        for tag in ("raw", "E23", "smooth", "joint"):
            target = current[tag] = {}
            for i, n in enumerate((90, 91)):
                z = np.load(root / f"code/refs/{tag}{n}.npz")
                p = z["p"]
                q = p[roi(p) & (p[:, 2] > 21634) & (z["ct"] >= 80)]
                d = closest(*grids[i], q)[0]
                a = d <= 2
                c = closest(*grids[1 - i], q)[0] <= 2
                row = {
                    "count": len(q),
                    "same_only": int((a & ~c).sum()),
                    "both": int((a & c).sum()),
                    "other_only": int((c & ~a).sum()),
                    "none": int((~a & ~c).sum()),
                }
                if tag == "E23" and g in ("AB", "CD"):
                    require(row == old[g][str(n)], "R1 reference mismatch")
                row["p95_vox"] = float(np.percentile(d, 95))
                target[str(n)] = row
        print(g, current["E23"], flush=True)
        save(root / "anchor-study.json", out)


if __name__ == "__main__":
    compare()
