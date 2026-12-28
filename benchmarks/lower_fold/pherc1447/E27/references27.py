"""Compare prior mesh anchors with the assembled OBJ selections."""

import numpy as np
from metrics import closest, roi

from local27 import BASE, R, digest, read, require, save


def run(keys):
    groups = {}
    for label, dirs in keys.items():
        grids = []
        for key in dirs:
            root = BASE / "ensemble" / key
            require(
                digest(root / "mesh.npz")
                == read(root / "report.json")["outputs"]["mesh.npz"],
                "mesh",
            )
            data = np.load(root / "mesh.npz")
            grids.append((data["xyz_vox"], data["tri"]))
        rows = groups[label] = {}
        for code in ("raw", "smooth", "joint", "E23"):
            row = rows[code] = {}
            for i, n in enumerate((90, 91)):
                f = R / "code/refs" / f"{code}{n}.npz"
                a = np.load(f)
                p = a["p"]
                q = p[roi(p) & (p[:, 2] > 21634) & (a["ct"] >= 80)]
                d = closest(*grids[i], q)[0]
                c = closest(*grids[1 - i], q)[0]
                hit, other = d <= 2, c <= 2
                row[str(n)] = {
                    "count": len(d),
                    "source": digest(f),
                    "same_only": int((hit & ~other).sum()),
                    "other_only": int((other & ~hit).sum()),
                    "both": int((hit & other).sum()),
                    "none": int((~hit & ~other).sum()),
                    "p95_vox": float(np.percentile(d, 95)),
                }
                require(
                    len(q)
                    == read(R / "anchor-study.json")["AB"][code][str(n)]["count"],
                    "anchor population",
                )
        print(label, rows["E23"], flush=True)
        save(BASE / "references.json", groups)


if __name__ == "__main__":
    run(
        {
            "A": ["AB90", "AB91"],
            "C": ["CD90", "CD91"],
            "repair": ["AB90-repair", "AB91"],
        }
    )
