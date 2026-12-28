"""Accepted subset in D, excluding anchors within two CT voxels of the Z seam."""

import sys
import tempfile
from pathlib import Path

import numpy as np

from campaign import ROOT, block, read, require, save
from metrics import closest, compile_kernel, intersect, mesh, roi
from seam_check import independent


def run(lab, archive):
    name = block((169, 9, 5))
    out = lab / "merged"
    base = out / "pilot" / name
    require(read(base / "paired.json")["blocks"] == 1, "pair")
    old = np.load(archive / "Dbase-anchors.npz")
    src = old["xyz"]
    anchors = src[src[:, 2] > 21634]
    results = {"deduplicated": len(anchors)}
    with tempfile.TemporaryDirectory() as temp:
        lib = compile_kernel(Path(temp))
        for group in ("AB", "CD"):
            folder = base / group / name
            require(
                all(
                    row["converged"]
                    for row in read(folder / "done.json")["levels"].values()
                ),
                "not converged",
            )
            grids = [mesh(folder, n)[:2] for n in (90, 91)]
            d = np.column_stack([closest(*t, anchors)[0] for t in grids])
            near = d <= 2
            pairs, witness = intersect(lib, *grids[0], *grids[1])
            (p, t), (q, f) = grids
            proof = independent(p[t[pairs[:, 0]]], q[f[pairs[:, 1]]])
            require(np.isfinite(proof).all(), "unconfirmed crossing")
            np.savez_compressed(
                out / f"accepted-{group}-crossings.npz",
                pairs=pairs,
                xyz=witness,
                recheck=proof,
            )
            data = {
                "strict_pairs": len(pairs),
                "recheck_in_stratum": int((roi(proof) & (proof[:, 2] > 21634)).sum()),
                "any": int(near.any(1).sum()),
                "both": int(near.all(1).sum()),
                "D_crossings_z_gt_21634": int(
                    (roi(witness) & (witness[:, 2] > 21634)).sum()
                ),
            }
            for i, n in enumerate((90, 91)):
                z = np.load(ROOT / f"refs/E23{n}.npz")
                p = z["p"]
                q = p[roi(p) & (p[:, 2] > 21634) & (z["ct"] >= 80)]
                here = closest(*grids[i], q)[0] <= 2
                other = closest(*grids[1 - i], q)[0] <= 2
                data[str(n)] = {
                    "count": len(q),
                    "same_only": int((here & ~other).sum()),
                    "both": int((here & other).sum()),
                    "other_only": int((other & ~here).sum()),
                    "none": int((~here & ~other).sum()),
                }
            results[group] = data
    save(out / "d-stratum.json", results)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
