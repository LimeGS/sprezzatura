"""Count strict inter-level intersections near D in excluded trials."""

import sys
import tempfile
from pathlib import Path

from campaign import block, save
from metrics import compile_kernel, intersect, mesh, np, roi
from seam_check import independent


def combined(folder, group, n):
    grids = []
    for z in [168, 169]:
        name = block((z, 9, 5))
        grids.append(mesh(folder / "pilot" / name / group / name, n)[:2])
    p, t = grids[0]
    q, f = grids[1]
    return np.ascontiguousarray(np.vstack((p, q))), np.ascontiguousarray(
        np.vstack((t, f + len(p))), dtype=np.int32
    )


def audit(folder):
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_kernel(Path(tmp))
        for g in ("AB", "CD"):
            grids = [combined(folder, g, n) for n in (90, 91)]
            hits, pts = intersect(lib, *grids[0], *grids[1])
            (p, t), (q, f) = grids
            proof = independent(p[t[hits[:, 0]]], q[f[hits[:, 1]]])
            if not np.isfinite(proof).all():
                raise ValueError("unconfirmed witness")
            result[g] = {
                "confirmed": len(proof),
                "D_away_from_z_seam": int(
                    (roi(pts) & (abs(pts[:, 2] - 21632) > 2)).sum()
                ),
                "both_cores": len(hits),
                "inside_D": int(roi(pts).sum()),
            }
            np.savez_compressed(folder / f"interlevel-{g}.npz", pairs=hits, xyz=pts)
    save(folder / "interlevel.json", result)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
