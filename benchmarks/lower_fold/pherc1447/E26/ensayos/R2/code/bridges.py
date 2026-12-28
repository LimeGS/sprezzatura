"""Measure triangle edge spans at strict crossings. Never discard faces."""

import sys
import tempfile
from pathlib import Path

import numpy as np

from campaign import block, read, require, save
from metrics import compile_kernel, geom, intersect, mesh
from seam_check import independent

root = Path(__file__).resolve().parents[1]
b = block((169, 9, 5))


def examine(lib, tag, path):
    d = read(path / "done.json")
    require(all(x["converged"] for x in d["levels"].values()), "convergence")
    grids = [mesh(path, n)[:2] for n in (90, 91)]
    (p, t), (q, u) = grids
    ids, x = intersect(lib, p, t, q, u)
    a, h = ids.T
    check = independent(p[t[a]], q[u[h]])
    require(np.isfinite(check).all(), "witness")
    result = {"crossings": len(a)}
    spans = []
    for n, ((v, f), ix) in enumerate(zip(grids, (a, h)), 90):
        points = v[f]
        size = np.linalg.norm(points - np.roll(points, 1, 1), axis=2).max(1)
        spans.append(size[ix])
        area = geom(v, f)[1]
        z = np.unique(ix)
        result[str(n)] = {
            "faces": len(f),
            "involved": len(z),
            "edges_p50_p95_max": np.percentile(size, [50, 95, 100]).tolist(),
            "involved_p50_p95_max": np.percentile(size[z], [50, 95, 100]).tolist()
            if len(z)
            else None,
            "area_fraction_over4": float(area[size > 4].sum() / area.sum()),
            "involved_over4": int((size[z] > 4).sum()),
        }
    m = np.max(np.stack(spans), 0)
    result["pairs_by_max_edge_gt_vox"] = {
        str(k): int((m > k).sum()) for k in (2, 4, 8, 16, 32, 64)
    }
    np.savez_compressed(
        root / ("bridges-" + tag + ".npz"),
        ids=ids,
        witness=x,
        independent=check,
        max_edges_vox=spans,
    )
    save(root / ("bridges-" + tag + ".json"), result)
    print(tag, result, flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        lib = compile_kernel(Path(td))
        for g in sys.argv[1:]:
            path = (
                root.parent / "merged/pilot" / b / g / b
                if g in ("AB", "CD")
                else root / g / b
            )
            examine(lib, g, path)
