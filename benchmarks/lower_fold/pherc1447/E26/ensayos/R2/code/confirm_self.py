"""Re-evaluate strict non-adjacent face intersections on candidate meshes."""

import sys
import tempfile
from pathlib import Path

import numpy as np

from campaign import read, require, save
from seam_check import compile_kernel, independent, intersect, owned_grid


def confirm(root):
    rows = read(root / "metrics.json")
    checks = {}
    with tempfile.TemporaryDirectory() as temp:
        lib = compile_kernel(Path(temp))
        for name, metrics in rows.items():
            for group in ("AB", "CD"):
                for n in (90, 91):
                    result = metrics[group + str(n)]
                    if not result.get("self_crossings"):
                        continue
                    xyz, t = owned_grid(root / "pilot" / name / group / name, n)
                    ids, _ = intersect(lib, xyz, t, xyz, t)
                    a, b = ids[ids[:, 0] < ids[:, 1]].T
                    distinct = ~(t[a, :, None] == t[b, None, :]).any((1, 2))
                    a, b = a[distinct], b[distinct]
                    pts = independent(xyz[t[a]], xyz[t[b]])
                    require(
                        len(pts) == result["self_crossings"] and np.isfinite(pts).all(),
                        "intersection mismatch",
                    )
                    key = f"{name}-{group}{n}"
                    np.savez_compressed(
                        root / f"self-{key}.npz", pairs=np.column_stack((a, b)), xyz=pts
                    )
                    checks[key] = {
                        "pairs": len(a),
                        "distinct_voxels": len(np.unique(np.floor(pts), axis=0)),
                        "min_xyz": pts.min(0).tolist(),
                        "max_xyz": pts.max(0).tolist(),
                    }
    save(root / "self.json", checks)


if __name__ == "__main__":
    confirm(Path(sys.argv[1]))
