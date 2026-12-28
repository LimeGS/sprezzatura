"""Area concentration in connected UV charts, independent of packing labels."""

import sys
from pathlib import Path

import numpy as np
from develop import graph
from local27 import BASE, read, require, save
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def measure(key):
    folder = BASE / "ensemble" / key
    source = np.load(folder / "mesh.npz")
    p, t = source["xyz_vox"], source["tri"]
    _, adj, _ = graph(p, t, source["twin_vertices"])
    u = np.flatnonzero(adj > np.arange(len(adj)))
    v = adj[u]
    e, f = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
    area = 0.5 * np.linalg.norm(np.cross(e, f), axis=1) * (0.00864**2)
    results = {}
    for name, xx in [
        ("reference", folder),
        ("candidate", Path(key)),
        ("weighted", Path("weighted") / key),
        ("intrinsic", BASE / "intrinsic" / key),
    ]:
        path = xx / ("mesh.npz" if name == "reference" else "metric.npz")
        uv = np.load(path)["uv_px"]
        a = uv.reshape(-1, 2)
        b = uv[:, [1, 2, 0]].reshape(-1, 2)
        keep = (a[u] == b[v]).all(1) & (a[v] == b[u]).all(1)
        g = sparse.coo_matrix(
            (np.ones(int(keep.sum()), "u1"), (u[keep] // 3, v[keep] // 3)),
            shape=(len(t), len(t)),
        )
        count, labels = connected_components(g, directed=False)
        check = read(
            Path("weighted") / key / "check.json"
            if name == "weighted"
            else Path(key) / "check.json"
        )
        require(
            count == check["candidate" if name == "weighted" else name]["charts"],
            "connected components",
        )
        areas = np.bincount(labels, weights=area)
        order = np.argsort(-areas)

        def count_to_cover(target, areas=areas, order=order):
            return 1 + int(
                np.searchsorted(np.cumsum(areas[order]), target * areas.sum())
            )

        single = np.bincount(labels) == 1
        large = areas >= 1.0
        results[name] = {
            "charts": count,
            "single": int(single.sum()),
            "single_fraction": float(areas[single].sum() / areas.sum()),
            "largest_mm2": float(areas.max()),
            "charts_for_95pct": count_to_cover(0.95),
            "charts_for_50pct": count_to_cover(0.5),
            "over_1mm2": int(large.sum()),
            "fraction_over_1mm2": float(areas[large].sum() / areas.sum()),
        }
        print(key, name, results[name], flush=True)
    save(Path(key) / "areas.json", results)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        measure(name)
