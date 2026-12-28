"""Independent checks from the delivered UV and original indexed OBJ assembly."""

import sys
from pathlib import Path

import numpy as np
from develop import graph
from local27 import BASE, digest, read, require, save
from PIL import Image
from render27 import address, grid
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from topology import collisions


def statistics(p, t, plane, face):
    pts = p[t]
    e = pts[:, 1] - pts[:, 0]
    f = pts[:, 2] - pts[:, 0]
    area = 0.5 * np.linalg.norm(np.cross(e, f), axis=1)
    size = np.linalg.norm(e, axis=1)
    rel = plane[:, 1:] - plane[:, :1]
    inv = np.zeros((len(t), 2, 2))
    inv[:, 0, 0] = 1 / size
    inv[:, 0, 1] = -(e * f).sum(1) / (2 * area * size)
    inv[:, 1, 1] = size / (2 * area)
    jac = rel.transpose(0, 2, 1) @ inv
    require(np.min(np.linalg.det(jac)) > 0, "inversion")
    # Independent closed form for the two singular values.
    a, b = jac[:, 0].T
    c, d = jac[:, 1].T
    u, v = np.hypot(a + d, c - b), np.hypot(a - d, c + b)
    err = np.maximum(abs((u + v) / 2 - 1), abs((u - v) / 2 - 1))
    order = np.argsort(err)
    p95 = err[order[np.searchsorted(np.cumsum(area[order]), 0.95 * area.sum())]]
    count = np.bincount(face, minlength=len(area))
    return {
        "area_rms": float(np.sqrt(np.average(err**2, weights=area))),
        "p95_area": float(p95),
        "maximum": float(err.max()),
        "above_1pct": int((err > 0.01).sum()),
        "above_1pct_area": float(area[err > 0.01].sum() / area.sum()),
        "no_center_faces": int((count == 0).sum()),
        "no_center_area_fraction": float(area[count == 0].sum() / area.sum()),
        "area_mm2": float(area.sum() * 8.64**2 / 1.0e6),
    }


def audit(key, src_root=Path(".")):
    folder = src_root / key
    report = read(folder / "report.json")
    for path, h in report["outputs"].items():
        require(digest(folder / path) == h, path)
    src = BASE / "ensemble" / key / "mesh.npz"
    require(digest(src) == report["source_sha256"], "mesh checksum")
    mesh = np.load(src)
    p, t = mesh["xyz_vox"], mesh["tri"]
    _, adj, twins = graph(p, t, mesh["twin_vertices"])
    j = np.flatnonzero(adj > np.arange(len(adj)))
    k = adj[j]
    audit = {}
    for name, path in [
        ("reference", src),
        ("intrinsic", BASE / "intrinsic" / key / "metric.npz"),
        ("candidate", folder / "metric.npz"),
    ]:
        uv = np.load(path)["uv_px"]
        require(len(uv) == len(t) and np.isfinite(uv).all(), "UV indexing")
        if name == "candidate":
            require(not len(collisions(uv)), "positive overlap")
        start = uv.reshape(-1, 2)
        end = uv[:, [1, 2, 0]].reshape(-1, 2)

        def shared(a, b, start=start, end=end):
            return (start[a] == end[b]).all(1) & (end[a] == start[b]).all(1)

        joined = shared(j, k)
        g = sparse.coo_matrix(
            (np.ones(int(joined.sum()), "u1"), (j[joined] // 3, k[joined] // 3)),
            shape=(len(t), len(t)),
        )
        count, _ = connected_components(g, directed=False)
        pix, face, _ = grid(uv)
        mask = np.asarray(Image.open(path.parent / "CT0.png"))[:, :, 1] > 0
        hits = address(pix, mask.shape[::-1])
        require(
            np.array_equal(np.unique(hits), np.flatnonzero(mask)), "sample mismatch"
        )
        s = statistics(p, t, uv, face)
        s.update(
            cut_edges=int((~joined).sum()),
            edges=len(j),
            charts=count,
            seams_joined=int(shared(twins[:, 0], twins[:, 1]).sum()),
            seams=len(twins),
            occupied=int(mask.sum()),
        )
        if name == "candidate":
            require(
                abs(s["area_rms"] - report["after"]["area_rms"]) < 1e-10
                and s["maximum"] <= 0.25000001,
                "stretch",
            )
            require(
                s["seams_joined"] == report["twin_joined"]
                and s["charts"] == report["charts"]
                and s["cut_edges"] == report["cuts"],
                "adjacency",
            )
        audit[name] = s
        print(key, name, s, flush=True)
    save(folder / "check.json", audit)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        audit(name)
