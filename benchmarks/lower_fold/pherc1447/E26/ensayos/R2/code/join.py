"""Exact indexed partition of an atlas reconstructed over both sides of an internal plane."""

import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from campaign import block, read, require, save
from metrics import closest, compile_kernel, geom, intersect, mesh

PITCH = 8.64
root = Path(__file__).resolve().parents[1]


def split(points, faces, uv, plane, axis=0):
    """Partition a shared surface. Return indexed XYZ and per-corner local UV in parent charts."""
    d = points[:, axis] - plane
    lo = d[faces].min(1)
    hi = d[faces].max(1)
    require(not ((lo == 0) & (hi == 0)).any(), "coplanar face")
    cut = np.flatnonzero((lo < 0) & (hi > 0))
    require(len(cut), "no interior section")
    side = (lo >= 0).astype("i1")
    visible = (hi <= 0) | (lo >= 0)
    vertices = {}
    added = []
    child = []
    ids = []
    sides = []
    xy = []
    for k in cut:
        for s in (0, 1):
            polygon = []
            for i in range(3):
                j = (i + 1) % 3
                a, b = faces[k, i], faces[k, j]
                if d[a] <= 0 if s == 0 else d[a] >= 0:
                    polygon.append((a, uv[k, i]))
                if d[a] * d[b] < 0:
                    edge = min(a, b), max(a, b)
                    w = d[a] / (d[a] - d[b])
                    if edge not in vertices:
                        vertices[edge] = len(points) + len(added)
                        x = points[a] + w * (points[b] - points[a])
                        x[axis] = plane
                        added.append(x)
                    polygon.append(
                        (vertices[edge], uv[k, i] + w * (uv[k, j] - uv[k, i]))
                    )
            require(len(polygon) in (3, 4), "invalid section")
            for i in range(1, len(polygon) - 1):
                tri = polygon[0], polygon[i], polygon[i + 1]
                child.append([r[0] for r in tri])
                xy.append([r[1] for r in tri])
                ids.append(k)
                sides.append(s)
    p = np.vstack((points, added))
    child = np.asarray(child, "i4")
    new = np.vstack((faces[visible], child)).astype("i4")
    parent = np.r_[np.flatnonzero(visible), ids]
    local = np.concatenate((uv[visible], xy))
    side = np.r_[side[visible], np.array(sides, "i1")]

    # Require per-parent oriented area preservation, including every cut sliver.
    def areas(x):
        return np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]) / 2

    a = areas(points[faces[cut]])
    b = areas(p[child])
    index = np.searchsorted(cut, ids)
    suma = np.zeros_like(a)
    np.add.at(suma, index, b)
    require(
        (np.sum(a[index] * b, 1) > 0).all()
        and np.allclose(a, suma, rtol=1e-7, atol=1e-8),
        "orientation/area",
    )

    def determinant(x):
        v = x[:, 1:] - x[:, :1]
        return v[:, 0, 0] * v[:, 1, 1] - v[:, 1, 0] * v[:, 0, 1]

    for j in (0, 2):
        before = determinant(uv[cut, :, j : j + 2])
        after = determinant(np.asarray(xy)[:, :, j : j + 2])
        require(
            (before[index] * after > 0).all()
            and np.allclose(
                np.bincount(index, weights=after), before, rtol=1e-7, atol=1e-8
            ),
            "UV area",
        )
    edges = []
    for s in (0, 1):
        t = new[side == s]
        require(((p[t, axis] - plane) * (2 * s - 1) >= 0).all(), "wrong side")
        u = t[(p[t, axis] == plane).sum(1) == 2]
        u = np.stack((u, np.roll(u, -1, axis=1)), 2).reshape(-1, 2)
        edges.append(u[(p[u, axis] == plane).all(1)])
    e = edges[0]
    require(
        len(e) > 0 and Counter(map(tuple, e)) == Counter(map(tuple, edges[1][:, ::-1])),
        "unpaired seam",
    )
    require(
        len(set(map(tuple, np.sort(e, 1)))) == len(e)
        and max(Counter(e.ravel()).values()) <= 2,
        "branched seam",
    )
    return p, new, parent, local, side, e, float(np.abs(a - suma).max())


def support(source, target):
    centers, area, _ = geom(*source)
    use = np.abs(centers[:, 0] - 3072) <= 8
    d, _ = closest(*target, centers[use])
    weights = area[use]
    return {
        "n": len(d),
        "p95": float(np.percentile(d, 95)),
        "maximum": float(d.max()),
        "lost_mm2": float(weights[d > 2].sum() * PITCH**2 / 1e6),
        "area_mm2": float(weights.sum() * PITCH**2 / 1e6),
    }


def test_joint(lib, group, n):
    b = block((168, 8, 5))
    base = root / ("joint" + group) / b
    data = read(base / "done.json")
    rec = data["levels"][str(-n)]
    require(
        rec["converged"] and data["core_stop_zyx"] == [10816, 2304, 1792],
        "incomplete joint",
    )
    folder = base / f"turn_-0{n}"
    from charts import Atlas

    atlas = Atlas(folder / "atlas.npz")
    idx, u, tri, chart = atlas.expand()
    xyz = np.load(folder / "sheet/xyz.npy").reshape(-1, 3).astype(float) / PITCH
    src = idx[tri]
    xy = np.column_stack((idx % atlas.shape[1], idx // atlas.shape[1])) * PITCH
    uv = np.column_stack((xy, u))[tri]
    original, inv = np.unique(src.ravel(), return_inverse=True)
    t = inv.reshape(-1, 3).astype("i4")
    x = xyz[original]
    require(np.isfinite(uv).all() and len(t) == rec["audit"]["triangles"], "chart")
    p, f, parent, local, side, edges, err = split(x, t, uv, 3072.0)
    require(
        np.isclose(geom(p, f)[1].sum() * PITCH**2, rec["audit"]["area_um2"], rtol=1e-7),
        "audit area",
    )
    count = len(intersect(lib, p, f[side == 0], p, f[side == 1])[0])
    require(count == 0, "crossing")
    old = []
    for col in (5, 6):
        name = block((168, 8, col))
        path = root.parent / "merged/pilot" / name / group / name
        d = read(path / "done.json")
        for k in ("field_sources", "ct_sources"):
            require(
                all(data[k].get(i) == v for i, v in d[k].items()), "input provenance"
            )
        old.append(mesh(path, n)[:2])
    (a, m), (q, r) = old
    previous = (np.vstack((a, q)), np.vstack((m, r + len(a))))
    before = len(intersect(lib, a, m, q, r)[0])
    ids, _ = intersect(lib, x, t, x, t)
    i, j = ids[ids[:, 0] < ids[:, 1]].T
    same = int((~(t[i, :, None] == t[j, None, :]).any((1, 2))).sum())
    np.savez_compressed(
        root / f"join-{group}{n}.npz",
        xyz_vox=p,
        tri=f,
        side=side,
        parent=parent,
        grid_index=original,
        chart=chart[parent],
        uv_native_um=local[:, :, :2],
        uv_e21_um=local[:, :, 2:],
        seam=edges,
    )
    return {
        "before": before,
        "after": count,
        "edges": len(edges),
        "self_joint": same,
        "source_faces": len(t),
        "split_faces": len(f),
        "length_um": float(
            np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1).sum() * PITCH
        ),
        "max_area_component_error_vox2": err,
        "old_to_joint": support(previous, (x, t)),
        "joint_to_old": support((x, t), previous),
        "joint_rms": rec["audit"]["before"]["area_rms_error"],
        "charts": rec["audit"]["charts"],
        "ct": rec["ct_check"],
    }


if __name__ == "__main__":
    import sys

    with tempfile.TemporaryDirectory() as temp:
        lib = compile_kernel(Path(temp))
        for group in sys.argv[1:]:
            path = root / ("joint" + group) / block((168, 8, 5))
            for n in (90, 91):
                result = test_joint(lib, group, n)
                print(group, n, result, flush=True)
                save(root / f"join-{group}{n}.json", result)
            save(
                root / f"between-{group}.json",
                {
                    "pairs": len(
                        intersect(lib, *mesh(path, 90)[:2], *mesh(path, 91)[:2])[0]
                    )
                },
            )
