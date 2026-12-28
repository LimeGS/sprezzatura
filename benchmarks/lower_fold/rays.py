"""E20 local ray preservation on the fixed original UV domain.

Only the changed triangles can alter a ray. Before narrowing the audit,
test every original vertex and centroid against every possible endpoint
subset of these triangles, including mixtures introduced by a rollback.
Intersections of the selected rays with the rest of the mesh remain fixed.
"""

import argparse
import ctypes
import hashlib
import json
import resource
import subprocess
import time
from pathlib import Path

import numpy as np

from joint import triangles


def library(src: Path, out: Path):
    so = out / "rays.so"
    subprocess.run(
        ["g++", "-O3", "-fPIC", "-shared", "-std=c++20", str(src), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so.resolve()))
    v = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    f = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    i = ctypes.c_int64
    lib.recto_hits.argtypes = [i, v, v, i, v, i, f, v]
    lib.recto_hits.restype = ctypes.c_int
    return lib


def hits(lib, o, n, q, t):
    depth = np.empty((len(o), 2))
    if not len(t) or not len(o):
        depth[:, 0], depth[:, 1] = np.inf, -np.inf
        return depth
    if not np.isfinite(o).all() or not np.allclose(
        np.linalg.norm(n, axis=1), 1, atol=1e-8
    ):
        raise ValueError("Invalid reference segment")
    if lib.recto_hits(
        len(o),
        np.ascontiguousarray(o, float),
        np.ascontiguousarray(n, float),
        len(q),
        np.ascontiguousarray(q, float),
        len(t),
        np.ascontiguousarray(t, "i8"),
        depth,
    ):
        raise ValueError("E20 BVH failure or degenerate triangle")
    return depth


def normalize(n):
    mag = np.linalg.norm(n, axis=1)
    if not (mag > 1.0e-12).all():
        raise ValueError("Missing unit normal")
    return n / mag[:, None]


def directions(n, q, f):
    n = n.astype(float)
    bad = ~(np.linalg.norm(n, axis=1) > 1.0e-9)
    count = int(bad.sum())
    if count:
        adjacent = f[bad[f].any(1)]
        x, y, z = q[adjacent].transpose(1, 0, 2)
        normal = np.cross(y - x, z - x)
        n[bad] = 0
        for j in range(3):
            idx = adjacent[:, j]
            use = bad[idx]
            np.add.at(n, idx[use], normal[use])
        # Isolated UV vertices have no incident complete cell. Count
        # their fallback probes separately, including their intersections.
        orphan = np.linalg.norm(n, axis=1) < 1.0e-12
        n[orphan] = [0.0, 0.0, 1.0]
        return normalize(n), count, int(orphan.sum())
    return normalize(n), 0, 0


def combinations(q, p, t):
    """Every old/new choice for the active vertices of a changed face."""
    ids, local = np.unique(t, return_inverse=True)
    local = local.reshape(t.shape)
    points = np.concatenate([q[ids], p[ids]])
    moved = (q[ids] != p[ids]).any(1)[local]
    subsets = []
    for j in range(8):
        use = (j & np.array([1, 2, 4])) != 0
        valid = moved[:, use].all(1)
        subsets.append(local[valid] + len(ids) * use)
    return points, np.concatenate(subsets)


def narrow(lib, q, n, f, points, subsets):
    keep = []
    for k in range(0, len(q) + len(f), 180000):
        h = min(k + 180000, len(q) + len(f))
        v = np.arange(k, min(h, len(q)))
        t = f[max(0, k - len(q)) : max(0, h - len(q))]
        o = np.concatenate((q[v], q[t].mean(1)))
        u = np.concatenate((n[v], normalize(n[t].mean(1))))
        hit = hits(lib, o, u, points, subsets)
        mask = np.isfinite(hit[:, 0])
        if mask.any():
            keep.append((o[mask], u[mask], np.arange(k, h)[mask]))
    if not keep:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0, "i8")
    return tuple(map(np.concatenate, zip(*keep)))


def states(static, delta):
    lo = np.minimum(static[:, 0], delta[:, 0])
    hi = np.maximum(static[:, 1], delta[:, 1])
    return np.where(~np.isfinite(lo), 0, np.where(hi - lo > 1.0e-4, 2, 1))


def freeze(o, n, q, p, t):
    """All moving triangles whose swept bounding balls meet any lost segment."""
    a = q[t]
    b = p[t]
    c = (a.mean(1) + b.mean(1)) / 2
    radius = (
        np.maximum(
            np.linalg.norm(a - c[:, None], axis=2).max(1),
            np.linalg.norm(b - c[:, None], axis=2).max(1),
        )
        + 1.0e-4
    )
    bad = np.zeros(len(t), bool)
    for center, d in zip(o, n):
        v = c - center
        s = np.clip(v @ d, -12.0, 12.0)
        bad |= np.linalg.norm(v - s[:, None] * d, axis=1) <= radius
    ids = np.unique(t[bad])
    return ids[(q[ids] != p[ids]).any(1)]


def audit(lib, q, p, n, f):
    moved = (q != p).any(1)
    changed = moved[f].any(1)
    dynamic = f[changed]
    xyz, mix = combinations(q, p, dynamic)
    o, u, idx = narrow(lib, q, n, f, xyz, mix)
    print("relevant", len(o), "faces", len(dynamic), flush=True)
    static = hits(lib, o, u, q, f[~changed])
    orig = states(static, hits(lib, o, u, q, dynamic))
    report = {
        "vertices": len(q),
        "centroids": len(f),
        "changed_faces": len(dynamic),
        "vertex_probes_selected": int((idx < len(q)).sum()),
        "centroid_probes_selected": int((idx >= len(q)).sum()),
        "endpoint_combinations": len(mix),
        "rounds": [],
    }
    for _ in range(int(moved.sum()) + 1):
        now = states(static, hits(lib, o, u, p, dynamic))
        rejected = ((orig == 1) & (now != 1)) | ((orig == 0) & (now == 2))
        item = {}
        for label, group in [("vertex", idx < len(q)), ("centroid", idx >= len(q))]:
            table = np.bincount((3 * orig + now)[group], minlength=9).reshape(3, 3)
            item[label] = {
                "transitions": table.tolist(),
                "lost": int(table[1, 0] + table[1, 2]),
                "new_ambiguous": int(table[0, 2] + table[1, 2]),
            }
        report["rounds"].append(item)
        if not rejected.any():
            break
        ids = freeze(o[rejected], u[rejected], q, p, dynamic)
        if not len(ids):
            raise ValueError("Unresolved coverage loss")
        p[ids] = q[ids]
        item["restored"] = len(ids)
    else:
        raise ValueError("Rollback did not finish")
    veto = moved & (p == q).all(1)
    report["veto"] = int(veto.sum())
    report["kept"] = int(moved.sum() - veto.sum())
    return veto, report


def run(lib, refs, folder, out, k):
    start = time.monotonic()
    a = np.load(refs / f"{k}.npz")
    b = np.load(folder / f"accepted{k}.npz")
    y, x = a["row"], a["col"]
    q = np.ascontiguousarray(a["old_xyz"], float)
    p = q.copy()
    key = y.astype("i8") * 100000 + x
    expected = b["row"].astype("i8") * 100000 + b["col"]
    indices = np.searchsorted(key, expected)
    if not np.array_equal(key[indices], expected) or not np.array_equal(
        q[indices], b["old_xyz"]
    ):
        raise ValueError("Coordinate mismatch")
    p[indices] = b["new_xyz"]
    f = np.concatenate(list(triangles({"row": y, "col": x}, full_cells=True)))
    n, fallback, isolated = directions(a["normals"], q, f)
    veto, result = audit(lib, q, p, n, f)
    result.update(
        fallback=fallback,
        isolated=isolated,
        elapsed_s=time.monotonic() - start,
        peak_kib=resource.getrusage(0).ru_maxrss,
        accepted_sha256=hashlib.sha256(
            (folder / f"accepted{k}.npz").read_bytes()
        ).hexdigest(),
        table_labels=["missing", "unique", "ambiguous"],
    )
    np.savez(out / f"veto{k}.npz", row=y[veto], col=x[veto])
    (out / f"rays{k}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(k, result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "refs", "accepted", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    lib = library(args.source, args.out)
    for k in (90, 91):
        run(lib, args.refs, args.accepted, args.out, k)


if __name__ == "__main__":
    main()
