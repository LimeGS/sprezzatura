"""Lift UV edges through OBJ adjacency. Keep coincident sheets distinct. Diagnostic only."""

import tempfile
from pathlib import Path

import numpy as np

from campaign import require, save
from metrics import compile_kernel, geom, intersect, mesh
from overlap import b, root

src = root.parent / "merged/pilot" / b / "CD" / b


def neighbors(f):
    edges = np.sort(f[:, [1, 2, 2, 0, 0, 1]].reshape(-1, 2), 1)
    order = np.lexsort(edges.T)
    i = np.flatnonzero((edges[order][1:] == edges[order][:-1]).all(1))
    require((np.diff(i) > 1).all(), "nonmanifold OBJ")
    adj = np.full(len(edges), -1, dtype="i4")
    adj[order[i]] = order[i + 1] // 3
    adj[order[i + 1]] = order[i] // 3
    return adj.reshape(-1, 3)


def walk(start, p, q, matrix, adj):
    """Trace straight segments in UV through successive faces. No XYZ jump test."""
    target = np.full(len(p), -1, "i4")
    current = start.copy()
    ids = np.arange(len(p))
    progress = np.zeros(len(p))
    for _ in range(128):
        if not len(ids):
            break
        face = current[ids]
        coeff = matrix[face]
        u = np.einsum("ijk,ik->ij", coeff, p[ids])
        v = np.einsum("ijk,ik->ij", coeff, q[ids])
        done = v.min(1) >= -1e-9
        target[ids[done]] = face[done]
        if done.all():
            break
        sub = ids[~done]
        u, v = u[~done], v[~done]
        crossing = np.full_like(v, np.inf)
        np.divide(u, u - v, out=crossing, where=(v < -1.0e-9) & (u - v > 1.0e-12))
        col = crossing.argmin(1)
        tau = crossing.min(1)
        dest = adj[current[sub], col]
        ok = (
            (dest >= 0)
            & (tau > progress[sub] - 1e-10)
            & (tau < 1)
            & (np.sort(crossing, 1)[:, 1] > tau + 1e-10)
        )
        ids = sub[ok]
        progress[ids] = tau[ok]
        current[ids] = dest[ok]
    return target


def lift(n):
    z = np.load(root / f"layers-CD{n}.npz")
    offsets = z["offsets"]
    faces = z["source_face"]
    tri = z["tri"]
    uv = z["uv_um"]
    uv = (uv - uv.min(0)) / 8.64
    xyz = z["sample_xyz_vox"]
    w = int(z["shape_yx"][1])
    y, x = np.nonzero(np.load(src / f"turn_-0{n}" / "owned.npy"))
    a = y * w + x
    flat = np.vstack(
        (np.stack((a, a + 1, a + w), 1), np.stack((a + w + 1, a + w, a + 1), 1))
    )
    adj = neighbors(tri)
    matrix = np.linalg.inv(
        np.concatenate((uv[tri], np.ones((len(tri), 3, 1))), 2).transpose(0, 2, 1)
    )
    counts = np.diff(offsets)
    require((counts[flat] > 0).all(), "missing OBJ samples")
    selected = []
    parents = []
    for lo in range(0, len(flat), 40000):
        block = flat[lo : lo + 40000]
        count = counts[block[:, 0]]
        ids = np.repeat(np.arange(len(block)), count)
        first = (
            offsets[block[ids, 0]]
            + np.arange(len(ids))
            - np.repeat(count.cumsum() - count, count)
        )
        pixels = block[ids]
        plane = np.stack([pixels % w, pixels // w, np.ones_like(pixels)], 2).astype(
            float
        )
        layers = [first]
        for j in (1, 2, 0):
            q = plane[:, j]
            p = plane[:, j - 1]
            prev = faces[layers[-1]]
            end = walk(prev, p, q, matrix, adj)
            match = np.full(len(end), -1)
            for k in range(int(counts.max())):
                valid = np.flatnonzero(counts[pixels[:, j]] > k)
                index = offsets[pixels[valid, j]] + k
                equal = faces[index] == end[valid]
                match[valid[equal]] = index[equal]
            ok = match >= 0
            valid = np.flatnonzero(ok)
            ok[valid] &= (
                walk(end[valid], q[valid], p[valid], matrix, adj) == prev[valid]
            )
            if j == 0:
                ok &= match == layers[0]
            ids = ids[ok]
            pixels = pixels[ok]
            plane = plane[ok]
            layers = [raw[ok] for raw in layers] + [match[ok]]
        parents.append(lo + ids)
        selected.append(np.stack(layers[:3], 1))
    parent = np.concatenate(parents)
    raw = np.vstack(selected)
    count = np.bincount(parent, minlength=len(flat))
    used, inv = np.unique(raw.ravel(), return_inverse=True)
    p = xyz[used]
    t = inv.reshape(-1, 3).astype("i4")
    require(
        np.array_equal(
            np.searchsorted(offsets, used[t], side="right") - 1, flat[parent]
        ),
        "UV mapping",
    )
    newarea = geom(p, t)[1]
    edges = np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    incidence = np.unique(edges, axis=0, return_counts=True)[1]
    result = {
        "source": len(flat),
        "output": len(t),
        "unused": int((count == 0).sum()),
        "multiple": int((count > 1).sum()),
        "max_layers": int(count.max()),
        "max_edge": float(
            np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1).max()
        ),
        "area_mm2": float(newarea.sum() * 8.64**2 / 1e6),
        "nonmanifold": int((incidence > 2).sum()),
        "boundary_edges": int((incidence == 1).sum()),
    }
    if n == 90:
        bad = np.load(root / "bridges-CD.npz")["ids"][:, 0]
        result.update(
            missing_bad_pairs=int((count[bad] == 0).sum()),
            missing_bad_faces=int((count[np.unique(bad)] == 0).sum()),
        )
    np.savez_compressed(
        root / f"lift-{n}.npz",
        xyz_vox=p,
        tri=t,
        ct=z["ct"][used],
        source_sample=used,
        source_grid_triangle=parent,
    )
    return p, t, result


def main():
    with tempfile.TemporaryDirectory() as temp:
        lib = compile_kernel(Path(temp))
        allmesh = []
        result = {}
        for n in (90, 91):
            p, t, r = lift(n)
            allmesh.extend((p, t))
            ids, _ = intersect(lib, p, t, p, t)
            i, j = ids[ids[:, 0] < ids[:, 1]].T
            r["self"] = int((~(t[i, :, None] == t[j, None, :]).any((1, 2))).sum())
            result[str(n)] = r
            print(n, r, flush=True)
        result["lift90_vs_original91"] = len(
            intersect(lib, *allmesh[:2], *mesh(src, 91)[:2])[0]
        )
        result["lift90_vs_lift91"] = len(intersect(lib, *allmesh)[0])
        save(root / "lift.json", result)
        print(result, flush=True)


if __name__ == "__main__":
    main()
