"""Patchwise least-strain UV on the exact E27 seam derivative."""

import ctypes as ct
import itertools
import resource
import sys
import time
from pathlib import Path

import numpy as np
from assembly import render
from develop import graph, metric
from local27 import BASE, digest, parent, read, require, save
from PIL import Image
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import splu, spsolve
from topology import collisions, library, pack


def basis(points):
    a, b = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    d = np.linalg.norm(a, axis=1)
    h = np.linalg.norm(np.cross(a, b), axis=1) / d
    x = np.sum(a * b, axis=1) / d
    require((d > 0).all() and (h > 0).all(), "degenerate XYZ")
    return d, h, x


def unit(z):
    return np.divide(z, abs(z), out=np.ones_like(z), where=abs(z) > 1e-14)


def solve(coords, t, adj):
    # Each face uses an orthonormal tangent chart, from its first oriented edge.
    d, h, x = basis(coords[t])
    z = x + 1j * h
    n = len(t)
    if n == 1:
        return np.array([[0, d[0], z[0]]])
    e = unit(np.stack((d, z - d, -z), axis=1)).reshape(-1)
    half = np.flatnonzero(adj >= 0)
    other = adj[half]
    transport = -e[other] / e[half]
    weight = sparse.coo_matrix(
        (transport, (half // 3, other // 3)), shape=(n, n)
    ).tocsc()
    # Complex connection Laplacian. Unit source at one face fixes the gauge.
    seed = n // 2
    diag = np.bincount(half // 3, minlength=n) + 1.0e-7
    diag[seed] += 1
    fixed = np.zeros(n, complex)
    fixed[seed] = 1
    rot = unit(
        spsolve(
            sparse.diags(diag, format="csc") - weight, fixed, permc_spec="MMD_AT_PLUS_A"
        )
    )
    _, tri = np.unique(t, return_inverse=True)
    tri = tri.reshape(-1, 3)
    rows = np.repeat(np.arange(n), 3)
    gx = np.stack((-1 / d, 1 / d, np.zeros(n)), axis=1)
    gy = np.stack(((x / d - 1) / h, -x / (d * h), 1 / h), axis=1)

    def gradient(data):
        return sparse.coo_matrix((data.ravel(), (rows, tri.ravel()))).tocsr()[:, 1:]

    g0, g1 = gradient(gx), gradient(gy)
    w = d * h
    m0, m1 = g0.T.multiply(w).tocsc(), g1.T.multiply(w).tocsc()
    solver = splu(
        (m0 @ g0 + m1 @ g1).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0
    )
    for _ in range(6):
        q = m0 @ rot + 1j * (m1 @ rot)
        uv = solver.solve(q.real) + 1j * solver.solve(q.imag)
        rot = unit(g0 @ uv - 1j * (g1 @ uv))
    # Orient the fit toward the global Z axis when the Z projection is nontrivial.
    sites = np.r_[0.0, uv][tri]
    height = coords[t, 2]
    dots = np.sum((height - height.mean(1, keepdims=True)) * sites.conj())
    return sites * (1j * unit(np.array(dots)))


def targets(points, t, adj, side):
    bins = np.floor(points[t].mean(1) / side).astype(int)
    key = (bins[:, 0] * 65536 + bins[:, 1]) * 65536 + bins[:, 2]
    links = adj.copy()
    j = np.flatnonzero(links >= 0)
    links[j[key[j // 3] != key[links[j] // 3]]] = -1
    j = np.flatnonzero(links >= 0)
    g = sparse.coo_matrix(
        (np.ones(len(j), "u1"), (j // 3, links[j] // 3)), shape=(len(t), len(t))
    ).tocsr()
    k, label = csgraph.connected_components(g, directed=False)
    del g, j
    order = np.argsort(label, kind="stable")
    rev = np.empty(len(label), int)
    rev[order] = np.arange(len(label))
    splits = np.r_[0, np.bincount(label).cumsum()]
    uv = np.empty((len(t), 3), complex)
    links = links.reshape(-1, 3)
    print("patches", k, "largest", np.diff(splits).max(), flush=True)
    for i, (a, b) in enumerate(itertools.pairwise(splits)):
        group = order[a:b]
        local = links[group].ravel()
        ok = local >= 0
        nb = local[ok]
        local[ok] = (rev[nb // 3] - a) * 3 + nb % 3
        require((local[ok] >= 0).all() and (local[ok] < (b - a) * 3).all(), "adjacency")
        uv[group] = solve(points, t[group], local)
        if i % 100 == 0:
            print("fitted", i, b, flush=True)
    return uv, label


def invalid(p, t, uv):
    d, h, x = basis(p[t])
    a = (uv[:, 1] - uv[:, 0]) / d
    b = (uv[:, 2] - uv[:, 0] - a * x) / h
    u, v = abs(a - 1j * b), abs(a + 1j * b)
    err = np.maximum(abs(0.5 * (u + v) - 1), abs(0.5 * (u - v) - 1))
    return (u <= v) | (err > 0.25) | (~np.isfinite(err)), (u <= v).sum()


def fallback(p, t, adj, mask):
    fn = ct.CDLL(str(BASE / "develop_kernel.so")).develop
    fn.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 6
    faces = t[mask]
    count = len(faces)
    remap = np.full(len(t), -1, "i4")
    remap[mask] = np.arange(count)
    neighbors = adj.reshape(-1, 3)[mask].copy()
    nb = neighbors.copy()
    active = (nb >= 0) & mask[nb // 3]
    neighbors[active] = 3 * remap[nb[active] // 3] + nb[active] % 3
    neighbors[~active] = -1
    out = np.empty((count, 3, 2))
    labels = np.empty(count, "i4")
    seeds = np.arange(count, dtype="i4")
    arrays = (p, faces, neighbors, seeds, out, labels)
    require(
        p.dtype == np.float64
        and t.dtype == np.int32
        and neighbors.dtype == np.int32
        and all(a.flags.c_contiguous for a in arrays),
        "native args",
    )
    k = fn(count, len(p), *[a.ctypes.data for a in arrays])
    require(k > 0 and labels.min() == 0 and labels.max() == k - 1, ("fallback", k))
    return out, labels


def components(n, links, bad):
    ids = np.arange(n, dtype="i4")
    labels = np.full(n, -1, "i4")
    lib = library()
    links = np.ascontiguousarray(links, dtype="i4")
    bad = np.ascontiguousarray(bad, dtype="i4")
    k = lib.grow(
        n,
        len(links),
        links.ctypes.data,
        len(bad),
        bad.ctypes.data,
        ids.ctypes.data,
        labels.ctypes.data,
    )
    require(labels.min() == 0 and labels.max() == k - 1, "split")
    return labels


def refine(p, t, twins, side=96):
    rep, adj, pairs = graph(p, t, twins)
    uv, initial = targets(p, rep, adj, side)
    mask, inv = invalid(p, t, uv)
    result = {
        "patches": int(initial.max() + 1),
        "fallback_faces": int(mask.sum()),
        "initial_inversions": int(inv),
    }
    tri = np.stack([uv.real, uv.imag], axis=2)
    del uv
    if mask.any():
        local, labs = fallback(p, rep, adj, mask)
        tri[mask] = local
        initial[mask] = labs + initial.max() + 1
    i = np.flatnonzero(adj > np.arange(len(adj)))
    links = np.stack((i // 3, adj[i] // 3), axis=1)
    links = links[initial[links[:, 0]] == initial[links[:, 1]]]
    labels = components(len(t), links, [])
    offsets, _ = pack(tri, labels)
    bad = collisions(tri + offsets[labels, None, :] + 0.5)
    result["initial_conflicts"] = len(bad)
    if len(bad):
        labels = components(len(t), links, bad)
    offset, size = pack(tri, labels)
    packed = tri + offset[labels, None, :] + 0.5
    require(not len(collisions(packed)), "final collision")
    cut = labels[i // 3] != labels[adj[i] // 3]
    same = labels[pairs[:, 0] // 3] == labels[pairs[:, 1] // 3]
    origin = packed.reshape(-1, 2)
    ext = packed[:, [1, 2, 0]].reshape(-1, 2)
    require(
        np.array_equal(origin[i[~cut]], ext[adj[i[~cut]]])
        and np.array_equal(ext[i[~cut]], origin[adj[i[~cut]]]),
        "within chart gap",
    )
    length = np.linalg.norm(origin[pairs] - ext[pairs], axis=2)
    result.update(
        charts=int(labels.max() + 1),
        edges=len(i),
        cuts=int(cut.sum()),
        twin_joined=int(same.sum()),
        twin_total=len(same),
        twin_length_difference_p95_px=float(
            np.percentile(abs(length[:, 0] - length[:, 1]), 95)
        )
        if len(pairs)
        else None,
        wh=size.tolist(),
        conflicts=0,
    )
    return packed, labels, size, result


def image(src, key, p, t, packed, size):
    starts = src["tile_vertex_offsets"]
    owner = src["source_tile"]
    names = read(BASE / "costuras" / f"stitch-{key}.json")["blocks"]
    parts = []
    for i, name in enumerate(names):
        root = parent(tuple(map(int, name.split("_")[1:])), key[:2])
        parts.append(
            (
                i,
                root,
                p[starts[i] : starts[i + 1]],
                t[owner == i] - starts[i],
                None,
                None,
                None,
            )
        )
    require(np.all(owner[1:] >= owner[:-1]), "owner order")
    return render(parts, packed, size)


def run(key):
    started = time.monotonic()
    dest = Path(key)
    dest.mkdir(exist_ok=False)
    folder = BASE / "ensemble" / key
    path = folder / "mesh.npz"
    sha = digest(path)
    require(sha == read(folder / "report.json")["outputs"]["mesh.npz"], "source SHA")
    z = np.load(path)
    p, t = z["xyz_vox"], z["tri"]
    packed, labels, size, result = refine(p, t, z["twin_vertices"])
    result.update(
        source_sha256=sha,
        before=metric(p, t, z["uv_px"]),
        after=metric(p, t, packed),
        faces=len(t),
        fit_seconds=time.monotonic() - started,
    )
    print(key, result, flush=True)
    save(dest / "fit.json", result)
    np.savez_compressed(dest / "metric.npz", uv_px=packed, labels=labels)
    out, hits, missed, delta = image(z, key, p, t, packed, size)
    Image.fromarray(out).save(dest / "CT0.png")
    record = read(BASE / "intrinsic" / key / "report.json")
    result.update(
        samples=hits,
        occupied=int((out[:, :, 1] > 0).sum()),
        unsampled_faces=missed,
        ct_error=delta,
        meets_goal=bool(
            result["cuts"] / result["edges"] < 0.1
            and result["charts"] < 0.5 * record["charts"]
            and result["after"]["area_rms"] < 0.5 * result["before"]["area_rms"]
        ),
        wall_s=time.monotonic() - started,
        rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        outputs={f.name: digest(f) for f in dest.iterdir()},
    )
    save(dest / "report.json", result)
    print("verified", result, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
