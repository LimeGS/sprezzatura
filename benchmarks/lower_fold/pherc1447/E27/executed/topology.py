"""Charts on frozen OBJ connectivity. The CT raster never defines an edge."""

import ctypes as C
from pathlib import Path

import numpy as np

from local27 import BASE, require

PITCH = 8.64


def load_obj(path: Path):
    lines = path.read_bytes().splitlines()

    def numbers(prefix, cols):
        return np.fromstring(
            b" ".join(row[len(prefix) :] for row in lines if row.startswith(prefix)),
            sep=" ",
        ).reshape(-1, cols)

    p = numbers(b"v ", 3)
    normals = numbers(b"vn ", 3)
    uv = numbers(b"vt ", 2)
    f = (
        np.fromstring(
            b" ".join(row[2:] for row in lines if row.startswith(b"f ")).replace(
                b"/", b" "
            ),
            sep=" ",
            dtype="i4",
        ).reshape(-1, 3, 3)
        - 1
    )
    require(
        len(normals) == len(p)
        and np.isfinite(p).all()
        and np.isfinite(uv).all()
        and np.isfinite(normals).all(),
        "OBJ arrays",
    )
    require(
        f.min() >= 0
        and f[:, :, 0].max() < len(p)
        and f[:, :, 1].max() < len(uv)
        and np.array_equal(f[:, :, 0], f[:, :, 2]),
        "OBJ indices",
    )
    return p, f[:, :, 0].copy(), normals, uv, f[:, :, 1].copy()


def library():
    lib = C.CDLL(str(BASE / "charts27.so"))
    i, p = C.c_int, C.c_void_p
    lib.collisions.argtypes = [i, p, i, p]
    lib.grow.argtypes = [i, i, p, i, p, p, p]
    return lib


def collisions(tri):
    tri = np.ascontiguousarray(tri, dtype="f8")
    require(
        tri.shape == (len(tri), 3, 2) and np.max(np.abs(tri)) < 1e8, "triangle domain"
    )
    cap = max(16, len(tri))
    lib = library()
    while True:
        out = np.empty((cap, 2), "i4")
        m = lib.collisions(len(tri), tri.ctypes.data, cap, out.ctypes.data)
        require(0 <= m <= 30000000, ("UV degenerate or capacity exceeded", m))
        if m <= cap:
            return out[:m].copy()
        cap = m


def dual(t):
    directed = t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges = np.sort(directed, axis=1)
    key = (edges[:, 0].astype(np.int64) << 32) + edges[:, 1]
    order = np.argsort(key, kind="stable")
    same = np.diff(key[order]) == 0
    require(not np.any(same[:-1] & same[1:]), "nonmanifold edge")
    i = np.flatnonzero(same)
    pair = np.stack((order[i], order[i + 1]), axis=1)
    require(
        np.array_equal(directed[pair[:, 0]], directed[pair[:, 1], ::-1]),
        "inconsistent half-edges",
    )
    return (pair // 3).astype("i4"), edges[pair[:, 0]]


def split(t, p, tri, bad):
    adj, edge = dual(t)
    n = len(t)
    costs = np.linalg.norm(p[edge[:, 0]] - p[edge[:, 1]], axis=1)
    lib = library()

    def grow(avoid, order):
        order = np.ascontiguousarray(order, dtype="i4")
        labels = np.empty(n, "i4")
        count = lib.grow(
            n,
            len(adj),
            adj.ctypes.data,
            len(avoid),
            avoid.ctypes.data,
            order.ctypes.data,
            labels.ctypes.data,
        )
        require(labels.min() == 0 and count == labels.max() + 1, "unassigned")
        return count, labels

    ids = np.arange(n, dtype="i4")
    components, base = grow(bad[:0], ids)
    if len(bad):
        center = tri.mean(1)
        orders = [ids, ids[::-1]]
        for axis in (0, 1):
            ix = np.argsort(center[:, axis], kind="stable")
            orders.extend([ix, ix[::-1]])
        best = None
        for order in orders:
            k, c = grow(bad, order)
            cut = c[adj[:, 0]] != c[adj[:, 1]]
            score = (float(costs[cut].sum()), k)
            if best is None or score < best[0]:
                best = (score, c, cut)
        (length, k), labels, cut = best
    else:
        k, labels, cut, length = components, base, np.zeros(len(adj), bool), 0.0
    require((labels[bad[:, 0]] != labels[bad[:, 1]]).all(), "unresolved UV conflict")
    links = np.column_stack((edge[cut], adj[cut]))
    return (
        labels,
        links,
        {
            "components": components,
            "charts": k,
            "cut_edges": len(links),
            "cut_um": length,
            "total_inner_um": float(costs.sum()),
            "open_edges": 3 * n - 2 * len(adj),
        },
    )


def pack(tri, label):
    # One native texel is always one unit. Preserve the original pixel phase.
    k = int(label.max()) + 1
    lo = np.full((k, 2), np.inf)
    hi = -lo.copy()
    np.minimum.at(lo, label, tri.min(1))
    np.maximum.at(hi, label, tri.max(1))
    origin = np.floor(lo).astype("i4")
    dims = np.ceil(hi).astype("i4") - origin + 1
    limit = max(
        int(dims[:, 0].max() + 4),
        int(np.ceil(np.sqrt(np.prod(dims + 4, axis=1).sum()))),
    )
    offset = np.zeros_like(origin)
    x = y = 2
    bottom = width = 0
    for i in np.argsort(-dims[:, 1], kind="stable"):
        w, h = map(int, dims[i])
        if x > 2 and x + w + 2 > limit:
            y = bottom + 4
            x = 2
        offset[i] = [x, y] - origin[i]
        x += w + 4
        bottom = max(bottom, y + h)
        width = max(width, x - 2)
    return offset, np.array([width, bottom + 2], dtype="i4")


def texcoords(t, uv, labels, offset, size):
    key = labels.astype("i8")[:, None] * len(uv) + t
    entries, idx = np.unique(key, return_inverse=True)
    pix = uv[entries % len(uv)] + offset[entries // len(uv)]
    require((pix >= 1).all() and (pix <= size - 2).all(), "gutter")
    return (pix + 0.5) / size, idx.astype("i4").reshape(t.shape)


def export(out, p, t, normal, vt, ft):
    path = out / "atlas.obj"
    (out / "atlas.mtl").write_text("newmtl CT0\nKd 1 1 1\nmap_Kd material.png\n")
    with path.open("w") as f:
        f.write(
            "# XYZ in micrometres, vt normalized to pixel centres\nmtllib atlas.mtl\n"
        )
        for a, fmt in [
            (p, "v %.17g %.17g %.17g"),
            (normal, "vn %.17g %.17g %.17g"),
            (vt, "vt %.17g %.17g"),
        ]:
            np.savetxt(f, a, fmt=fmt)
        f.write("usemtl CT0\n")
        np.savetxt(
            f,
            np.stack([t, ft, t], axis=-1).reshape(-1, 9) + 1,
            fmt="f %d/%d/%d %d/%d/%d %d/%d/%d",
        )
    q, u, v, w, r = load_obj(path)
    for a, b in zip((p, t, normal, vt, ft), (q, u, v, w, r)):
        require(np.array_equal(a, b), "round-trip OBJ")
    require(not len(collisions(w[r] * 1024)), "packed OBJ overlap")
    return w[r]
