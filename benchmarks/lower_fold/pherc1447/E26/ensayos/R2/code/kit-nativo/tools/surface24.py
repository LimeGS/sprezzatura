"""Two winding levels from one piecewise-linear scalar field."""

import itertools

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def contour(v, origin, spacing, level):
    # Input arrays are in XYZ order. Triangulate consistently across cube faces.
    shape = np.array(v.shape)
    corners = np.array(list(itertools.product([0, 1], repeat=3)))
    inc = np.array([v.shape[1] * v.shape[2], v.shape[2], 1], dtype="i8")
    v = np.ascontiguousarray(v, dtype=float)
    if not np.isfinite(v).all():
        raise ValueError("Field must be finite")
    if (v == level).any():
        raise ValueError("Use a sub-grid level when an exact node tie occurs")
    over = v > level
    lo = np.ones(shape - 1, bool)
    hi = np.zeros_like(lo)
    for d in corners:
        m = over[tuple(slice(i, j - 1 + i) for i, j in zip(d, shape))]
        lo &= m
        hi |= m
    root = np.argwhere(hi & ~lo) @ inc
    out = []
    for perm in itertools.permutations(range(3)):
        tet = root[:, None] + np.r_[0, np.cumsum(inc[list(perm)])]
        code = (over.ravel()[tet] * np.array([1, 2, 4, 8])).sum(1)
        for s in range(1, 15):
            sel = tet[code == s]
            if not len(sel):
                continue
            a, b = ([i for i in range(4) if (s >> i) & 1 == k] for k in [1, 0])
            if len(a) > len(b):
                a, b = b, a
            if len(a) == 1:
                polys = [[(a[0], i) for i in b]]
            else:
                h, i, j, k = itertools.product(a, b)
                polys = [[h, i, j], [j, i, k]]
            for poly in polys:
                out.append(np.sort(sel[:, np.array(poly)], axis=2))
    if not out:
        raise ValueError("Missing isosurface")
    edges = np.concatenate(out)
    keys = edges[:, :, 0] * v.size + edges[:, :, 1]
    uniq, ids = np.unique(keys.ravel(), return_inverse=True)
    del out, edges
    left, right = uniq // v.size, uniq % v.size
    a, b = (
        np.column_stack(np.unravel_index(left, shape)),
        np.column_stack(np.unravel_index(right, shape)),
    )
    diff = v.ravel()[right] - v.ravel()[left]
    p = (a + (b - a) * ((level - v.ravel()[left]) / diff)[:, None]) * spacing + origin
    faces = ids.reshape(-1, 3).astype("i4")
    d = (b - a) * np.sign(diff)[:, None]
    f = p[faces]
    neg = (np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]) * d[faces[:, 0]]).sum(1) < 0
    faces[neg] = faces[neg, ::-1]
    return np.ascontiguousarray(p), np.ascontiguousarray(faces)


def topology(p, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    n = len(p)
    mat = coo_matrix((np.ones(len(e)), e.T), shape=(n, n))
    _, labs = connected_components(mat, directed=False)
    k = np.minimum(e[:, 0], e[:, 1]).astype("i8") * n + np.maximum(e[:, 0], e[:, 1])
    u, c = np.unique(k, return_counts=True)
    directed = e[:, 0].astype("i8") * n + e[:, 1]
    inconsistent = int(len(e) - len(np.unique(directed)))
    boundary = u[c == 1]
    valence = np.bincount(np.r_[boundary // n, boundary % n], minlength=n)
    sizes = np.bincount(labs)
    first = np.argsort(sizes)[::-1]
    faces = np.bincount(labs[f[:, 0]], minlength=len(p))[: len(sizes)]
    ne = np.bincount(labs[u // n], minlength=len(sizes))
    return labs, {
        "vertices": n,
        "triangles": len(f),
        "repeated_directed": inconsistent,
        "bad_boundary": int(((valence != 0) & (valence != 2)).sum()),
        "nonmanifold": int((c > 2).sum()),
        "boundary": int((c == 1).sum()),
        "components": len(first),
        "big": [(int(sizes[i]), int(sizes[i] - ne[i] + faces[i])) for i in first[:8]],
    }
