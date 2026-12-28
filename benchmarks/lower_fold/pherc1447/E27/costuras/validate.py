"""Replay a face selection and check its seams independently of the ownership decisions."""

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from baseline import (
    KEYS,
    ORIGIN,
    WIDTH,
    closest,
    compile_kernel,
    geom,
    intersect,
    read,
    require,
    save,
    tiles,
)
from fusion import edge_keys, inside


def replay(data, tag):
    name = "stitch-" + tag
    d = read(Path(name + ".json"))
    z = dict(np.load(name + ".npz"))
    require(d["inputs"] == [a.sha for a in data], "source SHA")
    starts = z["starts"]
    require(
        np.array_equal(starts, np.cumsum([0] + [len(a.p) for a in data])),
        "vertex indices",
    )
    require(
        np.array_equal(z["face_starts"], np.cumsum([0] + [len(a.t) for a in data])),
        "face indices",
    )
    p0 = np.vstack([a.p for a in data])
    p = p0.copy()
    p[z["indices"]] = z["xyz_vox"]
    masks = np.split(z["keep"], z["face_starts"][1:-1])
    f = np.vstack(
        [a.t[sel] + starts[i] for i, (a, sel) in enumerate(zip(data, masks))]
    ).astype("i4")
    owner = np.repeat(np.arange(len(data)), [sel.sum() for sel in masks])
    require(len(f) == d["triangles"] and np.isin(z["indices"], f).all(), "selection")
    return d, z, p0, p, f, owner, masks


def open_edges(t):
    key = edge_keys(t)
    y = np.argsort(key)
    k = key[y]
    require(not (k[2:] == k[:-2]).any(), "more than two faces on an edge")
    i = y[(np.r_[True, k[:-1] != k[1:]] & np.r_[k[:-1] != k[1:], True])[: len(y)]]
    return np.stack((t[i // 3, i % 3], t[i // 3, (i + 1) % 3]), axis=1)


def keys(a):
    return (a[:, 0].astype("i8") << 32) + a[:, 1]


def bounds(q, edge):
    x = q[edge]
    return ((x.max(1) >= ORIGIN) & (x.min(1) < ORIGIN + 2 * WIDTH)).all(1)


def border_audit(data, z, p0, p, f):
    # Re-enumerate true open edges after all guards and clipping. Include every edge
    # whose bounding box touches the core. Classification does not rely on centroids.
    original = np.vstack([open_edges(q.t) + z["starts"][i] for i, q in enumerate(data)])
    out = open_edges(f)
    twins = z["twin_edges"]
    pair = twins.reshape(-1, 2)
    require(np.unique(keys(pair)).size == len(pair), "duplicate twin")
    require(np.isin(keys(pair), keys(out)).all(), "twin not on boundary")
    require(np.array_equal(p[twins[:, 0]], p[twins[:, 1, ::-1]]), "seam gap")
    require((z["twin_tiles"][:, 0] != z["twin_tiles"][:, 1]).all(), "same tile seam")
    out = out[bounds(p, out)]
    inherited = np.isin(keys(out), keys(original))
    aligned = np.isin(keys(out), keys(pair))
    require(not (inherited & aligned).any(), "inherited edge claimed as cut")
    # Detect broken pre-existing coincident boundaries. Do not identify their indices.
    old = out[inherited]

    def missing(x):
        _, idx = np.unique(x[old].reshape(-1, 3), axis=0, return_inverse=True)
        e = idx.reshape(-1, 2)
        return ~np.isin(keys(e), keys(e[:, ::-1]))

    oldbad = missing(p0)
    current = missing(p)
    return {
        "unpaired_new": int((~inherited & ~aligned).sum()),
        "inherited": len(old),
        "inherited_unpaired_before": int(oldbad.sum()),
        "inherited_unpaired_after": int(current.sum()),
        "inherited_broken": int((~oldbad & current).sum()),
        "matched_cut": int(aligned.sum()),
    }


def summary(x):
    return {
        "n": len(x),
        "p95": float(np.percentile(x, 95)) if len(x) else None,
        "maximum": float(x.max()) if len(x) else None,
    }


def interface(data, z, p0, p):
    e = z["twin_edges"]
    tile = z["twin_tiles"]
    face = z["twin_faces"]
    tri = np.empty((len(e), 2, 3), "i4")
    for i, q in enumerate(data):
        idx = tile == i
        tri[idx] = q.t[face[idx]] + z["starts"][i]
    require(
        all(((tri == e[:, :, None, i]).any(2)).all() for i in (0, 1)), "face incidence"
    )
    ok = inside(p[e[:, 0]].mean(1))
    n = geom(p, tri.reshape(-1, 3))[2].reshape(-1, 2, 3)
    angle = np.degrees(np.arccos(np.clip((n[:, 0] * n[:, 1]).sum(1), -1, 1)))
    dist = np.linalg.norm(p0[e[:, 0]] - p0[e[:, 1, ::-1]], axis=2)
    d = np.sort(tile, axis=1)
    stats = []
    for i, j in np.unique(d[ok], axis=0):
        k = (d[:, 0] == i) & (d[:, 1] == j) & ok
        axes = np.flatnonzero(np.array(KEYS[i]) != np.array(KEYS[j]))
        stats.append(
            {
                "tiles": [int(i), int(j)],
                "axes": "".join("XYZ"[a] for a in axes),
                "edges": int(k.sum()),
                "normal_deg": summary(angle[k]),
                "gap_before": summary(dist[k].ravel()),
                "gap_after_vox": 0,
            }
        )
    return stats


def area_audit(data, z, p0, p, f, masks):
    # Coverage from all independently owned source centroids, without counting halos twice.
    total = lost = 0.0
    query = []
    weights = []
    moved = np.zeros(len(p), bool)
    moved[z["indices"]] = True
    for i, (q, mask) in enumerate(zip(data, masks)):
        if not len(q.t):
            continue
        c, area, _ = geom(q.p, q.t)
        owned = ((c >= q.lo) & (c < q.hi)).all(1)
        total += area[owned].sum()
        test = owned & (~mask | moved[q.t + z["starts"][i]].any(1))
        query.append(c[test])
        weights.append(area[test])
    query = np.vstack(query)
    weights = np.concatenate(weights)
    dist, _ = closest(p, f, query)
    lost = weights[dist > 2].sum()
    c0, a0, n0 = geom(p0, f)
    _c1, a1, n1 = geom(p, f)
    valid = inside(c0)
    shift = np.linalg.norm(p[z["indices"]] - p0[z["indices"]], axis=1)
    return {
        "owned_source_area_mm2": float(total * 8.64**2 / 1e6),
        "lost_over_2vox_mm2": float(lost * 8.64**2 / 1e6),
        "p95_max_nontrivial_vox": summary(dist),
        "selected_area_before_mm2": float(a0[valid].sum() * 8.64**2 / 1e6),
        "selected_area_after_mm2": float(a1[valid].sum() * 8.64**2 / 1e6),
        "flipped": int(((n0 * n1).sum(1) <= 0).sum()),
        "vertex_shift_vox": summary(shift),
    }


def crosses(lib, p, f, owner):
    ij, x = intersect(lib, p, f, p, f)
    a, b = ij.T
    keep = (a < b) & ~(f[a, :, None] == f[b, None, :]).any((1, 2))
    return ij[keep], x[keep], (owner[a] != owner[b])[keep]


def geom_audit(lib, z, p0, p, f, owner):
    before, _, _ = crosses(lib, p0, f, owner)
    after, x, seam = crosses(lib, p, f, owner)
    new = ~np.isin(keys(after), keys(before))
    return {
        "selected_before": len(before),
        "after": len(after),
        "after_core": int(inside(x).sum()),
        "new": int(new.sum()),
        "different_tiles": int(seam.sum()),
        "new_core": int((new & inside(x)).sum()),
        "new_points": x[new].tolist(),
    }


def audit(lib, tag):
    start = time.monotonic()
    data = tiles(tag[:2], int(tag[2:]))
    _d, z, p0, p, f, owner, masks = replay(data, tag)
    report = {
        "border": border_audit(data, z, p0, p, f),
        "interfaces": interface(data, z, p0, p),
        "area": area_audit(data, z, p0, p, f, masks),
        "crossings": geom_audit(lib, z, p0, p, f, owner),
        "seconds": time.monotonic() - start,
    }
    save(Path(f"audit-{tag}.json"), report)
    print(tag, {k: v for k, v in report.items() if k != "interfaces"}, flush=True)
    return p, f


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        lib = compile_kernel(Path(tmp))
        for group in sys.argv[1:]:
            a, b = [audit(lib, group + n) for n in ("90", "91")]
            pair, x = intersect(lib, *a, *b)
            result = {"pairs": len(pair), "core": int(inside(x).sum())}
            save(Path(f"between-{group}.json"), result)
            print(group, result, flush=True)
