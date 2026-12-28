"""Propose common-index seams between separately extracted tiles, tracking each source face."""

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from baseline import KEYS, MID, ORIGIN, WIDTH, Tile, reciprocal, require, save, tiles


def pairs(
    data: list[Tile], starts: np.ndarray, limit: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    joins = []
    for i, a in enumerate(data):
        for j, b in enumerate(data[:i]):
            axes = np.flatnonzero(a.lo != b.lo)
            l, r = [
                np.flatnonzero((np.abs(x.p[:, axes] - MID[axes]) <= 12).all(1))
                for x in (a, b)
            ]
            u, v = reciprocal(a.p[l], b.p[r], limit)
            joins.append(np.column_stack((l[u] + starts[i], r[v] + starts[j])))
    ids = np.arange(starts[-1], dtype="i4")
    if not joins:
        return ids, np.array([], int)
    allpairs = np.concatenate(joins)
    groups, local = np.unique(allpairs.ravel(), return_inverse=True)
    u, v = local.reshape(-1, 2).T
    c = coo_matrix((np.ones(len(u)), (u, v)), shape=(len(groups), len(groups)))
    count, label = connected_components(c, directed=False)
    # Reject non-injective transitive components.
    owner = np.searchsorted(starts[1:], groups, side="right")
    x = np.sort(label.astype("i8") * len(data) + owner)
    ambig = np.unique(x[1:][np.diff(x) == 0] // len(data))
    vert = np.full(count, len(ids), int)
    np.minimum.at(vert, label, groups)
    ids[groups] = np.where(np.isin(label, ambig), groups, vert[label])
    return ids, ambig


def edge_keys(t: np.ndarray) -> np.ndarray:
    q = t.ravel().astype("i8")
    r = t[:, [1, 2, 0]].ravel().astype("i8")
    return (np.minimum(q, r) << 32) + np.maximum(q, r)


def ownership(
    data: list[Tile], starts: np.ndarray, p: np.ndarray, representative: np.ndarray
) -> list[np.ndarray]:
    keep = []
    for i, q in enumerate(data):
        center = p[representative[q.t + starts[i]]].mean(1)
        keep.append(((center >= MID) == KEYS[i]).all(1))
    return keep


def inside(x: np.ndarray, margin: float = 0.0) -> np.ndarray:
    return ((x >= ORIGIN - margin) & (x < ORIGIN + 2 * WIDTH + margin)).all(1)


def border(
    data: list[Tile], starts: np.ndarray, keep: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Every selected half-edge with a second incident face excluded by ownership is a seam candidate.
    cut = []
    natural = []
    tiles = []
    sources = []
    for i, (q, mask) in enumerate(zip(data, keep)):
        y = edge_keys(q.t)
        ids = np.argsort(y)
        u = y[ids]
        require(not np.any(u[2:] == u[:-2]), "nonmanifold source edge")
        chosen = np.repeat(mask, 3)
        match = np.flatnonzero(
            (u[1:] == u[:-1]) & (chosen[ids[1:]] != chosen[ids[:-1]])
        )
        k = np.where(chosen[ids[match]], ids[match], ids[match + 1])
        n = ids[
            (np.r_[True, u[1:] != u[:-1]] & np.r_[u[1:] != u[:-1], True])[: len(ids)]
        ]
        n = n[chosen[n]]

        def edges(z, q=q, i=i):
            return (
                np.column_stack((q.t[z // 3, z % 3], q.t[z // 3, (z + 1) % 3]))
                + starts[i]
            )

        cut.append(edges(k))
        natural.append(edges(n))
        tiles.append(np.full(len(k), i))
        sources.append(k // 3)
    return tuple(map(np.concatenate, (cut, natural, tiles, sources)))


def inspect(
    data: list[Tile],
    starts: np.ndarray,
    p: np.ndarray,
    representative: np.ndarray,
    keep: list[np.ndarray],
) -> tuple:
    cut, natural, owner, source = border(data, starts, keep)
    e = representative[cut]
    keys = (np.min(e, 1).astype("i8") << 32) + np.max(e, 1)
    ids = np.argsort(keys)
    y = keys[ids]
    match = np.flatnonzero(y[1:] == y[:-1])
    i, j = ids[match], ids[match + 1]
    valid = ((e[i] == e[j, ::-1]).all(1)) & (owner[i] != owner[j])
    valid &= (
        (np.r_[True, y[1:] != y[:-1]][match])
        & (np.r_[y[1:] != y[:-1], True][match + 1])
    )
    left, right = i[valid], j[valid]
    bad = np.ones(len(cut), bool)
    bad[left] = False
    bad[right] = False
    centers = p[cut].mean(1)
    out = {
        "cut_halfedges": len(cut),
        "paired": len(left),
        "failed": int(bad.sum()),
        "failed_core": int(inside(centers[bad]).sum()),
        "failed_near": int(inside(centers[bad], 6).sum()),
        "natural_core": int(inside(p[natural].mean(1)).sum()),
    }
    return out, cut, owner, left, right, bad, natural, source


def base(data: list[Tile]):
    starts = np.cumsum([0] + [len(t.p) for t in data], dtype="i4")
    p = np.vstack([t.p for t in data])
    representative, ambig = pairs(data, starts)
    keep = ownership(data, starts, p, representative)
    return starts, p, representative, ambig, keep


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        data = tiles(tag[:2], int(tag[2:]))
        starts, p, rep, ambig, keep = base(data)
        out, cut, owner, left, right, bad, natural, source = inspect(
            data, starts, p, rep, keep
        )
        out.update(ambiguous=len(ambig), faces=sum(int(i.sum()) for i in keep))
        save(Path(f"trial-{tag}.json"), out)
        np.savez(
            f"reject-{tag}.npz",
            p=p[cut[bad]],
            tile=owner[bad],
            face=source[bad],
            inside=inside(p[cut[bad]].mean(1)),
        )
        print(tag, out, flush=True)
