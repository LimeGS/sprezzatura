"""Route a common ownership seam along verified source edges. No new triangles."""

import itertools
import sys
from pathlib import Path

import numpy as np

from baseline import KEYS, MID, Tile, require, save, tiles
from fusion import base, edge_keys, inside, inspect

SHIFT = np.array([0] + [s * i / 2 for i in range(1, 17) for s in (1, -1)])


def prepare(data: list[Tile], starts: np.ndarray, p: np.ndarray, rep: np.ndarray):
    rows = []
    for i, (q, k) in enumerate(zip(data, KEYS)):
        t = q.t + starts[i]
        center = p[rep[t]].mean(1) - MID
        y = edge_keys(q.t)
        ids = np.argsort(y)
        u = y[ids]
        match = np.flatnonzero(u[1:] == u[:-1])
        a, b = ids[match], ids[match + 1]
        c, d = center[a // 3], center[b // 3]
        v = np.where(np.array(k), np.maximum(c, d) >= -8, np.minimum(c, d) < 8).all(
            1
        ) & ((np.minimum(c, d) < 8) & (np.maximum(c, d) >= -8)).any(1)
        z = a[v]
        e = np.column_stack((t[z // 3, z % 3], t[z // 3, (z + 1) % 3]))
        use = inside(p[e].mean(1), 6)
        e = rep[e[use]]
        rows.append((c[v][use], d[v][use], e, np.tile(k, (len(e), 1))))
    return tuple(map(np.concatenate, zip(*rows)))


def bad_edges(e: np.ndarray) -> int:
    key = (np.min(e, 1).astype("i8") << 32) + np.max(e, 1)
    ids = np.argsort(key)
    y = key[ids]
    match = np.flatnonzero(y[1:] == y[:-1])
    valid = (e[ids[match]] == e[ids[match + 1], ::-1]).all(1)
    valid &= (
        (np.r_[True, y[1:] != y[:-1]][match])
        & (np.r_[y[1:] != y[:-1], True][match + 1])
    )
    return int(len(y) - 2 * valid.sum())


def check(
    a: np.ndarray, b: np.ndarray, e: np.ndarray, k: np.ndarray, shift: np.ndarray
):
    m = ((a >= shift) == k).all(1)
    n = ((b >= shift) == k).all(1)
    return bad_edges(np.vstack((e[m & ~n], e[n & ~m, ::-1])))


def grid(graph):
    a, b, e, k = graph
    results = []
    for i in range(3):
        other = [j for j in range(3) if j != i]
        keep = (
            (np.minimum(np.abs(a[:, other]), np.abs(b[:, other])) > 10)
            & ((a[:, other] >= 0) == k[:, other])
            & ((b[:, other] >= 0) == k[:, other])
        ).all(1)
        x, y, u, v = a[keep, i], b[keep, i], e[keep], k[keep, i]
        counts = []
        for s in SHIFT:
            m = (x >= s) == v
            n = (y >= s) == v
            counts.append(bad_edges(np.vstack((u[m & ~n], u[n & ~m, ::-1]))))
        results.append(counts)
    return np.array(results)


def search(tags: list[str]):
    grids = []
    graphs = []
    for tag in tags:
        data = tiles(tag[:2], int(tag[2:]))
        starts, p, rep, _ambig, keep = base(data)
        graph = prepare(data, starts, p, rep)
        graph_zero = check(*graph, np.zeros(3))
        require(
            graph_zero == inspect(data, starts, p, rep, keep)[0]["failed_near"],
            "routing score",
        )
        counts = grid(graph)
        print(tag, graph_zero, counts, flush=True)
        grids.append(counts)
        graphs.append(graph)
    total = np.sum(grids, axis=0)
    options = [SHIFT[score == score.min()] for score in total]
    print("options", options, flush=True)
    candidates = sorted(
        itertools.product(*options), key=lambda w: sum(abs(x) for x in w)
    )
    trials = []
    for shift in candidates[:100]:
        scores = [check(*q, np.array(shift)) for q in graphs]
        trials.append({"shift": shift, "bad": scores})
        if not sum(scores):
            break
    save(
        Path("route.json"),
        {
            "tags": tags,
            "grid": SHIFT.tolist(),
            "bad": np.array(grids).tolist(),
            "trials": trials,
        },
    )
    print(trials[:8], flush=True)


if __name__ == "__main__":
    search(sys.argv[1:])
