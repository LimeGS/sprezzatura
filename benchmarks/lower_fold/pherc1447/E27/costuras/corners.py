"""Check oriented edge incidence and vertex links under virtual twin adjacency."""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from baseline import require, save, tiles
from fusion import inside
from validate import open_edges, replay


def valid_link(edges):
    # Link of an internal point must be a single cycle. A boundary point has a single path.
    adj = defaultdict(set)
    for i, j in edges:
        if i == j or j in adj[i]:
            return False
        adj[i].add(j)
        adj[j].add(i)
    degree = Counter(map(len, adj.values()))
    if not adj or set(degree) - {1, 2} or degree[1] not in (0, 2):
        return False
    stack = [next(iter(adj))]
    seen = set()
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        stack.extend(adj[x] - seen)
    return len(seen) == len(adj)


def check(p, t, starts, twins):
    nodes, ids = np.unique(twins.ravel(), return_inverse=True)
    ids = ids.reshape(-1, 2, 2)
    i = ids[:, 0].ravel()
    j = ids[:, 1, ::-1].ravel()
    n = len(nodes)
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    count, label = connected_components(graph, directed=False)
    new = np.full(count, len(p))
    np.minimum.at(new, label, nodes)
    rep = np.arange(len(p), dtype="i4")
    rep[nodes] = new[label]
    require(np.array_equal(p[rep], p), "glued unequal positions")
    keep = inside(p[new])
    owner = np.searchsorted(starts[1:], nodes, side="right")
    classes = defaultdict(list)
    for k, v in zip(label, owner):
        if keep[k]:
            classes[int(new[k])].append(int(v))
    seam = np.zeros(len(p), bool)
    seam[nodes[keep[label]]] = True
    band = rep[t[seam[t].any(1)]]
    links = defaultdict(list)
    for a, b, c in band.tolist():
        if a in classes:
            links[a].append((b, c))
        if b in classes:
            links[b].append((c, a))
        if c in classes:
            links[c].append((a, b))
    require(set(links) == set(classes), "isolated seam")
    failed = [a for a in links if not valid_link(links[a])]
    corners = [a for a, c in classes.items() if len(set(c)) >= 3]
    aliases = [a for a, c in classes.items() if len(set(c)) != len(c)]
    return {
        "classes": len(classes),
        "distinct_tiles": dict(Counter(len(set(c)) for c in classes.values())),
        "same_tile_aliases": len(aliases),
        "alias_xyz": p[aliases].tolist(),
        "bad_links": len(failed),
        "bad_xyz": p[failed].tolist(),
        "three_or_more_tiles": len(corners),
        "bad_junctions": len(set(failed) & set(corners)),
    }


def run(tag):
    data = tiles(tag[:2], int(tag[2:]))
    _, z, _p0, p, f, _, _ = replay(data, tag)
    r = check(p, f, z["starts"], z["twin_edges"])
    # Report independent evidence at the pre-existing boundary edges, e.g. duplicated OBJ corners.
    old = open_edges(f)
    source = old[inside(p[old].mean(1))]
    v, idx = np.unique(p[source].reshape(-1, 3), axis=0, return_inverse=True)
    k = idx.reshape(-1, 2)
    y = np.minimum(k[:, 0], k[:, 1]) * len(v) + np.maximum(k[:, 0], k[:, 1])
    _, size = np.unique(y, return_counts=True)
    r["boundary_geometric_multiplicity"] = dict(Counter(size.tolist()))
    save(Path(f"corners-{tag}.json"), r)
    print(tag, {k: v for k, v in r.items() if "xyz" not in k}, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        run(tag)
