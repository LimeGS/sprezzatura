import sys

import numpy as np
from scipy.spatial import cKDTree

from baseline import MID, tiles
from fusion import base, inside, inspect

for tag in sys.argv[1:]:
    data = tiles(tag[:2], int(tag[2:]))
    starts, p, rep, ambig, keep = base(data)
    out, cut, owner, left, right, bad, natural, source = inspect(
        data, starts, p, rep, keep
    )
    ids = np.where(bad & inside(p[cut].mean(1)))[0]
    trees = {i: cKDTree(a.p) for i, a in enumerate(data) if len(a.p)}
    print(tag)
    for i in ids:
        k = owner[i]
        u, v = cut[i]
        c = p[[u, v]].mean(0)
        ax = abs(c - MID).argmin()
        j = k ^ (4 >> ax)
        print(k, source[i], u, v, rep[u], rep[v], np.round(c, 2), j)
        if j not in trees:
            continue
        for x in [u, v]:
            for h in [k, j]:
                d, ix = trees[h].query(p[x], k=3)
                print(h, np.round(d, 4), ix + starts[h])
