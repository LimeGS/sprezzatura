"""Assess matched original and new grids against fixed spatial criteria."""

import json
import sys
from pathlib import Path

import numpy as np
from audit_crossings import compile_kernel, intersect
from distance import closest

from experiment24 import roi


def mesh(parent, n):
    p = Path(parent) / f"turn_-0{n}"
    m = np.load(p / "owned.npy")
    z = np.load(p / "sheet/xyz.npy") / 8.64
    g = np.load(p / "ct0.npy")
    a = np.flatnonzero(np.pad(m, ((0, 1), (0, 1))))
    b = a + 1
    c = a + g.shape[1]
    d = c + 1
    t = np.concatenate([np.stack([a, b, c], 1), np.stack([d, c, b], 1)])
    idx, ii = np.unique(t.ravel(), return_inverse=True)
    return (
        z.reshape(-1, 3)[idx].astype("d"),
        ii.reshape(-1, 3).astype("i4"),
        g.ravel()[idx],
    )


def cert(src, out):
    out = Path(out)
    lib = compile_kernel(out.parent)
    records = {}
    before = {}
    for parent in src:
        row = {}
        pair = []
        for n in (90, 91):
            p, t, g = mesh(parent, n)
            pair.append((p, t))
            hits, _pts = intersect(lib, p, t, p, t)
            a, b = hits[hits[:, 0] < hits[:, 1]].T
            distinct = ~(t[a, :, None] == t[b, None, :]).any((1, 2))
            r = {"self": int(distinct.sum()), "n": len(p), "ct80": int((g >= 80).sum())}
            if n not in before:
                before[n] = (p, g)
            else:
                q, c = before[n]
                d, _ = closest(p, t, q)
                dd, _ = closest(*mesh(src[0], n)[:2], p)
                for k, dist, bright in [
                    ("retained", d, c >= 80),
                    ("supported", dd, g >= 80),
                ]:
                    r[k] = [
                        int((dist <= 2).sum()),
                        len(dist),
                        int((dist[bright] <= 2).sum()),
                        int(bright.sum()),
                    ]
            row[str(n)] = r
        _, xyz = intersect(lib, *pair[0], *pair[1])
        row.update(crossings=len(xyz), core=int(roi(xyz).sum()))
        records[str(parent)] = row
        print(parent, row, flush=True)
    out.write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    cert(sys.argv[2:], sys.argv[1])
