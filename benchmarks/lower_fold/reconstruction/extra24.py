"""Check nearby levels without adding them to the output surfaces."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from distance import closest
from experiment24 import ORIGIN, Scan, roi
from surface24 import contour


def check(scan, folder):
    _xyz, raw = scan.lattice()
    sm = gaussian_filter(raw, 1)
    groups = []
    for n in [90, 91]:
        z = np.load(folder / f"E23{n}.npz")
        p = z["p"]
        sel = roi(p) & (z["ct"] >= 80)
        groups.append(p[sel])
    q = np.vstack(groups)
    _, ids = np.unique(np.floor(q).astype(int), axis=0, return_index=True)
    p = q[ids]
    offsets = scan.level(p)
    distances = []
    for n in [89, 90, 91, 92]:
        if n in [90, 91]:
            m = np.load(folder / f"joint{n}.npz")
            pos, tri = m["p"], m["t"]
        else:
            # Smooth-field neighboring contours serve as a diagnostic.
            pos, tri = contour(sm, ORIGIN, 2, 90 - n)
        distances.append(closest(pos, tri, p)[0])
    d = np.stack(distances, axis=1)
    lost = d[:, 1:3].min(1) > 2
    other = d[:, [0, 3]].min(1) <= 2
    result = {
        "unique": len(p),
        "missing": int(lost.sum()),
        "near_other": int((lost & other).sum()),
        "near_neither": int((lost & ~other).sum()),
        "nearest_level": {
            str(i): int((lost & (np.rint(offsets) == 90 - i)).sum())
            for i in [89, 90, 91, 92]
        },
    }
    np.savez_compressed(
        folder / "unresolved.npz",
        xyz=p[lost],
        old_turn=np.where(ids[lost] < len(groups[0]), -90, -91),
        ct=scan.intensity(p[lost]),
        level=offsets[lost] - 90,
        distance_89_90_91_92=d[lost],
    )
    (folder / "neighbors.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    check(Scan(Path(sys.argv[1]), Path(sys.argv[2])), Path(sys.argv[3]))
