"""Three-way ablation on the intersection of radius-2 accepted rays."""

import json
import sys
from pathlib import Path

import numpy as np
from full import hits, mesh, sample


def main(root, which, k):
    tag = f"{which}{k}"
    z = np.load(tag + ".npz")
    smooth = (
        root
        / ("Dsmooth" if which == "D" else "smooth100/b_0100_0005_0004")
        / f"turn_-0{k}"
    )
    cfg = json.loads((smooth / "config.json").read_text())
    co = np.rint(np.array(cfg["ct_grid"]["origin_xyz"]) / 8.64)
    vol = np.load(
        root / "Dbase/inputs/ct.npy" if which == "D" else Path("../ct.npy"), "r"
    )
    p = z["p"][z["matched"]]
    n = z["g"][z["matched"]]
    a = z["area"][z["matched"]]
    d = hits(p, n, *mesh(smooth))
    sel = np.isfinite(d).all(1) & ((d[:, 1] - d[:, 0]) <= 0.0001) & (abs(d[:, 0]) <= 2)
    cs = sample(
        vol[:, :, 1::2], (p[sel] + n[sel] * d[sel, :1] - co - [1, 0, 0]) / [2, 1, 1]
    )
    edge = z["edge"][sel]
    good = z["why"][sel] == 0
    after = z["after"][z["matched"]][sel, 0]
    out = {"matched": len(cs), "edges": int(good.sum())}
    for name, intensity, dist in [
        ("base", z["ct0"][sel], -edge),
        ("smooth", cs, d[sel, 0] - edge),
        ("joint", z["ct1"][sel], after - edge),
    ]:
        q = dist[good]
        out[name] = {
            "ct80": float(np.average(intensity >= 80, weights=a[sel])),
            "edge_mae": float(np.mean(abs(q))),
            "edge_signed": float(np.mean(q)),
            "edge_p95": float(np.percentile(abs(q), 95)),
        }
    print(tag, out, flush=True)
    Path(tag + "three.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
