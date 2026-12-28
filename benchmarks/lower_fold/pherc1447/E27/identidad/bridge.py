"""Exploratory edge analysis on the E23 -90 adjacency and trilinear CT."""

import numpy as np
from edge import npy_hash, sample
from local27 import R, inputs, parent, read, require, save

from audit import FOLDER
from extract import COORD, membership


def run(d):
    a = dict(np.load(R / "code/refs/E2390.npz"))
    p, t = a["p"], a["t"]
    edges = np.unique(np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    valid = d["origin"] == 90
    lut = np.full(len(p), -1, "i4")
    lut[d["index"][valid]] = np.flatnonzero(valid)
    e = lut[edges]
    e = e[(e >= 0).all(1)]
    cat = membership(d["A"], 90)
    e = e[np.arange(len(e))[:, None], np.argsort(cat[e], axis=1)]
    cc = cat[e]
    require((d["origin"][e] == 90).all(), "turn selection")
    index = d["index"][e]
    rc = np.stack([a["row"], a["col"]], axis=1)[index]
    uvjump = np.abs(np.diff(rc, axis=1)).max((1, 2))
    require((uvjump == 1).all(), "native E23 adjacency")
    meta = read(parent(COORD, "AB") / "done.json")
    co = np.array(meta["ct_lo_zyx"][::-1])
    ct = inputs(meta)
    require(npy_hash(ct) == meta["ct_sha256"], "CT archive")
    q = p[index]
    length = np.linalg.norm(q[:, 1] - q[:, 0], axis=1)
    minimum = []
    fraction = []
    # Same relative abscissas on each edge, excluding both endpoints.
    for a0 in range(0, len(q), 2048):
        start, end = q[a0 : a0 + 2048].transpose(1, 0, 2)
        param = np.arange(1, 64)[None, :, None] / 64
        x = start[:, None, :] * (1 - param) + end[:, None, :] * param
        values = sample(ct, x - co)
        require(np.isfinite(values).all(), "edge support")
        minimum.append(values.min(1))
        fraction.append((values < 80).mean(1))
    minimum = np.concatenate(minimum)
    fraction = np.concatenate(fraction)
    out = {}
    for i, j in sorted(set(map(tuple, cc))):
        k = (cc == [i, j]).all(1)
        out[f"{i}-{j}"] = {
            "count": int(k.sum()),
            "min_median_max_length": np.percentile(length[k], [0, 50, 100]).tolist(),
            "below80": int((minimum[k] < 80).sum()),
            "median_min_intensity": float(np.median(minimum[k])),
            "at_least_half_below80": int((fraction[k] >= 0.5).sum()),
            "median_fraction_below80": float(np.median(fraction[k])),
        }
    select = (cc == [0, 1]).all(1)
    np.savez_compressed(
        FOLDER / "bridge.npz",
        E23_vertices=index[select],
        anchor_rows=e[select],
        xyz=q[select],
        row_col=rc[select],
        min_ct=minimum[select],
        fraction_below80=fraction[select],
        length_vox=length[select],
    )
    return out


if __name__ == "__main__":
    out = run(dict(np.load(FOLDER / "anchors.npz")))
    save(FOLDER / "bridge.json", out)
    print(out)
