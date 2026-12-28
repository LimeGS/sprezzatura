"""For each unweighted ARAP atlas, select reproducible CT and PNG profiles on new cuts."""

import os
import sys

import numpy as np

from local27 import BASE, require, save

os.environ["E"] = str(BASE)
sys.path[:0] = [str(BASE / "muestreo"), str(BASE / "lectura-parches")]
from arap_read import reader


def profiles(key):
    r = reader(key)
    ids = np.flatnonzero(r.patch["is_new"])
    pairs = r.patch["chart_halfedge_ids"][ids]
    faces = pairs // 3
    tile = r.mesh["source_tile"][faces]
    center = r.cut("chart", ids[:, None], [0, 1], 0.5)
    p = center["xyz_vox"][:, 0]
    keep = ((p >= [2560, 4576, 21504]) & (p < [3584, 5600, 21760])).all(1)
    gap = abs(np.diff(center["png_gray"], axis=1)).ravel()
    rows = []
    for i in np.unique(tile[keep, 0]):
        domain = keep & (tile == i).all(1)
        finite = np.flatnonzero(domain & np.isfinite(gap))
        missing = np.flatnonzero(domain & ~np.isfinite(gap))
        selected = []
        if len(finite):
            selected.append(finite[np.argmax(gap[finite])])
        if len(missing):
            selected.append(missing[0])
        for j in selected:
            idx = int(ids[j])
            d = r.cut("chart", idx, np.array([[0], [1]]), np.linspace(0, 1, 101))
            require(
                np.isfinite(d["value"]).all()
                and (d["ct_fraction"] == 1).all()
                and np.array_equal(d["value"][0], d["value"][1]),
                "new cut closure",
            )
            rows.append(
                {
                    "id": idx,
                    "tile": int(i),
                    "xyz": d["xyz_vox"][0, [0, -1]].tolist(),
                    "uv": d["uv_px"][:, [0, -1]].tolist(),
                    "png": [
                        [v if np.isfinite(v) else None for v in line]
                        for line in d["png_gray"].round(3).tolist()
                    ],
                    "ct": d["value"].round(3).tolist(),
                }
            )
    require(
        rows and any(None in r["png"][0] or None in r["png"][1] for r in rows),
        "missing control",
    )
    return rows


if __name__ == "__main__":
    os.chdir(BASE / "lectura-parches")
    out = {k: profiles(k) for k in ("AB90", "AB91")}
    save(BASE / "cut-profiles.json", out)
    print({k: len(r) for k, r in out.items()})
