"""Precompute paired CT samples across each reported interface for offline inspection."""

import sys

import numpy as np

from local27 import BASE, require, save

sys.path.insert(0, str(BASE / "muestreo"))
from reference import core
from sampler import SeamSampler


def sample(name):
    reader = SeamSampler.open(
        BASE / "ensemble" / name, BASE / "muestreo" / f"full-{name}.npz"
    )
    ids = core(reader.mesh)
    png = reader.edge(ids[:, None], [0, 1], 0.5)["png_gray"]
    loss = np.abs(png[:, 0] - png[:, 1])
    tile = reader.mesh["twin_tiles"][ids]
    rank = np.argsort(-np.nan_to_num(loss))
    taken = set()
    rows = []
    t = np.linspace(0, 1, 101)
    for j in rank:
        key = tuple(sorted(map(int, tile[j])))
        if key in taken or np.isnan(loss[j]):
            continue
        idx = int(ids[j])
        d = reader.edge(idx, np.array([[0], [1]]), t)
        if not np.isfinite(d["png_gray"]).all():
            continue
        require(
            np.nanmax(abs(d["value"][0] - d["value"][1])) < 1e-7
            and np.isfinite(d["value"]).all(),
            "seam query",
        )
        taken.add(key)
        rows.append(
            {
                "id": idx,
                "tile": key,
                "xyz": d["xyz_vox"][0, [0, -1]].tolist(),
                "uv": d["uv_px"][:, [0, -1]].tolist(),
                "png": d["png_gray"].round(3).tolist(),
                "ct": d["value"].round(3).tolist(),
            }
        )
    return rows


if __name__ == "__main__":
    rows = {
        f.name: sample(f.name)
        for f in sorted((BASE / "ensemble").iterdir())
        if f.is_dir() and not f.name.startswith(".")
    }
    require(len(rows) == 5 and all(rows.values()), "profiles")
    save(BASE / "profiles.json", rows)
    print({k: len(v) for k, v in rows.items()})
