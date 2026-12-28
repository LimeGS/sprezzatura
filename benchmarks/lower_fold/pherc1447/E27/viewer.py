"""Write an offline, two-pane CT inspector with the recorded scientific metrics."""

import json

import numpy as np
from PIL import Image

from local27 import BASE, read, require


def build():
    tiles = {}
    for f in sorted((BASE / "results").glob("*/report.json")):
        m = read(f)
        root = f.parent.relative_to(BASE)
        row = {
            "key": m["key"],
            "url": str(root),
            "pairs": m["pairs"],
            "charts": m["charts"],
            "recovered": m["after"]["occupied"] - m["before"]["occupied"],
            "faces": m["faces"],
            "rms": m["rms"],
            "missing": m["unsampled_faces"],
            "width": m["shape_wh"][0],
            "height": m["shape_wh"][1],
        }
        for name in ("antes.png", "CT0.png", "atlas.obj", "map.npz"):
            require((f.parent / name).is_file(), name)
        tiles[m["key"]] = row
    stitched = {}
    for f in sorted((BASE / "ensemble").glob("*/report.json")):
        name = f.parent.name
        root = f.parent.relative_to(BASE)
        m = read(f)
        data = np.load(f.parent / "mesh.npz")
        uv = data["twin_uv_px"]
        dist = np.abs(
            np.diff(np.linalg.norm(uv[:, :, 0] - uv[:, :, 1], axis=2), axis=1)
        ).ravel()
        i = int(np.argmax(dist))
        e = data["twin_vertices"][i, 0]
        pt = data["xyz_vox"][e].mean(0)
        with Image.open(f.parent / "CT0.png") as im:
            require(tuple(m["size_wh"]) == im.size, "dimensions")
        stitched[name] = {
            "url": str(root),
            "pairs": m["pairs"],
            "occupied": m["occupied"],
            "seam": uv[i].mean(1).tolist(),
            "xyz": pt.round(3).tolist(),
            "p95": m["p95_edge_length_diff_px"],
            "max": float(dist[i]),
            "components": read(BASE / "components.json")[name]["components"],
        }
    data = {
        "tiles": tiles,
        "profiles": read(BASE / "profiles.json"),
        "cuts": read(BASE / "cut-profiles.json"),
        "stitched": stitched,
        "sample": read(BASE / "results/b_0169_0009_0005-CD-90/witness.json"),
    }
    require(len(tiles) == 41 and len(stitched) == 5, "scope")
    src = (BASE / "viewer.html.in").read_text()
    (BASE / "visor.html").write_text(
        src.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    )


if __name__ == "__main__":
    build()
