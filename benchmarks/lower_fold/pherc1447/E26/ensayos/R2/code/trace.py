"""Link the first-hit raster of CD90 to the source OBJ vertices, one crossing witness."""

import numpy as np

from campaign import require, save
from overlap import b, root

z = np.load(root / "layers-CD90.npz")
off = z["offsets"]
p, t, uv = z["xyz_vox"], z["tri"], z["uv_um"]
uv = (uv - uv.min(0)) / 8.64
samples = z["sample_xyz_vox"]
cid = z["source_face"]
w = int(z["shape_yx"][1])
path = root.parent / "merged/pilot" / b / "CD" / b / "turn_-090"
grid = np.load(path / "sheet/xyz.npy").reshape(-1, 3) / 8.64
y, x = np.nonzero(np.load(path / "owned.npy"))
a = y * w + x
tri = np.vstack(
    (np.stack((a, a + 1, a + w), 1), np.stack((a + w + 1, a + w, a + 1), 1))
)
br = np.load(root / "bridges-CD.npz")
faces = br["ids"][:, 0]
require(
    np.array_equal(tri[faces], np.load(root / "overlap-CD.npz")["bridge_tri"]),
    "pixel order",
)


def explain(k):
    xy = [int(k % w), int(k // w)]
    hits = []
    for j in range(off[k], off[k + 1]):
        face = int(cid[j])
        ids = t[face]
        weights = np.linalg.solve(np.vstack((uv[ids].T, np.ones(3))), [*xy, 1.0])
        require(
            np.allclose(weights @ p[ids], samples[j], atol=1e-7, rtol=0)
            and min(weights) > -1e-8,
            "OBJ mismatch",
        )
        hits.append(
            {
                "face_0": face,
                "vertices_1": (ids + 1).tolist(),
                "vertices_xyz_vox": p[ids].tolist(),
                "weights": weights.tolist(),
                "xyz": samples[j].tolist(),
                "ct": float(z["ct"][j]),
            }
        )
    return {"col_row": xy, "grid": grid[k].tolist(), "hits": hits}


out = []
for i in np.argsort(-br["max_edges_vox"][0]):
    inds = tri[faces[i]]
    delta = np.linalg.norm(grid[inds] - np.roll(grid[inds], -1, axis=0), axis=1)
    j = int(delta.argmax())
    m, n = inds[j], inds[(j + 1) % 3]
    if abs(m - n) not in (1, w) or min(np.diff(off)[[m, n]]) < 1:
        continue
    d0, d1 = explain(m), explain(n)
    choices = [
        np.linalg.norm(np.asarray(s["xyz"]) - r["xyz"])
        for s in d0["hits"]
        for r in d1["hits"]
    ]
    if (
        min(choices) > 2
        or max(np.linalg.norm(grid[v] - samples[off[v]]) for v in [m, n]) > 0.001
    ):
        continue
    record = {
        "index": int(i),
        "faces_0": br["ids"][i].tolist(),
        "witness": br["witness"][i].tolist(),
        "span": float(delta[j]),
        "nearest_possible": float(min(choices)),
        "left": d0,
        "right": d1,
        "third": explain(inds[(j + 2) % 3]),
    }
    save(root / "example.json", record)
    print(i, delta[j], min(choices))
    for item in (d0, d1):
        print(
            item["col_row"],
            [
                (
                    x["face_0"],
                    x["vertices_1"],
                    np.round(x["xyz"], 2).tolist(),
                    np.round(x["weights"], 4).tolist(),
                )
                for x in item["hits"]
            ],
        )
    break
else:
    raise RuntimeError("no example")
