"""Load the full selected surfaces and reproduce strict tests, then cache locally."""

import os
import time
from pathlib import Path

import numpy as np
from campaign import digest, read, require, save
from metrics import compile_kernel, intersect
from topology import load_obj


def open_edges(f):
    edges = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    key = (edges[:, 0].astype("int64") << 32) + edges[:, 1]
    _, idx, counts = np.unique(key, return_index=True, return_counts=True)
    require(counts.max() <= 2, "nonmanifold")
    return edges[idx[counts == 1]]


BASE = Path(__file__).resolve().parent
S = Path(os.environ["S"])
R = Path(os.environ["R"])


def source(n):
    tag = f"stitch-AB{n}"
    cfg = read(S / (tag + ".json"))
    z = dict(np.load(S / (tag + ".npz")))
    verts = []
    faces = []
    tex = []
    for i, (b, sha) in enumerate(zip(cfg["blocks"], cfg["inputs"])):
        if not sha:
            require(
                z["starts"][i] == z["starts"][i + 1]
                and z["face_starts"][i] == z["face_starts"][i + 1],
                "empty",
            )
            continue
        folder = (
            R / "h14AB" / b
            if b == "b_0168_0009_0005"
            else R / "run/pilot" / b / "AB" / b
        ) / f"turn_-0{n}"
        obj = folder / "sheet/mesh.obj"
        require(digest(obj) == sha, b)
        v, t, _, vt, ft = load_obj(obj)
        require(
            len(v) == np.diff(z["starts"])[i]
            and len(t) == np.diff(z["face_starts"])[i]
            and np.array_equal(t, ft),
            "layout",
        )
        sel = z["keep"][slice(*z["face_starts"][i : i + 2])]
        verts.append(v / 8.64)
        tex.append(vt / 8.64)
        faces.append(t[sel] + z["starts"][i])
    p = np.vstack(verts)
    p[z["indices"]] = z["xyz_vox"]
    f = np.vstack(faces).astype("i4")
    uv = np.vstack(tex)
    frozen = np.unique(
        np.concatenate([open_edges(f).ravel(), z["twin_edges"].ravel(), z["indices"]])
    )
    require(
        len(f) == cfg["triangles"] and p.shape[0] == uv.shape[0] == z["starts"][-1],
        "counts",
    )
    return {"p": p, "f": f, "uv": uv, "frozen": frozen}


def strict(lib, p, f):
    pair, xyz = intersect(lib, p, f, p, f)
    a, b = pair.T
    keep = (a < b) & ~(f[a, :, None] == f[b, None, :]).any((1, 2))
    return pair[keep].copy(), xyz[keep].copy()


def main():
    lib = compile_kernel(BASE)
    rows = {}
    meshes = []
    for n in (90, 91):
        start = time.monotonic()
        data = source(n)
        p, f = data["p"], data["f"]
        pair, x = strict(lib, p, f)
        np.savez(BASE / f"base{n}.npz", **data, pair=pair, x=x)
        rows[str(n)] = {
            "pair": pair.tolist(),
            "x": x.tolist(),
            "faces": f[pair].tolist(),
            "vertices": p[f[pair]].tolist(),
            "frozen": np.isin(f[pair], data["frozen"]).tolist(),
            "count": len(f),
            "sha": digest(S / f"stitch-AB{n}.npz"),
            "time_s": time.monotonic() - start,
        }
        print(n, rows[str(n)], flush=True)
        meshes.extend([p, f])
    cross, xyz = intersect(lib, *meshes)
    rows["between"] = {"pairs": cross.tolist(), "xyz": xyz.tolist()}
    save(BASE / "baseline.json", rows)
    print("between", len(cross), flush=True)


if __name__ == "__main__":
    main()
