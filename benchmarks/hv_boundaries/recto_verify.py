"""Verify exported local meshes, supported motion, paired errors and cohort IDs."""

import json
import sys
from pathlib import Path

import numpy as np
from local_surface import sample
from recto_geometry import bad_faces, shape_stats
from recto_layers import UM
from replay import hold


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(root, out):
    metrics = json.loads((out / "metrics.json").read_text())

    def read(name):
        return np.genfromtxt(out / name, delimiter=",", names=True)

    a = read("paired.csv")
    b = read("synthetic.csv")
    ids = {(row["crop"], row["vertex"]): row["half_height"] for row in a}
    check(len(ids) == len(a) and set(a["crop"]) == set(hold), "real cohort")
    check(
        len(set(zip(b["crop"], b["vertex"], strict=True))) == len(b),
        "duplicate synthetic",
    )
    check(
        all(ids[row["crop"], row["vertex"]] == row["target"] for row in b),
        "moved targets",
    )
    for name, d in metrics["primary"].items():
        errors = abs(a[name] - a["half_height"]) * UM
        check(abs(errors.mean() - d["mae"]) < 1e-9 and len(errors) == d["n"], "MAE")
    prior = 0
    for k in hold:
        src = root / str(k)
        w = np.load(src / "w.npy")
        origin = np.load(src / "origin.npy")
        nodes = np.load(src / "nodes.npy")
        rows = a[a["crop"] == k]
        j = rows["vertex"].astype(int)
        with np.load(out / f"{k}.npz") as z:
            p, n, v, f = z["seed"], z["normals"], z["valid"], z["faces"]
            check(np.array_equal(nodes, np.c_[p, n, z["native"]]), "source geometry")
            check(np.array_equal(f, np.load(src / "faces.npy")) and v[j].all(), "patch")
            stats = shape_stats(p, f)
            before = bad_faces(stats, z["native"], f)
            prior += int(before.sum())
            w0 = sample(w, (p[v] - origin) / 2)
            for name, key in (
                ("open_only", "open_only"),
                ("E6", "E6"),
                ("E8", "vertices"),
            ):
                mesh = z[key]
                check(
                    np.isfinite(mesh).all()
                    and np.array_equal(mesh[~v], z["native"][~v]),
                    "unsupported motion",
                )
                check(
                    not (bad_faces(stats, mesh, f) & ~before).any(),
                    "new face violation",
                )
                new = sample(w, (mesh[v] - origin) / 2)
                check((abs(new - w0) <= 0.3500001).all(), "W bound")
                check(
                    np.allclose(
                        mesh[j], p[j] + n[j] * rows[name][:, None], atol=1e-7, rtol=0
                    ),
                    "ledger mismatch",
                )
                if name != "open_only":
                    d = z["depths_e6" if name == "E6" else "depths"]
                    check(
                        (np.diff(d, axis=1) > 0).all()
                        and np.allclose(
                            p[v] + n[v] * d[:, :1], mesh[v], rtol=0, atol=1e-7
                        ),
                        "depths",
                    )
    print(
        f"Verified {len(a)} real and {len(b)} simulated rows. {prior} pre-existing face flags."
    )


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
