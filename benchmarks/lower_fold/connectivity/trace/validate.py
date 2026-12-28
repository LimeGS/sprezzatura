"""Test local line continuation at +/-4 voxels and orthogonal controls."""

import argparse
import json
import resource
from pathlib import Path

import numpy as np
from fibre import dot, tensor


def validate(volumes, out, k):
    data = dict(np.load(out / f"scan{k}.npz"))
    ct = np.load(volumes / "ct.npy", mmap_mode="r")
    origin = np.array(
        json.loads((volumes / "frame.json").read_text())["ct_origin_xyz"], "f4"
    )
    data = {name: a[data["good"]] for name, a in data.items()}
    p = data["xyz"] - origin
    for axis, label in enumerate(["line", "across"]):
        direction = data["basis"][:, :, axis]
        q = np.concatenate([p - 4 * direction, p + 4 * direction])
        val, basis = tensor(ct, q)
        identifiable = (
            (val[:, 1] >= 9)
            & (val[:, 1] >= 1.5 * val[:, 0])
            & (val[:, 1] >= 0.075 * val[:, 2])
        )
        aligned = abs(dot(basis[:, :, 0], np.tile(direction, (2, 1)))) >= np.cos(
            np.deg2rad(25)
        )
        data[label] = (identifiable & aligned).reshape(2, -1).all(0)
        print(
            "persistence",
            k,
            label,
            len(p),
            data[label].sum(),
            resource.getrusage(0).ru_maxrss,
            flush=True,
        )
    np.savez(out / f"persist{k}.npz", **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("volumes", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    for k in (90, 91):
        validate(a.volumes, a.out, k)
