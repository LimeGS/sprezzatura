"""Repeat 24-voxel tracks in one-voxel steps, using identical 3D seed points."""

import json
import sys
from pathlib import Path

import numpy as np

from audit_crossings import load, topo
from paths import trace
from surface import closest


def main(work, src, extra):
    dest = work / "delivery"
    folder = work / "aligned/union"
    result = {}

    def opposite(a, b):
        diff = a - b
        return (diff.min(1) < -2) & (diff.max(1) > 2)

    for code, vol in [("D", src), ("B", extra)]:
        z = np.load(dest / f"witness_{code}.npz")
        ct = np.load(vol / "ct.npy", "r")
        co = np.array(json.loads((vol / "frame.json").read_text())["ct_origin_xyz"])
        p = z["paths"][:, 6]
        _, curves, valid = trace(ct, p - co, stride=1)
        take = valid.all(1)
        ends = curves[take][:, [0, -1]] + co
        prev = np.load(dest / f"surface_{code}.npz")
        result[code] = {}
        save = {"paths": curves[take] + co, "indices": np.flatnonzero(take)}
        for stage, patch in [("before", []), ("after", [folder])]:
            dist = []
            for n in [90, 91]:
                mesh = load(folder / "refs", patch, n)
                dist.append(
                    closest(mesh, topo(mesh), ends.reshape(-1, 3)).reshape(-1, 2)
                )
                del mesh
            first = np.flatnonzero(z["valid"].all(1))[
                opposite(prev[stage + "90"][:, [0, -1]], prev[stage + "91"][:, [0, -1]])
            ]
            second = np.flatnonzero(take)[opposite(*dist)]
            save[stage + "90"], save[stage + "91"] = dist
            shared = np.intersect1d(first, second)
            a = np.searchsorted(np.flatnonzero(take), shared)
            b = np.searchsorted(np.flatnonzero(z["valid"].all(1)), shared)
            signs1 = np.sign((dist[0] - dist[1])[a, 0])
            signs2 = np.sign((prev[stage + "90"] - prev[stage + "91"])[b, 0])
            result[code][stage] = {
                "same_order": int((signs1 == signs2).sum()),
                "shared_long": int((take & z["valid"].all(1)).sum()),
                "long_at_step1": int(take.sum()),
                "different_at_step1": second.tolist(),
                "different_at_step2": first.tolist(),
                "shared": np.intersect1d(first, second).tolist(),
            }
            print(code, stage, result[code][stage], flush=True)
            if code == "D":
                break
        np.savez_compressed(dest / f"step1_{code}.npz", **save)
    (dest / "stability.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
