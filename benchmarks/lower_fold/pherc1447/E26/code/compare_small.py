"""Recheck monolithic D against the frozen archive."""

import sys
from pathlib import Path

import numpy as np

from campaign import read, save
from edge import mesh, rays
from metrics import closest, retention


def run(root, history):
    frame = read(root / "inputs/frame.json")
    origin = np.array(frame["ct_origin_xyz"])
    field_origin = np.array(frame["field_source_start_zyx"])[::-1] * 2 + [0, 480, 0]
    w = np.load(root / "AB/inputs/W.npy")
    v = np.load(root / "inputs/ct.npy")
    anchors = np.load(history / "Dbase-anchors.npz")
    old = anchors["xyz"]
    unresolved = anchors["unresolved_xyz"]
    result = {}
    for n in (90, 91):
        a, b = [mesh(root / g / f"turn_-0{n}") for g in ("AB", "CD")]
        result[str(n)] = {
            "edge": rays(w, v, field_origin, origin, a, b),
            "retention": retention(a, b),
        }
    for g in ("AB", "CD"):
        d = np.column_stack(
            [
                closest(*mesh(root / g / f"turn_-0{n}"), np.vstack((old, unresolved)))[
                    0
                ]
                for n in (90, 91)
            ]
        )
        near = d.min(1) <= 2
        other = anchors["source"] != -90 - d[len(old) :].argmin(1)
        result[g] = {
            "near_any": int(near[: len(old)].sum()),
            "same_level": int((near[len(old) :] & ~other).sum()),
            "other": int((near[len(old) :] & other).sum()),
        }
    save(root / "compare.json", result)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
