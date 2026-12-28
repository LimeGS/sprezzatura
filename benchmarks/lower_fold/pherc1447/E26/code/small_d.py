"""Replicate the archived monolithic E25 crop and compare it with the native-block diagnostic."""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from campaign import KIT, block, read, save

sys.path.insert(0, str(KIT / "tools"))
from native_sources import CT, FIELD, CTStore, Field

import pilot
from metrics import compile_kernel, intersect, mesh, roi


def run(root, result):
    result.mkdir()
    pilot.base = result
    folder = result / "inputs"
    folder.mkdir()
    lo = np.array([21534, 5020, 2848])
    hi = np.array([21746, 5272, 3064])
    start = lo // 2 - [0, 240, 0]
    stop = hi // 2 - [0, 240, 0]
    field = Field(FIELD, root / "cache")
    ct = CTStore(CT, root / "cache", sparse=True)
    np.save(folder / "field.npy", field.read(start, stop))
    np.save(folder / "ct.npy", ct.read(lo - 16, hi + 16))
    save(
        folder / "frame.json",
        {
            "field_source_start_zyx": start.tolist(),
            "ct_origin_xyz": (lo - 16)[::-1].tolist(),
            "field": field.proofs,
            "ct": ct.proofs,
        },
    )
    os.environ["I"] = str(folder)
    os.environ["NATIVE_SETTINGS"] = str(
        root / "pilot" / block((100, 5, 4)) / "AB/settings.json"
    )
    stats = {}
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_kernel(Path(tmp))
        for name, region in [("AB", "base"), ("CD", "joint")]:
            pilot.run(name, lo, hi, [21570, 5056, 2884], [21710, 5236, 3028], region)
            a, b = [mesh(result / name, n)[:2] for n in (90, 91)]
            ids, points = intersect(lib, *a, *b)
            stats[name] = {"crossings": len(ids), "in_D": int(roi(points).sum())}
            for n in (90, 91):
                d = read(result / name / f"turn_-0{n}/audit.json")
                stats[name][str(n)] = {
                    "converged": d["converged"],
                    "rms": d["audit"]["before"]["area_rms_error"],
                    "triangles": d["audit"]["triangles"],
                }
        save(result / "results.json", stats)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
