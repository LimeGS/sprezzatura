"""Certify an uncut forward UV on every complete cell using exact Gram inequalities."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from atlas import exact_check, library, metric, source
from recto_preservation import digest


def certify(lib, sheet, uv_path, target):
    xyz = np.load(sheet / "xyz.npy")
    mask = np.load(sheet / "mask.npy")
    ids = source(xyz, mask, xyz)
    pitch = json.loads((sheet / "SHEET-EXTRACT.json").read_text())["pitch_um"]
    uv = np.load(uv_path)
    if uv.shape != (*mask.shape, 2) or not np.isfinite(uv).all() or not 0 < pitch < 1e6:
        raise ValueError("Invalid map")
    # Store exact dyadic coordinates in micrometres with one UV per source
    # vertex. Use one label for all cells, including disconnected components.
    fixed = np.rint(np.ldexp(uv * pitch, 34))
    if not np.isfinite(fixed).all() or abs(fixed).max() > 2**52:
        raise ValueError("Out of range")
    uv_um = np.ldexp(fixed, -34)
    q = uv_um.reshape(-1, 2)[ids]
    if lib.atlas_check(len(ids), np.zeros(len(ids), dtype=np.int64), q):
        raise ValueError("UV inversion or positive-area overlap")
    v = xyz.reshape(-1, 3)[ids]
    s = metric(v, q, 0.01)
    upper = (math.ceil(s["max"] * 1e8) + 1) / 1e8
    if not upper < 1:
        raise ValueError("Need a positive lower stretch")
    exact_check(v, v, q, upper)
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / "uv_um.npy", uv_um)
    receipt = {
        "triangles": 2 * len(ids),
        "exact_upper_inclusive": upper,
        "vertex_count": len(np.unique(ids)),
        "uncut": True,
        "hashes": {
            str(f.name): digest(f)
            for f in [
                sheet / "xyz.npy",
                sheet / "mask.npy",
                uv_path,
                target / "uv_um.npy",
            ]
        },
        "metric": s,
    }
    (target / "certificate.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False)
    )
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sheet", type=Path)
    p.add_argument("uv", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(
        args.sheet.name,
        certify(library(args.library), args.sheet, args.uv, args.output)[
            "exact_upper_inclusive"
        ],
    )
