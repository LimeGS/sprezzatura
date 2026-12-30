"""Verify a whole-turn OBJ obstruction using the recto_turn snapshots.

Each pair of faces must form a quad, with stored winding [a,b,c], [a,c,d].
The four cells around the witness can choose either diagonal independently.
The proof is local. It does not establish global attainability, anatomical
correctness, or impossibility after changing the stencil or making cuts.

Use --fixed-error for the fitted XYZ and --motion-error for a ball around
each original point. Report 1% separately at --radius. Units are voxels.
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from recto_bound import CIRCLE_LO, ORDER, compose, moving, pair_bound
from ring import D, S, check_uv, make_uv


def stencil(tri, center):
    """Recover four intact incident quads from the complete face array."""
    if tri.ndim != 2 or tri.shape[1] != 3 or len(tri) % 2:
        raise ValueError("Expected paired triangles")
    ids = np.full((3, 3), -1, dtype=np.int64)
    offsets = np.array([[1, 0], [0, 0], [0, 1], [1, 1]])
    cells = set()
    for start in range(0, len(tri), 65536):
        hit = np.flatnonzero((tri[start : start + 65536] == center).any(1))
        cells.update(((hit + start) // 2).tolist())
    if len(cells) != 4:
        raise ValueError("The center must have four incident quads")
    for i in cells:
        (a, b, c), (aa, cc, d) = tri[2 * i : 2 * i + 2]
        quad = [a, b, c, d]
        if a != aa or c != cc or len(set(quad)) != 4:
            raise ValueError("Invalid quad")
        for (y, x), node in zip(1 + offsets - offsets[quad.index(center)], quad):
            if node < 0 or ids[y, x] not in (-1, node):
                raise ValueError("Inconsistent quad layout")
            ids[y, x] = node
    if ids.min() < 0 or len(np.unique(ids)) != 9:
        raise ValueError("Incomplete link")
    return ids.ravel()


def fixed(points, error, bins):
    """Maximize the bound over all 16 choices and all shared edge bins.

    Each cell supplies either the direct angle or two angles through the
    opposite corner. Their pointwise maximum dominates both choices.
    """
    e = Fraction(error) * D
    if e.denominator != 1 or not 0 < e < D or not 2 <= bins <= 512:
        raise ValueError("Invalid error or partition size")
    e = int(e)
    lo, hi = (D - e) * S, (D + e) * S
    q = [lo] + [int(lo * (hi / lo) ** (i / bins)) for i in range(1, bins)] + [hi]
    matrix = pair_bound(points[[4, *ORDER]], q)
    sides = []
    for i in range(0, 8, 2):
        j = (i + 2) % 8
        direct = matrix(i, j)
        corner = compose(matrix(i, i + 1), matrix(i + 1, j))
        sides.append(np.maximum(direct, corner))
    # The two half-cycles must agree on both end lengths.
    upper = int(np.max(compose(sides[0], sides[1]) + compose(sides[2], sides[3]).T))
    return {
        "tested_error": str(error),
        "excluded": upper < CIRCLE_LO,
        "angle_upper_scaled": upper,
        "circle_lower_scaled": CIRCLE_LO,
        "scale": S,
        "bins": bins,
    }


def relaxed(points, radius, error):
    result = moving(points, radius, error=error)
    result["radius_voxels"] = result.pop("radius_um")
    result["tested_error"] = str(error)
    return result


def run(base, scan, fit, fixed_error, motion_error, radius, bins, cap, local_witness):
    from recto_joint import bands, guarded
    from recto_turn import read

    witness = json.loads((fit / "fan.json").read_text())["witness"]
    center = witness["center"]
    tri = read(base.with_suffix(".tri"), 3, "<i4")
    ids = stencil(tri, center)
    x = read(base.with_suffix(".pos"), 3)[ids]
    n = read(base.with_suffix(".rays"), 6)[ids, :3]
    uv = read(scan.with_suffix(".uv"), 2)[ids]
    ct = read(scan.with_suffix(".ct"), 31, "<f4")[ids]
    phase = read(scan.with_suffix(".field"), 9, "<f4")[ids]
    shift = np.load(fit / "shift.npy", mmap_mode="r")[ids, 0]
    target = guarded(bands(ct, strict=True), phase, float(cap))
    if (
        not np.isfinite(x).all()
        or not np.isfinite(shift).all()
        or not np.isfinite(n).all()
    ):
        raise ValueError("Nonfinite witness")
    if np.any((shift < target - 1e-10) | (shift > 1e-10)) or np.any(
        shift[target == 0] != 0
    ):
        raise ValueError("Shift outside strict targets")
    fitted = x + n * shift[:, None]
    if set(witness["neighbors"]) != set(ids[[1, 2, 5, 7, 6, 3]]):
        raise ValueError("Inconsistent link")
    group = [center, *witness["neighbors"]]
    if not np.array_equal(
        fitted[[ids.tolist().index(i) for i in group]], witness["xyz"]
    ):
        raise ValueError("The witness disagrees with the fitted positions")
    lengths = np.linalg.norm(uv[[1, 5, 7, 3]] - uv[4], axis=1)
    if not np.isfinite(lengths).all() or lengths.min() <= 0:
        raise ValueError("Invalid source UV")
    result = {
        "ids": ids.tolist(),
        "original_uv_edge_lengths": lengths.tolist(),
        "strict_mobile": int(np.count_nonzero(target)),
        "max_abs_shift": float(np.abs(shift).max()),
        "fixed_fitted": fixed(fitted, fixed_error, bins),
        "cap_motion": relaxed(x, cap, motion_error),
        "radius_motion": relaxed(x, radius, Fraction(1, 100)),
    }
    if local_witness:
        # This is an upper bound for the isolated link only.
        w = {"xyz": fitted[[4, *ORDER]], "sense": "deficit"}
        uv, hi = make_uv(w, float(fixed_error))
        if not check_uv(w, uv, hi):
            raise ArithmeticError("Local witness failed")
        result["isolated_fan"] = {"upper_inclusive": hi, "denominator": D, "uv": uv}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "scan", "fit"):
        p.add_argument(name, type=Path)
    p.add_argument("--fixed-error", type=Fraction, required=True)
    p.add_argument("--motion-error", type=Fraction, required=True)
    p.add_argument("--radius", type=Fraction, required=True)
    p.add_argument("--cap", type=Fraction, default=Fraction(6, 5))
    p.add_argument("--bins", type=int, default=170)
    p.add_argument("--local-witness", action="store_true")
    print(json.dumps(run(**vars(p.parse_args())), indent=2, allow_nan=False))
