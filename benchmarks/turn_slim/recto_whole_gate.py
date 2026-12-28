"""E20. Audit a signed normal update on all original rays of a complete turn.

The input prefix has .pos (little-endian float64 XYZ), .tri (little-endian
int32 triples with zero-based indices) and .rays (six little-endian float64
values per vertex: unit normal XYZ, signed CT half-height and threshold-80
depths and winding field). XYZ and depths are in CT voxels. Use column zero
of the three-column NPY update as a signed depth. UV columns do not affect
ray coverage. Verify the source CT profiles separately before the audit.

This test assesses the negative-W proxy at fixed original ray addresses.
It does not certify anatomical accuracy or continuous coverage between rays.
An update of 1.5 voxels or more needs a separate CT crossing check and fails
this conservative screen. A smaller update cannot traverse an interval of
that length. A thinner gap can still exist.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from recto_gate import comparison, coverage, intersect, library
from recto_preservation import digest


def counts(reference, original, candidate, ok):
    a = (original - reference)[ok]
    b = (candidate - reference)[ok]
    change = abs(b) - abs(a)
    return comparison(a, b) | {
        "better": int((change < -1e-9).sum()),
        "worse": int((change > 1e-9).sum()),
        "max_regression_vox": float(max(0.0, change.max())) if len(change) else None,
    }


def audit_whole(prefix, update, lib):
    inputs = {key: Path(str(prefix) + "." + key) for key in ("pos", "rays", "tri")}
    points = np.memmap(inputs["pos"], dtype="<f8", mode="r").reshape(-1, 3)
    rays = np.memmap(inputs["rays"], dtype="<f8", mode="r").reshape(-1, 6)
    faces = np.memmap(inputs["tri"], dtype="<i4", mode="r").reshape(-1, 3)
    data = np.load(update, mmap_mode="r")
    if (
        rays.shape != (len(points), 6)
        or data.shape != points.shape
        or data.dtype.kind != "f"
        or not np.isfinite(data).all()
    ):
        raise ValueError(
            "Expected six ray values and three finite update values per vertex"
        )
    n = rays[:, :3]
    edge, t80 = rays[:, 3:5].T
    visible = np.isfinite(edge)
    if not np.array_equal(visible, np.isfinite(t80)) or np.isinf(rays[:, 3:5]).any():
        raise ValueError("Inconsistent CT reference")
    shift = data[:, 0]
    old = intersect(lib, points, n, points, faces)
    new = intersect(lib, points, n, points + n * shift[:, None], faces)
    b, q = old[0], new[0]
    lost = np.isfinite(b) & ~np.isfinite(q)
    gained = np.isfinite(q) & ~np.isfinite(b)
    paired = np.isfinite(b) & np.isfinite(q)
    all_points = np.ones(len(b), bool)
    results = {}
    for name, ref in [("half_height", edge), ("threshold80", t80)]:
        results[name] = {
            "vertex": counts(ref, np.zeros_like(shift), shift, visible),
            "paired": counts(ref, b, q, visible & paired),
        }
    large = (np.abs(shift) >= 1.5) | (paired & (np.abs(q - b) >= 1.5))
    passed = bool(
        not lost.any()
        and not large.any()
        and all(row["pass"] for site in results.values() for row in site.values())
    )
    report = {
        "pass": passed,
        "faces": len(faces),
        "hashes": {k: digest(f) for k, f in (inputs | {"shift": update}).items()},
        "coverage": coverage(old, new, all_points),
        "proxy_coverage": coverage(old, new, visible),
        "needs_path_check": int(large.sum()),
        "max_shift_vox": float(abs(shift).max()),
        "max_paired_travel_vox": float(abs(q[paired] - b[paired]).max())
        if paired.any()
        else None,
    } | results
    return report, {
        "original": b,
        "candidate": q,
        "original_multiple": old[1],
        "candidate_multiple": new[1],
        "lost": lost,
        "gained": gained,
        "edge": edge,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["prefix", "update", "output"]:
        parser.add_argument(arg, type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--dump", type=Path)
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    report, arrays = audit_whole(args.prefix, args.update, library(args.library))
    if args.dump:
        with args.dump.open("xb") as f:
            np.savez_compressed(f, **arrays)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    if args.require_pass and not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
