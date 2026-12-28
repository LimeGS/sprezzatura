"""Use every original triangle centroid as an additional coverage probe.

Use the same files and CT voxel units as recto_whole_gate.py. Directions
are normalized averages of the three original vertex normals. This tests
the interior of cells. It does not prove continuous surface coverage.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from recto_gate import coverage, intersect, library
from recto_preservation import digest


def centers(points, normals, faces):
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or faces.dtype.kind not in "iu"
        or faces.min() < 0
        or faces.max() >= len(points)
        or normals.shape != points.shape
        or points.ndim != 2
        or points.shape[1] != 3
        or not np.allclose(np.linalg.norm(normals, axis=1), 1.0, rtol=1e-6, atol=1e-9)
    ):
        raise ValueError("Expected triangles, XYZ points and unit normals")
    p = np.empty((len(faces), 3), dtype=np.float64)
    n = np.empty_like(p)
    for start in range(0, len(faces), 32768):
        rows = slice(start, start + 32768)
        p[rows] = points[faces[rows]].mean(1)
        axes = normals[faces[rows]].mean(1)
        length = np.linalg.norm(axes, axis=1)
        if not (length > 1e-12).all():
            raise ValueError("No stable interpolated normal")
        n[rows] = axes / length[:, None]
    return p, n


def audit_centroids(prefix, update, lib):
    files = {k: Path(str(prefix) + "." + k) for k in ["pos", "rays", "tri"]}
    points = np.memmap(files["pos"], dtype="<f8", mode="r").reshape(-1, 3)
    rays = np.memmap(files["rays"], dtype="<f8", mode="r").reshape(-1, 6)
    faces = np.memmap(files["tri"], dtype="<i4", mode="r").reshape(-1, 3)
    shifts = np.load(update, mmap_mode="r")
    if (
        shifts.shape != points.shape
        or shifts.dtype.kind != "f"
        or not np.isfinite(shifts).all()
    ):
        raise ValueError("Expected one finite shift triple per vertex")
    p, n = centers(points, rays[:, :3], faces)
    old = intersect(lib, p, n, points, faces)
    new = intersect(lib, p, n, points + rays[:, :3] * shifts[:, 0, None], faces)
    lost = np.flatnonzero(np.isfinite(old[0]) & ~np.isfinite(new[0]))
    report = coverage(old, new, np.ones(len(p), bool))
    report["pass"] = bool(not len(lost) and report["paired"] > 0)
    report["sha256"] = {k: digest(f) for k, f in (files | {"shift": update}).items()}
    return report, lost


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    for k in ["prefix", "update", "output"]:
        arg.add_argument(k, type=Path)
    arg.add_argument("--library", type=Path)
    arg.add_argument("--lost", type=Path)
    arg.add_argument("--require-pass", action="store_true")
    args = arg.parse_args()
    report, lost = audit_centroids(args.prefix, args.update, library(args.library))
    if args.lost:
        with args.lost.open("xb") as f:
            np.save(f, lost)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    if args.require_pass and not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
