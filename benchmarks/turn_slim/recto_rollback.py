"""Restore signed shifts near each lost original ray and audit the full mesh.

Use the snapshots described by recto_whole_gate.py. A lost ray is a unique
hit that becomes missing or ambiguous. Newly gained rays never offset losses.
Only the signed displacement column can change. Recheck physical orientation
and UV distortion on the returned geometry before accepting a candidate.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from recto_centroid import audit_centroids
from recto_gate import library
from recto_preservation import digest
from recto_whole_gate import audit_whole
from scipy.spatial import cKDTree


def affected(prefix, shift, vertices, centroids):
    """Find movers on triangles whose swept bounds touch a lost ray segment."""
    points = np.memmap(Path(str(prefix) + ".pos"), dtype="<f8", mode="r").reshape(-1, 3)
    faces = np.memmap(Path(str(prefix) + ".tri"), dtype="<i4", mode="r").reshape(-1, 3)
    origins = np.vstack([points[vertices], points[faces[centroids]].mean(1)])
    tree = cKDTree(origins)
    freeze = np.zeros(len(points), bool)
    for i in range(0, len(faces), 65536):
        tri = faces[i : i + 65536]
        tri = tri[(shift[tri] != 0).any(1)]
        xyz = points[tri]
        center = xyz.mean(1)
        radius = np.linalg.norm(xyz - center[:, None], axis=2).max(1) + abs(
            shift[tri]
        ).max(1)
        # Any ray hit is within 12 voxels of its origin. Include a small
        # numerical margin and recheck all rays after every rollback.
        dist = tree.query(
            center, k=1, distance_upper_bound=12.0001 + radius.max(initial=0)
        )[0]
        freeze[tri[dist <= 12.0001 + radius]] = True
    return freeze & (shift != 0)


def write(path, record):
    with path.open("x") as f:
        json.dump(record, f, allow_nan=False, indent=2)
        f.write("\n")


def rollback(prefix, update, out, lib):
    out.mkdir(parents=True, exist_ok=False)
    values = np.load(update)
    trace = {"initial_sha256": digest(update), "rounds": []}
    while True:
        current = out / "shift.npy"
        np.save(current, values)
        vertex, diagnostics = audit_whole(prefix, current, lib)
        lost = np.flatnonzero(diagnostics["lost"])
        del diagnostics
        centroid, ids = audit_centroids(prefix, current, lib)
        state = {"vertex_losses": len(lost), "centroid_losses": len(ids), "restored": 0}
        trace["rounds"].append(state)
        if not len(lost) and not len(ids):
            break
        mask = affected(prefix, values[:, 0], lost, ids)
        if not mask.any():
            raise ValueError("No active vertex near a lost ray")
        state["restored"] = int(mask.sum())
        values[mask, 0] = 0.0
    trace.update(
        final_sha256=digest(current), accepted=bool(vertex["pass"] and centroid["pass"])
    )
    write(out / "vertex.json", vertex)
    write(out / "centroid.json", centroid)
    write(out / "rollback.json", trace)
    return trace


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    for k in ["prefix", "update", "out"]:
        arg.add_argument(k, type=Path)
    arg.add_argument("--library", type=Path)
    args = arg.parse_args()
    trace = rollback(args.prefix, args.update, args.out, library(args.library))
    if not trace["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
