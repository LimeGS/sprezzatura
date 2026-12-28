"""Recompute the whole-turn metric via direct SVD on the saved coordinates.

Use the input prefix of recto_whole_gate.py and the raw little-endian
float64 UV pairs. The safe directory contains physical audit receipts.
The candidate directory contains shift.npy and fit.npy from UV refinement.
All spatial coordinates and UVs use one isotropic CT voxel as length unit.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from recto_embedding import verify
from recto_preservation import digest


def norms(x):
    return np.linalg.norm(x, axis=-1)


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def svd(x, u):
    """Use an orthonormal frame on each 3D triangle as the input basis."""
    a, b, c = x.transpose(1, 0, 2)
    v, w = b - a, c - a
    normal = np.cross(v, w)
    length = norms(v)
    area = norms(normal)
    if not (area > 0).all():
        raise ValueError("Degenerate 3D face")
    A, B, C = u.transpose(1, 0, 2)
    col1 = (B - A) / length[:, None]
    col2 = ((C - A) * length[:, None] - col1 * dot(v, w)[:, None]) / area[:, None]
    s = np.linalg.svd(np.stack((col1, col2), axis=-1), compute_uv=False)
    return s, normal


def metric(points, rays, faces, uv, update):
    n = len(faces)
    error = np.empty(n)
    angle = np.empty(n)
    minimum, maximum = np.inf, 0.0
    reversed_faces = before = after = added = 0
    for start in range(0, n, 32768):
        j = slice(start, start + 32768)
        ids = faces[j]
        base = points[ids]
        norm = rays[ids, :3]
        v = base + norm * update[ids, 0, None]
        sig, new = svd(v, uv[ids])
        error[j] = abs(sig - 1).max(1)
        minimum = min(minimum, float(sig.min()))
        maximum = max(maximum, float(sig.max()))
        old = np.cross(base[:, 1] - base[:, 0], base[:, 2] - base[:, 0])
        if not (norms(old) > 0).all():
            raise ValueError("Degenerate original face")
        prod = dot(old, new)
        angle[j] = np.degrees(np.arctan2(norms(np.cross(old, new)), prod))
        reversed_faces += int((prod <= 0).sum())
        orientation = norm.sum(1)
        a = dot(old, orientation)
        b = dot(new, orientation)
        before += int((a <= 0).sum())
        after += int((b <= 0).sum())
        added += int(((a > 0) & (b <= 0)).sum())
    return error, {
        "min_stretch": minimum,
        "max_stretch": maximum,
        "mean": float(error.mean()),
        "rms": float(np.linalg.norm(error) / np.sqrt(n)),
        "p95": float(np.quantile(error, 0.95)),
        "p99": float(np.quantile(error, 0.99)),
        "maximum": float(error.max()),
        "worst_face": int(error.argmax()),
        "over_1pct": int((error > 0.01).sum()),
        "normal_rotation_deg": {
            "p95": float(np.quantile(angle, 0.95)),
            "max": float(angle.max()),
        },
        "orientation_reversals": reversed_faces,
        "nonpositive_vs_original_ray_sum": {
            "before": before,
            "after": after,
            "new": added,
        },
    }


def recheck(prefix, source_uv, safe, candidate):
    files = {k: Path(str(prefix) + "." + k) for k in ["pos", "tri", "rays"]}
    files.update(
        uv=source_uv,
        shift=safe / "shift.npy",
        vertex=safe / "vertex.json",
        centroid=safe / "centroid.json",
        candidate=candidate / "shift.npy",
        fit=candidate / "fit.npy",
    )
    checks = {k: digest(p) for k, p in files.items()}
    for kind, field in [("vertex", "hashes"), ("centroid", "sha256")]:
        report = json.loads(files[kind].read_text())
        if not report["pass"] or any(
            report[field][k] != checks[k] for k in ("pos", "tri", "rays", "shift")
        ):
            raise ValueError("Missing or mismatched physical audit")
    p = np.memmap(files["pos"], dtype="<f8", mode="r").reshape(-1, 3)
    r = np.memmap(files["rays"], dtype="<f8", mode="r").reshape(-1, 6)
    t = np.memmap(files["tri"], dtype="<i4", mode="r").reshape(-1, 3)
    u = np.memmap(source_uv, dtype="<f8", mode="r").reshape(-1, 2)
    first = np.load(files["shift"], mmap_mode="r")
    last = np.load(files["candidate"], mmap_mode="r")
    expected = np.load(files["fit"], mmap_mode="r")
    if (
        first.shape != p.shape
        or first.shape != last.shape
        or first.dtype != last.dtype
        or r.shape != (len(p), 6)
        or u.shape != (len(p), 2)
        or expected.shape != (len(t),)
        or first[:, 0].tobytes() != last[:, 0].tobytes()
    ):
        raise ValueError("Changed signed column or invalid dimensions")
    checks["signed_depth"] = hashlib.sha256(last[:, 0].tobytes()).hexdigest()
    uv = u + last[:, 1:]
    embedding = verify(uv, t)
    err, metrics = metric(p, r, t, uv, last)
    np.testing.assert_allclose(err, expected, rtol=1e-8, atol=1e-8)
    distances = norms(r[:, :3] * last[:, 0, None])
    passed = bool(
        metrics["orientation_reversals"] == 0
        and metrics["nonpositive_vs_original_ray_sum"]["new"] == 0
        and distances.max() < 1.5
    )
    return {
        "sha256": checks,
        "signed_depth_identical": True,
        "physical_and_embedding_checks": passed,
        "within_one_percent": metrics["maximum"] <= 0.01,
        "max_metric_discrepancy": float(abs(err - expected).max()),
        "movement_vox": {
            "max_xyz": float(distances.max()),
            "moved": int((distances > 1e-9).sum()),
            "p95_xyz": float(np.quantile(distances, 0.95)),
            "max_uv": float(norms(last[:, 1:]).max()),
        },
        "svd": metrics,
        "embedding": embedding,
    }


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    for k in ["prefix", "source_uv", "safe", "candidate", "output"]:
        arg.add_argument(k, type=Path)
    args = arg.parse_args()
    report = recheck(args.prefix, args.source_uv, args.safe, args.candidate)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    if not report["physical_and_embedding_checks"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
