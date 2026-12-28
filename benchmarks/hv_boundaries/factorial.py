"""E6 2x2 replay. Compare all arms in the original CT frame."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from recto_layers import train
from recto_run import dataset, score
from replay import hold, pilot
from scipy.spatial import cKDTree

ARMS = ("native", "mesh", "field", "both")


def export_model(root, dense, output):
    if set(pilot) & set(hold):
        raise ValueError("pilot and evaluation overlap")
    x, y, _ = dataset(root, dense, pilot)
    model = train(x, y)
    rows = []
    offset = 0
    for i, estimator in enumerate(model.estimators_):
        t = estimator.tree_
        left, right = (
            np.where(a < 0, -1, a + offset) for a in (t.children_left, t.children_right)
        )
        rows.append(
            np.c_[
                np.full(t.node_count, i),
                t.feature,
                t.threshold,
                left,
                right,
                t.value[:, :, 0],
            ]
        )
        offset += t.node_count
    np.save(output, np.vstack(rows))
    return len(y)


def intersect(p, n, vertices, faces):
    """Signed depth of a unique intersection. Merge shared edge hits."""
    triangles = vertices[faces]
    center = triangles.mean(1)
    radius = np.linalg.norm(triangles - center[:, None], axis=2).max()
    tree = cKDTree(center)
    lo = np.full(len(p), np.inf)
    hi = np.full(len(p), -np.inf)
    for start in range(0, len(p), 128):
        rows = tree.query_ball_point(p[start : start + 128], 12 + radius + 1e-6)
        i = np.repeat(np.arange(len(rows)) + start, list(map(len, rows)))
        if not len(i):
            continue
        a, b, c = triangles[np.concatenate(rows).astype(int)].transpose(1, 0, 2)
        e, f = b - a, c - a
        h = np.cross(n[i], f)
        s = p[i] - a
        q = np.cross(s, e)

        def dot(x, y):
            return np.einsum("ij,ij->i", x, y)

        det = dot(e, h)
        det[abs(det) < 1e-12] = np.nan
        u, v, t = dot(s, h) / det, dot(n[i], q) / det, dot(f, q) / det
        good = (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7) & (abs(t) <= 12)
        np.minimum.at(lo, i[good], t[good])
        np.maximum.at(hi, i[good], t[good])
    missing = ~np.isfinite(lo)
    multi = (hi - lo) > 1e-4
    lo[missing | multi] = np.nan
    return lo, {"missing": int(missing.sum()), "multiple": int(multi.sum())}


def run_patch(args, k, ref):
    base = args.root / str(k)
    crop = args.dense / str(k)
    dest = args.out / str(k)
    dest.mkdir()
    level = json.loads((base / "native.json").read_text())["level"]

    def extract(path, field):
        path.mkdir()
        shutil.copyfile(field, path / "w.npy")
        for name in ("origin.npy", "lines.npy"):
            shutil.copyfile(base / name, path / name)
        subprocess.run([args.extract, crop, path, str(level)], check=True)
        return np.load(path / "nodes.npy"), np.load(path / "faces.npy")

    def run(command, patch, target):
        cfg = dest / (target + ".json")

        def rel(file):
            return os.path.relpath(file, dest)

        spec = {
            "method": "e6",
            "ct": rel(crop / "ct.npy"),
            "forest": rel(args.out / "forest.npy"),
            "level": level,
            "field_origin_vox": np.load(patch / "origin.npy").tolist(),
            "field": rel(patch / "w.npy"),
            "nodes": rel(patch / "nodes.npy"),
            "faces": rel(patch / "faces.npy"),
        }
        if command == "correct-field" and args.diagnostic_unguarded:
            spec["diagnostic_unguarded"] = True
        cfg.write_text(json.dumps(spec))
        subprocess.run(
            [args.cli, command, "--config", cfg, "--output", dest / target],
            check=True,
            stdout=subprocess.DEVNULL,
        )

    orig = dest / "original"
    nodes, faces = extract(orig, base / "w.npy")
    np.testing.assert_array_equal(faces, np.load(base / "faces.npy"))
    np.testing.assert_allclose(nodes, np.load(base / "nodes.npy"), atol=1e-9, rtol=0)
    run("correct-mesh", orig, "mesh")
    run("correct-field", orig, "field")
    a = np.load(orig / "w.npy").astype(float)
    b = np.load(dest / "field" / "corrected.npy")
    g, h = [np.stack(np.gradient(x), axis=3) for x in (a, b)]
    reverse = ((g * h).sum(3) <= 0) & ((g * g).sum(3) > 0)
    receipt = json.loads((dest / "field" / "CORRECTION.json").read_text())
    expected = receipt["gradient_conflicts_before"] if args.diagnostic_unguarded else 0
    if reverse.sum() != expected or np.max(abs(a - b)) > 0.09 + 1e-9:
        raise ValueError("field check failed")
    new = dest / "reextracted"
    changed, tri = extract(new, dest / "field" / "corrected.npy")
    run("correct-mesh", new, "both")
    ids = ref["vertex"].astype(int)
    p, n, locked = np.split(nodes[ids], 3, axis=1)
    native = ((locked - p) * n).sum(1)
    mesh = ((np.load(dest / "mesh" / "vertices.npy")[ids] - p) * n).sum(1)
    np.testing.assert_allclose(native, ref["native"], atol=1e-8, rtol=0)
    field, fstat = intersect(p, n, changed[:, 6:], tri)
    both, bstat = intersect(p, n, np.load(dest / "both" / "vertices.npy"), tri)
    native_hit, nstat = intersect(p, n, nodes[:, 6:], faces)
    mesh_hit, mstat = intersect(p, n, np.load(dest / "mesh" / "vertices.npy"), faces)
    for hit, direct in ((native_hit, native), (mesh_hit, mesh)):
        ok = np.isfinite(hit)
        np.testing.assert_allclose(hit[ok], direct[ok], atol=1e-7, rtol=0)
    diff = abs(mesh - ref["open_only"])
    np.testing.assert_allclose(mesh, ref["open_only"], atol=1e-6, rtol=0)
    stats = {
        "native": nstat,
        "mesh": mstat,
        "field": fstat,
        "grid_nodes": int(a.size),
        "gradient_conflicts_before": receipt["gradient_conflicts_before"],
        "gradient_conflicts_after": int(reverse.sum()),
        "reversed_near_level": int((reverse & (abs(a - level) <= 0.35)).sum()),
        "both": bstat,
        "original": len(nodes),
        "new": len(changed),
        "parity_max_vox": float(diff.max()),
        "parity_over_1e_6": int((diff > 1e-6).sum()),
    }
    print(k, stats, flush=True)
    return np.c_[
        ref["crop"],
        ids,
        ref["half_height"],
        ref["threshold80"],
        native,
        mesh,
        field,
        both,
        native_hit,
        mesh_hit,
    ], stats


def summarize(rows):
    mask = np.isfinite(rows[:, :8]).all(1)
    symmetric = np.isfinite(rows).all(1)

    def metrics(a, col):
        return {name: score(a[:, 4 + i] - a[:, col]) for i, name in enumerate(ARMS)}

    full = np.where(np.isfinite(rows), rows, rows[:, 4, None])
    return {
        "total": len(rows),
        "common": metrics(rows[mask], 2),
        "symmetric": metrics(rows[symmetric][:, [0, 1, 2, 3, 8, 9, 6, 7]], 2),
        "threshold80": metrics(rows[mask], 3),
        "native_fallback": metrics(full, 2),
        "available": {
            name: int(np.isfinite(rows[:, 4 + i]).sum()) for i, name in enumerate(ARMS)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cli", "extract", "root", "dense", "reference", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--diagnostic-unguarded", action="store_true")
    args = parser.parse_args()
    args.out.mkdir()
    count = export_model(args.root, args.dense, args.out / "forest.npy")
    data = np.genfromtxt(args.reference, delimiter=",", names=True)
    if (
        len(data) != 6261
        or set(data["crop"]) != set(hold)
        or len(np.unique(data[["crop", "vertex"]])) != len(data)
    ):
        raise ValueError("unexpected reference cohort")
    stats = {
        "training": count,
        "gradient_guard": not args.diagnostic_unguarded,
        "patches": {},
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
    }
    all_rows = []
    for k in hold:
        rows, info = run_patch(args, k, data[data["crop"] == k])
        all_rows.append(rows)
        stats["patches"][str(k)] = dict(**info, **summarize(rows))
    rows = np.vstack(all_rows)
    stats.update(summarize(rows))
    np.savetxt(
        args.out / "paired.csv",
        rows,
        delimiter=",",
        comments="",
        header="crop,vertex,half_height,threshold80,"
        + ",".join(ARMS)
        + ",native_ray,mesh_ray",
    )
    (args.out / "metrics.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    print(stats["common"])


if __name__ == "__main__":
    main()
