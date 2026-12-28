"""E16/E17. Compare the native mesh to raw Surface Nets and the export to fixed CT rays.

Pass a parent of reference NAME/SHEET-EXTRACT.json folders with sibling
NAME.json recipes, then an output parent. With --cli, create raw, pair and
guarded subdirectories. Without --cli, audit existing outputs. Use local NPY
calibrated 8-bit CT crops, a unit field stride and the negative-W hypothesis.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from recto_gate import comparison, crossing, library, native_audit, sample
from recto_preservation import digest, reference


def extract(base, out, mode, cli):
    recipe = base.with_suffix(".json")
    cfg = json.loads(recipe.read_text())
    for key in ("ct", "field", "mask", "fibres"):
        if key in cfg:
            cfg[key] = str((recipe.parent / cfg[key]).resolve())
    if mode == "raw":
        cfg["sheet_lock"] = False
        cfg["turn_metric"] = {"iterations": 0, "coarse_stride": 1}
    else:
        cfg["sheet_lock"].update(pixel_lock=False, recto_edges=mode, recto_threshold=80)
        cfg["turn_metric"] = {"coarse_stride": 1}
    out.parent.mkdir(parents=True, exist_ok=True)
    recipe = out.with_suffix(".json")
    with recipe.open("x") as f:
        json.dump(cfg, f)
    subprocess.run(
        [
            str(cli.resolve()),
            "extract-sheet",
            "--config",
            str(recipe),
            "--output",
            str(out),
        ],
        check=True,
    )


def mesh(folder):
    vertices, faces, normals = [], [], []
    with (folder / "mesh.obj").open() as f:
        for line in f:
            if line.startswith("v "):
                vertices.append(list(map(float, line.split()[1:])))
            elif line.startswith("vn "):
                normals.append(list(map(float, line.split()[1:])))
            elif line.startswith("f "):
                faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    x, t, n = np.array(vertices), np.array(faces), np.array(normals)
    if (
        not len(x)
        or not len(t)
        or n.shape != x.shape
        or x.shape[1] != 3
        or t.shape[1] != 3
        or t.min() < 0
        or t.max() >= len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(n).all()
        or (np.linalg.norm(n, axis=1) == 0).any()
    ):
        raise ValueError("Invalid native OBJ geometry")
    return x, t, n


def paired_mesh(raw, candidate, cfg):
    x, faces, n = mesh(raw)
    y, other, _ = mesh(candidate)
    if x.shape != y.shape or not np.array_equal(faces, other):
        raise ValueError("Native face correspondence changed")
    ct = np.load(cfg["ct"], mmap_mode="r")
    spacing = cfg["ct_grid"]["spacing_xyz"][0]
    p = (x - cfg["ct_grid"]["origin_xyz"]) / spacing
    move = (y - x) / spacing
    alert, unknown = crossing(ct, p, move)
    a, b = [u[faces[:, 1:]] - u[faces[:, :1]] for u in (x, y)]
    c, d = [np.cross(e[:, 0], e[:, 1]) for e in (a, b)]
    cosine = (c * d).sum(1) / (np.linalg.norm(c, axis=1) * np.linalg.norm(d, axis=1))
    gram = a @ a.transpose(0, 2, 1)
    sv = np.linalg.svd(np.linalg.solve(np.linalg.cholesky(gram), b), compute_uv=False)
    stretch = np.maximum(sv[:, 0], 1 / sv[:, 1])
    edges = np.sort(faces[:, [[0, 1], [0, 2], [2, 1]]].reshape(-1, 2), axis=1)
    edges, count = np.unique(edges, axis=0, return_counts=True)
    border = np.unique(edges[count == 1])
    n /= np.linalg.norm(n, axis=1)[:, None]
    step = np.asarray(cfg["grid"]["spacing_xyz"])
    pos = (x - cfg["grid"]["origin_xyz"]) / step
    field = np.load(cfg["field"]).astype(float)
    grad = np.stack([sample(g, pos) for g in np.gradient(field, *step[::-1])[::-1]], -1)
    dot = (grad * n).sum(1)
    n[dot < 0] *= -1
    profiles = sample(
        ct, p[:, None, :] + np.arange(-15, 16)[None, :, None] * n[:, None, :]
    )
    good = np.isfinite(profiles).all(1) & np.isfinite(dot) & (dot != 0)
    depth = np.full(len(p), np.nan)
    depth[good] = -reference(profiles[good])[:, 0]
    good = np.isfinite(depth)
    errors = np.linalg.norm(move[good] - n[good] * depth[good, None], axis=1)
    moved = np.linalg.norm(move, axis=1) > 1e-6
    lock = cfg["sheet_lock"]
    return {
        "raw_sha256": digest(raw / "mesh.obj"),
        "mesh_sha256": digest(candidate / "mesh.obj"),
        "vertices": len(y),
        "faces": len(faces),
        "boundary": len(border),
        "moved_boundary": int(moved[border].sum()),
        "moved": int(moved.sum()),
        "alerts": int(alert.sum()),
        "unassessed": int(unknown.sum()),
        "min_cosine": float(cosine.min()),
        "max_relative_stretch": float(stretch.max()),
        "invalid_cosine": int((cosine < lock.get("anti_fold_min_cos", 0.35)).sum()),
        "invalid_stretch": int((stretch > lock.get("mesh_max_stretch", 1.45)).sum()),
        "proxy": comparison(depth[good], errors),
    }


def study(baseline, out, cli=None):
    lib = library()
    roots = sorted(p.parent for p in baseline.glob("*/SHEET-EXTRACT.json"))
    if not roots:
        raise ValueError("Empty extraction parent")
    if cli:
        out.mkdir(parents=True, exist_ok=False)
    rows = {}
    for base in roots:
        raw = out / "raw" / base.name
        if cli:
            extract(base, raw, "raw", cli)
        ref = json.loads((base / "SHEET-EXTRACT.json").read_text())
        initial = json.loads((raw / "SHEET-EXTRACT.json").read_text())
        if initial["sheet_lock"]["enabled"] or initial["inputs"] != ref["inputs"]:
            raise ValueError("Expected unlocked Surface Nets from the same inputs")
        rows[base.name] = {}
        for mode in ("pair", "guarded"):
            d = out / mode / base.name
            if cli:
                extract(base, d, mode, cli)
            receipt = json.loads((d / "SHEET-EXTRACT.json").read_text())
            cfg = json.loads(d.with_suffix(".json").read_text())
            diag = receipt["sheet_lock"]["recto_edges"]
            if (
                diag["mode"] != mode
                or receipt["inputs"] != ref["inputs"]
                or diag["threshold"] != 80
            ):
                raise ValueError("Wrong mode, CT threshold or inputs")
            for key in ("field", "ct"):
                cfg[key] = d.parent / cfg[key]
            result, _ = native_audit(base, d, lib)
            native = paired_mesh(raw, d, cfg)
            rows[base.name][mode] = {
                "native": native,
                "export": result,
                "edges": diag,
                "metric": receipt["turn_metric"],
            }
            print(
                base.name,
                mode,
                native["alerts"],
                result["coverage"]["lost"],
                result["pass"],
                flush=True,
            )
    with (out / "recto_native.json").open("x") as f:
        json.dump(rows, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cli", type=Path)
    args = parser.parse_args()
    study(args.baseline, args.out, args.cli)
