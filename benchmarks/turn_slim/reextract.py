"""E11. Re-extract meshes at different field strides, then match CT samples."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from fan_bound import audit, grid
from recto_preservation import measure
from scipy.spatial import cKDTree


def run(cli, recipe, dest, step):
    cfg = json.loads(recipe.read_text())
    for key in ("ct", "field", "fibres"):
        if key in cfg:
            cfg[key] = str((recipe.parent / cfg[key]).resolve())
    pitch = cfg["ct_grid"]["spacing_xyz"][0]
    if not np.allclose(cfg["grid"]["spacing_xyz"], 2 * pitch):
        raise ValueError("Expected half resolution winding field")
    cfg["turn_metric"] = {"coarse_stride": step // 2}
    cfg["material_fit"] = {"iterations": 32}
    dest.parent.mkdir(parents=True, exist_ok=True)
    child = dest.with_suffix(".json")
    child.write_text(json.dumps(cfg))
    subprocess.run(
        [str(cli), "extract-sheet", "--config", str(child), "--output", str(dest)],
        check=True,
    )


def points(d):
    mask = np.load(d / "mask.npy").astype(bool)
    return np.load(d / "xyz.npy")[mask]


def match(base, xyz, errors, child):
    # Match in physical 3D at a declared radius and keep only reciprocal
    # neighbours. Compare errors on the same accepted pairs, not pooled supports.
    candidate = points(child)
    err, _ = measure(child)
    d, i = cKDTree(candidate).query(xyz)
    _, j = cKDTree(xyz).query(candidate)
    pitch = json.loads(base.with_suffix(".json").read_text())["ct_grid"]["spacing_xyz"][
        0
    ]
    close = d <= pitch
    mutual = close & (j[i] == np.arange(len(i)))
    ok = mutual & np.isfinite(errors[:, 0]) & np.isfinite(err[i, 0])
    m = np.load(child / "mask.npy").astype(bool)
    v, t = grid(np.load(child / "xyz.npy"), m)
    bound = audit(v, t)
    receipt = json.loads((child / "SHEET-EXTRACT.json").read_text())
    metric = receipt["turn_metric"]
    return {
        "vertices": len(candidate),
        "original": len(xyz),
        "within_one": int(close.sum()),
        "mutual": int(mutual.sum()),
        "paired": int(ok.sum()),
        "distance_p95_vox": float(np.quantile(d, 0.95) / pitch),
        "sum_error_base": float(abs(errors[ok, 0]).sum()),
        "sum_error_candidate": float(abs(err[i[ok], 0]).sum()),
        "recto": metric["export_xyz"],
        "material": metric["material_fit"]["after"],
        "fixed_fan": bound,
        "mesh_faces": receipt["faces"],
        "stride": metric["coarse_stride"],
    }


def study(base, output, cli=None):
    rows = {}
    roots = sorted(p.parent for p in base.glob("*/SHEET-EXTRACT.json"))
    if not roots:
        raise ValueError("no reference extract")
    reference = {d.name: (points(d), measure(d)[0]) for d in roots}
    for step in (4, 8, 12, 16, 20):
        sub = {}
        for d in roots:
            child = output / ("step" + str(step)) / d.name
            if cli:
                run(cli, d.with_suffix(".json"), child, step)
            sub[d.name] = match(d, *reference[d.name], child)
            if sub[d.name]["stride"] != step // 2:
                raise ValueError("unexpected field stride")
        rows[step] = sub

        def total(key, sub=sub):
            return sum(x[key] for x in sub.values())

        print(
            step,
            total("vertices"),
            total("within_one") / total("original"),
            total("paired"),
            total("sum_error_base") / max(1, total("paired")),
            total("sum_error_candidate") / max(1, total("paired")),
            max(x["recto"]["max_error"] for x in sub.values()),
            max(x["material"]["max_error"] for x in sub.values()),
            sum(x["fixed_fan"]["lower_bound"] > 0.01 for x in sub.values()),
            flush=True,
        )
        (output / "reextract.json").write_text(
            json.dumps(rows, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cli", type=Path, help="If omitted, evaluate existing exports")
    args = p.parse_args()
    study(args.reference, args.output, args.cli)
