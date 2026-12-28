"""Audit preserved CT samples and the negative-W edge proxy on saved turns.

Run with three extraction parents (reference, E9, E10) and an output path.
Each reference directory NAME has a sibling NAME.json extraction recipe.
The CT proxy uses 31 points centred at the exported XYZ. Centre selection
favours narrow, separable bands. It cannot establish anatomical accuracy.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def samples(root):
    """Require every geometry file and the entire TIFF layer set."""
    files = {Path(k + ".npy") for k in ("xyz", "mask", "normals")}
    files.update(
        p.relative_to(root)
        for p in (root / "tifxyz").rglob("*")
        if p.suffix.lower() in (".tif", ".tiff")
    )
    required = {
        Path("tifxyz") / (k + ".tif")
        for k in ("x", "y", "z", "normal-x", "normal-y", "normal-z", "mask")
    }
    layers = {p.stem for p in files if p.parent.name == "layers"}
    masks = {stem.removesuffix("-mask") for stem in layers if stem.endswith("-mask")}
    if (
        not required <= files
        or not masks
        or masks != {stem for stem in layers if not stem.endswith("-mask")}
    ):
        raise ValueError(f"Incomplete TIFF set in {root}")
    return sorted(files)


def compare(root, other, paths):
    if samples(other) != paths:
        raise ValueError(f"Different sampler file sets in {other}")
    for p in paths:
        if (root / p).read_bytes() != (other / p).read_bytes():
            raise ValueError(f"Changed sampler in {other / p}")


def reference(x):
    """Vectorized CT part of hv_boundaries/recto_layers.reference, 80 cutoff."""
    # Return signed errors in voxels. Positive means the sample is above
    # the negative-W edge along the increasing-W axis.
    out = np.full((len(x), 2), np.nan)
    transitions = np.diff((x >= 80).astype(np.int8), axis=1, prepend=0, append=0)
    row, l = np.nonzero(transitions == 1)
    _, h = np.nonzero(transitions == -1)
    dist = np.abs(l + h - 31)
    runs = (h - l >= 3) & (dist <= 6)
    best = np.full(len(x), 31)
    np.minimum.at(best, row[runs], dist[runs])
    choice = runs & (dist == best[row])
    ties = np.bincount(row[choice], minlength=len(x))
    ok = choice & (ties[row] == 1) & (h - l <= 14) & (l >= 3) & (h <= 29)
    row, l, h = row[ok], l[ok], h[ok]
    ok = np.maximum(x[row, l - 2], x[row, h + 1]) < 80
    row, l, h = row[ok], l[ok], h[ok]

    def edge(i, step):
        low = np.minimum(x[row, i - step], x[row, i - 2 * step])
        high = np.maximum.reduce([x[row, i + j * step] for j in range(3)])
        target = (low + high) * 0.5
        result = np.full(len(row), np.nan)
        for j in range(-1, 3):
            a = i + (j - 1) * step
            u, v = x[row, a], x[row, a + step]
            use = np.isnan(result) & (high - low >= 35) & (u < target) & (target <= v)
            result[use] = (
                a[use] - 15 + step * (target[use] - u[use]) / (v[use] - u[use])
            )
        return result

    r, b = edge(l, 1), edge(h - 1, -1)
    ok = (2 <= b - r) & (b - r <= 14)
    t = l - 16 + (80 - x[row, l - 1]) / (x[row, l] - x[row, l - 1])
    out[row[ok], 0] = -r[ok]
    out[row[ok], 1] = -t[ok]
    return out


def measure(root):
    recipe = root.with_suffix(".json")
    cfg = json.loads(recipe.read_text())
    if cfg["sheet_lock"]["surface_side"] != "recto":
        raise ValueError("Expected explicit recto mode")
    ctfile = recipe.parent / cfg["ct"]
    wfile = recipe.parent / cfg["field"]
    ct = np.load(ctfile, mmap_mode="r")
    field = np.load(wfile).astype(float)
    mask = np.load(root / "mask.npy").astype(bool)
    xyz = np.load(root / "xyz.npy")[mask]
    normals = np.load(root / "normals.npy")[mask]
    spacing = np.array(cfg["ct_grid"]["spacing_xyz"])
    if not (spacing[0] > 0 and np.all(spacing == spacing[0])):
        raise ValueError("Expected isotropic CT spacing")
    p = (xyz - cfg["ct_grid"]["origin_xyz"]) / spacing
    n = normals / np.linalg.norm(normals, axis=1)[:, None]
    if not np.isfinite(p).all() or not np.isfinite(n).all():
        raise ValueError("Nonfinite geometry or zero normal")
    step = np.array(cfg["grid"]["spacing_xyz"])
    position = (xyz - cfg["grid"]["origin_xyz"]) / step
    gradient = np.stack(
        [
            map_coordinates(a, position.T[::-1], order=1, cval=np.nan)
            for a in np.gradient(field, *step[::-1])[::-1]
        ],
        axis=1,
    )
    dot = (n * gradient).sum(axis=1)
    flip = dot < 0
    n[flip] *= -1
    known = np.isfinite(dot) & (dot != 0)
    errors = np.full((len(n), 2), np.nan)
    count = 0
    for start in range(0, len(n), 4096):
        rows = np.arange(start, min(start + 4096, len(n)))
        offsets = (
            p[rows, None, :] + np.arange(-15, 16)[None, :, None] * n[rows, None, :]
        )
        x = map_coordinates(
            ct,
            offsets[..., ::-1].transpose(2, 0, 1),
            order=1,
            output=np.float64,
            cval=np.nan,
        )
        ok = np.isfinite(x).all(1) & known[rows]
        count += int(ok.sum())
        errors[rows[ok]] = reference(x[ok])
    return errors, {
        "reoriented_to_plus_W": int(flip.sum()),
        "unknown_W_sign": int((~known).sum()),
        "complete_oriented_profiles": count,
        "voxel_um": float(spacing[0]),
        "hashes": {
            "recipe": digest(recipe),
            "ct": digest(ctfile),
            "field": digest(wfile),
        },
    }


def summary(errors):
    valid = np.isfinite(errors).all(1)
    out = {
        "vertices": len(errors),
        "assessed": int(valid.sum()),
        "unassessed": int((~valid).sum()),
        "fraction": float(valid.mean()),
        "dense_hv_assessed": 0,
        "dense_hv_unassessed": len(errors),
    }
    for i, label in enumerate(("half_height", "threshold80")):
        z = errors[valid, i]
        a = abs(z)
        out[label] = (
            {
                "mae_vox": float(a.mean()),
                "p95_vox": float(np.percentile(a, 95)),
                "median_vox": float(np.median(a)),
                "bias_vox": float(z.mean()),
                "within_one": int((a <= 1).sum()),
                "within_one_fraction": float((a <= 1).mean()),
            }
            if len(a)
            else None
        )
    return out


def audit(base, others, prefix=""):
    results = {"comparison": [str(x) for x in others], "crops": {}}
    all_errors = []
    for path in sorted(base.glob("*.json")):
        root = path.with_suffix("")
        if not root.is_dir() or not root.name.startswith(prefix):
            continue
        paths = samples(root)
        for other in others:
            compare(root, other / root.name, paths)
        err, record = measure(root)
        record["sampler_sha256"] = {str(p): digest(root / p) for p in paths}
        record["identical_files_per_variant"] = len(paths)
        results["crops"][root.name] = record | summary(err)
        all_errors.append(err)
    if not all_errors:
        raise ValueError("No reference crops")
    results["pooled"] = summary(np.vstack(all_errors))
    results["all_sampler_bytes_identical"] = True
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "e9", "e10", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--prefix",
        default="",
        help="Only include crops whose names start with this prefix",
    )
    args = parser.parse_args()
    result = audit(args.baseline, [args.e9, args.e10], args.prefix)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
