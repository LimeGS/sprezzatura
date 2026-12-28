"""E20. Compare a candidate against the original CT rays, without retargeting.

The input folder has a sibling extraction recipe NAME.json. CT and field
are local NPY crops. Candidate XYZ has the same grid and original support.
With --rerasterized only physical ray correspondence applies, not vertex pairing.
An optional tri.npy gives flat C-order grid indices, two triangles per
complete cell with either diagonal. All distances in this audit are CT voxels.

This screen uses the negative-W half-height proxy. It cannot prove anatomical
identity. Distortion and UV overlap require a separate test on the same faces.
"""

import argparse
import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from fan_bound import grid
from recto_preservation import digest, reference
from scipy.ndimage import map_coordinates


def library(path=None):
    if path is None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "recto_rays.so"
            subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    str(Path(__file__).with_name("recto_rays.cpp")),
                    "-o",
                    str(target),
                ],
                check=True,
            )
            return library(target)
    lib = ctypes.CDLL(str(Path(path).resolve()))
    idx = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    xyz = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i = ctypes.c_int64
    lib.recto_hits.argtypes = [i, xyz, xyz, i, xyz, i, idx, xyz]
    lib.recto_hits.restype = ctypes.c_int
    return lib


def intersect(lib, origins, normals, vertices, faces):
    """Depth of a unique +/-12 voxel hit, NaN otherwise. Return ambiguity flags."""
    p, n, v = [
        np.ascontiguousarray(a, dtype=np.float64) for a in (origins, normals, vertices)
    ]
    f = np.asarray(faces)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or n.shape != p.shape
        or v.ndim != 2
        or v.shape[1] != 3
        or f.ndim != 2
        or f.shape[1] != 3
        or f.dtype.kind not in "iu"
        or not np.isfinite(p).all()
        or not np.allclose(np.linalg.norm(n, axis=1), 1, rtol=1e-6, atol=1e-9)
        or (f < 0).any()
        or (f >= len(v)).any()
        or not np.isfinite(v[f]).all()
    ):
        raise ValueError("Invalid faces, vertices or rays")
    f = np.ascontiguousarray(f, dtype=np.int64)
    out = np.empty((len(p), 2), float)
    if lib.recto_hits(len(p), p, n, len(v), v, len(f), f, out):
        raise ValueError("Empty mesh or rays, degenerate face or BVH failure")
    low, high = out.T
    multiple = high - low > 1e-4
    return np.where(multiple | ~np.isfinite(low), np.nan, low), multiple


def validate_faces(mask, faces):
    """Require both complementary triangles on every complete reference cell."""
    w = mask.shape[1]
    cells = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
    if (
        faces.shape != (int(2 * cells.sum()), 3)
        or not len(faces)
        or faces.dtype.kind not in "iu"
        or (faces < 0).any()
        or (faces >= mask.size).any()
    ):
        raise ValueError("Expected two integer address triples per cell")
    y, x = np.divmod(faces.astype(np.int64), w)
    top, left = y.min(1), x.min(1)
    if (
        (np.ptp(y, axis=1) != 1).any()
        or (np.ptp(x, axis=1) != 1).any()
        or not cells[top, left].all()
    ):
        raise ValueError("Face outside reference cells")
    corners = 2 * (y - top[:, None]) + x - left[:, None]
    omitted = 6 - corners.sum(1)
    ids = top * w + left
    order = ids.argsort()
    if (
        (np.diff(np.sort(corners, axis=1), axis=1) == 0).any()
        or not np.array_equal(ids[order], np.repeat(top_left(cells, w), 2))
        or not (omitted[order].reshape(-1, 2).sum(1) == 3).all()
    ):
        raise ValueError("Missing or repeated area in candidate topology")


def top_left(cells, w):
    row, col = np.nonzero(cells)
    return row * w + col


def sample(volume, xyz):
    return map_coordinates(
        volume,
        np.moveaxis(xyz[..., ::-1], -1, 0),
        order=1,
        output=np.float64,
        cval=np.nan,
    )


def frozen(base, xyz, mask):
    recipe = base.with_suffix(".json")
    cfg = json.loads(recipe.read_text())
    if cfg["sheet_lock"]["surface_side"] != "recto":
        raise ValueError("Expected an explicit recto recipe")
    ctpath = recipe.parent / cfg["ct"]
    fieldpath = recipe.parent / cfg["field"]
    ct = np.load(ctpath, mmap_mode="r")
    wf = np.load(fieldpath).astype(float)
    spacing = np.asarray(cfg["ct_grid"]["spacing_xyz"], float)
    step = np.asarray(cfg["grid"]["spacing_xyz"], float)
    if (
        ct.ndim != 3
        or ct.dtype != np.uint8
        or wf.ndim != 3
        or spacing.shape != (3,)
        or step.shape != (3,)
        or not np.isfinite(spacing).all()
        or not np.isfinite(step).all()
        or not (spacing > 0).all()
        or not (step > 0).all()
        or not (spacing[0] == spacing).all()
    ):
        raise ValueError("Expected isotropic 8-bit CT, a 3D field and valid spacing")
    p = (xyz[mask] - cfg["ct_grid"]["origin_xyz"]) / spacing
    pos = (xyz[mask] - cfg["grid"]["origin_xyz"]) / step
    n = np.load(base / "normals.npy")
    if n.shape != xyz.shape or not np.isfinite(p).all() or not np.isfinite(pos).all():
        raise ValueError("Invalid physical geometry")
    n = n[mask].astype(float)
    length = np.linalg.norm(n, axis=1)
    if not (length > 0).all():
        raise ValueError("Invalid support normal")
    n /= length[:, None]
    grad = np.stack(
        [sample(g, pos) for g in np.gradient(wf, *step[::-1])[::-1]], axis=-1
    )
    dot = (grad * n).sum(1)
    n[dot < 0] *= -1
    known = np.isfinite(dot) & (dot != 0)
    edge = np.full(len(p), np.nan)
    for start in range(0, len(p), 4096):
        rows = np.arange(start, min(start + 4096, len(p)))
        x = sample(
            ct, p[rows, None, :] + np.arange(-15, 16)[None, :, None] * n[rows, None, :]
        )
        complete = known[rows] & np.isfinite(x).all(1)
        edge[rows[complete]] = -reference(x[complete])[:, 0]
    meta = {
        "voxel_um": float(spacing[0]),
        "ct_origin_xyz": cfg["ct_grid"]["origin_xyz"],
        "unknown_W_sign": int((~known).sum()),
        "hashes": {
            k: digest(f)
            for k, f in [
                ("recipe", recipe),
                ("ct", ctpath),
                ("field", fieldpath),
                ("xyz", base / "xyz.npy"),
                ("mask", base / "mask.npy"),
                ("normals", base / "normals.npy"),
            ]
        },
    }
    return ct, p, n, edge, meta


def crossing(ct, p, move):
    """Search both directions for bright-dark-bright crossings on the 3D path.

    At most 1/8 voxel between samples. A dark interval of at least 1.5 voxels
    between two samples of intensity >=80 is a potential identity change.
    A missing path sample or travel beyond the audited radius fails the gate.
    """
    distance = np.linalg.norm(move, axis=1)
    unknown = (distance > 12) | ~np.isfinite(distance)
    flag = np.zeros(len(move), bool)
    chosen = np.flatnonzero((distance > 1e-9) & ~unknown)
    for start in range(0, len(chosen), 2048):
        rows = chosen[start : start + 2048]
        steps = int(np.ceil(distance[rows].max() * 8))
        path = (
            p[rows, None, :]
            + move[rows, None, :] * np.linspace(0, 1, steps + 1)[None, :, None]
        )
        x = sample(ct, path)
        unknown[rows] = ~np.isfinite(x).all(1)
        transitions = np.diff((x < 80).astype(np.int8), axis=1, prepend=0, append=0)
        i, a = np.nonzero(transitions == 1)
        _, b = np.nonzero(transitions == -1)
        between = (
            (a > 0) & (b <= steps) & ((b - a - 1) * distance[rows[i]] / steps >= 1.5)
        )
        flag[rows[i[between]]] = True
    return flag, unknown


def coverage(old, new, select):
    def counts(hits):
        d, m = hits
        return {
            "unique": int((np.isfinite(d) & select).sum()),
            "missing": int((~np.isfinite(d) & ~m & select).sum()),
            "multiple": int((m & select).sum()),
        }

    b, q = np.isfinite(old[0]), np.isfinite(new[0])
    return {
        "total": int(select.sum()),
        "original": counts(old),
        "candidate": counts(new),
        "paired": int((select & b & q).sum()),
        "lost": int((select & b & ~q).sum()),
        "gained": int((select & q & ~b).sum()),
    }


def stats(error):
    a = np.abs(error)
    if not len(a):
        return None
    return {
        "mae_vox": float(a.mean()),
        "p95_vox": float(np.quantile(a, 0.95)),
        "max_vox": float(a.max()),
        "within_one": int((a <= 1).sum()),
    }


def comparison(before, after):
    if len(before) != len(after):
        raise ValueError("Non-paired error arrays")
    worse = int(np.sum(np.abs(after) > np.abs(before) + 1e-9))
    prev, now = stats(before), stats(after)
    passed = bool(
        prev
        and now
        and worse == 0
        and all(now[k] <= prev[k] + 1e-9 for k in ["mae_vox", "p95_vox"])
    )
    return {
        "n": len(before),
        "worse": worse,
        "original": prev,
        "candidate": now,
        "pass": passed,
    }


def native_audit(base, candidate, lib):
    """Compare rerasterized geometry by physical ray only, with no vertex pairing."""
    return audit(base, candidate, lib, rerasterized=True)


def read_mask(path):
    mask = np.load(path)
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError("Invalid mask")
    return mask.astype(bool)


def audit(base, candidate, lib, *, rerasterized=False):
    mask = read_mask(base / "mask.npy")
    alt = candidate / "mask.npy"
    support = read_mask(alt) if rerasterized or alt.exists() else mask
    if not rerasterized and not np.array_equal(support, mask):
        raise ValueError("Candidate support differs")
    x = np.load(base / "xyz.npy").astype(float)
    y = np.load(candidate / "xyz.npy").astype(float)
    if (
        y.shape != (*support.shape, 3)
        or x.shape != (*mask.shape, 3)
        or not np.isfinite(y[support]).all()
    ):
        raise ValueError("Invalid grid geometry")
    ct, p, n, edge, meta = frozen(base, x, mask)
    if alt.exists():
        meta["hashes"]["candidate_mask"] = digest(alt)
    tri = grid(x, mask)[1]
    alt = candidate / "tri.npy"
    faces = np.load(alt) if alt.exists() else grid(y, support)[1]
    validate_faces(support, faces)
    meta["hashes"]["candidate_xyz"] = digest(candidate / "xyz.npy")
    if alt.exists():
        meta["hashes"]["candidate_faces"] = digest(alt)
    index = mask.ravel().cumsum() - 1
    old = intersect(lib, p, n, p, index[tri])
    coords = (y[support] - meta["ct_origin_xyz"]) / meta["voxel_um"]
    index = support.ravel().cumsum() - 1
    new = intersect(lib, p, n, coords, index[faces])
    b, q = old[0], new[0]
    known = np.isfinite(edge)
    both = np.isfinite(b) & np.isfinite(q)
    usable = both & known
    lost = np.isfinite(b) & ~np.isfinite(q)
    vertex_alert = bad_xyz = np.zeros(len(p), bool)
    vertex = None
    if not rerasterized:
        change = (y[mask] - x[mask]) / meta["voxel_um"]
        vertex_alert, bad_xyz = crossing(ct, p, change)
        delta = np.linalg.norm(change - edge[:, None] * n, axis=1)
        vertex = comparison(edge[known], delta[known])
    ray_move = np.where(both, q - b, 0)[:, None] * n
    ray_alert, bad_ray = crossing(ct, p + np.where(both, b, 0)[:, None] * n, ray_move)
    paired = comparison((b - edge)[usable], (q - edge)[usable])
    alerts = vertex_alert | ray_alert
    unassessed = bad_xyz | bad_ray
    gate = bool(
        not lost.any()
        and not alerts.any()
        and not unassessed.any()
        and paired["pass"]
        and (rerasterized or vertex["pass"])
    )
    result = meta | {
        "pass": gate,
        "rerasterized": rerasterized,
        "candidate_vertices": int(support.sum()),
        "faces": len(faces),
        "coverage": coverage(old, new, np.ones(len(p), bool)),
        "proxy_coverage": coverage(old, new, known),
        "paired": paired,
        "vertex": vertex,
        "crossings": {
            "vertex": None if rerasterized else int(vertex_alert.sum()),
            "paired_ray": int(ray_alert.sum()),
            "union": int(alerts.sum()),
            "union_proxy": int((alerts & known).sum()),
            "unassessed_moves": int(unassessed.sum()),
        },
    }
    arrays = {
        "original": b,
        "candidate": q,
        "edge": edge,
        "lost": lost,
        "original_multiple": old[1],
        "candidate_multiple": new[1],
        "ray_alert": ray_alert,
        "unassessed": unassessed,
    }
    if not rerasterized:
        arrays.update(vertex_error=delta, vertex_alert=vertex_alert)
    dump = {"mask": mask}
    for k, v in arrays.items():
        dump[k] = np.full(
            mask.shape, False if v.dtype == bool else np.nan, dtype=v.dtype
        )
        dump[k][mask] = v
    return result, dump


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "candidate", "output"):
        arg.add_argument(name, type=Path)
    arg.add_argument(
        "--dump", type=Path, help="Save grid-aligned diagnostics in NPZ format."
    )
    arg.add_argument(
        "--library",
        type=Path,
        help="Use a prebuilt recto_rays.so instead of compiling with g++.",
    )
    arg.add_argument(
        "--require-pass",
        action="store_true",
        help="Exit 1 if the CT and coverage screen fails.",
    )
    arg.add_argument(
        "--rerasterized",
        action="store_true",
        help="Use physical ray correspondence only. Candidate mask is mandatory.",
    )
    args = arg.parse_args()
    result, data = audit(
        args.base, args.candidate, library(args.library), rerasterized=args.rerasterized
    )
    if args.dump:
        with args.dump.open("xb") as f:
            np.savez_compressed(f, **data)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    if args.require_pass and not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
