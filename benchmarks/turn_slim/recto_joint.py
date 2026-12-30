"""E16-E19. CT-constrained joint depth/UV fit. Coordinates in isotropic CT voxels."""

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
from atlas import exact_check, library, metric, source
from fan_bound import audit
from free_uv import solve
from material_ablation import raster_uv
from scipy.ndimage import map_coordinates


def bands(x, level=80.0, strict=False):
    """Find two edges of the same density band. Leave ambiguous rays unchanged.

    Estimate both edges at fixed contrast. The separate evaluator uses
    local half-height on the original CT, never these fitted targets.
    """
    if x.ndim != 2 or x.shape[1] != 31 or not np.isfinite(level) or level <= 0:
        raise ValueError("Expected 31 samples and a positive level")
    bright = x >= level
    signs = np.diff(bright.astype(np.int8), axis=1, prepend=0, append=0)
    i, l = np.nonzero(signs == 1)
    _, h = np.nonzero(signs == -1)
    # Require a bright origin in the selected run and two exterior samples.
    use = (
        (l <= 15)
        & (h > 15)
        & (l >= 2)
        & (h <= 29)
        & (h - l >= 3)
        & (h - l <= 14)
        & (abs(l + h - 31) <= 6)
    )
    i, l, h = i[use], l[use], h[use]
    ok = (x[i, l - 2] < level) & (x[i, h + 1] < level) & np.isfinite(x[i]).all(1)
    if strict:
        # Four consecutive bright samples through the anchor. Even a
        # sloped leading edge can then be located before the travel cap.
        ok &= (l <= 12) & (x[i, 12:16].min(1) > level + 0.01)
    i, l, h = i[ok], l[ok], h[ok]

    def edge(a, b):
        return a - 15 + (b - a) * (level - x[i, a]) / (x[i, b] - x[i, a])

    front = edge(l - 1, l)
    back = edge(h, h - 1)
    pair = np.zeros((len(x), 2))
    pair[i] = np.c_[front, back]
    return pair


def guarded(pair, phase, cap=2.0, max_phase=0.35):
    """Use a connected interval from the seed toward the near edge."""
    if not 0 < cap <= 4 or not 0 < max_phase <= 0.5 or phase.shape != (len(pair), 9):
        raise ValueError("Invalid movement budget")
    target = np.clip(pair[:, 0], -cap, 0.0)
    width = pair[:, 1] - pair[:, 0]
    # For subvoxel proposals check the next full sample as well.
    safe = np.isfinite(phase[:, :5]) & (np.abs(phase[:, :5]) <= max_phase)
    reach = np.cumprod(safe[:, ::-1], 1).sum(1) - 1
    return np.where(
        (width >= 2) & (width <= 14) & (reach > 0), np.maximum(target, -reach), 0.0
    )


def profiles(root, x, n, pitch):
    cfg = json.loads(root.with_suffix(".json").read_text())
    if cfg["sheet_lock"]["surface_side"] != "recto" or cfg["sheet_step"] != 1:
        raise ValueError("Need explicit recto and a unit winding period")
    sp = np.array(cfg["ct_grid"]["spacing_xyz"])
    if not np.all(sp == pitch) or not pitch > 0:
        raise ValueError("Expected one isotropic CT voxel per pixel")
    ct = np.load(root.parent / cfg["ct"], mmap_mode="r")
    field = np.load(root.parent / cfg["field"]).astype(float)
    spacing = np.array(cfg["grid"]["spacing_xyz"])

    def at(a, p):
        return map_coordinates(
            a, np.moveaxis(p[..., ::-1], -1, 0), order=1, cval=np.nan, output=float
        )

    p = (x - cfg["grid"]["origin_xyz"]) / spacing
    g = np.stack([at(z, p) for z in np.gradient(field, *spacing[::-1])[::-1]], 1)
    sign = (g * n).sum(1)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    if not np.isfinite(length).all() or (length <= 0).any():
        raise ValueError("Invalid input normals")
    n = n / length
    n[sign < 0] *= -1
    q = (x - cfg["ct_grid"]["origin_xyz"]) / pitch
    gray = at(ct, q[:, None] + np.arange(-15, 16)[None, :, None] * n[:, None])
    vals = at(
        field,
        p[:, None] + np.arange(-4, 5)[None, :, None] * n[:, None] * pitch / spacing,
    )
    vals[(~np.isfinite(sign)) | (sign == 0)] = np.nan
    return n, gray, vals - vals[:, 4:5]


def fit(so, x, n, u, tri, target, steps, weight, uv_cap=0.20):
    if (
        len(x) >= 2**31
        or len(tri) >= 2**31
        or tri.ndim != 2
        or tri.shape[1] != 3
        or tri.dtype.kind not in "iu"
        or tri.min() < 0
        or tri.max() >= len(x)
    ):
        raise ValueError("Invalid topology")
    if (
        x.shape != (len(x), 3)
        or n.shape != x.shape
        or u.shape != (len(x), 2)
        or target.shape != (len(x),)
        or not np.allclose(np.linalg.norm(n, axis=1), 1)
    ):
        raise ValueError("Invalid nodes")
    nodes = np.ascontiguousarray(np.column_stack((x, n, u, target)), dtype=float)
    if (
        not np.isfinite(nodes).all()
        or not np.isfinite([uv_cap, weight]).all()
        or not 0 <= steps < 2**31
    ):
        raise ValueError("Nonfinite nodes or invalid controls")
    lib = ctypes.CDLL(str(Path(so).resolve()))
    integer = ctypes.c_int32
    number = ctypes.c_double
    array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.recto_fit.argtypes = [
        integer,
        integer,
        array,
        np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
        integer,
        number,
        number,
        array,
        array,
        array,
    ]
    lib.recto_fit.restype = ctypes.c_int
    shifts = np.empty_like(x, dtype=float, order="C")
    error = np.empty(len(tri))
    log = np.empty(3)
    rc = lib.recto_fit(
        len(x),
        len(tri),
        nodes,
        np.ascontiguousarray(tri, dtype=np.int32),
        steps,
        weight,
        uv_cap,
        shifts,
        error,
        log,
    )
    if rc or not np.isfinite(shifts).all():
        raise ValueError("Failed joint fit")
    return shifts, error, log


def faces(ids):
    return np.concatenate([ids[:, [0, 1, 2]], ids[:, [3, 2, 1]]])


def reorder(ids, mask, center):
    # Rotate cell labels to preserve the CCW orientation on the other diagonal.
    w = mask.shape[1]
    if center < w + 1 or center >= mask.size - w - 1 or center % w in (0, w - 1):
        raise ValueError("Expected an interior cell fan")
    q = ids.copy()
    change = (q[:, 0] == center) | (q[:, 3] == center)
    if change.sum() != 2:
        raise ValueError("Incomplete fan")
    q[change] = q[change][:, [1, 3, 0, 2]]
    return q


def protect(so, raw, normals, mask, pitch, ids, xyz):
    """Rollback at lost or ambiguous rays. Never drop a ray from the denominator."""
    from recto_gate import intersect
    from recto_gate import library as rays
    from scipy.spatial import cKDTree

    lib = rays(so)
    p = raw[mask] / pitch
    n = normals[mask].astype(float)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    default = source(raw, mask, raw)
    from recto_centroid import centers

    cell = mask.ravel().cumsum() - 1
    center, axis = centers(p, n, cell[faces(default)])
    origins = np.r_[p, center]
    directions = np.r_[n, axis]
    base = intersect(
        lib, origins, directions, raw.reshape(-1, 3) / pitch, faces(default)
    )[0]
    neighbors = cKDTree(p)
    pinned = np.zeros(len(p), bool)
    history = []
    for radius in (3.0, 7.0, 16.0, 32.0, np.inf):
        changed = intersect(
            lib, origins, directions, xyz.reshape(-1, 3) / pitch, faces(ids)
        )[0]
        lost = np.isfinite(base) & ~np.isfinite(changed)
        history.append(int(lost.sum()))
        if not lost.any():
            break
        if np.isfinite(radius):
            # Include the complete segment, not just the ray origin.
            a = np.arange(-12.0, 13.0, 2.0)
            q = origins[lost, None] + directions[lost, None] * a[None, :, None]
            close = neighbors.query_ball_point(q.reshape(-1, 3), radius)
            for row in close:
                pinned[row] = True
        else:
            pinned[:] = True
        v = xyz[mask]
        v[pinned] = raw[mask][pinned]
        xyz[mask] = v
        affected = pinned[cell[ids]].any(1)
        ids[affected] = default[affected]
    if history[-1]:
        history.append(
            int(
                np.count_nonzero(
                    np.isfinite(base)
                    & ~np.isfinite(
                        intersect(
                            lib,
                            origins,
                            directions,
                            xyz.reshape(-1, 3) / pitch,
                            faces(ids),
                        )[0]
                    )
                )
            )
        )
    if history[-1]:
        raise ValueError("Coverage repair failed")
    return history


def adapt(ids, xyz, uv, normal, limit=0.15):
    """Minimize worst per-cell stretch, screening both orientations."""
    from atlas import stretches

    other = ids[:, [1, 3, 0, 2]]
    rotated = ids[:, 0] != ids.min(1)
    other[rotated] = ids[rotated][:, [2, 0, 3, 1]]
    x = xyz.reshape(-1, 3)
    q = uv.reshape(-1, 2)

    def test(cells):
        t = faces(cells)
        a, b, c = x[t].transpose(1, 0, 2)
        signed = (np.cross(b - a, c - a) * normal.reshape(-1, 3)[t].sum(1)).sum(1)
        a, b, c = q[t].transpose(1, 0, 2)
        area = np.linalg.det(np.stack([b - a, c - a], axis=1))
        valid = ((area > 0) & (signed > 0)).reshape(2, -1).all(0)
        errors = np.full(len(cells), np.inf)
        if valid.any():
            z = cells[valid]
            errors[valid] = (
                abs(stretches(x[z], q[z]) - 1).reshape(2, -1, 2).max(axis=(0, 2))
            )
        return errors

    a = test(ids)
    b = test(other)
    flip = (a >= limit) & (b < a * 0.999)
    ids[flip] = other[flip]


def run(
    root,
    out,
    so,
    atlas,
    steps=32,
    weight=0.05,
    cap=2.0,
    mode="original",
    iterations=60,
    seed=None,
    rays=None,
    strict=False,
):
    if (
        not np.isfinite(cap)
        or iterations < 0
        or mode not in ("original", "fan", "adaptive")
    ):
        raise ValueError("Invalid controls")
    if strict and rays is None:
        raise ValueError("Strict mode requires ray coverage checks")
    if strict and cap > 1.49:
        raise ValueError("Requires cap below gap guard")
    pitch = float(json.loads((root / "SHEET-EXTRACT.json").read_text())["pitch_um"])
    raw = np.load(root / "xyz.npy")
    normals = np.load(root / "normals.npy")
    mask = np.load(root / "mask.npy").astype(bool)
    ids = source(raw, mask, raw)
    n, gray, phase = profiles(root, raw[mask], normals[mask], pitch)
    pair = bands(gray, strict=strict)
    target = guarded(pair, phase, cap)
    uv = raster_uv(mask) if seed is None else np.load(seed) / pitch
    if (
        uv.shape != (*mask.shape, 2)
        or not np.isfinite(uv).all()
        or abs(uv).max() > 2**18
    ):
        raise ValueError("Expected bounded UV grid")
    index = mask.ravel().cumsum() - 1
    lib = library(atlas)
    t = faces(ids)
    z, error, info = fit(
        so, raw[mask] / pitch, n, uv[mask], index[t], target, steps, weight
    )
    xyz = raw.copy()
    xyz[mask] += z[:, 0, None] * n * pitch
    uv[mask] += z[:, 1:]
    before = audit(xyz.reshape(-1, 3), t)
    extra = {}
    if mode in ("fan", "adaptive") and before["witness"] is not None:
        center = before["witness"]["center"]
        # Reobserve the alternative patch on the same rays, then refit.
        ids = reorder(ids, mask, center)
        t = faces(ids)
        n, gray, phase = profiles(root, raw[mask], normals[mask], pitch)
        target = guarded(bands(gray, strict=strict), phase, cap)
        z, error, info = fit(
            so,
            raw[mask] / pitch,
            n,
            raster_uv(mask)[mask],
            index[t],
            target,
            steps,
            weight,
        )
        xyz[mask] = raw[mask] + z[:, 0, None] * n * pitch
        uv = raster_uv(mask)
        uv[mask] += z[:, 1:]
        extra = {"center": center, "base_lower": before["lower_bound"]}
    if mode == "adaptive":
        adapt(ids, xyz, uv, normals)
    if rays is not None:
        extra["lost_history"] = protect(rays, raw, normals, mask, pitch, ids, xyz)
    t = faces(ids)
    extra["diagonals"] = int((ids[:, 0] != source(raw, mask, raw)[:, 0]).sum())
    z[:, 0] = np.einsum("ij,ij->i", (xyz[mask] - raw[mask]) / pitch, n)
    uv = np.ldexp(np.rint(np.ldexp(uv, 34)), -34)
    if lib.atlas_check(len(ids), np.zeros(len(ids), np.int64), uv.reshape(-1, 2)[ids]):
        uv = raster_uv(mask)
    if iterations:
        uv, _history = solve(
            xyz / pitch, mask, normals, lib, iterations, True, cells=ids, seed=uv
        )
    u = np.ldexp(np.rint(np.ldexp(uv * pitch, 34)), -34)
    q = u.reshape(-1, 2)[ids]
    if (
        not np.isfinite(u).all()
        or np.max(abs(u)) > 2**18
        or lib.atlas_check(len(ids), np.zeros(len(ids), np.int64), q)
    ):
        raise ValueError("Invalid UV embedding")
    v = xyz.reshape(-1, 3)[ids]
    stat = metric(v, q, 0.01)
    bound = audit(xyz.reshape(-1, 3), t, certify_count=True)
    out.mkdir(exist_ok=False, parents=True)
    for tag, a in {
        "mask": mask,
        "xyz": xyz,
        "tri": t,
        "uv_um": u,
        "depth": z[:, 0],
        "target": target,
        "edges": pair,
    }.items():
        np.save(out / (tag + ".npy"), a)
    result = dict(
        stat,
        paired=int((pair[:, 1] > 0).sum()),
        mobile=int((target != 0).sum()),
        moved=int((abs(z[:, 0]) > 1e-9).sum()),
        depth_mean=float(-z[:, 0].mean()),
        steps=int(info[2]),
        initial_fit_peak=float(error.max()),
        lower=bound["lower_bound"],
        locked=bound["proved_over_1pct_at_least"],
        faces=len(t),
        mode=mode,
        cap=cap,
        weight=weight,
        iterations=iterations,
        **extra,
    )
    if stat["max"] < 1:
        high = (int(stat["max"] * 1e8) + 2) / 1e8
        exact_check(v, v, q, high)
        result["upper"] = high
    (out / "fan.json").write_text(json.dumps(bound, indent=2))
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "out", "so", "atlas"]:
        p.add_argument(k, type=Path)
    p.add_argument(
        "--mode", choices=["original", "fan", "adaptive"], default="original"
    )
    p.add_argument("--iterations", type=int, default=60)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--cap", type=float, default=2.0)
    p.add_argument("--weight", type=float, default=0.05)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--rays", type=Path)
    p.add_argument("--seed", type=Path)
    a = p.parse_args()
    print(a.root.name, run(**vars(a)), flush=True)
