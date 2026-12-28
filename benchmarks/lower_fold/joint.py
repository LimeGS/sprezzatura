"""Local paired extraction on archived UV domains, in CT voxels.

Use with Python 3.12, NumPy and SciPy. A profile starts at a fresh native
field crossing, proceeds along increasing W and targets the first CT edge.
Only proposals that preserve the local surface pass to the coupled solve.
This benchmark keeps the UV map fixed. It does not reparameterize the sheet.
"""

from __future__ import annotations

import argparse
import json
import mmap
import resource
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


def evict(*arrays: np.ndarray) -> None:
    for a in arrays:
        if isinstance(a, np.memmap):
            a._mmap.madvise(mmap.MADV_DONTNEED)


def anchors(path: Path, origin: np.ndarray, shape: tuple) -> dict:
    """Keep all valid archived pixels with trilinear support in the crop."""
    xyz, mask = (np.load(path / f"{k}.npy", mmap_mode="r") for k in ("pts", "mask"))
    assert xyz.shape == (3, *mask.shape)
    end = origin + np.asarray(shape[::-1]) - 1
    found = []
    for i in range(0, len(mask), 256):
        a = xyz[:, i : i + 256]
        ok = (a[2] >= origin[2]) & (a[2] <= end[2])
        if ok.any():
            for k in (0, 1):
                ok &= (a[k] >= origin[k]) & (a[k] <= end[k])
            ok &= mask[i : i + 256] > 0
            y, x = np.nonzero(ok)
            if len(y):
                found.append(
                    ((i + y).astype("i4"), x.astype("i4"), a[:, y, x].T.copy())
                )
        evict(xyz, mask)
    if not found:
        raise ValueError(f"No covered pixels in {path}")
    return dict(zip(("row", "col", "old_xyz"), map(np.concatenate, zip(*found))))


def sample(vol: np.ndarray, points: np.ndarray) -> np.ndarray:
    return map_coordinates(
        vol,
        np.moveaxis(points[..., ::-1], -1, 0),
        output=np.float32,
        order=1,
        prefilter=False,
        mode="constant",
        cval=np.nan,
    )


def residual(
    q: np.ndarray, w: np.ndarray, origin: np.ndarray, axis: np.ndarray, k: int
) -> np.ndarray:
    x, y = (np.interp(q[:, 2], axis[:, 2], axis[:, j]) for j in (0, 1))
    angle = (np.arctan2(q[:, 1] - y, q[:, 0] - x) / (2 * np.pi)) % 1
    return (sample(w, (q - origin) / 2.0) / 1.016 + angle + k).astype("f4")


def profile_edges(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Conservative subset of E16. Require one band through the W root."""
    bright = p >= 80
    first = 15 - np.argmax(~bright[:, 15::-1], axis=1) + 1
    last = 15 + np.argmax(~bright[:, 15:], axis=1) - 1
    ok = (
        bright[:, 15]
        & (first >= 2)
        & (last <= 28)
        & (last - first >= 2)
        & (last - first <= 13)
        & (np.abs(last + first - 30) <= 6)
        & np.isfinite(p).all(1)
    )
    idx = np.arange(len(p))
    edges = []
    for start, step in ((first, 1), (last, -1)):
        get = p[idx[:, None], np.clip(start[:, None] + step * np.arange(-2, 3), 0, 30)]
        low = get[:, :2].min(1)
        high = get[:, 2:].max(1)
        mid = ((low + high) / 2)[:, None]
        cross = (get[:, :-1] < mid) & (get[:, 1:] >= mid)
        j = cross.argmax(1)
        ok &= (get[:, 0] < 80) & (high - low >= 35) & (cross.sum(1) == 1)
        f = (mid[:, 0] - get[idx, j]) / np.maximum(1e-5, get[idx, j + 1] - get[idx, j])
        edges.append(start - 15 + step * (j - 2 + f))
    left, right = edges
    return left.astype("f4"), ok & (left <= 0) & (right >= 0) & (right - left >= 2) & (
        right - left <= 14
    )


def proposals(
    q: np.ndarray,
    k: int,
    w: np.ndarray,
    ct: np.ndarray,
    wo: np.ndarray,
    co: np.ndarray,
    axis: np.ndarray,
) -> tuple:
    def r(a):
        return residual(a, w, wo, axis, k)

    grad = np.column_stack(
        [(r(q + b) - r(q - b)) / 4 for b in np.eye(3, dtype="f4") * 2]
    )
    slope = np.linalg.norm(grad, axis=1)
    n = grad / np.maximum(slope[:, None], 1e-6)
    val = r(q)
    offset = np.zeros(len(q), "f4")
    valid = (slope > 0.009) & (slope < 0.4) & (abs(val) <= 0.48)
    # Refit the crossing per UV, independently of the old lock distance.
    for _ in range(4):
        offset = np.clip(offset - val / np.maximum(slope, 0.009), -7, 7)
        val = r(q + offset[:, None] * n)
    root = q + offset[:, None] * n
    valid &= (abs(val) < 0.003) & (r(root - 0.5 * n) < 0) & (r(root + 0.5 * n) > 0)
    p = sample(
        ct,
        (root - co)[:, None, :]
        + n[:, None, :] * np.arange(-15, 16, dtype="f4")[None, :, None],
    )
    edge, band = profile_edges(p)
    shift = offset + edge
    estimate = q + shift[:, None] * n
    target = r(estimate)
    accept = (
        valid
        & band
        & (abs(shift) < 3.0)
        & (abs(shift) > 0.06)
        & (target >= -0.38)
        & (target <= 0.025)
    )
    return (
        np.where(accept[:, None], estimate, q),
        n,
        int(valid.sum()),
        int((band & valid).sum()),
    )


def triangles(a: dict, full_cells: bool = False):
    """Both triangles of each cell including triangles with one missing corner."""
    y = a["row"] - a["row"].min()
    x = a["col"] - a["col"].min()
    grid = np.full((int(y.max()) + 2, int(x.max()) + 2), -1, "i4")
    grid[y, x] = np.arange(len(x))
    for i in range(0, len(x), 80000):
        sl = slice(i, i + 80000)
        v, u = y[sl], x[sl]
        for j in (1, -1):
            tri = np.column_stack([grid[v, u], grid[v, u + j], grid[v + j, u]])
            keep = (tri >= 0).all(axis=1)
            if full_cells:
                keep &= grid[v + j, u + j] >= 0
            if keep.any():
                yield tri[keep]


def bound_geometry(a: dict, proposal: np.ndarray) -> np.ndarray:
    """Bound each proposal for *all* subsets, so a later veto cannot create a flip.

    For each adjacent pixel triangle the moved vertex can contribute at
    most a fixed fraction of its minimum singular value to the Jacobian.
    A displacement of the base vertex affects both columns. A stronger
    check on the combined triangle follows independently in the report.
    """
    q = a["old_xyz"]
    limit = np.full(len(q), np.inf, "f4")
    for t in triangles(a):
        p = q[t]
        u, v = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        s = np.sqrt(
            np.maximum(
                0,
                (
                    (u * u + v * v).sum(1)
                    - np.sqrt(((u * u - v * v).sum(1)) ** 2 + 4 * (u * v).sum(1) ** 2)
                )
                / 2,
            )
        )
        for i in range(3):
            np.minimum.at(limit, t[:, i], s * 0.27)
    length = np.linalg.norm(proposal - q, axis=1)
    return (
        q
        + (proposal - q)
        * np.minimum(1, np.minimum(0.35, limit) / np.maximum(length, 1e-6))[:, None]
    )


def joint(a: dict, b: dict, floor: float) -> tuple:
    """Require clearance against every anchor and every possible opposite endpoint."""
    q, p = a["old_xyz"], a["control_xyz"]
    moved = np.flatnonzero((q != p).any(1))
    other = b["old_xyz"]
    other_p = b["control_xyz"]
    tree = cKDTree(other)
    # Existing sub-threshold pairs may remain only at their original positions.
    bound = floor
    safe = tree.query(p[moved], distance_upper_bound=floor)[0] >= bound
    del tree
    changed = other_p[(other_p != other).any(1)]
    if len(changed):
        safe &= cKDTree(changed).query(p[moved], distance_upper_bound=floor)[0] >= bound
    out = q.copy()
    out[moved[safe]] = p[moved[safe]]
    return out, int((~safe).sum())


def contrast(ct, points, n, h):
    return sample(ct, points + h * n) - sample(ct, points - h * n)


def prep(a, k, w, ct, wo, co, axis):
    q = a["old_xyz"]
    normals = np.zeros_like(q)
    p = np.empty_like(q)
    before = np.empty(len(q), "f4")
    roots = bands = 0
    for i in range(0, len(q), 32768):
        s = slice(i, i + 32768)
        p[s], normals[s], nr, nb = proposals(q[s], k, w, ct, wo, co, axis)
        before[s] = sample(ct, q[s] - co)
        roots += nr
        bands += nb
        evict(w, ct)
    assert np.isfinite(before).all()
    stats = {
        "anchors": len(q),
        "roots": roots,
        "paired_edges": bands,
        "proposed": int(np.any(p != q, axis=1).sum()),
    }
    print(k, stats, "rss", resource.getrusage(0).ru_maxrss, flush=True)
    p = bound_geometry(a, p)
    change = np.flatnonzero(np.any(p != q, axis=1))
    for i in range(0, len(change), 65536):
        t = change[i : i + 65536]
        old = contrast(ct, q[t] - co, normals[t], 0.75)
        new = contrast(ct, p[t] - co, normals[t], 0.75)
        bad = t[~(new > old + 0.10)]
        p[bad] = q[bad]
        evict(ct)
    a.update(control_xyz=p, before=before, normals=normals)
    stats["ct_accepted"] = int((p != q).any(1).sum())
    return stats


def load_input(path, axis):
    frame = json.loads((path / "frame.json").read_text())
    assert frame["ct_spacing_xyz"] == [1] * 3 and frame["field_spacing_xyz"] == [2] * 3
    assert frame["voxel_um"] == 8.64
    w, ct = (np.load(path / f"{key}.npy", mmap_mode="r") for key in ("field", "ct"))
    for vol, key in ((ct, "ct"), (w, "field")):
        assert list(vol.shape) == frame[f"{key}_shape_zyx"]
    wo, co = (np.asarray(frame[f"{key}_origin_xyz"], "f4") for key in ("field", "ct"))
    umbilicus = np.array(json.loads(axis.read_text())) / frame["voxel_um"]
    return w, ct, wo, co, umbilicus


def metric(t):
    """Inverse singular values measure UV lengths per unit XYZ length."""
    u = t[:, 1] - t[:, 0]
    v = t[:, 2] - t[:, 0]
    normal = np.cross(u, v)
    tr = np.einsum("ij,ij->i", u, u) + np.einsum("ij,ij->i", v, v)
    det = np.einsum("ij,ij->i", normal, normal)
    high = (tr + np.sqrt(np.maximum(0, tr**2 - 4 * det))) / 2
    high = np.maximum(high, 1e-18)
    low = np.maximum(det / high, 1e-18)
    return normal, np.maximum(1 / np.sqrt(low) - 1, 1 - 1 / np.sqrt(high))


def guard(a: dict) -> int:
    """Allow only motions whose every endpoint subset preserves each incident face.

    Requiring all subsets permits the two sheets to veto any proposal in
    the next stage without opening another fold in the accepted solution.
    """
    q = a["old_xyz"]
    p = a["control_xyz"]
    moved = (p != q).any(1)
    bad = np.zeros(len(p), bool)
    for t in triangles(a):
        t = t[moved[t].any(1)]
        if not len(t):
            continue
        orig = q[t].astype(float)
        trial = p[t].astype(float)
        n, e = metric(orig)
        # A vertex can only be accepted when all incident triangles keep
        # their error within 0.1 percentage point and preserve the 1% test.
        lim = np.where(e <= 0.01, np.minimum(e + 0.001, 0.01), e + 0.001)
        for bits in range(1, 8):
            v = (bits & np.array([1, 2, 4])) != 0
            consider = moved[t[:, v]].all(1)
            if not consider.any():
                continue
            new = np.where(v[None, :, None], trial[consider], orig[consider])
            nn, ee = metric(new)
            reject = (ee > lim[consider]) | ((nn * n[consider]).sum(1) <= 0)
            bad[t[consider][reject][:, v]] = True
    p[bad] = q[bad]
    return int(bad.sum())


def diagnose(a: dict) -> dict:
    q = a["old_xyz"]
    quant = {}
    for key in ["old_xyz", "control_xyz", "new_xyz"]:
        x = a[key]
        err = []
        flips = 0
        worse = 0
        for t in triangles(a, full_cells=True):
            n, e = metric(q[t].astype(float))
            nn, ee = metric(x[t].astype(float))
            err.append(ee)
            flips += int((((n * nn).sum(1) <= 0) & ((n * n).sum(1) > 0)).sum())
            worse += int(((e <= 0.01) & (ee > 0.01)).sum())
        v = np.concatenate(err)
        if flips or worse:
            raise ValueError("surface guard failed")
        quant[key] = {
            "count": len(v),
            "rms_pct": float(100 * np.sqrt(np.mean(v * v))),
            "p95_pct": float(np.percentile(v, 95) * 100),
            "max_pct": float(v.max() * 100),
            "flips": flips,
            "new_over_1pct": worse,
        }
    return quant


def render(a, ct, co, stats):
    q = a["old_xyz"]
    norm = a["normals"]
    for key, label in [("control_xyz", "control"), ("new_xyz", "after")]:
        p = a[key]
        d = np.linalg.norm(p - q, axis=1)
        change = np.flatnonzero(d > 0)
        values = a["before"].copy()
        probe = []
        for i in range(0, len(change), 32768):
            t = change[i : i + 32768]
            values[t] = sample(ct, p[t] - co)
            probe.append(
                np.stack(
                    [
                        contrast(ct, q[t] - co, norm[t], 1.65),
                        contrast(ct, p[t] - co, norm[t], 1.65),
                    ]
                )
            )
            evict(ct)
        a[label] = values
        out = {"moved": len(change), "fraction": len(change) / len(q)}
        if len(change):
            old, new = np.concatenate(probe, axis=1)
            assert np.isfinite(old + new).all()
            out.update(
                max_motion_vox=float(d.max()),
                mean_motion_vox=float(d[change].mean()),
                validation_contrast_before=float(old.mean()),
                validation_contrast_after=float(new.mean()),
                validation_improved_fraction=float((new > old).mean()),
            )
        stats[label] = out


def perimeter(a: dict, co: np.ndarray, shape: tuple, clearance: float) -> int:
    """Freeze incomplete UV neighborhoods and incomplete CT clearance balls."""
    y = a["row"] - a["row"].min() + 1
    x = a["col"] - a["col"].min() + 1
    valid = np.zeros((int(y.max()) + 2, int(x.max()) + 2), bool)
    valid[y, x] = True
    p = a["control_xyz"]
    q = a["old_xyz"]
    ids = np.flatnonzero((p != q).any(1))
    end = co + np.asarray(shape[::-1]) - 1
    keep = np.ones(len(ids), bool)
    for j in (-1, 0, 1):
        for i in (-1, 0, 1):
            keep &= valid[y[ids] + j, x[ids] + i]
    for t in (p[ids], q[ids]):
        keep &= np.minimum(t - co, end - t).min(1) >= clearance
    bad = ids[~keep]
    p[bad] = q[bad]
    return len(bad)


def verify_clearance(a, b, floor):
    """Compare identical UV subsets in all arms, including vetoed candidates."""
    idx = (a["control_xyz"] != a["old_xyz"]).any(1)
    moved = (a["new_xyz"][idx] != a["old_xyz"][idx]).any(1)
    out = {}
    if not idx.any():
        return out
    for key in ("old_xyz", "control_xyz", "new_xyz"):
        d = cKDTree(b[key]).query(a[key][idx])[0]
        out[key] = {
            "n": len(d),
            "below_floor": int((d < floor).sum()),
            "median": float(np.median(d)),
            "min": float(d.min()),
        }
        if key == "new_xyz":
            if (d[moved] < floor).any():
                raise ValueError("a moved endpoint violates clearance")
            out[key]["moved_below_floor"] = 0
    return out


def solve(data, report, ct, co, out, clearance):
    for k in (90, 91):
        a = data[k]
        report[k]["boundary_veto"] = perimeter(a, co, ct.shape, clearance)
        report[k]["geometry_veto"] = guard(a)
        print(k, report[k], flush=True)
    for k, other in ((90, 91), (91, 90)):
        a = data[k]
        a["new_xyz"], report[k]["separation_veto"] = joint(a, data[other], clearance)
        render(a, ct, co, report[k])
        print(k, report[k], flush=True)
        np.savez(out / f"{k}.npz", **a)
    for k in (90, 91):
        report[k]["geometry"] = diagnose(data[k])
        report[k]["nearest_xyz_vox"] = verify_clearance(
            data[k], data[181 - k], clearance
        )
    report["validation"] = (
        "Contrast at +/-1.65 CT voxels along original oriented W normal, moved points only. Selection used +/-0.75 and a paired root profile. This is a correlated CT proxy."
    )
    report["geometry_scope"] = (
        "All four-corner UV cells in crop with diagonal NE-SW. Singular values of XYZ to UV, in voxels."
    )
    report["peak_kib"] = resource.getrusage(0).ru_maxrss
    report["clearance_vox"] = clearance
    report["field"] = {"h": -1, "step": 1.016, "phase": 0}
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("volumes", "references", "axis", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--clearance", type=float, default=7.0)
    args = parser.parse_args()
    if args.clearance <= 0 or not np.isfinite(args.clearance):
        raise ValueError("Invalid clearance")
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    w, ct, wo, co, axis = load_input(args.volumes, args.axis)
    data = {}
    stats = {}
    for k in (90, 91):
        data[k] = anchors(args.references / f"all{k}", co, ct.shape)
        stats[k] = prep(data[k], k, w, ct, wo, co, axis)
    solve(data, stats, ct, co, args.out, args.clearance)
    print(f"elapsed {time.monotonic() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
