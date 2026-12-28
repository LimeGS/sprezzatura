"""Offline E23 correction of the X-positive component using E22 as baseline."""

import argparse
import json
import resource
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, label, map_coordinates

from bounded import optimize, unit
from seed import grad, lap, newton


def sample(vol, p):
    return map_coordinates(
        vol,
        np.moveaxis(p[..., ::-1], -1, 0),
        order=1,
        output="d",
        mode="constant",
        cval=np.nan,
    )


def solve(args):
    from audit_crossings import compile_kernel, intersect, load, topo

    a, b = (
        load(
            args.replay / "jointout",
            [args.replay / "out"] if args.site != "edge" else [],
            k,
        )
        for k in (90, 91)
    )
    t, tp = map(topo, [a, b])
    q = a["p"]
    x, y = a["x"], a["y"]
    ct, field = (
        np.load(args.volumes / f"{k}.npy", mmap_mode="r") for k in ["ct", "field"]
    )
    meta = json.loads((args.volumes / "frame.json").read_text())
    co, fo = (np.array(meta[f"{k}_origin_xyz"]) for k in ["ct", "field"])
    ax = np.array(json.loads(args.axis.read_text())) / 8.64

    def res(p):
        u, v = (np.interp(p[..., 2], ax[:, 2], ax[:, j]) for j in [0, 1])
        angle = (np.arctan2(p[..., 1] - v, p[..., 0] - u) / (2 * np.pi)) % 1
        return sample(field, (p - fo) * 0.5) / 1.016 + angle + 90

    yy = y - y.min() + 1
    xx = x - x.min() + 1
    grid = np.full((yy.max() + 2, xx.max() + 2), -1, "i4")
    grid[yy, xx] = np.arange(len(y))
    phase = np.concatenate([res(q[j : j + 65536]) for j in range(0, len(q), 65536)])
    ids, _ = label((grid >= 0) & (abs(phase[grid]) > 0.46))
    group = ids[yy, xx]
    region = (
        ((x == 2812) & (y == 23586))
        if args.site == "contact"
        else (x >= 2923) & (x <= 2995) & (y >= 24220) & (y <= 24265)
    )
    if args.site == "residual":
        region = (x == 3278) & (y == 23880)
    count = np.bincount(group[region])
    idx = 1 + np.argmax(count[1:])
    core = group == idx
    print(
        "core",
        idx,
        core.sum(),
        (x[core].min(), x[core].max(), y[core].min(), y[core].max()),
        q[core].min(0),
        q[core].max(0),
        np.percentile(phase[core], [0, 50, 100]),
    )
    lib = compile_kernel(args.out)
    chosen = binary_dilation(ids == idx, iterations=args.pad)[yy, xx]
    k = np.flatnonzero(chosen)
    ne = grid[yy[k, None] + [-1, 1, 0, 0], xx[k, None] + [0, 0, -1, 1]]
    print("padded", len(k), "missing", sum((ne < 0).any(1)))
    t0 = t[chosen[t].any(1)]
    prior = newton(q[k], res)
    fill = lap(q, k, ne, 0.22, prior)
    for _ in range(8):
        fill = lap(q, k, ne, 1, newton(fill, res, steps=3))
    print("fill", np.percentile(abs(res(fill)), [0, 50, 95, 100]))
    touched = np.flatnonzero(chosen[t].any(1))
    eligible = np.isin(k, np.unique(t0))
    print("isolated", int((~eligible).sum()))
    k, prior, fill = k[eligible], prior[eligible], fill[eligible]
    base = q.copy()

    def assess(candidate):
        base[k] = candidate.astype("f4")
        faces = base[t0]
        u = faces[:, 1] - faces[:, 0]
        v = faces[:, 2] - faces[:, 0]
        normal = unit(np.cross(u, v))
        expected = unit(grad(faces.mean(1), res))
        angle = np.rad2deg(np.arccos(np.clip((normal * expected).sum(1), -1, 1)))
        sv = np.linalg.svd(np.stack([u, v], axis=1), compute_uv=False)
        err = abs(1 / sv - 1).max(1) * 100
        pairs, _ = intersect(lib, base, t, base, t0)
        pairs = pairs[:, ::-1]
        if len(pairs):
            pairs = pairs[
                ~(t0[pairs[:, 0], :, None] == t[pairs[:, 1], None, :]).any(axis=(1, 2))
            ]
        sc = {tuple(sorted([int(touched[i]), int(j)])) for i, j in pairs}
        cross, _ = intersect(lib, b["p"], tp, base, t0)
        p = sample(ct, base[k] - co)
        r = abs(res(base[k]))

        def pct(a):
            return np.percentile(a, [50, 95, 100]).tolist()

        return {
            "pixels": len(k),
            "faces": len(t0),
            "cross": len(cross),
            "self_pairs": len(sc),
            "normal_opposed": int((angle >= 90).sum()),
            "normal_angle": pct(angle),
            "stretch_pct": pct(err),
            "ct_mean": float(p.mean()),
            "ct80": int((p >= 80).sum()),
            "off_layer": int((r > 0.46).sum()),
            "phase": pct(r),
            "move_vox": pct(np.linalg.norm(base[k] - q[k], axis=1)),
        }, sc

    old, sc = assess(q[k])
    print("before", old)
    rec = {}
    for stage, p in [
        ("fill", fill),
        ("opt", optimize(q, k, t0, prior, fill, res, weight=15, steps=38)),
    ]:
        stats, after = assess(p)
        stats["new_self"] = len(after - sc)
        print(stage, stats)
        rec[stage] = stats
        np.savez(args.out / f"{stage}.npz", k=k, p=p)
    n = unit(grad(p, res))
    z = np.arange(-3, 3.01, 0.25)
    prof = sample(ct, p[:, None, :] - co + n[:, None, :] * z[None, :, None])
    wt = np.maximum(prof - 82, 0) * np.exp(-0.5 * (z / 1.45) ** 2)
    shift = np.sum(wt * z, axis=1) / np.maximum(1e-8, wt.sum(1))
    center = p + n * shift[:, None]
    conf = np.clip(wt.sum(1) / 180, 0, 1.0)
    anchor = (center, n, conf * 1.2)
    result = optimize(q, k, t0, prior, p, res, anchor=anchor, weight=8, steps=35)
    stats, after = assess(result)
    stats["new_self"] = len(after - sc)
    print("project", stats)
    rec["project"] = stats
    report = {
        "core": int(core.sum()),
        "pad": args.pad,
        "before": old,
        **rec,
        "peak_kib": resource.getrusage(0).ru_maxrss,
    }
    record_before = sample(ct, q[k] - co)
    record_after = sample(ct, base[k] - co)
    global_old = intersect(lib, q, t, b["p"], tp)[0]
    global_new = intersect(lib, base, t, b["p"], tp)[0]
    report.update(
        archive="E22 local CT crop, absolute XYZ in native voxels",
        percentile_order=[50, 95, 100],
        angle_reference="Face normal vs local winding gradient, degrees",
        core_uv_min_max=[
            [int(x[core].min()), int(y[core].min())],
            [int(x[core].max()), int(y[core].max())],
        ],
        core_xyz_min_max=[q[core].min(0).tolist(), q[core].max(0).tolist()],
        unchanged_without_face=int((~eligible).sum()),
        ct80_lost=int(((record_before >= 80) & (record_after < 80)).sum()),
        ct80_gained=int(((record_before < 80) & (record_after >= 80)).sum()),
        no_profile_weight=int((conf == 0).sum()),
        expanded_pairs_before=len(global_old),
        expanded_pairs_after=len(global_new),
        peak_kib=resource.getrusage(0).ru_maxrss,
    )
    if (
        stats["cross"]
        or stats["new_self"]
        or stats["normal_opposed"]
        or stats["off_layer"]
        or not np.isfinite(record_after).all()
        or not np.isfinite(result).all()
        or stats["stretch_pct"][2] > old["stretch_pct"][2]
        or len(global_old) - len(global_new) != old["cross"]
    ):
        (args.out / "rejected.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        if args.site == "residual":
            return
        raise ValueError("Correction failed the local geometry or phase checks")
    for turn, src, ids_, coords in (
        (90, a, k, result),
        (91, b, np.empty(0, "i4"), np.empty((0, 3))),
    ):
        np.savez(
            args.out / f"accepted{turn}.npz",
            row=src["y"][ids_],
            col=src["x"][ids_],
            old_xyz=src["p"][ids_].astype("f4"),
            new_xyz=coords.astype("f4"),
        )
    (args.out / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("volumes", "replay", "axis", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pad", type=int, default=4)
    parser.add_argument(
        "--site", choices=["edge", "contact", "residual"], required=True
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    solve(args)
