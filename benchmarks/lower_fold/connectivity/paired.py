"""Local paired collision constraint at the south-east contact in E22.

Motion penalizes deviation from the nominal sheet, with a compact spatial
kernel. This is an anti-penetration constraint. Run the CT and intersection
checks before accepting a result. It cannot identify both sheets by itself.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from audit_crossings import compile_kernel, intersect, load, topo
from bounded import unit
from solve import sample


def response(mesh, volumes, axis, n, sites, lib, params):
    x, y, p = mesh["x"], mesh["y"], mesh["p"]
    meta = json.loads((volumes / "frame.json").read_text())
    co, fo = (np.asarray(meta[k + "_origin_xyz"]) for k in ("ct", "field"))
    field, ct = (np.load(volumes / f"{key}.npy", "r") for key in ("field", "ct"))

    def residual(q):
        u, v = (np.interp(q[..., 2], axis[:, 2], axis[:, i]) for i in (0, 1))
        return (
            sample(field, (q - fo) / 2) / 1.016
            + (np.arctan2(q[..., 1] - v, q[..., 0] - u) / (2 * np.pi)) % 1
            + n
        )

    sigma, radius, offset, amplitude = params
    t = topo(mesh)
    distance = cKDTree(sites).query(p, distance_upper_bound=radius)[0]
    active = distance < radius
    ids = np.flatnonzero(active)
    a = p[ids]
    start = np.floor(a.min(0) - 20)
    end = np.ceil(a.max(0) + 20)
    # Enough halo for the truncated convolution.
    margin = int(np.ceil(2 * sigma)) + 3
    box = tuple(
        slice(int(i) - margin, int(j) + margin + 1)
        for i, j in zip(np.floor((start - fo) / 2)[::-1], np.ceil((end - fo) / 2)[::-1])
    )
    if any(s.start < 0 or s.stop > size for s, size in zip(box, field.shape)):
        raise ValueError("Field halo incomplete")
    low = fo + 2 * np.array([s.start for s in box][::-1])
    smooth = gaussian_filter(field[box], sigma / 2)
    direction = unit(
        np.stack([sample(d, (a - low) / 2) for d in np.gradient(smooth)[::-1]], axis=1)
    )
    polarity = 1 if n == 90 else -1
    strength = np.clip((-polarity * residual(a) + offset) / (1.0 + offset), 0, 1)
    delta = (
        polarity
        * amplitude
        * direction
        * (np.clip(1 - (distance[ids] / radius) ** 2, 0, 1) ** 2 * strength)[:, None]
    )
    b = (a + delta).astype("f4").astype("f8")
    mask = np.zeros(len(p), bool)
    mask[ids] = np.any(a != b, axis=1)
    selected = mask[t].any(1)
    faces = t[selected]
    used = np.intersect1d(np.unique(faces), np.flatnonzero(mask))

    def score(q):
        f = q[faces]
        e = f[:, 1:] - f[:, 0, None]
        norm = unit(np.cross(e[:, 0], e[:, 1]))
        g = np.stack(
            [
                (residual(f.mean(1) + d) - residual(f.mean(1) - d)) * 0.5
                for d in np.eye(3)
            ],
            axis=1,
        )
        angle = np.degrees(np.arccos(np.clip((norm * unit(g)).sum(1), -1, 1)))
        sv = np.linalg.svd(e, compute_uv=False)
        strain = abs(1 / sv - 1).max(1) * 100
        vals = sample(ct, q[used] - co)
        err = abs(residual(q[used]))
        return {
            "pixels": len(used),
            "ct80": int((vals >= 80).sum()),
            "ct_mean": float(vals.mean()),
            "normal_opposed": int((angle >= 90).sum()),
            "normal_angle": np.percentile(angle, [50, 95, 100]).tolist(),
            "off_layer": int((err > 0.46).sum()),
            "mean_abs_phase": float(err.mean()),
            "stretch_pct": np.percentile(strain, [50, 95, 100]).tolist(),
            "faces": len(faces),
        }, vals

    old, prev = score(p)
    q = p.copy()
    q[used] = b[np.searchsorted(ids, used)]
    new, after = score(q)
    stats = {
        "before": old,
        "after": new,
        "parameters": list(params),
        "ct80_gained": int(((prev < 80) & (after >= 80)).sum()),
        "ct80_lost": int(((prev >= 80) & (after < 80)).sum()),
    }
    common = set()
    for label, pts in [("before", p), ("after", q)]:
        pairs, _ = intersect(lib, pts, t, pts, faces)
        tri = np.flatnonzero(selected)[pairs[:, 1]]
        distant = ~(t[pairs[:, 0], :, None] == t[tri, None, :]).any(axis=(1, 2))
        matches = {
            tuple(sorted([int(u), int(v)]))
            for u, v in zip(pairs[distant, 0], tri[distant])
        }
        stats[label]["self"] = len(matches)
        if label == "before":
            common = matches
        else:
            stats["new_self"] = len(matches - common)
    return (
        stats,
        t,
        q,
        {
            "row": y[used],
            "col": x[used],
            "old_xyz": p[used].astype("f4"),
            "new_xyz": q[used].astype("f4"),
        },
    )


def run(args):
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    sites = np.load(args.pairs)["xyz"]
    sites = sites[(sites[:, 2] < 21400) & (sites[:, 0] < 3100)]
    if not len(sites):
        raise ValueError("No E22 witness in contact")
    axis = np.array(json.loads(args.axis.read_text())) / 8.64
    with tempfile.TemporaryDirectory() as td:
        lib = compile_kernel(td)
        stats = {}
        meshes = []
        patches = []
        for n, param in [(90, args.left), (91, args.right)]:
            m = load(args.replay / "jointout", [args.replay / "out"], n)
            metrics, t, q, patch = response(m, args.volumes, axis, n, sites, lib, param)
            stats[n] = metrics
            meshes.append((m["p"], t, q))
            patches.append(patch)
        (p, t, q), (a, f, b) = meshes
        ori, _ = intersect(lib, p, t, a, f)
        final, _ = intersect(lib, q, t, b, f)
        unresolved = set(map(tuple, final))
        original = set(map(tuple, ori))
        stats.update(
            seeds=len(sites),
            before_pairs=len(original),
            after_pairs=len(unresolved),
            new_pairs=len(unresolved - original),
        )
        print(json.dumps(stats), flush=True)
        (dest / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
        if (
            len(original - unresolved) != len(sites)
            or unresolved - original
            or any(stats[n]["new_self"] for n in (90, 91))
        ):
            raise ValueError("Unresolved local crossings or newly intersecting faces")
        for n, patch in zip((90, 91), patches):
            np.savez(dest / f"accepted{n}.npz", **patch)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("volumes", "replay", "axis", "pairs", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--left", type=float, nargs=4, default=(11.0, 27.0, 0.15, 3.0))
    p.add_argument("--right", type=float, nargs=4, default=(15.0, 18.0, 0.15, 3.0))
    run(p.parse_args())
