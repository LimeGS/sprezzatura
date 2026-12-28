"""Reproduce signed dense comparisons, raw CT flank tests and withheld surface fits."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from local_surface import bilateral, reconstruct, sample
from replay import CROPS, check, hold, pilot
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def rows(folder, name):
    return np.loadtxt(folder / (name + ".csv"), delimiter=",", skiprows=1, ndmin=2)


def geometry(rays, a):
    r = rays[a[:, 0].astype(int)]
    n = r[:, 3:]
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    return r[:, :3] + n * a[:, 1, None], n


def margin(p):
    return np.minimum(p, 127 - p).min(1)


def distances(a, b):
    # Match only on the same ray. A missing neighbor has infinite distance.
    by_ray = {}
    for ray, d in b[:, :2]:
        by_ray.setdefault(ray, []).append(d)
    return np.array(
        [
            min((abs(d - x) for x in by_ray.get(ray, ())), default=np.inf)
            for ray, d in a[:, :2]
        ]
    )


def counts(rays, a, core=False):
    if core:
        p, _ = geometry(rays, a)
        a = a[margin(p) >= 16]
    g = a[a[:, 2] == 0]
    out = [len(g)]
    for order in (1, -1):
        e = a[a[:, 2] == order]
        out.extend([len(e), int(sum(e[:, 6] >= 2)), int(sum(distances(g, e) <= 2))])
    return out


def fits(ct, q, p, n):
    result = []
    for i in range(0, len(p), 48):
        result.append(reconstruct(ct, q, p[i : i + 48], n[i : i + 48]))
    return np.vstack(result)


def audit(ct, q, rays, events, dense, k, order):
    p, n = geometry(rays, events)
    # Validate center darkness on the exact sampling lattice of main.cpp.
    t = events[:, 1, None] + np.arange(-1, 2)
    orig = rays[events[:, 0].astype(int), :3]

    def get(steps):
        return sample(ct, orig[:, None] + n[:, None] * steps[:, :, None])

    profile = 0.5 * (get(np.floor(t)) + get(np.ceil(t)))
    if not np.allclose(profile.min(1), events[:, 4], atol=0.001) or np.any(
        profile < 80
    ):
        raise ValueError("CT mismatch in frozen events")
    axes, sides = bilateral(ct, p, n)
    match = distances(events, dense[dense[:, 2] == order]) <= 2
    opposite = distances(events, dense[dense[:, 2] == -order]) <= 2
    status = np.select(
        [axes < 0, axes >= 2, sides > 0],
        ["incomplete", "bilateral", "partial"],
        default="unsupported",
    )
    # Connected components can be longer than two voxels. This is a sensitivity analysis.
    tree = cKDTree(p)
    _, labels = connected_components(
        tree.sparse_distance_matrix(tree, 2, output_type="coo_matrix"), directed=False
    )
    source = p + 128 * np.array(CROPS[str(k)]["xyz_chunk"])
    params = fits(ct, q, p, n) if order == 1 else np.full((len(p), 5), np.nan)
    for j, event in enumerate(events):
        estimates = params[j, :3] * 8.64
        yield {
            "crop": k,
            "ray": int(event[0]),
            "depth_vox": event[1],
            "x": source[j, 0],
            "y": source[j, 1],
            "z": source[j, 2],
            "cluster": f"{k}-{labels[j]}",
            "core": int(margin(p)[j] >= 16),
            "ct_min": profile[j].min(),
            "ct_inner": profile[j, 0],
            "ct_center": profile[j, 1],
            "ct_outer": profile[j, 2],
            "ct_flank_axes": int(axes[j]),
            "ct_sides": int(sides[j]),
            "ct_evidence": str(status[j]),
            "dense_same": int(match[j]),
            "dense_opposite": int(opposite[j]),
            "shift_ct_um": estimates[0],
            "shift_vh_um": estimates[1],
            "shift_hv_um": estimates[2],
            "ct_anchors": params[j, 3],
            "vh_anchors": params[j, 4],
        }


def visible(ct, q, rays, baseline, k):
    # Select only the reference here. The model receives the original ray center,
    # never the target gap depth. Discard equidistant competing targets.
    g = baseline[(baseline[:, 2] == 0) & (np.abs(baseline[:, 1]) <= 6)]
    selected = {}
    for i, d in g[:, :2]:
        selected.setdefault(int(i), []).append(d)
    targets = []
    for i, c in selected.items():
        c.sort(key=abs)
        if len(c) == 1 or abs(c[0]) != abs(c[1]):
            targets.append((i, c[0]))
    if not targets:
        return np.empty((0, 9))
    r = rays[[i for i, d in targets]]
    n = r[:, 3:] / np.linalg.norm(r[:, 3:], axis=1, keepdims=True)
    return np.c_[
        np.full(len(r), k),
        np.array(targets),
        fits(ct, q, r[:, :3], n),
        margin(r[:, :3]),
    ]


def summarize_events(events):
    out = {
        s: sum(x["ct_evidence"] == s for x in events)
        for s in ["bilateral", "partial", "unsupported", "incomplete"]
    }
    unique = {r["cluster"] for r in events}
    matches = [x for x in events if x["dense_same"]]
    jointly = [x for x in matches if x["ct_evidence"] == "bilateral"]
    out.update(
        total=len(events),
        core=sum(x["core"] for x in events),
        clusters=len(unique),
        dense=len(matches),
        both=len(jointly),
        joint_clusters=len({r["cluster"] for r in jointly}),
        opposite=sum(x["dense_opposite"] for x in events),
        ambiguous=sum(x["dense_same"] * x["dense_opposite"] for x in events),
    )
    return out


def surface_stats(a):
    use = a[np.isfinite(a[:, 3])]
    if len(use) == 0:
        return {"n": 0}
    err = abs(use[:, 3:6] - use[:, 2, None]) * 8.64
    return {
        "n": len(use),
        "references": len(a),
        "mae_um": err.mean(0).tolist(),
        "p95_um": np.percentile(err, 95, axis=0).tolist(),
        "within_two": (err <= 17.28).sum(0).tolist(),
        "improved": int(sum(err[:, 1] < err[:, 0] - 1e-6)),
        "worsened": int(sum(err[:, 1] > err[:, 0] + 1e-6)),
        "with_hv": int(sum(use[:, 7] > 0)),
    }


def save_ledger(path, entries):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(entries[0]))
        writer.writeheader()
        for row in entries:
            writer.writerow(
                {
                    key: ("" if not np.isfinite(val) else round(float(val), 5))
                    if isinstance(val, float)
                    else val
                    for key, val in row.items()
                }
            )


def analyze(root, out):
    out.mkdir(parents=True)
    cohort = hashlib.sha256(
        b"".join((root / str(i) / "sparse.csv").read_bytes() for i in hold)
    )
    if (
        cohort.hexdigest()
        != "b54d8bcb0dc8a7e081de94fe7e379acda554a2d6bbdc600b5c3a89861ab4fc4f"
    ):
        raise ValueError("Frozen sparse evaluation rows changed")
    metrics = {}
    events = []
    controls = []
    visible_rows = []
    for k in hold + pilot:
        folder = root / str(k)
        receipt = json.loads((folder / "receipt.json").read_text())
        for name, pin in receipt["sha256"].items():
            with (folder / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != pin:
                    raise ValueError("Input hash mismatch")
        rays = np.load(folder / "rays.npy")
        ct = np.load(folder / "ct.npy")
        q = np.load(folder / "qual.npy")
        a = rows(folder, "normal")
        for j, m in enumerate(("swap", "reverse", "both"), 1):
            check(a, rows(folder, m), bool(j & 1), bool(j & 2))
        sparse = rows(folder, "sparse")
        if not np.array_equal(a[a[:, 2] == 0], sparse[sparse[:, 2] == 0]):
            raise ValueError("Changed CT baseline")
        info = {
            label: counts(rays, b, core)
            for label, b, core in (
                ("dense", a, False),
                ("core", a, True),
                ("sparse", sparse, False),
            )
        }
        if k in hold:
            for sign, dest in [(1, events), (-1, controls)]:
                ev = sparse[(sparse[:, 2] == sign) & (sparse[:, 6] == 0)]
                records = list(audit(ct, q, rays, ev, a, k, sign))
                info["positive" if sign == 1 else "negative"] = summarize_events(
                    records
                )
                dest.extend(records)
            v = visible(ct, q, rays, sparse, k)
            info["surface"] = surface_stats(v)
            visible_rows.append(v)
        metrics[k] = info
        print(k, info, flush=True)
    if (
        len(events) != 1104
        or len(controls) != 1570
        or len({(r["crop"], r["ray"], r["depth_vox"]) for r in events}) != 1104
    ):
        raise ValueError("Wrong evaluation cohort")
    for name, ids in [("pilot", pilot), ("evaluation", hold)]:
        metrics[name] = {
            key: np.sum([metrics[i][key] for i in ids], axis=0).tolist()
            for key in ("dense", "core", "sparse")
        }
    vis = np.vstack(visible_rows)
    shifts = np.array(
        [[r["shift_ct_um"], r["shift_vh_um"], r["shift_hv_um"]] for r in events]
    )
    shifts = shifts[np.isfinite(shifts[:, 0])]
    metrics.update(
        positive=summarize_events(events),
        negative=summarize_events(controls),
        surface=surface_stats(vis),
        surface_with_vh=surface_stats(vis[vis[:, 7] > 0]),
        contact_fit={
            "n": len(shifts),
            "delta_median_um": float(np.median(abs(shifts[:, 1] - shifts[:, 0]))),
        },
    )
    save_ledger(out / "PHerc1447-HV-1104.csv", events)
    save_ledger(out / "controls.csv", controls)
    np.savetxt(
        out / "surfaces.csv",
        vis,
        delimiter=",",
        header="crop,ray,reference,ct,vh,hv,ct_count,vh_count,margin",
        comments="",
    )
    (out / "summary.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    print({k: v for k, v in metrics.items() if isinstance(k, str)})


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), Path(sys.argv[2]))
