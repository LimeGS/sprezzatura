"""Paired CT check of the k16 trial at the original -90/-91 intersections.

All profiles use the original -90 barycentric coordinates, without retracing
the patch. The neighboring-section holdout excludes every trilinear stencil
used by the local CT objective and the four vertex assessments in solve.py.
These are correlated neighboring samples, not independent anatomical labels.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates


def unit(p):
    return p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1.0e-8)


def barycentric(tri, p):
    u, v = (tri[:, j] - tri[:, 0] for j in (1, 2))
    w = p - tri[:, 0]
    n = np.cross(u, v)
    den = np.sum(n * n, axis=1)
    if not (den > 1.0e-15).all():
        raise ValueError("Singular input triangle")
    a = np.sum(np.cross(w, v) * n, axis=1) / den
    b = np.sum(np.cross(u, w) * n, axis=1) / den
    weights = np.column_stack((1 - a - b, a, b))
    if weights.min() < -1.0e-6 or not np.allclose(
        (weights[:, :, None] * tri).sum(1), p, rtol=0, atol=1e-6
    ):
        raise ValueError("Off-face witness")
    return weights


def positions(pairs, patch):
    uv = pairs["uv90"]
    lookup = {
        tuple(map(int, key)): i for i, key in enumerate(zip(patch["col"], patch["row"]))
    }
    idx = np.array([lookup.get(tuple(k), -1) for k in uv.reshape(-1, 2)]).reshape(-1, 3)
    selected = (idx >= 0).any(1)
    tri = pairs["xyz90"][selected]
    peer = pairs["xyz91"][selected]
    p = pairs["xyz"][selected]
    out = tri.copy()
    valid = idx[selected] >= 0
    ids = idx[selected][valid]
    if not np.allclose(patch["old_xyz"][ids], tri[valid], rtol=0, atol=0.001):
        raise ValueError("Patch is not based on this geometry")
    out[valid] = patch["new_xyz"][ids]
    alpha = barycentric(tri, p)
    barycentric(peer, p)
    q = (alpha[:, :, None] * out).sum(1)
    return np.flatnonzero(selected), p, q, alpha


def stencil_keys(q):
    lo = np.floor(q).astype("i8")
    base = lo[..., 0] + lo[..., 1] * 4096 + lo[..., 2] * 4096**2
    d = np.array([0, 1, 4096, 4097])
    return base[..., None] + np.r_[d, d + 4096**2]


def audit(volumes, axis_path, pairs, folder):
    frame = json.loads((volumes / "frame.json").read_text())
    ct = np.load(volumes / "ct.npy", mmap_mode="r")
    w = np.load(volumes / "field.npy", mmap_mode="r")
    co, fo = (np.asarray(frame[key + "_origin_xyz"]) for key in ("ct", "field"))
    axis = np.array(json.loads(axis_path.read_text())) / 8.64

    def sample(arr, p):
        return map_coordinates(
            arr, np.moveaxis(p[..., ::-1], -1, 0), order=1, output=float, cval=np.nan
        )

    def level(p):
        a, b = (np.interp(p[..., 2], axis[:, 2], axis[:, j]) for j in [0, 1])
        return (
            sample(w, (p - fo) / 2) / 1.016
            + (np.arctan2(p[..., 1] - b, p[..., 0] - a) / (2 * np.pi)) % 1
        )

    patch = np.load(folder / "accepted90.npz")
    ids, p, q, alpha = positions(pairs, patch)
    print("selected", len(p), flush=True)
    if not len(ids):
        raise ValueError("Empty trial")
    opt = np.load(folder / "opt.npz")["p"]
    fill = np.load(folder / "fill.npz")["p"]
    grad = np.stack([(level(opt + d) - level(opt - d)) / 2 for d in np.eye(3)], axis=1)
    fitted = (
        opt[:, None, :]
        + unit(grad)[:, None, :] * np.arange(-3.0, 3.01, 0.25)[None, :, None]
    )
    touched = np.concatenate(
        [
            fitted.reshape(-1, 3),
            patch["old_xyz"],
            patch["new_xyz"],
            fill.astype("f4"),
            opt.astype("f4"),
        ]
    )
    blocked = np.unique(stencil_keys(touched - co))
    d = q - p
    n = unit(d)
    tangent = unit(np.cross(n, [1.0, 0.0, 0.0]))
    along = unit(np.cross(tangent, n))
    sides = np.stack([along, -along, tangent, -tangent], axis=1)
    distances = np.arange(1, 17)
    fractions = np.arange(-20, 21) / 20
    origins = p[:, None, :] + fractions[None, :, None] * d[:, None, :]
    vals = sample(ct, origins - co)

    def rate(mask):
        return int(np.count_nonzero(mask))

    def summary(data):
        if not len(data):
            return {"n": 0}
        old, mid, new, mirror = data[:, 20], data[:, 30], data[:, 40], data[:, 0]
        gap = data[:, 24:37].min(1)
        return {
            "n": len(data),
            "mean_ct": {
                k: float(a.mean())
                for k, a in [
                    ("old", old),
                    ("mid", mid),
                    ("new", new),
                    ("mirror", mirror),
                ]
            },
            "old80": rate(old >= 80),
            "mid80": rate(mid >= 80),
            "new80": rate(new >= 80),
            "mirror80": rate(mirror >= 80),
            "both80": rate((old >= 80) & (new >= 80)),
            "both80_gap_lt80": rate((old >= 80) & (new >= 80) & (gap < 80)),
            "both100_gap_lt60": rate((old >= 100) & (new >= 100) & (gap < 60)),
            "both80_gap_drop20": rate(
                (old >= 80) & (new >= 80) & (gap + 20 < np.minimum(old, new))
            ),
            "median_gap": float(np.median(gap)),
            "median_new_minus_mid": float(np.median(new - mid)),
            "median_new_minus_mirror": float(np.median(new - mirror)),
        }

    # Do not choose sections by their CT values. Test all four signed tangent directions.
    selected = np.empty((len(ids), 4, len(distances)), bool)
    held = np.empty(selected.shape + (len(fractions),))
    for i, distance in enumerate(distances):
        x = origins[:, None] + distance * sides[:, :, None, :] - co
        signal = sample(ct, x)
        held[:, :, i] = signal
        keys = stencil_keys(x)
        excluded = np.isin(keys, blocked, kind="sort").any(axis=(-2, -1))
        selected[:, :, i] = (~excluded) & np.isfinite(signal).all(2)
    old_lvl, new_lvl = level(p), level(q)
    out = {
        "pairs": len(ids),
        "unique_90_faces": len(
            np.unique(pairs["uv90"][ids].reshape(len(ids), -1), axis=0)
        ),
        "unique_91_faces": len(
            np.unique(pairs["uv91"][ids].reshape(len(ids), -1), axis=0)
        ),
        "blocked_CT_voxels": len(blocked),
        "central": summary(vals),
        "old_rounds_to_91": rate(np.rint(old_lvl) == -91),
        "new_rounds_to_90": rate(np.rint(new_lvl) == -90),
        "old_level_p05_p50_p95": np.percentile(old_lvl, [5, 50, 95]).tolist(),
        "new_level_p05_p50_p95": np.percentile(new_lvl, [5, 50, 95]).tolist(),
        "shift_vox_p05_p50_p95": np.percentile(
            np.linalg.norm(d, axis=1), [5, 50, 95]
        ).tolist(),
        "held": summary(held[selected]),
        "offset_summary": {},
        "holdout_pairs_with_at_least_one": rate(selected.any((1, 2))),
    }
    for j, k in [(1, 4), (5, 8), (9, 12), (13, 16)]:
        ok = selected[:, :, j - 1 : k]
        if ok.any():
            out["offset_summary"][f"{j}-{k}"] = summary(held[:, :, j - 1 : k][ok])
    out["protocol"] = {
        "units": "CT voxels at 8.64 um",
        "central": "Original E22 intersection on both triangles. Preserve the barycentric coordinates on the moved -90 triangle.",
        "control_mid": "Half the displacement to the corrected point.",
        "control_mirror": "The same displacement in the opposite direction from the original point.",
        "offsets": "Four signed unit tangent axes perpendicular to the correction, distances 1 through 16.",
        "gap": "Minimum CT between fractions 0.20 and 0.80 of the correction, sampled every 0.05.",
        "holdout": "Exclude a complete line if any trilinear support voxel overlaps the CT fitting profile or a vertex assessment. Spatial offsets remain correlated.",
        "limitation": "Offset lines are parallel translations. They do not refit the bend. No independent anatomical reference is available.",
    }
    out["offset_counts"] = [int(selected[:, :, i].sum()) for i in range(len(distances))]
    out["near_1_to_3_including_fit"] = summary(
        held[:, :, :3].reshape(-1, len(fractions))
    )
    old = held[..., 20]
    new = held[..., 40]
    mid = held[..., 30]
    mirror = held[..., 0]
    gap = held[..., 24:37].min(-1)
    for name, ok in [
        ("valid", selected),
        ("bright_old", old >= 80),
        ("bright_new", new >= 80),
        ("bright_mid", mid >= 80),
        ("bright_mirror", mirror >= 80),
        ("bright_both", (old >= 80) & (new >= 80)),
        ("bright_both_gap80", (old >= 80) & (new >= 80) & (gap < 80)),
        (
            "bright_both_drop20",
            (old >= 80) & (new >= 80) & (gap + 20 < np.minimum(old, new)),
        ),
    ]:
        seq = np.lib.stride_tricks.sliding_window_view(ok & selected, 3, axis=2).all(-1)
        out["witnesses_with_3_consecutive_" + name] = rate(seq.any((1, 2)))
    for key, mask in [
        ("gap80", (old >= 80) & (new >= 80) & (gap < 80)),
        ("drop20", (old >= 80) & (new >= 80) & (gap + 20 < np.minimum(old, new))),
    ]:
        out["witnesses_near_1_to_3_consecutive_including_fit_" + key] = rate(
            mask[:, :, :3].all(2).any(1)
        )
    examples = []
    for h in np.argsort(vals[:, 24:37].min(1) - np.minimum(vals[:, 20], vals[:, 40])):
        if len(examples) >= 4:
            break
        if any(np.linalg.norm(p[h] - row["old_xyz"]) < 3 for row in examples):
            continue
        examples.append(
            {
                "pair": int(ids[h]),
                "uv90": pairs["uv90"][ids[h]].tolist(),
                "uv91": pairs["uv91"][ids[h]].tolist(),
                "weights": alpha[h].tolist(),
                "old_xyz": p[h].tolist(),
                "new_xyz": q[h].tolist(),
                "ct_every_tenth": np.round(vals[h, 20::2], 2).tolist(),
            }
        )
    out["examples"] = examples
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["volumes", "axis", "pairs", "patch", "result"]:
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.volumes, args.axis, dict(np.load(args.pairs)), args.patch)
    args.result.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(str(report)[:900])
