"""Apply an explicit no-regression gate after the first blind edge measurement."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import edge_check
import flat as f
import joint
from measure import evaluate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "turn_slim"))
from recto_preservation import reference


def approve(edge, why, shift, before, after):
    return (
        (why == 0)
        & (abs(edge - shift) <= abs(edge))
        & (after >= before)
        & np.isfinite(shift)
        & np.isfinite(after)
        & np.isfinite(before)
    )


def forward_error(p, q):
    # Jacobian from a 3D edge frame to the final non-rigid UV.
    u = p[:, 1] - p[:, 0]
    v = p[:, 2] - p[:, 0]
    a = np.linalg.norm(u, axis=1)
    b = (u * v).sum(1) / a
    c = np.linalg.norm(np.cross(u, v), axis=1) / a
    s = (q[:, 1] - q[:, 0]) / a[:, None]
    t = (q[:, 2] - q[:, 0] - b[:, None] * s) / c[:, None]
    sv = np.linalg.svd(np.stack([s, t], axis=-1), compute_uv=False)
    return abs(sv - 1).max(1)


def final_guard(row, col, q, p, uv, which):
    """Check all subsets again in final UV. Forbid *any* increase in this metric."""
    eligible = np.zeros(len(row), bool)
    eligible[which] = True
    bad = np.zeros_like(eligible)
    for ids in joint.triangles({"row": row, "col": col}, full_cells=True):
        ids = ids[eligible[ids].any(1)]
        if not len(ids):
            continue
        a = q[ids].astype(float)
        b = p[ids].astype(float)
        w = uv[row[ids] - f.Y0, col[ids]]
        init = forward_error(a, w)
        for bits in range(1, 8):
            sel = (np.array([1, 2, 4]) & bits) != 0
            keep = eligible[ids[:, sel]].all(1)
            if not keep.any():
                continue
            e = forward_error(np.where(sel[None, :, None], b[keep], a[keep]), w[keep])
            bad[ids[keep][e > init[keep]][:, sel]] = True
    return ~bad[which]


def e20_check(ct, origin, q, p, dirs):
    # Use the signed sampled edge offset in the original frame. Preserve the
    # original coordinates whenever either E20 edge is ambiguous.
    n = dirs.astype(float)
    n /= np.linalg.norm(n, axis=1)[:, None]
    z = np.arange(-15, 16)
    samples = joint.sample(
        ct, q[:, None, :] - origin + n[:, None, :] * z[None, :, None]
    )
    prev = reference(samples.astype(float))
    change = ((p.astype(float) - q) * n).sum(1)
    post = prev + change[:, None]
    finite = np.isfinite(samples).all(1) & np.isfinite(prev).all(1)
    ok = finite & (abs(post) <= abs(prev) + 1e-9).all(1)
    return ok, prev, post, finite


def gate(base, inputs, solutions, out, n, veto=None):
    src = solutions / f"{n}.npz"
    ct = np.load(inputs / "ct.npy", "r")
    origin = np.array(json.loads((inputs / "frame.json").read_text())["ct_origin_xyz"])
    stats, raw = edge_check.run(ct, origin, src)
    edge, why, shift = raw["moved"]
    a = np.load(src)
    q = a["old_xyz"]
    p = a["new_xyz"]
    moved = np.flatnonzero((p != q).any(1))
    old, new, norm = q[moved], p[moved], a["normals"][moved]
    before = joint.contrast(ct, old - origin, norm, 1.65)
    after = joint.contrast(ct, new - origin, norm, 1.65)
    use = approve(edge, why, shift, before, after)
    row = a["row"]
    col = a["col"]
    uv = np.load(out / f"native{n}.npy", "r")
    keep = final_guard(row, col, q, p, uv, moved[use])
    stats["final_uv_veto"] = int((~keep).sum())
    use[use] = keep
    picks = moved[use]
    ok, prev, post, finite = e20_check(
        ct, origin, q[picks], p[picks], a["normals"][picks]
    )
    stats["E20_unmeasured"] = int((~finite).sum())
    stats["E20_worse"] = (
        ((abs(post) > abs(prev) + 1e-9) & finite[:, None]).sum(0).tolist()
    )
    if veto is not None:
        with np.load(veto / f"veto{n}.npz") as rejected:
            remove = rejected["row"].astype("i8") * 100000 + rejected["col"]
        ok &= ~np.isin(row[picks].astype("i8") * 100000 + col[picks], remove)
    use[use] = ok
    idx = moved[use]
    if not len(idx):
        raise ValueError("No physically approved moves")
    stats["E20_kept_before_mae"] = abs(prev[ok]).mean(0).tolist()
    stats["E20_kept_after_mae"] = abs(post[ok]).mean(0).tolist()
    gated = q.copy()
    gated[idx] = p[idx]
    xyz, mask, _gray = f.source(base, n)
    if not np.array_equal(xyz[row - f.Y0, col], q):
        raise ValueError("Mismatch on source XYZ")
    if not np.isfinite(a["after"][idx]).all():
        raise ValueError("Bad CT")
    np.savez_compressed(
        out / f"accepted{n}.npz",
        row=row[idx],
        col=col[idx],
        old_xyz=q[idx],
        new_xyz=p[idx],
        before=a["before"][idx],
        after=a["after"][idx],
    )
    result = {
        "blind": stats,
        "accepted": len(idx),
        "ambiguous_or_not_assessed": int((why != 0).sum()),
        "worsened_edge": int(((why == 0) & (abs(edge - shift) > abs(edge))).sum()),
        "endpoint_check": edge_check.score(edge, why, np.where(use, shift, 0)),
        "accepted_check": edge_check.score(edge[use], why[use], shift[use]),
        "max_step_vox": float(
            np.max(np.linalg.norm(p[idx] - q[idx], axis=1), initial=0)
        ),
    }
    # Paired surfaces on all CT-supported cells, including anchors outside the proposal mask.
    y0, x0 = int(row.min()), int(col.min())
    y, x = row - y0, col - x0
    h, w = int(y.max() + 1), int(x.max() + 1)
    region = np.zeros((h, w), dtype="u1")
    region[y, x] = 1
    lattice = np.zeros((h, w, 3), "f4")
    ids = np.load(out / f"guided{n}.npz")["ids"]
    labels = np.repeat(np.repeat(ids, f.S, axis=0), f.S, axis=1)[
        : mask.shape[0], : mask.shape[1]
    ]
    s = np.s_[y0 - f.Y0 : y0 - f.Y0 + h, x0 : x0 + w]
    roi = {}
    for name, arr, planar in [
        ("original", q, None),
        ("joint_only", gated, None),
        ("flat_only", q, uv[s]),
        ("all", gated, uv[s]),
    ]:
        lattice[y, x] = arr
        roi[name] = evaluate(
            lattice, region, planar, labels[s] if planar is not None else None
        )
    result["crop"] = roi
    # Measured on full paired supports, not on the accepted proposals alone.
    altered = np.load(base / f"all{n}/pts.npy", mmap_mode="c").transpose(1, 2, 0)
    altered[row[idx], col[idx]] = p[idx]
    result["whole_lower"] = evaluate(altered[f.Y0 :], mask, uv, labels)
    result["relative_area_change_pct"] = (
        result["whole_lower"]["area_vox2"]
        / json.loads((out / f"ref{n}.json").read_text())["metric"]["area_vox2"]
        - 1
    ) * 100
    for left, right in [
        (roi["original"], roi["all"]),
        (
            json.loads((out / f"ref{n}.json").read_text())["metric"],
            result["whole_lower"],
        ),
    ]:
        for k in (
            "triangles",
            "cells",
            "valid_vertices",
            "covered_vertices",
            "flips",
            "collapsed_uv",
        ):
            assert left[k] == right[k], k
    (out / f"combined{n}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    print(n, len(idx), result["whole_lower"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "inputs", "solutions", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--veto", type=Path)
    args = parser.parse_args()
    for turn in (90, 91):
        gate(**vars(args), n=turn)
