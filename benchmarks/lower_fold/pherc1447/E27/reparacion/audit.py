"""Recheck full surfaces, relative orientation, stretch and CT evidence on all changed faces."""

import argparse
import time

import numpy as np
from campaign import digest, read, require, save
from edge import T, detect, npy_hash, sample
from local27 import inputs, parent
from metrics import compile_kernel, geom, intersect
from seam_check import independent

from assembled27 import BASE, S
from separate27 import GAP, clearance, local, proper


def intersections(lib, p, f):
    pair, pts = intersect(lib, p, f, p, f)
    a, b = pair.T
    keep = a < b
    shared = (f[a, :, None] == f[b, None, :]).any((1, 2))
    return {
        "without_common_vertices": int((keep & ~shared).sum()),
        "sharing_vertices": int((keep & shared).sum()),
        "ids": pair[keep].tolist(),
        "points": pts[keep].tolist(),
    }


def statistics(points, faces, uv):
    center, area, normals = geom(points, faces)
    x, y, z = np.moveaxis(points[faces], 1, 0)
    a, b = y - x, z - x
    d = np.linalg.norm(a, axis=1)
    basis = np.zeros((len(d), 2, 2))
    basis[:, 0, 0] = d
    basis[:, 0, 1] = (a * b).sum(1) / d
    basis[:, 1, 1] = 2 * area / d
    jac = (uv[faces[:, 1:]] - uv[faces[:, :1]]).transpose(0, 2, 1) @ np.linalg.inv(
        basis
    )
    err = np.abs(np.linalg.svd(jac, compute_uv=False) - 1).max(1)
    return (
        center,
        area,
        normals,
        {
            "area_um2": float(area.sum() * 8.64**2),
            "rms_stretch": float(np.sqrt(np.average(err**2, weights=area))),
            "peak_stretch": float(err.max()),
            "p95_face": float(np.percentile(err, 95)),
            "determinant_min": float(np.linalg.det(jac).min()),
        },
    )


def ct(before, after, vo, vn):
    coord = (169, 9, 5)
    meta = read(parent(coord, "AB") / "done.json")
    w, v = inputs(meta, False), inputs(meta)
    require(
        npy_hash(w) == meta["field_sha256"] and npy_hash(v) == meta["ct_sha256"],
        "data hashes",
    )
    co = np.array(meta["ct_lo_zyx"])[::-1]
    fo = (np.array(meta["input_lo_zyx"]) * 2 + [0, 480, 0])[::-1]
    gradient = np.column_stack(
        [
            sample(w, (before - fo + a) / 2) - sample(w, (before - fo - a) / 2)
            for a in np.eye(3)
        ]
    )
    norm = np.linalg.norm(gradient, axis=1)
    require((norm > 1e-3).all() and co[0] % 2 == 0, "gradient")
    g = gradient / norm[:, None]

    def trace(query):
        line = query[:, None] + T[None, :, None] * g[:, None]
        return detect(sample(v[:, :, 1::2], (line - co - [1, 0, 0]) / [2, 1, 1]))

    old, ao = trace(before)
    new, an = trace(after)
    valid = (ao == 0) & (an == 0)

    def change(x, y):
        d = abs(sample(v, x - co) - sample(v, y - co))
        require(np.isfinite(d).all(), "CT range")
        return {"max": float(d.max()), "mean": float(d.mean())}

    row = {
        "source": meta["ct_sha256"],
        "W": meta["field_sha256"],
        "ct_change_vertex": change(vo, vn),
        "ct_change_center": change(before, after),
        "common_edges": int(valid.sum()),
        "reject_before": np.bincount(ao, minlength=5).tolist(),
        "reject_after": np.bincount(an, minlength=5).tolist(),
    }
    if valid.any():
        row["mae_vox"] = [float(abs(x[valid]).mean()) for x in (old, new)]
        row["p95_vox"] = [float(np.percentile(abs(x[valid]), 95)) for x in (old, new)]
    return row


def audit(lib, patch, margin):
    baseline = read(BASE / "baseline.json")
    for n in (90, 91):
        require(digest(S / f"stitch-AB{n}.npz") == baseline[str(n)]["sha"], "source")
    before, other = [dict(np.load(BASE / f"base{n}.npz")) for n in (90, 91)]
    z = dict(np.load(BASE / patch))
    p, f, uv = before["p"], before["f"], before["uv"]
    m = z["indices"]
    require(
        len(m) == len(np.unique(m))
        and np.array_equal(p[m], z["original_vox"])
        and not np.intersect1d(m, before["frozen"]).size,
        "pinned boundaries",
    )
    q = p.copy()
    q[m] = z["xyz_vox"]
    d = np.linalg.norm(q[m] - p[m], axis=1)
    require(d.max() <= 1, "patch size")
    pair = before["pair"][0]
    require(
        np.array_equal(before["pair"], z["pair"])
        and np.isfinite(independent(p[f[pair[:1]]], p[f[pair[1:]]])).all(),
        "before",
    )
    sep = float(clearance(*q[f[pair]]))
    require(sep >= margin - 1e-10, "margin")
    touched = np.flatnonzero(np.isin(f, m).any(1))
    co, ao, no, old = statistics(p, f[touched], uv)
    cn, an, nn, new = statistics(q, f[touched], uv)
    dot = np.sum(no * nn, axis=1)
    require((dot > 0).all(), "flip")
    fg, active = local(q, f, m)
    bad, margin = proper(q, fg, active)
    require(not bad and margin > 1e-8, "local independent")
    report = {
        "sha256": digest(BASE / patch),
        "faces": len(f),
        "changed_faces": len(touched),
        "face_ids": touched.tolist(),
        "vertices": m.tolist(),
        "max_shift_vox": float(d.max()),
        "norm_l2_vox": float(np.linalg.norm(d)),
        "rank": int(z["rank"]),
        "pair_clearance_vox": sep,
        "min_local_clearance_vox": margin,
        "max_normal_change_deg": float(np.degrees(np.arccos(dot.clip(-1, 1))).max()),
        "before": old,
        "after": new,
        "min_area_ratio": float((an / ao).min()),
        "max_area_ratio": float((an / ao).max()),
        "ct": ct(co, cn, p[m], q[m]),
    }
    print(report, flush=True)
    report["before90"] = intersections(lib, p, f)
    report["after90"] = intersections(lib, q, f)
    report["unchanged91"] = intersections(lib, other["p"], other["f"])
    report["between"] = len(intersect(lib, q, f, other["p"], other["f"])[0])
    print(
        {k: report[k] for k in ("before90", "after90", "unchanged91", "between")},
        flush=True,
    )
    require(
        not report["between"]
        and not report["after90"]["without_common_vertices"]
        and not report["unchanged91"]["without_common_vertices"],
        "full strict",
    )
    return report


if __name__ == "__main__":
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensitivity", action="store_true")
    sensitivity = parser.parse_args().sensitivity
    patch, margin = ("margin-0.002.npz", 0.002) if sensitivity else ("patch90.npz", GAP)
    result = audit(compile_kernel(BASE), patch, margin)
    result["wall_s"] = time.monotonic() - start
    save(BASE / ("sensitivity-audit.json" if sensitivity else "audit.json"), result)
