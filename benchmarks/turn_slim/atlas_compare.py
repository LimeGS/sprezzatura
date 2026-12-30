"""Recheck two corresponding E15 atlases and pool triangle statistics."""

import argparse
import hashlib
import json
from pathlib import Path

import atlas
import numpy as np


def read(path):
    with path.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    with np.load(path, allow_pickle=False) as data:
        return dict(data), checksum


def interior_witness(x, r, m, ids, normals, limit):
    # Diagnostic subset only. Screen both faces in each cell on both sources.
    if normals.shape != x.shape:
        raise ValueError("Invalid normal dimensions")
    keep = np.ones(len(ids), dtype=bool)
    for xyz in (x, r):
        t = xyz.reshape(-1, 3)[ids]
        for tri in [[0, 1, 2], [3, 2, 1]]:
            p, q, s = t[:, tri].transpose((1, 0, 2))
            ref = normals.reshape(-1, 3)[ids[:, tri]].sum(axis=1)
            keep &= np.sum(np.cross(q - p, s - p) * ref, axis=1) > 0
            for _ in range(3):
                u, v = q - p, s - p
                keep &= np.sum(u * v, axis=1) < np.cos(np.pi / 9) * np.linalg.norm(
                    u, axis=1
                ) * np.linalg.norm(v, axis=1)
                p, q, s = q, s, p
        z = xyz[:, :, 2][m.astype(bool)]
        keep &= (t[:, :, 2].min(axis=1) > z.min() + 0.1 * np.ptp(z)) & (
            t[:, :, 2].max(axis=1) < z.max() - 0.1 * np.ptp(z)
        )
    ids = ids[keep]
    if not len(ids):
        return None
    return {
        "cells": len(ids),
        **atlas.joint_bound(x.reshape(-1, 3)[ids], r.reshape(-1, 3)[ids], ids, limit),
    }


def compare(lib, recto_path, fit_path, pitch, limit, normals_path=None):
    a, sha_a = read(recto_path)
    b, sha_b = read(fit_path)
    x, r, m = b["material"], b["recto"], b["mask"]
    if not (
        np.array_equal(a["mask"], m)
        and np.array_equal(a["ids"], b["ids"])
        and np.array_equal(a["material"], r, equal_nan=True)
        and np.array_equal(a["recto"], r, equal_nan=True)
    ):
        raise ValueError("Different supports or recto positions")

    # The first source in score is the one the chart actually optimizes.
    aa = atlas.score(lib, r, m, x, a["ids"], a["chart"], a["uv_um"], limit, exact=True)
    bb = atlas.score(lib, x, m, r, b["ids"], b["chart"], b["uv_um"], limit, exact=True)
    bad = bb["exact_counts"]["incompatible_faces"]
    if aa["exact_counts"]["incompatible_faces"] != bad:
        raise ValueError("Joint certificate is not symmetric")

    case = {
        "sha256": {"recto": sha_a, "fit": sha_b},
        "triangles": aa["triangles"],
        "joint": bb["joint"],
        "incompatible_faces": bad,
    }
    if normals_path is not None:
        normals = np.load(normals_path, allow_pickle=False)
        with normals_path.open("rb") as f:
            case["sha256"]["normals"] = hashlib.file_digest(f, "sha256").hexdigest()
        case["interior_joint"] = interior_witness(x, r, m, b["ids"], normals, limit)
        case["recto_normal_disagreements"] = atlas.normal_disagreements(
            r, normals, b["ids"]
        )
    errors = {}
    grid = np.broadcast_to(
        pitch * np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        a["uv_um"].shape,
    )
    for label, uv in (
        ("native", grid),
        ("recto_uv", a["uv_um"]),
        ("fit_uv", b["uv_um"]),
    ):
        for source, points in (("recto", r), ("fit", x)):
            e = abs(atlas.stretches(points.reshape(-1, 3)[a["ids"]], uv) - 1).max(
                axis=1
            )
            key = f"{label}_on_{source}"
            errors[key] = e
            case[key] = stats(e, limit)
    for k, s in (("recto_uv", aa), ("fit_uv", bb)):
        case[k] = {
            **s["topology"],
            "other_metric_exceeds_exact": s["exact_counts"]["recto_exceeds"],
        }
    return case, errors


def stats(e, limit):
    return {
        "max": float(e.max()),
        "p95": float(np.quantile(e, 0.95)),
        "exceeds": int((e > limit).sum()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("recto", type=Path)
    p.add_argument("fit", type=Path)
    p.add_argument("cases", nargs="+")
    p.add_argument("--pitch-um", type=float, required=True)
    p.add_argument("--normal-root", type=Path)
    p.add_argument("--limit", type=float, default=0.01)
    args = p.parse_args()
    if len(set(args.cases)) != len(args.cases) or not (
        0 < args.limit < 1 and args.pitch_um > 0
    ):
        p.error("Use distinct cases, a limit in (0,1) and a positive uniform pitch")
    lib = atlas.library(args.library)
    cases = {}
    errors = {}
    for k in args.cases:
        cases[k], scores = compare(
            lib,
            args.recto / (k + ".npz"),
            args.fit / (k + ".npz"),
            args.pitch_um,
            args.limit,
            args.normal_root / k / "normals.npy" if args.normal_root else None,
        )
        for key, e in scores.items():
            errors.setdefault(key, []).append(e)
    pooled = {
        k: stats(np.concatenate(values), args.limit) for k, values in errors.items()
    }
    pooled["triangles"] = sum(c["triangles"] for c in cases.values())
    pooled["incompatible_faces"] = sum(c["incompatible_faces"] for c in cases.values())
    pooled["common_floor"] = max(c["joint"]["floor"] for c in cases.values())
    for k in ("recto_uv", "fit_uv"):
        out = {
            name: sum(c[k][name] for c in cases.values())
            for name in (
                "charts",
                "cut_edges",
                "internal_edges",
                "cut_length_um",
                "internal_length_um",
                "singleton_cells",
                "other_metric_exceeds_exact",
            )
        }
        out["cut_fraction"] = (
            out["cut_length_um"] / out["internal_length_um"]
            if out["internal_length_um"]
            else 0
        )
        out["largest_chart_cells"] = max(
            c[k]["largest_chart_cells"] for c in cases.values()
        )
        out["area_fraction_in_charts_ge_100_cells"] = sum(
            c[k]["area_mm2"] * c[k]["area_fraction_in_charts_ge_100_cells"]
            for c in cases.values()
        ) / sum(c[k]["area_mm2"] for c in cases.values())
        pooled[k] = out
    print(
        json.dumps(
            {
                "pitch_um": args.pitch_um,
                "limit": args.limit,
                "pooled": pooled,
                "cases": cases,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
