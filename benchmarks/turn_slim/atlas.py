"""E15 adaptive UV charts for complete cells of paired XYZ grids.

The source corner addresses are C-order indices. Chart UV units are physical
micrometres. A chart id and two UV coordinates identify a point in a separate
UV domain. A seam has one address on each side. Preserve the index array for
both material and recto interpolation. See atlas.md for the experiment.
"""

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def library(path):
    lib = ctypes.CDLL(str(Path(path).resolve()))
    idx = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    xyz = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i = ctypes.c_int64
    lib.atlas_build.argtypes = [i, i, i, idx, xyz, ctypes.c_double, idx, xyz]
    lib.atlas_build.restype = ctypes.c_int
    lib.atlas_check.argtypes = [i, idx, xyz]
    lib.atlas_check.restype = ctypes.c_int
    return lib


def source(material, mask, recto):
    if (
        mask.ndim != 2
        or material.shape != (*mask.shape, 3)
        or recto.shape != material.shape
    ):
        raise ValueError("Incompatible XYZ or mask dimensions")
    if not np.isin(mask, [0, 1]).all():
        raise ValueError("Use a binary mask")
    mask = mask.astype(bool)
    if not np.isfinite(material[mask]).all() or not np.isfinite(recto[mask]).all():
        raise ValueError("Invalid point on input support")
    ok = mask[1:, 1:] & mask[1:, :-1] & mask[:-1, 1:] & mask[:-1, :-1]
    r, c = np.nonzero(ok)
    if not len(r):
        raise ValueError("No complete cells")
    width = mask.shape[1]
    return np.ascontiguousarray(
        (r * width + c)[:, None] + [0, 1, width, width + 1], dtype=np.int64
    )


def solve(lib, material, mask, recto, limit):
    ids = source(material, mask, recto)
    xyz = np.ascontiguousarray(material, dtype=np.float64)
    label = np.empty(len(ids), np.int64)
    uv = np.empty((len(ids), 4, 2), np.float64)
    if lib.atlas_build(
        mask.shape[1], mask.size, len(ids), ids[:, 0].copy(), xyz, limit, label, uv
    ):
        raise ValueError("Atlas construction failed or a source face is singular")
    _, chart = np.unique(label, return_inverse=True)
    return ids, chart.astype(np.int64), np.ldexp(np.rint(np.ldexp(uv, 34)), -34)


def edges(x):
    u = np.concatenate([x[:, 1] - x[:, 0], x[:, 2] - x[:, 3]])
    v = np.concatenate([x[:, 2] - x[:, 0], x[:, 1] - x[:, 3]])
    return u, v


def dyadic(points):
    parts = [[float(v).as_integer_ratio() for v in p] for p in points]
    denom = max(d for row in parts for _, d in row)
    return [[n * (denom // d) for n, d in row] for row in parts], denom


def gram(a, b, c):
    x = [i - j for i, j in zip(b, a, strict=True)]
    y = [i - j for i, j in zip(c, a, strict=True)]
    return (
        sum(i * i for i in x),
        sum(i * j for i, j in zip(x, y, strict=True)),
        sum(j * j for j in y),
    )


def psd(g, h, s, t):
    # Positive semidefinite test of s*g - t*h with exact Python integers.
    a, b, c = g[0] * s - h[0] * t, g[1] * s - h[1] * t, g[2] * s - h[2] * t
    return min(a, c) >= 0 and a * c >= b * b


def exact_check(material, recto, uv, limit):
    # Test both singular bounds on every original face. Float inputs are
    # interpreted exactly, the distortion limit as its shortest decimal.
    from fractions import Fraction

    e = Fraction(str(limit))
    incompatible = recto_exceeds = 0
    same = np.array_equal(material, recto)
    for start in range(0, len(uv), 4096):
        a, sa = dyadic(material[start : start + 4096].reshape(-1, 3))
        b, sb = dyadic(uv[start : start + 4096].reshape(-1, 2))
        low, high = ((e.denominator + i * e.numerator) ** 2 * sb**2 for i in (-1, 1))
        scale = (sa * e.denominator) ** 2
        if not same:
            r, sr = dyadic(recto[start : start + 4096].reshape(-1, 3))
            r_scale = (sr * e.denominator) ** 2
            m_high, m_low = (
                (e.denominator + e.numerator) ** 2,
                (e.denominator - e.numerator) ** 2,
            )
        for i in range(0, len(a), 4):
            for j, k, l in ((i, i + 1, i + 2), (i + 3, i + 2, i + 1)):
                x = gram(a[j], a[k], a[l])
                y = gram(b[j], b[k], b[l])
                if not (psd(x, y, high, scale) and psd(y, x, scale, low)):
                    raise ValueError("Exact material strain check failed")
                if not same:
                    z = gram(r[j], r[k], r[l])
                    if not (psd(z, y, high, r_scale) and psd(y, z, r_scale, low)):
                        recto_exceeds += 1
                    if not (
                        psd(x, z, m_high * sr**2, m_low * sa**2)
                        and psd(z, x, m_high * sa**2, m_low * sr**2)
                    ):
                        incompatible += 1
    return {"incompatible_faces": incompatible, "recto_exceeds": recto_exceeds}


def joint_bound(material, recto, ids, limit):
    # A shared UV must sandwich both metrics, hence their relative length
    # ratios must be inside [1/K,K], K=(1+e)/(1-e), even after an edge cut.
    u, v = edges(material)
    p, q = edges(recto)
    a = np.linalg.norm(u, axis=1)
    b = np.sum(u * v, axis=1) / (a * a)
    c = np.linalg.norm(np.cross(u, v), axis=1) / a
    t = np.stack([p / a[:, None], (q - b[:, None] * p) / c[:, None]], axis=2)
    s = np.linalg.svd(t, compute_uv=False)
    threshold = (abs(s - 1) / (s + 1)).max(axis=1)
    i = int(threshold.argmax())
    half, cell = divmod(i, len(ids))
    tri = [3, 2, 1] if half else [0, 1, 2]
    x, sx = dyadic(material[cell, tri])
    y, sy = dyadic(recto[cell, tri])
    M, R = gram(*x), gram(*y)
    D = 10**10
    # Search downward by bisection to find a strictly infeasible threshold.
    lo, hi = 0, D
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if psd(M, R, (D + mid) ** 2 * sy**2, (D - mid) ** 2 * sx**2) and psd(
            R, M, (D + mid) ** 2 * sx**2, (D - mid) ** 2 * sy**2
        ):
            hi = mid
        else:
            lo = mid
    return {
        "floor": lo / D,
        "numerator": lo,
        "denominator": D,
        "vertex_ids": ids[cell, tri].tolist(),
        "incompatible_screen": int((threshold > limit).sum()),
        "same_points": np.array_equal(material, recto),
    }


def stretches(xyz, uv):
    u, v = edges(xyz)
    p, q = edges(uv)
    area2 = np.linalg.norm(np.cross(u, v), axis=1)
    if not (area2 > 0).all():
        raise ValueError("Cannot score a collapsed face")
    a = np.linalg.norm(u, axis=1)
    b = np.sum(u * v, axis=1) / (a * a)
    c = area2 / a
    t = np.stack([p / a[:, None], (q - b[:, None] * p) / c[:, None]], axis=2)
    if not np.isfinite(t).all() or (np.linalg.det(t) <= 0).any():
        raise ValueError("Invalid signed Jacobian")
    return np.linalg.svd(t, compute_uv=False)


def metric(xyz, uv, limit):
    s = stretches(xyz, uv)
    e = np.max(abs(s - 1), axis=1)
    return {
        "max": float(e.max()),
        "p95": float(np.quantile(e, 0.95)),
        "rms": float(np.mean(e**2) ** 0.5),
        "exceeds": int((e > limit).sum()),
        "min_stretch": float(s.min()),
        "max_stretch": float(s.max()),
    }


def topology(ids, labels, xyz, mask):
    # Test edge-connectedness, count new seams once, and compute compactness
    # from the area and full perimeter of each chart in the material metric.
    n = len(ids)
    lookup = np.full(mask.size, -1, dtype=np.int64)
    lookup[ids[:, 0]] = np.arange(n)
    parent = list(range(n))

    def root(a):
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    total_len = cut_len = 0.0
    cuts = interior = 0
    perimeter = np.zeros(labels.max() + 1)
    for a, b in ((0, 1), (0, 2), (1, 3), (2, 3)):
        lengths = np.linalg.norm(xyz[:, a] - xyz[:, b], axis=1)
        perimeter += np.bincount(labels, weights=lengths, minlength=len(perimeter))
        if b != 3:
            continue
        nbr = lookup[ids[:, a]]
        j = np.flatnonzero(nbr >= 0)
        interior += len(j)
        total_len += lengths[j].sum()
        cut = labels[j] != labels[nbr[j]]
        cuts += int(cut.sum())
        cut_len += lengths[j[cut]].sum()
        pair = j[~cut]
        perimeter -= 2 * np.bincount(
            labels[pair], weights=lengths[pair], minlength=len(perimeter)
        )
        for left, right in zip(pair.tolist(), nbr[pair].tolist(), strict=True):
            parent[root(left)] = root(right)
    if len({root(i) for i in range(n)}) != len(perimeter):
        raise ValueError("Disconnected chart")
    u, v = edges(xyz)
    area = np.bincount(
        np.tile(labels, 2), weights=np.linalg.norm(np.cross(u, v), axis=1) * 0.5
    )
    compact = 4 * math.pi * area / perimeter**2
    size = np.bincount(labels)
    return {
        "charts": len(size),
        "cut_edges": cuts,
        "internal_edges": interior,
        "cut_length_um": float(cut_len),
        "internal_length_um": float(total_len),
        "cut_fraction": float(cut_len / total_len) if total_len else 0,
        "median_chart_cells": float(np.median(size)),
        "cell_weighted_median_cells": float(np.median(size[labels])),
        "largest_chart_cells": int(size.max()),
        "singleton_cells": int((size == 1).sum()),
        "area_fraction_in_charts_ge_100_cells": float(
            area[size >= 100].sum() / area.sum()
        ),
        "median_compactness": float(np.median(compact)),
        "area_mm2": float(area.sum() / 1e6),
    }


def score(lib, material, mask, recto, ids, labels, uv, limit, exact=False):
    expected = source(material, mask, recto)
    n = len(ids)
    if ids.dtype != np.int64 or not np.array_equal(ids, expected):
        raise ValueError("Material support changed")
    if (
        labels.dtype != np.int64
        or labels.shape != (n,)
        or not np.array_equal(np.unique(labels), np.arange(len(np.unique(labels))))
    ):
        raise ValueError("Invalid chart ids")
    if uv.dtype != np.float64 or uv.shape != (n, 4, 2) or not np.isfinite(uv).all():
        raise ValueError("Invalid UV coordinates")
    fixed = np.ldexp(uv, 34)
    if (abs(fixed) > 2**52).any() or (np.rint(fixed) != fixed).any():
        raise ValueError("UV coordinates exceed the exact fixed-point domain")
    # Vertex positions must be identical wherever sources share a vertex within a chart.
    keys = np.stack([np.repeat(labels, 4), ids.ravel()], axis=1)
    k = np.lexsort((keys[:, 1], keys[:, 0]))
    same = (np.diff(keys[k], axis=0) == 0).all(axis=1)
    if np.any(np.diff(uv.reshape(-1, 2)[k], axis=0)[same] != 0.0):
        raise ValueError("A vertex has more than one position in the same chart")
    i = labels.argsort()
    if lib.atlas_check(n, labels[i], uv[i]):
        raise ValueError("Reversed or overlapping triangles")
    a = np.asarray(material, dtype=np.float64).reshape(-1, 3)[ids]
    b = np.asarray(recto, dtype=np.float64).reshape(-1, 3)[ids]
    mat = metric(a, uv, limit)
    if mat["exceeds"]:
        raise ValueError("Material distortion exceeds limit")
    proof = exact_check(a, b, uv, limit) if exact else None
    return {
        "schema": "turn-atlas-v1",
        "triangles": 2 * n,
        "cells": n,
        "limit": float(limit),
        "covered_cell_vertices": len(np.unique(ids)),
        "valid_mask_vertices": int(np.count_nonzero(mask)),
        "material": mat,
        "exact_material_check": exact,
        "exact_counts": proof,
        "joint": joint_bound(a, b, ids, limit),
        "recto": metric(b, uv, limit),
        "topology": topology(ids, labels, a, mask),
        "positive_area": True,
        "no_interior_overlap_within_charts": True,
        "complete_cell_coverage": 1.0,
    }


def normal_disagreements(xyz, normals, ids):
    if normals.shape != xyz.shape:
        raise ValueError("Invalid recto normal grid")
    x = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)[ids]
    n = np.asarray(normals, dtype=np.float64).reshape(-1, 3)[ids]
    u, v = edges(x)
    ref = np.concatenate((n[:, 0] + n[:, 1] + n[:, 2], n[:, 3] + n[:, 2] + n[:, 1]))
    return int((~(np.sum(np.cross(u, v) * ref, axis=1) > 0)).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("material", type=Path)
    p.add_argument("mask", type=Path)
    p.add_argument("recto", type=Path)
    p.add_argument("atlas", type=Path)
    p.add_argument(
        "--normals",
        type=Path,
        help="Report existing disagreements against recto normals",
    )
    p.add_argument("--exact", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--limit", type=float, default=0.01)
    args = p.parse_args()
    if not 0 < args.limit < 1:
        p.error("Use a limit in (0, 1)")
    lib = library(args.library)
    x, m, r = [
        np.load(path, allow_pickle=False)
        for path in [args.material, args.mask, args.recto]
    ]
    if args.verify:
        with np.load(args.atlas, allow_pickle=False) as payload:
            ids, labels, uv = payload["ids"], payload["chart"], payload["uv_um"]
            for k, a in (("material", x), ("recto", r), ("mask", m)):
                if not np.array_equal(payload[k], a, equal_nan=True):
                    raise ValueError("Embedded input changed")
    else:
        ids, labels, uv = solve(lib, x, m, r, args.limit)
    result = score(lib, x, m, r, ids, labels, uv, args.limit, args.exact)
    files = ["material", "mask", "recto", "atlas"]
    if args.normals is not None:
        normals = np.load(args.normals, allow_pickle=False)
        result["recto_normal_disagreements"] = normal_disagreements(r, normals, ids)
        files.append("normals")
    if not args.verify:
        with args.atlas.open("xb") as f:
            np.savez_compressed(
                f, ids=ids, chart=labels, uv_um=uv, material=x, recto=r, mask=m
            )
    result["sha256"] = {}
    for k in files:
        with getattr(args, k).open("rb") as f:
            result["sha256"][k] = hashlib.file_digest(f, "sha256").hexdigest()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
