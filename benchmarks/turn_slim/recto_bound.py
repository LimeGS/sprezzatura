"""Test one uncut 3 by 3 stencil for every choice of cell diagonals.

The fixed test assumes all nine positions stay fixed, the four complete
cells remain, and the chart is locally injective and affine on each face.
The rest of the mesh may move freely. The optional motion test allows each
position to move independently in a closed ball, even tangentially. Neither
result transfers to a cut, removal, different support or new vertices.

Use --mobile to require zero motion permissions on the stencil. A zero
proposal alone does not enforce a pin. The caller must check that solver
constraint separately. Coordinates and the optional radius use micrometres.
"""

import argparse
import json
from fractions import Fraction
from hashlib import file_digest
from itertools import pairwise, product
from math import isqrt, lcm
from pathlib import Path

import numpy as np
from fan_bound import certify
from ring import D, S, angle, dot, exact_points

CIRCLE_LO = 628318 * S // 100000
ORDER = (1, 2, 5, 8, 7, 6, 3, 0)


def link(pattern):
    """Bits 0..3 include NE, SE, SW, NW corners in the center link."""
    return [i for j, i in enumerate(ORDER) if j % 2 == 0 or (pattern >> (j // 2)) & 1]


def partition(e, bins):
    """Concentrate bins near short edges. Only the integer cover matters."""
    if not (0 < e < D and 2 <= bins <= 1024):
        raise ValueError("Invalid tolerance or partition size")
    a, b = (D - e) * S, (D + e) * S
    mid = min(b, a * 136 // 100)
    q = [a + (mid - a) * i // bins for i in range(bins + 1)]
    if mid < b:
        n = max(1, bins // 5)
        q.extend(int(mid * (b / mid) ** (i / n)) for i in range(1, n))
        q.append(b)
    if q[0] != a or q[-1] != b or any(i >= j for i, j in pairwise(q)):
        raise ArithmeticError("Invalid partition")
    return q


def pair_bound(points, q):
    """Upper bound on the chart angle sum, scaled by S, using shared lengths.

    Let r,s be chart lengths for adjacent unit source rays with dot c.
    Let L,H bound the stretches. In the chart, the cosine of the angle
    must be at least both of these values by the two Gram inequalities

        [L² c - sqrt((r²-L²)(s²-L²))] / (rs)
        [H² c - sqrt((H²-r²)(H²-s²))] / (rs).

    For the second, set z = sqrt((H²-r²)(H²-s²)). Rationalizing gives

        1 + H²/(rs) * [(r-s)² / (H² - rs + z) - (1-c)].

    The continuous extension applies at r=s=H. This form keeps the lower
    bound tight for nearly equal lengths. Use outward integer bounds and
    max-plus composition to cover every cyclic assignment of lengths.
    """
    if (
        q[0] <= 0
        or q[-1] + q[0] != 2 * S * D
        or any(type(z) != int for z in q)
        or any(a >= b for a, b in pairwise(q))
    ):
        raise ValueError("Invalid length cover")
    lo, hi = q[0] ** 2, q[-1] ** 2
    cells = [
        (i, j, isqrt(j * j - lo) + 1, isqrt(hi - i * i) + 1) for i, j in pairwise(q)
    ]
    v, _ = exact_points(points)
    rays = [[x - y for x, y in zip(p, v[0])] for p in v[1:]]
    if not 4 <= len(rays) <= 8:
        raise ValueError("Expected a grid link")

    def matrix(i, j):
        u, v = rays[i], rays[j]
        p = dot(u, v)
        r2 = dot(u, u) * dot(v, v)
        if r2 <= p * p:
            raise ValueError("Degenerate source face")
        c = p * S * S // (isqrt(r2 * S * S) + int(p >= 0))
        a, b = lo * (S + c), hi * (S - c)
        # Independent angular bound from fan_bound.py.
        ceiling = (a - b) * S // (a + b)

        def cost(x, y):
            i, j, l, h = x
            m, n, t, g = y
            left, right = i * m, j * n
            first = lo * c - S * l * t
            gap = max(0, i - n, m - j)
            denom = hi - left + h * g
            term = hi * (gap * gap * S - (S - c) * denom)
            cosine = max(
                ceiling,
                first // (left if first < 0 else right),
                S + term // (denom * (left if term < 0 else right)),
            )
            # A cosine above one excludes this pair of length intervals.
            return -40 * S if cosine > S else angle(cosine)

        mat = np.array([[cost(i, j) for j in cells] for i in cells], dtype=np.int64)
        if mat.min() < -40 * S or mat.max() > 4 * S:
            raise ArithmeticError("Angle outside safe range")
        return mat

    return matrix


def compose(a, b):
    # Magnitude at most 8 * 40 * S < 2**63. Limit temporary memory.
    out = np.empty_like(a)
    for i in range(0, len(a), 8):
        out[i : i + 8] = (a[i : i + 8, :, None] + b[None, :, :]).max(axis=1)
    return out


def angle_sum(points, e, bins):
    matrix = pair_bound(points, partition(e, bins))
    dp = matrix(0, 1)
    n = len(points) - 1
    for i in range(1, n):
        dp = compose(dp, matrix(i, (i + 1) % n))
    return int(np.diag(dp).max())


def mobility(mask, mobile):
    if mobile.shape == (mask.sum(),):
        m = np.zeros(mask.shape, dtype=bool)
        m[mask] = mobile != 0
        return m
    if mobile.shape != mask.shape:
        raise ValueError("Incompatible motion array")
    return mobile != 0


def disjoint(xyz, mask, mobile):
    """Count disjoint pinned stencils excluding 1% for all diagonal choices.

    Check in row-major order. Floating point selects candidates only.
    Integer arithmetic validates each reported center independently.
    """
    fixed = mask & ~mobility(mask, mobile)
    y, x = np.where(np.lib.stride_tricks.sliding_window_view(fixed, (3, 3)).all((2, 3)))
    used = np.zeros_like(mask)
    centers = []
    for start in range(0, len(y), 4096):
        row = y[start : start + 4096]
        col = x[start : start + 4096]
        idx = np.arange(9)[None]
        pts = xyz[row[:, None] + idx // 3, col[:, None] + idx % 3]
        rays = pts - pts[:, 4:5]
        keep = np.arange(len(row))
        for i in range(16):
            a = rays[keep][:, link(i)]
            b = np.roll(a, 1, axis=1)
            theta = np.arctan2(np.linalg.norm(np.cross(a, b), axis=2), (a * b).sum(2))
            t = np.tan(theta / 2)
            keep = keep[
                (np.arctan(t * (101 / 99)).sum(1) < np.pi)
                | (np.arctan(t * (99 / 101)).sum(1) > np.pi)
            ]
        for k in keep:
            r, c = int(row[k]), int(col[k])
            block = used[r : r + 3, c : c + 3]
            if block.any():
                continue
            if all(
                any(
                    certify(pts[k][[4, *link(i)]], 1, 100, sense)
                    for sense in ("deficit", "excess")
                )
                for i in range(16)
            ):
                block[:] = True
                centers.append([r + 1, c + 1])
    return {
        "tested_error": "1/100",
        "eligible": len(y),
        "count": len(centers),
        "centers_rc": centers,
    }


def certificate(xyz, mask, row, col, mobile=None, error=Fraction(1, 100), bins=195):
    """A proof for any diagonal requires exclusion of all sixteen patterns."""
    e = Fraction(error) * D
    if e.denominator != 1 or not 0 < e < D:
        raise ValueError("Use a positive error below one with up to 8 decimals")
    if (
        mask.ndim != 2
        or xyz.shape != (*mask.shape, 3)
        or xyz.dtype.kind != "f"
        or xyz.itemsize > 8
    ):
        raise ValueError("Expected a floating point XYZ grid")
    if not (0 < row < mask.shape[0] - 1 and 0 < col < mask.shape[1] - 1):
        raise ValueError("Need an interior vertex")
    sl = np.s_[row - 1 : row + 2, col - 1 : col + 2]
    if not mask[sl].all() or not np.isfinite(xyz[sl]).all():
        raise ValueError("Incomplete stencil")
    if mobile is not None and mobility(mask, mobile)[sl].any():
        raise ValueError("Require a fixed stencil")
    e = int(e)
    patterns = []
    for i in range(16):
        ids = link(i)
        points = xyz[sl].reshape(-1, 3)[[4, *ids]]
        item = {"id": i, "degree": len(ids)}
        if certify(points, e, D, "deficit") or certify(points, e, D, "excess"):
            item.update(excluded=True, method="independent_angles")
        else:
            total = angle_sum(points, e, bins)
            item.update(
                excluded=total < CIRCLE_LO,
                method="shared_rays",
                angle_upper_scaled=total,
            )
        patterns.append(item)
    return {
        "center_rc": [row, col],
        "tested_error": str(Fraction(e, D)),
        "patterns": patterns,
        "excluded": all(p["excluded"] for p in patterns),
        "pins_checked": mobile is not None,
        "bins": bins,
        "angle_scale": S,
        "circle_lower_scaled": CIRCLE_LO,
    }


def moving(points, radius, max_depth=9, error=Fraction(1, 100)):
    """Test independent Euclidean displacements in all directions.

    The sum of source angles cannot decrease when a corner ray is inserted,
    by the spherical triangle inequality. Thus the eight-ray link bounds
    every diagonal choice. The chart angle bound f(t)=2 atan(K tan(t/2))
    from fan_bound.py is increasing and concave on [0,pi]. Pad the angle
    list with zeros up to eight. By Jensen, for a total source angle A we
    need 8 f(A/8) >= 2 pi, i.e. A/2 >= 8 atan((sqrt(2)-1)/K).
    """
    if radius <= 0 or max_depth < 0 or np.shape(points) != (9, 3):
        raise ValueError("Require a positive radius and nine points")
    error = Fraction(error)
    if not 0 < error < 1:
        raise ValueError("Invalid error")
    k = (1 + error) / (1 - error)
    # Bound 8 atan((sqrt(2)-1)/K) from below. Its value is in (0, pi).
    qa = (1 << 100) * k.numerator
    qb = (isqrt(2 << 200) - (1 << 100)) * k.denominator
    for _ in range(3):
        qa, qb = qa * qa - qb * qb, 2 * qa * qb
    xyz, unit = exact_points(points)
    common = lcm(unit, radius.denominator) * (2**max_depth)
    r = int(radius * common)
    base = [
        tuple((x - y) * (common // unit) for x, y in zip(xyz[j], xyz[4])) for j in ORDER
    ]

    def excluded(center, h):
        # Moving the center within the cube and each endpoint within a ball
        # changes a ray by at most R = r + sqrt(3) h, hence its direction by
        # at most asin(R / length). Count each ray twice in the angle sum.
        rad = r + isqrt(3 * h * h) + 1
        rays = [tuple(x - y for x, y in zip(z, center)) for z in base]
        norms = [dot(z, z) for z in rays]
        if min(norms) <= rad * rad:
            return False
        angles = []
        for i, v in enumerate(rays):
            p = dot(v, rays[i - 1])
            n = norms[i] * norms[i - 1]
            if n <= p * p:
                return False
            angles.append((isqrt(n - p * p), isqrt(n) + 1 - p))
        angles.extend((isqrt(n - rad * rad), rad) for n in norms)
        # Outward half-angles. Check every partial sum stays below pi.
        a, b = 1, 0
        for x, y in angles:
            a, b = a * x - b * y, a * y + b * x
            if b <= 0:
                return False
        return a * qb - b * qa > 0

    stack = [((0, 0, 0), r, 0)]
    checked = outside = terminal = 0
    while stack:
        c, h, d = stack.pop()
        checked += 1
        if sum(max(abs(t) - h, 0) ** 2 for t in c) > r * r:
            outside += 1
        elif excluded(c, h):
            terminal += 1
        elif d >= max_depth:
            return {"excluded": False, "radius_um": str(radius), "checked": checked}
        else:
            hh = h // 2
            for signs in product((-1, 1), repeat=3):
                stack.append((tuple(t + hh * z for t, z in zip(c, signs)), hh, d + 1))
    return {
        "excluded": True,
        "radius_um": str(radius),
        "checked": checked,
        "outside": outside,
        "terminal": terminal,
        "tested_error": str(error),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sheet", type=Path)
    p.add_argument("row", type=int)
    p.add_argument("col", type=int)
    p.add_argument(
        "--mobile", type=Path, help="Zero at fixed points, full grid or mask order"
    )
    p.add_argument("--bins", type=int, default=195)
    p.add_argument("--error", type=Fraction, default=Fraction(1, 100))
    p.add_argument("--radius-um", type=Fraction)
    p.add_argument(
        "--count",
        action="store_true",
        help="Also count disjoint pinned stencils at 1% (requires --mobile)",
    )
    opt = p.parse_args()
    paths = [opt.sheet / "xyz.npy", opt.sheet / "mask.npy"]
    xyz = np.load(paths[0])
    mask = np.load(paths[1]).astype(bool)
    mobile = None
    if opt.mobile:
        paths.append(opt.mobile)
        mobile = np.load(opt.mobile)
    y, x = opt.row, opt.col
    report = certificate(xyz, mask, y, x, mobile, opt.error, opt.bins)
    if opt.radius_um:
        report["motion"] = moving(
            xyz[y - 1 : y + 2, x - 1 : x + 2].reshape(-1, 3), opt.radius_um
        )
    if opt.count:
        if mobile is None:
            p.error("--count requires --mobile")
        report["disjoint"] = disjoint(xyz, mask, mobile)
    report["sha256"] = {}
    for path in paths:
        with path.open("rb") as fp:
            report["sha256"][path.name] = file_digest(fp, "sha256").hexdigest()
    print(json.dumps(report, indent=2))
