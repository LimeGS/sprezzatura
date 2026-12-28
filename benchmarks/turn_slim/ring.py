"""Bounds on the optimal maximum principal-stretch error of ONE isolated fan.
Inputs are fan_bound.py JSON receipts for angle-deficit centers. Run
python ring.py inputs/*.json > brackets.json
with NumPy and SciPy. The verifier never needs SciPy, only the search does.

For adjacent unit input rays with dot c and output lengths r,s, let
t = r*s*cos(beta) be their output dot product. The squared stretch bounds
are equivalent to L² G <= G' <= H² G in the positive semidefinite order.
Taking two determinants implies

t >= max(L²*c - sqrt((r²-L²)*(s²-L²)),
         H²*c - sqrt((H²-r²)*(H²-s²))).

A partition of [L,H] covers all possible common lengths of the shared edges.
Outward interval bounds on beta for every adjacent pair of bins also use
the angular envelope from fan_bound.py. A max-plus product maximizes their
sum over every cyclic bin assignment. If even this sum is < 2*pi, no valid
continuous, injective piecewise affine chart on these triangles can attain e.

For the upper bound, certify an explicit chart by two 2x2 PSD tests per
triangle plus strict positive determinants and exactly one circuit about
the center. This proves local feasibility on the isolated fan only.
All proof decisions use integer arithmetic, except checked int64 sums.
The floating-point searches merely propose certificates.
"""

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

S = 10**14
D = 10**8


def ceildiv(n, d):
    return -(-n // d)


def angle(x):
    """Upper bound on S*acos(x/S). Inputs above S denote empty cells."""
    if x <= -S:
        return 314160 * S // 100000
    if x >= S:
        return 0
    t = math.isqrt((S - x) * S * S // (S + x)) + 1
    # Three applications of the increasing tangent half-angle formula.
    for _ in range(3):
        t = ceildiv(t * S, S + math.isqrt(S * S + t * t))
    if t > S:
        raise ArithmeticError("Taylor argument too large")
    # The first seven terms give an upper bound for arctan on [0,1].
    return 16 * sum(
        ceildiv((-1) ** j * t ** (2 * j + 1), (2 * j + 1) * S ** (2 * j))
        for j in range(7)
    )


def exact_points(p):
    pairs = [[float(x).as_integer_ratio() for x in row] for row in p]
    scale = max(d for row in pairs for _, d in row)
    return [[n * (scale // d) for n, d in row] for row in pairs], scale


def rays(w):
    p, scale = exact_points(w["xyz"])
    if len(p) < 4 or len(p) > 1000 or w["sense"] != "deficit":
        raise ValueError("Requires a degree 3..999 deficit fan")
    return [[v - t for v, t in zip(row, p[0])] for row in p[1:]], scale


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def partition(e, n):
    L, H = D - e, D + e
    return [L * S] + [int(S * L * (H / L) ** (i / n)) for i in range(1, n)] + [H * S]


def upper_angle_sum(w, e, q):
    R, _ = rays(w)
    L, H = D - e, D + e
    if not (
        0 < e < D
        and q[0] == L * S
        and q[-1] == H * S
        and all(a < b for a, b in itertools.pairwise(q))
        and all(type(x) is int for x in q)
    ):
        raise ValueError("Invalid interval cover")
    X = [
        (
            a,
            b,
            math.isqrt(b * b - (L * S) ** 2) + 1,
            math.isqrt((H * S) ** 2 - a * a) + 1,
        )
        for a, b in itertools.pairwise(q)
    ]
    dp = None
    for u, v in zip(R, R[1:] + R[:1]):
        p = dot(u, v)
        r2 = dot(u, u) * dot(v, v)
        if r2 <= p * p:
            raise ValueError("Degenerate source triangle")
        ca = p * S * S // (math.isqrt(r2 * S * S) + int(p >= 0))
        ca_hi = ceildiv(p * S * S, math.isqrt(r2 * S * S) + int(p < 0))
        t = H * H * (S - ca)
        s = L * L * (S + ca)
        ceiling = (s - t) * S // (s + t)

        def bound(a, b, ca=ca, ca_hi=ca_hi, ceiling=ceiling):
            i, j, l, h = a
            x, y, z, w0 = b
            val = max(L * L * ca * S - l * z, H * H * ca * S - h * w0)
            if val > min(L * L * ca_hi * S + l * z, H * H * ca_hi * S + h * w0):
                return -4 * S * len(R)
            lower = val * S // (i * x if val < 0 else j * y)
            return angle(max(lower, ceiling))

        U = np.array([[bound(a, b) for a in X] for b in X], dtype=np.int64)
        if U.min() < -4 * S * len(R) or U.max() > 4 * S or len(R) ** 2 * 4 * S >= 2**63:
            raise ArithmeticError("Unsafe integer range")
        dp = U if dp is None else np.max(dp[:, :, None] + U[None, :, :], axis=1)
    return int(np.diag(dp).max())


def check_uv(w, uv, e):
    R, rscale = rays(w)
    P, pscale = exact_points(uv)
    if len(P) != len(R) or any(len(x) != 2 for x in P) or not 0 < e < D:
        return False
    count = 0
    for u, v, a, b in zip(R, R[1:] + R[:1], P, P[1:] + P[:1]):
        if a[0] * b[1] <= a[1] * b[0]:
            return False
        count += a[1] <= 0 < b[1]
        G = (dot(u, u), dot(u, v), dot(v, v))
        M = (dot(a, a), dot(a, b), dot(b, b))
        for sign in (-1, 1):
            i, j, k = [
                sign * ((D + sign * e) ** 2 * g * pscale**2 - D**2 * m * rscale**2)
                for g, m in zip(G, M)
            ]
            if min(i, k) < 0 or i * k < j * j:
                return False
    return count == 1


def make_uv(w, e):
    from scipy.optimize import minimize

    X = np.array(w["xyz"])
    R = X[1:] - X[0]
    lengths = np.linalg.norm(R, axis=1)
    n = len(lengths)
    A = R / lengths[:, None]
    B = np.roll(A, -1, axis=0)
    ca = np.sum(A * B, axis=1)
    sa = np.linalg.norm(np.cross(A, B), axis=1)
    th = np.arctan2(sa, ca)
    beta = 2 * np.arctan((1 + e) / (1 - e) * np.tan(th / 2))
    beta *= 2 * np.pi / beta.sum()

    def limits(x):
        r = x[:n]
        s = np.roll(r, -1)
        b = x[n:-1]
        t = (s * np.cos(b) - r * ca) / sa
        z = s * np.sin(b) / sa
        hi = 0.5 * (np.hypot(r + z, t) + np.hypot(r - z, t))
        lo = r * z / hi
        return np.r_[lo - 1 + x[-1], 1 + x[-1] - hi]

    def closure(x):
        return x[n:-1].sum() - 2 * np.pi

    bounds = [(1e-6, 2.0)] * n + [(1e-7, np.pi - 1e-7)] * n + [(e, 1.0)]
    x0 = np.r_[np.ones(n) * (1 - e), beta, e]
    fit = minimize(
        lambda x: x[-1],
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": closure}, {"type": "ineq", "fun": limits}],
        options={"ftol": 1e-11, "maxiter": 500},
    )
    angles = np.r_[0, np.cumsum(fit.x[n:-2])]
    uv = (
        np.c_[np.cos(angles), np.sin(angles)] * (lengths * fit.x[:n])[:, None]
    ).tolist()
    lo, hi = 0, D - 1
    if not check_uv(w, uv, hi):
        raise ArithmeticError("Unusable candidate")
    while hi > lo + 1:
        mid = (lo + hi) // 2
        if check_uv(w, uv, mid):
            hi = mid
        else:
            lo = mid
    return uv, hi


def estimate(w, e, n):
    P = np.array(w["xyz"])
    R = P[1:] - P[0]
    R /= np.linalg.norm(R, axis=1)[:, None]
    C = (R * np.roll(R, -1, axis=0)).sum(1)
    k = (1 + e) / (1 - e)
    q = np.geomspace(1, k, n + 1)
    x, y = q[:-1], q[1:]
    A, B = np.sqrt(y**2 - 1), np.sqrt(k * k - x**2)
    I, J = np.outer(x, x), np.outer(y, y)
    low = np.maximum(
        C[:, None, None] - np.outer(A, A), k * k * C[:, None, None] - np.outer(B, B)
    )
    high = np.minimum(
        C[:, None, None] + np.outer(A, A), k * k * C[:, None, None] + np.outer(B, B)
    )
    ang = np.minimum(
        2 * np.arctan(k * np.sqrt((1 - C) / (1 + C)))[:, None, None],
        np.arccos(np.clip(np.minimum(low / I, low / J), -1, 1)),
    )
    ang[low > high] = -4 * len(C)
    F = ang[0]
    for g in ang[1:]:
        F = (F[:, :, None] + g[None, :, :]).max(1)
    return np.diag(F).max() - 2 * np.pi


def solve(path, n):
    start = time.monotonic()
    obj = json.loads(path.read_text())
    w = obj["witness"]
    uv, upper = make_uv(w, obj["lower_bound"])
    lo, hi = max(1, int(obj["lower_bound"] * D) - 10), upper
    while hi > lo + 1:
        x = (lo + hi) // 2
        if estimate(w, x / D, n) < -1e-5:
            lo = x
        else:
            hi = x
    q = partition(lo, n)
    total = upper_angle_sum(w, lo, q)
    if not total < 628318 * S // 100000 or not lo < upper:
        raise ArithmeticError("Lower proof failed")
    result = {
        "source": path.name,
        "center": w["center"],
        "denominator": D,
        "lower_exclusive": lo,
        "upper_inclusive": upper,
        "angle_sum_upper_scaled": total,
        "angle_scale": S,
        "partition_scaled": q,
        "uv_rays": uv,
        "seconds": time.monotonic() - start,
    }
    return result


def verify(root, result):
    w = json.loads((root / result["source"]).read_text())["witness"]
    lo, hi = result["lower_exclusive"], result["upper_inclusive"]
    total = upper_angle_sum(w, lo, result["partition_scaled"])
    if not (
        type(lo) is int
        and type(hi) is int
        and lo < hi
        and result["denominator"] == D
        and result["angle_scale"] == S
        and total == result["angle_sum_upper_scaled"]
        and total < 628318 * S // 100000
        and check_uv(w, result["uv_rays"], hi)
        and result["center"] == w["center"]
    ):
        raise ArithmeticError("Certificate failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--bins", type=int, default=128)
    p.add_argument(
        "--verify",
        type=Path,
        help="JSON file. Give the inputs directory as the sole path.",
    )
    args = p.parse_args()
    if args.verify:
        checked = json.loads(args.verify.read_text())
        for item in checked:
            verify(args.paths[0], item)
        print("Verified", len(checked), "local brackets")
    else:
        print(
            json.dumps(
                [solve(path, args.bins) for path in args.paths],
                indent=2,
                allow_nan=False,
            )
        )
