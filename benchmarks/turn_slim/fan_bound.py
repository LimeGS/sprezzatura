"""Certify a lower bound on the maximum error in principal stretches.

Assume a continuous, locally injective piecewise affine chart of a fixed
triangle mesh. Each interior fan must have total chart angle 2 pi. On a face
whose two stretches lie in [1-e,1+e], the angular speed under the linear map
in principal axes is k/(cos²(x)+k² sin²(x)), with 1 <= k <= K=(1+e)/(1-e).
The integral over an arc of width theta is largest when centered on the
compressed axis and smallest on the expanded axis. Thus the image half-angle
tangent lies in [t/K,K*t], t=tan(theta/2). Failure to bracket 2 pi rules out e.

NumPy finds candidate fans. Integer arithmetic verifies one witness exactly
on binary input coordinates. Counts from the floating point screen are estimates.
A bound does not establish attainability or apply after moving points, changing
connectivity, cutting the fan or allowing overlap. All coordinates must use
the same physical length unit. Run with --help for the file formats.
"""

import argparse
import json
import math
from hashlib import file_digest
from pathlib import Path

import numpy as np


def certify(points, num, den, sense):
    """Prove a strict angle inequality at e=num/den. Center first, then ordered rays."""
    if not 0 <= num < den or sense not in ("deficit", "excess") or len(points) < 4:
        raise ValueError("Invalid fan or bound")
    # Convert all binary doubles to a common dyadic scale. No rounded subtraction.
    pairs = [[float(x).as_integer_ratio() for x in p] for p in points]
    scale = max(b for p in pairs for a, b in p)
    coords = [[a * (scale // b) for a, b in p] for p in pairs]
    rays = [[x - y for x, y in zip(p, coords[0])] for p in coords[1:]]
    large = sense == "deficit"
    re, im = 1, 0
    crossed = False
    for a, b in zip(rays, rays[1:] + rays[:1]):
        dot = sum(x * y for x, y in zip(a, b))
        norm2 = sum(x * x for x in a) * sum(x * x for x in b)
        cross2 = norm2 - dot * dot
        if cross2 <= 0:
            return False
        # t = (|a||b| - dot)/|a x b|. Round outward with integer square roots.
        hi = math.isqrt(norm2 << 320) + int(large)
        lo = math.isqrt(cross2 << 320) + int(not large)
        n = (hi - (dot << 160)) * (den + num if large else den - num)
        d = lo * (den - num if large else den + num)
        # The argument of d+i*n is the bounded half-angle. All increments lie
        # in [0,pi/2). Positive imaginary parts at EVERY step imply a sum < pi.
        # Any strictly negative one proves a sum > pi, including multi-turn sums.
        re, im = re * d - im * n, im * d + re * n
        if large and im <= 0:
            return False
        crossed |= im < 0
    return large or crossed


def cycles(tri, corners):
    """A simple, oriented link cycle certifies an interior disk."""
    m, d = corners.shape
    faces, j = np.divmod(corners, 3)
    a = tri[faces, (j + 1) % 3]
    b = tri[faces, (j + 2) % 3]
    seen = np.zeros_like(a, dtype=bool)
    rows = np.arange(m)
    current = a[:, 0]
    ring = np.empty_like(a)
    for step in range(d):
        ring[:, step] = current
        link = (a == current[:, None]).argmax(axis=1)
        seen[rows, link] |= a[rows, link] == current
        current = b[rows, link]
    return ring, seen.all(axis=1) & (current == ring[:, 0])


def audit(xyz, tri, interior=False, certify_count=False):
    if xyz.ndim != 2 or xyz.shape[1] != 3 or tri.ndim != 2 or tri.shape[1] != 3:
        raise ValueError("Expected triples")
    if len(tri) and (tri.min() < 0 or tri.max() >= len(xyz)):
        raise ValueError("Invalid face index")
    degrees = np.bincount(tri.ravel(), minlength=len(xyz))
    if interior and len(tri):
        z = xyz[degrees > 0, 2]
        lo, hi = z.min(), z.max()
        pad = (hi - lo) * 0.1
        lo, hi = lo + pad, hi - pad
        cot = 1 / math.tan(math.radians(20))
    order = np.argsort(tri.ravel(), kind="stable")
    offset = np.cumsum(degrees) - degrees
    closed = over = proved = 0
    best = 0.0
    witness = None
    for degree in np.unique(degrees[degrees >= 3]):
        ids = np.flatnonzero(degrees == degree)
        block = max(1, 150000 // degree)
        for i in range(0, len(ids), block):
            ids0 = ids[i : i + block]
            ring, valid = cycles(tri, order[offset[ids0, None] + np.arange(degree)])
            a = xyz[ring] - xyz[ids0, None, :]
            b = np.roll(a, -1, axis=1)
            dot = np.einsum("ijk,ijk->ij", a, b)
            cross = np.linalg.norm(np.cross(a, b), axis=2)
            valid &= ((cross > 0) & np.isfinite(cross) & np.isfinite(dot)).all(axis=1)
            if interior:
                # Include a fan only if every incident triangle passes the
                # shape and axial checks. A cotangent uses the same cross
                # magnitude at all three corners.
                za = xyz[ring, 2]
                zc = xyz[ids0, 2]
                valid &= ((lo <= za) & (za <= hi)).all(axis=1)
                valid &= (lo <= zc) & (zc <= hi)
                aa = np.einsum("ijk,ijk->ij", a, a)
                bb = np.roll(aa, -1, axis=1)
                valid &= (np.maximum(dot, np.maximum(aa, bb) - dot) <= cot * cross).all(
                    axis=1
                )
            if not np.any(valid):
                continue
            ids0, ring = ids0[valid], ring[valid]
            closed += len(ids0)
            t = np.tan(0.5 * np.arctan2(cross[valid], dot[valid]))
            k = 101 / 99
            deficit = np.arctan(t * k).sum(1) < np.pi
            excess = np.arctan(t / k).sum(1) > np.pi
            hits = np.flatnonzero(deficit | excess)
            over += len(hits)
            if certify_count:
                for index in hits:
                    points = xyz[[ids0[index], *ring[index]]]
                    sense = "deficit" if deficit[index] else "excess"
                    proved += int(certify(points, 1, 100, sense))
            # Search only fans that can improve on the current witness.
            for sense in ("deficit", "excess"):
                low, high = best, 1.0
                ix = np.arange(len(t))
                for iteration in range(42):
                    e = low if iteration == 0 else (low + high) * 0.5
                    k = (1 + e) / (1 - e)
                    arg = np.arctan(t[ix] * (k if sense == "deficit" else 1 / k)).sum(1)
                    hit = (arg < np.pi) if sense == "deficit" else (arg > np.pi)
                    if hit.any():
                        low = e
                        ix = ix[hit]
                    elif iteration == 0:
                        break
                    else:
                        high = e
                if low > best:
                    best = low
                    r = ix[0]
                    witness = (int(ids0[r]), ring[r].tolist(), sense)
    result = {
        "interior_only": interior,
        "vertices": len(xyz),
        "faces": len(tri),
        "closed_fans": closed,
        "screen_over_1pct": over,
        "lower_bound": 0.0,
        "witness": None,
    }
    if certify_count:
        result["proved_over_1pct_at_least"] = proved
        # An edge cut can open a fan at either endpoint. If every triangle
        # stays intact and dimensions stay fixed, every obstructed center
        # requires an incident cut. This lower bound need not be sufficient.
        result["required_cut_edges_at_least"] = (proved + 1) // 2
    den = 10**11
    num = math.floor(best * den) - 1
    if witness and num > 0:
        center, neighbors, sense = witness
        points = xyz[[center] + neighbors]
        if not certify(points, num, den, sense):
            raise ArithmeticError(
                "The floating point candidate failed exact verification"
            )
        result.update(
            lower_bound=num / den,
            witness={
                "center": center,
                "neighbors": neighbors,
                "xyz": points.tolist(),
                "sense": sense,
                "numerator": num,
                "denominator": den,
            },
        )
    return result


def grid(xyz, mask):
    if xyz.shape != (*mask.shape, 3) or mask.ndim != 2:
        raise ValueError("Incompatible grid dimensions")
    h, w = mask.shape
    ok = mask[:-1, :-1] & mask[1:, 1:] & mask[1:, :-1] & mask[:-1, 1:]
    r, c = np.nonzero(ok)
    t = (r * w + c)[:, None]
    return xyz.reshape(h * w, 3), np.vstack([t + [0, 1, w], t + [1 + w, w, 1]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="Directory with xyz.npy and mask.npy, or raw little-endian float64 XYZ triples",
    )
    parser.add_argument(
        "faces",
        type=Path,
        nargs="?",
        help="Raw little-endian int32 triangle triples, zero based. Omit for grids.",
    )
    parser.add_argument(
        "--interior",
        action="store_true",
        help="Sensitivity check. Include only fans inside the central 80 percent of the mesh Z range with all triangle angles >= 20 degrees.",
    )
    parser.add_argument(
        "--certify-count",
        action="store_true",
        help="Verify all screened violations at 1 percent using integers. This can take longer on noisy meshes.",
    )
    args = parser.parse_args()
    if args.faces:
        paths = (args.source, args.faces)
        x = np.memmap(paths[0], mode="r", dtype="<f8").reshape(-1, 3)
        f = np.memmap(paths[1], mode="r", dtype="<i4").reshape(-1, 3)
    else:
        paths = (args.source / "xyz.npy", args.source / "mask.npy")
        x, f = grid(
            np.load(paths[0]).astype(np.float64, copy=False),
            np.load(paths[1]).astype(bool),
        )
    result = audit(x, f, args.interior, args.certify_count)
    if not args.faces and result["witness"]:
        result["witness"]["row_column"] = list(
            divmod(
                result["witness"]["center"],
                int(np.load(paths[1], mmap_mode="r").shape[1]),
            )
        )
    result["sha256"] = {}
    for path in paths:
        with path.open("rb") as fp:
            result["sha256"][path.name] = file_digest(fp, "sha256").hexdigest()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
