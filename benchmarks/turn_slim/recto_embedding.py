"""Check orientation and rule out positive-area overlap of triangle images.

All inputs denote stored binary64 positions after addition of the UV shift.
For a point away from edges, the sum of signed triangle winding numbers is
the number of covering faces if every triangle has positive orientation.
Interior directed edges cancel pairwise. Sweep the remaining boundary
segments by x. In each open slab between successive endpoint abscissae,
all nonvertical segments span the slab. Order at both ends proves order
throughout (the height functions are affine). The signed crossing count
from y=-infinity must stay at zero or one. No overlap of positive area can
hide on the finitely many excluded vertical lines. This check permits edge
or point contacts and does not prove 3D injectivity or bound metric error.
"""

import argparse
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
from recto_preservation import digest


def positive(uv, faces):
    # For |x|,|y| <= C = 2**k, each correctly rounded binary64 subtraction
    # has absolute error <= 4 eps C, each product of differences deviates
    # by <= 32 eps C², and the determinant by <= 128 eps C². Here C>=1,
    # so the bounds also cover subnormal differences. Fall back to exact
    # dyadic arithmetic whenever this filter cannot decide the sign.
    k = math.frexp(max(1.0, float(abs(uv).max())))[1]
    if k > 480:
        raise ValueError("UV out of supported range")
    error = math.ldexp(128 * np.finfo(float).eps, 2 * k)
    exact = 0
    for i in range(0, len(faces), 65536):
        t = faces[i : i + 65536]
        a, b, c = uv[t].transpose(1, 0, 2)
        x, y = b - a, c - a
        det = x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
        if (det < -error).any():
            raise ValueError("Negative face")
        for j in np.flatnonzero(det <= error):
            (x1, y1), (x2, y2), (x3, y3) = [
                [Fraction(float(z)) for z in p] for p in uv[t[j]]
            ]
            if (x2 - x1) * (y3 - y1) <= (x3 - x1) * (y2 - y1):
                raise ValueError("Inverted or degenerate face")
            exact += 1
    return exact


def boundary(faces):
    # 32 bits for the smaller address, 31 for the larger, one orientation bit.
    edges = np.empty(len(faces) * 3, np.uint64)
    for i in range(3):
        a, b = faces[:, i], faces[:, (i + 1) % 3]
        edges[i::3] = (
            (np.minimum(a, b).astype(np.uint64) << 32)
            + (np.maximum(a, b).astype(np.uint64) << 1)
            + (a > b)
        )
    edges.sort()
    pair = (edges[1:] >> 1) == (edges[:-1] >> 1)
    if (pair[1:] & pair[:-1]).any() or (edges[1:] == edges[:-1]).any():
        raise ValueError("Repeated or inconsistent edge")
    left = edges[~(np.r_[pair, False] | np.r_[False, pair])]
    small, large = left >> 32, (left >> 1) & 0x7FFFFFFF
    return np.column_stack(
        [np.where(left & 1, large, small), np.where(left & 1, small, large)]
    )


def sweep(uv, edges):
    # Scale all boundary dyadics to integers in the same exact lattice.
    points = {
        int(i): [float(z).as_integer_ratio() for z in uv[i]] for i in np.unique(edges)
    }
    denominator = max(q for p in points.values() for _, q in p)
    xy = {i: tuple(a * (denominator // b) for a, b in p) for i, p in points.items()}
    events = {}
    for i, (a, b) in enumerate(edges.tolist()):
        (x, y), (u, v) = xy[a], xy[b]
        if x == u:
            continue
        sign = 1 if x < u else -1
        if sign == -1:
            x, y, u, v = u, v, x, y
        # Numerator of y(X) is (v-y) X + yu - xv.
        events.setdefault(x, []).append((i, (v - y, y * u - x * v, u - x, sign)))
        events.setdefault(u, []).append((i, None))
    active = {}
    keys = sorted(events)
    if len(keys) < 2:
        raise ValueError("No open UV slab")
    for left, right in itertools.pairwise(keys):
        for i, line in events[left]:
            if line is None:
                del active[i]
            else:
                active[i] = line
        ordered = sorted(
            active.values(),
            key=lambda line: Fraction(line[0] * (left + right) + 2 * line[1], line[2]),
        )
        count = 0
        last = None
        for slope, bias, d, sign in ordered:
            low = slope * left + bias
            high = slope * right + bias
            if last is not None:
                a, b, c = last
                if (
                    low * c < a * d
                    or high * c < b * d
                    or (low * c == a * d and high * c == b * d)
                ):
                    raise ValueError("Crossing or coincident boundary")
            count += sign
            if count not in (0, 1):
                raise ValueError("Non-unit UV winding")
            last = low, high, d
        if count:
            raise ValueError("Open boundary")
    return len(keys) - 1


def verify(uv, faces):
    uv = np.asarray(uv, dtype=np.float64)
    if (
        uv.ndim != 2
        or uv.shape[1] != 2
        or not len(uv)
        or len(uv) >= 2**31
        or not np.isfinite(uv).all()
        or faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype.kind not in "iu"
        or not len(faces)
        or faces.min() < 0
        or faces.max() >= len(uv)
    ):
        raise ValueError("Invalid UV or faces")
    exact = positive(uv, faces)
    edges = boundary(faces)
    slabs = sweep(uv, edges)
    return {
        "vertices": len(uv),
        "positive_faces": len(faces),
        "exact_orientation_fallbacks": exact,
        "boundary_edges": len(edges),
        "slabs": slabs,
        "positive_area_overlap": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("uv", "tri", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--shift", type=Path, help="Add columns 1 and 2 of a signed update NPY"
    )
    args = p.parse_args()
    uv = np.memmap(args.uv, dtype="<f8", mode="r").reshape(-1, 2)
    tri = np.memmap(args.tri, dtype="<i4", mode="r").reshape(-1, 3)
    files = {"uv": args.uv, "tri": args.tri}
    if args.shift:
        update = np.load(args.shift, mmap_mode="r")
        if update.shape != (len(uv), 3) or update.dtype.kind != "f":
            raise ValueError("Expected one signed update triple per vertex")
        uv = uv + update[:, 1:]
        files["shift"] = args.shift
    report = verify(uv, tri)
    report["sha256"] = {k: digest(f) for k, f in files.items()}
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
