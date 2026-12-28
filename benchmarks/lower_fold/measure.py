"""Measure masked XYZ-to-UV triangles, coverage and cut edges.

Lengths are in CT voxels. One UV pixel has unit target length.
Cells own both NE-SW triangles if all four corners are valid. A change
of chart label cuts an internal edge. Rigid chart placement afterwards
preserves this metric. The audit does not check packing or global overlap.
The first call builds a temporary C++20 library on Linux.
"""

import ctypes as ct
import math
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

_SIDE = 512
_SPLIT = 2_000_001
_BINS = _SPLIT + 1023 * 4096


@cache
def _library() -> ct.CDLL:
    src = Path(__file__).resolve().with_name("measure.cpp")
    with tempfile.TemporaryDirectory(prefix="fold-measure-") as temp:
        binary = Path(temp) / "measure.so"
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++20",
                "-shared",
                "-fPIC",
                "-ffp-contract=off",
                "-fno-math-errno",
                str(src),
                "-o",
                str(binary),
            ],
            check=True,
        )
        lib = ct.CDLL(str(binary))
    lib.measure_tile.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 7
    lib.measure_tile.restype = ct.c_int
    return lib


def _interval(index: int) -> tuple[float, float]:
    if index < _SPLIT:
        return index * 0.0001, 0.0000501
    # Decode an IEEE 754 binary64 interval. Round the center to the nearest
    # representable value. Its width is at most 1/4096 of its lower edge.
    exp, part = divmod(index - _SPLIT, 4096)
    width = math.ldexp(1.0, exp - 11)
    return (4096 + part + 0.5) * width * 100, width * 50


def _quantile(hist: np.ndarray, n: int, q: int) -> tuple[float, float]:
    rank, rem = divmod((n - 1) * q, 100)
    i, j = np.searchsorted(hist, np.array([rank + 1, min(n, rank + 2)], dtype="u8"))
    a, da = _interval(int(i))
    b, db = _interval(int(j))
    return (a * (100 - rem) + b * rem) / 100, (da * (100 - rem) + db * rem) / 100


def _validate(
    xyz: np.ndarray, mask: np.ndarray, uv: np.ndarray | None, label: np.ndarray | None
) -> None:
    if mask.ndim != 2 or min(mask.shape) < 2 or mask.dtype.kind not in "bui":
        raise ValueError("Expected a two-dimensional integer or boolean mask")
    if xyz.shape != (*mask.shape, 3) or xyz.dtype.kind not in "fiu":
        raise ValueError("Expected XYZ at each grid point")
    if uv is not None and (uv.shape != (*mask.shape, 2) or uv.dtype.kind not in "fiu"):
        raise ValueError("Expected UV at each grid point")
    if label is not None and (
        label.shape != mask.shape or label.dtype.kind not in "iu"
    ):
        raise ValueError("Expected an integer chart label grid aligned with the mask")


def evaluate(
    xyz: np.ndarray,
    mask: np.ndarray,
    uv: np.ndarray | None = None,
    label: np.ndarray | None = None,
) -> dict[str, int | float]:
    """Evaluate the forward metric on every full cell of the input mask.

    xyz and uv have shapes (H,W,3) and (H,W,2). The default uv is (col,row).
    mask and label have shape (H,W). label[y,x] identifies the chart of
    the cell starting at (y,x). The last label row and column are ignored.
    All occupied cells require nonnegative chart IDs. None denotes one chart.
    Nonfinite coordinates or singular 3D faces on the support raise ValueError.
    A reflected or collapsed UV face is included and counted separately.
    *_pct means percentage. over_*_pct is the percentage of triangles above
    each threshold. Percentile bounds are absolute errors in percentage points.
    """
    _validate(xyz, mask, uv, label)
    height, width = mask.shape
    run = _library().measure_tile
    # A 512-cell block with a halo requires less than 14 MiB in double
    # precision. The histogram spans 48 MiB and is accumulated in place.
    hist = np.zeros(_BINS, "u8")
    counts = np.zeros(8, "u8")
    values = np.zeros(4, "f8")
    area = ss = peak = length = 0.0
    for r in range(0, height - 1, _SIDE):
        r0 = max(r - 1, 0)
        r1 = min(r + _SIDE, height - 1)
        for c in range(0, width - 1, _SIDE):
            c0 = max(c - 1, 0)
            c1 = min(c + _SIDE, width - 1)
            s = np.s_[r0 : r1 + 1, c0 : c1 + 2]
            active = np.ascontiguousarray(mask[s] != 0, dtype="u1")
            if not active.any():
                continue
            x = np.require(xyz[s], dtype="f8", requirements=["C", "A"])
            u = (
                None
                if uv is None
                else np.require(uv[s], dtype="f8", requirements=["C", "A"])
            )
            labels = (
                None
                if label is None
                else np.require(label[s], dtype="i8", requirements=["C", "A"])
            )
            rc = run(
                active.shape[1],
                r - r0,
                r1 - r0,
                c - c0,
                c1 - c0,
                x.ctypes.data,
                active.ctypes.data,
                None if u is None else u.ctypes.data,
                None if labels is None else labels.ctypes.data,
                hist.ctypes.data,
                counts.ctypes.data,
                values.ctypes.data,
            )
            if rc == 1:
                raise ValueError(f"Missing chart ID in block {r},{c}")
            if rc or not np.isfinite(values).all():
                raise ValueError(f"Nonfinite metric or singular XYZ in block {r},{c}")
            area += float(values[0])
            ss += float(values[1])
            peak = max(peak, float(values[2]))
            length += float(values[3])
    cells, covered, cuts, flips, collapsed, n1, n10, n20 = map(int, counts)
    if not cells:
        raise ValueError("Mask contains no complete cells")
    n = 2 * cells
    np.cumsum(hist, out=hist)
    if int(hist[-1]) != n:
        raise AssertionError("Triangle count mismatch")
    valid = int(np.count_nonzero(mask))
    result = {
        "triangles": n,
        "cells": cells,
        "valid_vertices": valid,
        "covered_vertices": covered,
        "uncovered_vertices": valid - covered,
        "coverage_pct": 100 * covered / valid,
        "area_vox2": area,
        "flips": flips,
        "collapsed_uv": collapsed,
        "cut_edges": cuts,
        "cut_length_vox": length,
        "rms_pct": 100 * math.sqrt(ss / n),
        "max_pct": 100 * peak,
        "over_1_pct": 100 * n1 / n,
        "over_10_pct": 100 * n10 / n,
        "over_20_pct": 100 * n20 / n,
        "over_1_count": n1,
        "over_10_count": n10,
        "over_20_count": n20,
    }
    for q in [50, 95]:
        result[f"p{q}_pct"], result[f"p{q}_bound_pct"] = _quantile(hist, n, q)
    return result
