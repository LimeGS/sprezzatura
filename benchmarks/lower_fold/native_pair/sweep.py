"""Check every chart by a boundary sweep independent of E21.
g++ -shared -fPIC -O3 -ffp-contract=off -std=c++20 sweep.cpp -o boundary.so
python sweep.py atlas.npz [audit.json]
"""

import ctypes as C
import json
import sys
from pathlib import Path

import numpy as np


def check(path):
    with np.load(path, allow_pickle=False) as z:
        s = np.ascontiguousarray(z["segments"], dtype="i4")
        offsets = np.ascontiguousarray(z["offsets"], dtype="i8")
        uv = np.ascontiguousarray(z["uv_um"], dtype="f8")
    return check_arrays(s, uv, offsets)


def check_arrays(segments, uv_um, offsets=None):
    s = np.ascontiguousarray(segments, dtype="i4")
    uv = np.ascontiguousarray(uv_um, dtype="f8")
    if offsets is None:
        offsets = np.r_[0, np.cumsum((s[:, 3].astype("i8") + 1) * 2)]
    else:
        offsets = np.ascontiguousarray(offsets, dtype="i8")
    fn = C.CDLL(str(Path(__file__).with_name("boundary.so"))).check
    fn.argtypes = [C.c_int, C.c_int64] + [C.c_void_p] * 4
    fn.restype = C.c_int
    if (
        s.ndim != 2
        or s.shape[1] != 4
        or uv.ndim != 2
        or uv.shape[1] != 2
        or offsets.shape != (len(s) + 1,)
    ):
        raise ValueError("invalid dimensions")
    if np.any(s[:, 3] <= 0) or not np.array_equal(
        offsets, np.r_[0, np.cumsum((s[:, 3].astype("i8") + 1) * 2)]
    ):
        raise ValueError("invalid chart offsets")
    data = np.zeros(5, dtype="i8")
    code = fn(len(s), len(uv), *(a.ctypes.data for a in [s, offsets, uv, data]))
    if code or int(data[0]) != 2 * int(s[:, 3].sum()):
        raise ValueError(f"UV check unresolved or failed, code {code}, chart {data[4]}")
    return {
        "charts": len(s),
        "positive_faces": int(data[0]),
        "boundary_edges": int(data[1]),
        "sweep_comparisons": int(data[2]),
        "nonadjacent_candidates": int(data[3]),
        "simple_boundaries": True,
        "positive_area_overlap_within_charts": False,
    }


if __name__ == "__main__":
    report = check(sys.argv[1])
    print(json.dumps(report))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(report, indent=2))
