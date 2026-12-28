"""Euclidean distance to a triangle soup, including face interiors and edges."""

import ctypes as C
import functools
import subprocess
import tempfile
from pathlib import Path

import numpy as np


@functools.cache
def _kernel():
    src = Path(__file__).resolve().with_suffix(".cpp")
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "nearest.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-ffp-contract=off",
                "-std=c++20",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(so),
            ],
            check=True,
        )
        fn = C.CDLL(str(so)).nearest_faces
    ptr = C.c_void_p
    fn.argtypes = [ptr, ptr, C.c_int32, ptr, C.c_size_t, ptr, ptr]
    fn.restype = C.c_int
    return fn


def closest(p, t, queries):
    """Return distance and zero-based nearest triangle ID for each query."""
    points = np.require(p, dtype=np.float64, requirements=["C", "A"])
    faces = np.asarray(t)
    q = np.require(queries, dtype=np.float64, requirements=["C", "A"])
    if any(x.ndim != 2 or x.shape[1] != 3 for x in (points, faces, q)):
        raise ValueError("Expected arrays with three columns")
    if (
        not len(faces)
        or not len(points)
        or max(len(faces), len(points)) > np.iinfo(np.int32).max
    ):
        raise ValueError("Invalid triangle soup size")
    if faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(points):
        raise ValueError("Invalid face indices")
    if not np.isfinite(points).all() or not np.isfinite(q).all():
        raise ValueError("Nonfinite coordinates")
    f = np.require(faces, dtype=np.int32, requirements=["C", "A"])
    d = np.empty(len(q), np.float64)
    ids = np.empty(len(q), np.int32)
    if len(q):
        status = _kernel()(
            points.ctypes.data,
            f.ctypes.data,
            len(f),
            q.ctypes.data,
            len(q),
            d.ctypes.data,
            ids.ctypes.data,
        )
        if status:
            raise RuntimeError(f"Nearest surface search failed ({status})")
    return d, ids
