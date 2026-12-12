"""Bounded read-only statistics of stored winding fields."""

from __future__ import annotations

import stat
from pathlib import Path

import numpy as np

RANGE_BYTES = 2 << 30


def _finite(lo, hi, values):
    finite = values[np.isfinite(values)]
    if not finite.size:
        return lo, hi
    return (
        float(finite.min()) if lo is None else min(lo, float(finite.min())),
        float(finite.max()) if hi is None else max(hi, float(finite.max())),
    )


def _npy_range(path: Path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("not a regular file")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    rows = max(1, (64 << 20) // max(1, array[0].nbytes))
    lo = hi = None
    for start in range(0, array.shape[0], rows):
        lo, hi = _finite(lo, hi, np.asarray(array[start : start + rows], dtype="float64"))
    return lo, hi


def _chunks_range(path: Path):
    files = sorted(path.parent.glob("*.npz"))
    if not files or len(files) > 4096:
        raise ValueError("not a chunked field")
    lo = hi = None
    total = 0
    for file in files:
        info = file.lstat()
        total += info.st_size
        if not stat.S_ISREG(info.st_mode) or total > RANGE_BYTES:
            raise ValueError("chunk exceeds the range scan budget")
        with np.load(file, allow_pickle=False) as chunk:
            if "delta" not in chunk or "offset" not in chunk:
                raise ValueError("not a field chunk")
            lo, hi = _finite(lo, hi, np.asarray(chunk["delta"], dtype="float64") + float(chunk["offset"]))
    return lo, hi


def field_range(kind: str, path: str) -> list:
    """Finite phi min/max of an ``npy`` field or a chunked ``npz`` checkpoint; [None, None] if none."""
    if kind not in ("npy", "chunks"):
        raise ValueError("Field range needs a stored npy or chunked field.")
    lo, hi = (_npy_range if kind == "npy" else _chunks_range)(Path(path))
    return [lo, hi]
