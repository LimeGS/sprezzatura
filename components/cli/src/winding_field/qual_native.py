"""Optional CPU kernels for bounded Qual generation. Inputs are ZYX, paths are XYZ.

The structure tensor preparation and family support tests follow the pinned
Apache-2.0 generator. See THIRD_PARTY.md for the upstream revision and changes.
"""

from __future__ import annotations

import ctypes as C
from functools import cache
import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .bounded_qual import PagedField

    Field = PagedField | np.ndarray


_Load = C.CFUNCTYPE(C.c_void_p, C.c_int, C.c_int, C.c_int)
_GEOMETRY = ("centrality", "presence", "nx", "ny")
_MAX_PATH = 2 * 32768 + 1


class _Source(C.Structure):
    _fields_ = [("dense", C.c_void_p), ("load", _Load), ("chunk", C.c_int)]


def _shape(shape):
    if len(shape) != 3 or any(
        not isinstance(n, (int, np.integer)) or not 2 <= n <= 2**24 for n in shape
    ):
        raise ValueError("Qual fields require three axes of 2 to 2**24 samples")
    return (C.c_int * 3)(*map(int, shape))


def _index(values, shape, label):
    # ctypes silently zero-fills short arrays and wraps oversized integers.
    if len(values) != 3 or any(
        not isinstance(v, (int, np.integer)) or isinstance(v, bool) or not 0 <= int(v) < n
        for v, n in zip(values, shape)
    ):
        raise ValueError(f"invalid native Qual {label}")
    return (C.c_int * 3)(*map(int, values))


def _points(value):
    a = np.require(value, dtype=np.float32, requirements=["C", "A", "E"])
    if a.ndim != 2 or a.shape[1] != 3 or len(a) > _MAX_PATH or not np.isfinite(a).all():
        raise ValueError("bounded Qual curve must contain finite XYZ vertices")
    return a


class _Views:
    """Keep one borrowed tile alive per field and relay loader exceptions."""

    def __init__(self, fields: list[Field], *, geometry: bool = False, sampling: bool = False):
        self.shape = _shape(fields[0].shape)
        shape = tuple(self.shape)
        self.fields = fields
        self.sources = (_Source * len(fields))()
        self.errors = []

        def borrow(field, errors, chunk, dtype):
            # Capture the field rather than this view. A ctypes callback that
            # references its owner would keep the whole tile cache alive.
            tile = None

            @_Load
            def load(z, y, x):
                nonlocal tile
                try:
                    tile = None
                    origin = (z, y, x)
                    tile = field.tile(origin)
                    expected = tuple(min(chunk, n - v) for n, v in zip(shape, origin))
                    if (
                        not isinstance(tile, np.ndarray)
                        or tile.shape != expected
                        or tile.dtype != dtype
                        or not tile.flags.c_contiguous
                        or not tile.flags.aligned
                    ):
                        raise ValueError("invalid native Qual tile layout")
                    return tile.ctypes.data
                except BaseException as error:
                    errors.append(error)
                    return None

            return load

        for i, field in enumerate(fields):
            dtype = np.uint16 if geometry and i == 0 else np.uint8
            if sampling and field.dtype == np.float32:
                dtype = np.float32
            if field.shape != shape or field.dtype != dtype:
                raise ValueError("incompatible Qual field shape or dtype")
            if isinstance(field, np.ndarray):
                if not field.flags.c_contiguous or not field.flags.aligned:
                    raise ValueError("dense Qual fields must be contiguous and aligned")
                self.sources[i].dense = field.ctypes.data
            else:
                chunk = field.chunk
                if field._compiled is not None or type(chunk) is not int or not 1 <= chunk <= 2**24:
                    raise ValueError("native Qual needs fresh paged readers and bounded chunks")
                self.sources[i].chunk = chunk
                self.sources[i].load = borrow(field, self.errors, chunk, dtype)

    def run(self, kernel, *args):
        status = kernel(self.shape, self.sources, *args)
        if self.errors:
            raise self.errors[0]
        if status == 1:
            raise ValueError("invalid native Qual input")
        if status == 3:
            raise RuntimeError("Qual tracing capacity reached, refusing an artificial endpoint")
        if status == 4:
            raise MemoryError("insufficient workspace for native Qual")
        if status:
            raise RuntimeError(f"native Qual kernel failed with status {status}")


def tensor_axes(block: np.ndarray, inner: tuple[slice, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Match the upstream Gaussian and LAPACK implementation on a local window."""
    from scipy.ndimage import gaussian_filter

    support = (block[0].astype("u2") + block[1])[inner] >= 40
    horizontal = (block[1] > block[0])[inner]
    result = np.full((2, *support.shape), 128, "u1")
    for family in (0, 1):
        ids = np.flatnonzero(support & (horizontal == family))
        if not len(ids):
            continue
        grad = np.gradient(gaussian_filter(block[family].astype("f4") / 255, 0.9))
        tensor = np.empty((len(ids), 3, 3), "f4")
        for u in range(3):
            for v in range(u, 3):
                values = gaussian_filter(grad[u] * grad[v], 1.5)[inner].reshape(-1)[ids]
                tensor[:, u, v] = tensor[:, v, u] = values
        for start in range(0, len(ids), 250000):
            span = slice(start, start + 250000)
            xyz = np.linalg.eigh(tensor[span])[1][:, :, 0][:, ::-1]
            xyz *= np.where(xyz[:, 2:3] < 0, -1, 1)
            result.reshape(2, -1)[:, ids[span]] = np.rint(xyz[:, :2].T * 127 + 128).clip(1, 255)
    return result[0], result[1]


def _stamp(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@cache
def _identity(path: Path) -> tuple[tuple[int, ...], str]:
    # dlopen may keep using the first mapping even after a replacement.
    if not path.is_file():
        raise ValueError("WF_QUAL_LIBRARY must name a regular file")
    stamp = _stamp(path)
    with path.open("rb") as binary:
        return stamp, hashlib.file_digest(binary, "sha256").hexdigest()


class QualNative:
    """Compiled ridge, tracing, replay and spline kernels with explicit identity."""

    def __init__(self, path: Path):
        path = path.resolve(strict=True)
        stamp, self.sha256 = _identity(path)
        if _stamp(path) != stamp:
            raise RuntimeError("WF_QUAL_LIBRARY changed, restart the process")
        self.lib = C.CDLL(str(path))
        if _stamp(path) != stamp:
            raise RuntimeError("WF_QUAL_LIBRARY changed during load")
        if self.lib.wf_qual_abi() != 1:
            raise RuntimeError("incompatible native Qual ABI")
        p, i = C.c_void_p, C.c_int
        self.lib.wf_qual_ridges.argtypes = [p, p, p, p]
        self.lib.wf_qual_trace.argtypes = [p, p, p, i, p, p, p, p]
        self.lib.wf_qual_mark.argtypes = [p, p, p, p, p, p, p, i]
        self.lib.wf_qual_fit.argtypes = [p, p, p, i, p, i, p]
        self.lib.wf_qual_sample.argtypes = [p, p, i, p, i, p]

    def sample(self, field: Field, xyz: np.ndarray) -> np.ndarray:
        points = np.require(xyz, dtype=np.float64, requirements=["C", "A", "E"])
        if points.ndim != 2 or points.shape[1:] != (3,) or points.size >= 2**31:
            raise ValueError("bounded Qual validation requires XYZ points")
        out = np.empty(len(points), np.float32)
        _Views([field], sampling=True).run(
            self.lib.wf_qual_sample,
            field.dtype.itemsize,
            points.ctypes.data,
            len(points),
            out.ctypes.data,
        )
        return out

    def ridges(self, presence, nx, ny):
        cent = np.zeros(presence.shape, np.uint16)
        seeds = np.zeros(presence.shape, np.uint8)
        fields = _Views([cent, presence, nx, ny], geometry=True)
        fields.run(self.lib.wf_qual_ridges, cent.ctypes.data, seeds.ctypes.data)
        return cent, seeds

    def trace(self, seed, priority, fields, coverage):
        if len(coverage) != 3 or priority not in (1, 2):
            raise ValueError("invalid native Qual priority or coverage")
        views = _Views([*(fields[k] for k in _GEOMETRY), *coverage], geometry=True)
        seed = _index(seed, views.shape, "seed")
        points = np.empty((2 * _MAX_PATH, 3), "f4")
        tangents = np.empty_like(points)
        offsets = np.empty(_MAX_PATH, "i8")
        count = C.c_int()
        views.run(
            self.lib.wf_qual_trace,
            seed,
            int(priority),
            points.ctypes.data,
            tangents.ctypes.data,
            offsets.ctypes.data,
            C.byref(count),
        )
        return [
            (points[a:b].copy(), tangents[a:b].copy())
            for a, b in zip(offsets[: count.value], offsets[1 : count.value + 1])
        ]

    def mark(self, fields, lo, output, points, tangents):
        points, tangents = _points(points), _points(tangents)
        if points.shape != tangents.shape or output.ndim != 4 or output.shape[0] != 3:
            raise ValueError("invalid native Qual coverage inputs")
        if output.dtype != np.uint8 or not output.flags.c_contiguous or not output.flags.writeable:
            raise ValueError("invalid native Qual output buffer")
        views = _Views([fields[k] for k in _GEOMETRY], geometry=True)
        lo = _index(lo, views.shape, "coverage origin")
        if any(
            not 1 <= size <= n - start for size, n, start in zip(output.shape[1:], views.shape, lo)
        ):
            raise ValueError("invalid native Qual coverage window")
        views.run(
            self.lib.wf_qual_mark,
            lo,
            (C.c_int * 3)(*output.shape[1:]),
            output.ctypes.data,
            points.ctypes.data,
            tangents.ctypes.data,
            len(points),
        )

    def fit(self, points, presence):
        points = _points(points)
        # Each input segment increases by at most 2 * max_dev in smoothing.
        arc = np.linalg.norm(np.diff(points.astype("f8"), axis=0), axis=1).sum()
        limit = int(np.ceil((arc + 0.6 * len(points)) / 0.8 * 1.01)) + 2
        if limit > 4 * _MAX_PATH:
            raise ValueError("unbounded Qual resampling request")
        fitted = np.empty((limit, 3), np.float32)
        samples = C.c_int()
        _Views([presence]).run(
            self.lib.wf_qual_fit,
            points.ctypes.data,
            len(points),
            fitted.ctypes.data,
            limit,
            C.byref(samples),
        )
        return fitted[: samples.value].copy()


def configured() -> QualNative | None:
    """A missing or unusable explicitly selected library is a hard error."""
    path = os.environ.get("WF_QUAL_LIBRARY")
    return QualNative(Path(path)) if path is not None else None
