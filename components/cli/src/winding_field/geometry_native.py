"""Strict opt-in adapter for bounded surface extraction and spiral rasterization."""

from __future__ import annotations

import ctypes as C
from functools import cache
import os
from pathlib import Path

import numpy as np

from .util import file_sha

_ABI = 1
_HITS = 65536


class LatticePrecisionError(ValueError):
    """The float32 topology needs the existing adaptive cell subdivision."""


def _check(status: int) -> None:
    if status == 2:
        raise LatticePrecisionError("level crossing rounded to a lattice node")
    if status == 3:
        raise LatticePrecisionError("level crossing underflows float32")
    if status == 4:
        raise ValueError("shifted field cannot be represented as finite float32")
    if status:
        raise ValueError(f"invalid native geometry input (status {status})")


def _array(data, dtype, shape=None):
    a = np.require(data, dtype=dtype, requirements=["C", "A", "E"])
    if shape is not None and a.shape != shape:
        raise ValueError("invalid native geometry array shape")
    return a


def _tile(values):
    a = _array(values, np.float64)
    if a.ndim != 3 or min(a.shape) < 2:
        raise ValueError("invalid native geometry tile")
    return a, (C.c_int64 * 3)(*a.shape)


def _triples(data, dtype):
    a = _array(data, dtype)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("native geometry requires triples")
    return a


def _stamp(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class Geometry:
    def __init__(self, library: Path):
        if not library.is_file():
            raise ValueError("WF_GEOMETRY_LIBRARY must name a regular file")
        self.stamp = _stamp(library)
        self.sha256 = file_sha(library)
        self.lib = C.CDLL(str(library))
        if self.lib.wf_geometry_abi() != _ABI:
            raise RuntimeError("incompatible native geometry ABI")
        p, i, d = C.c_void_p, C.c_int64, C.c_double
        self.lib.wf_geometry_prepare.argtypes = [p, p, p, p, p, p]
        self.lib.wf_geometry_shift.argtypes = [p, p, p, d, p]
        self.lib.wf_geometry_vertices.argtypes = [p, p, p, d, p, p, p, i, p, p, p, p]
        self.lib.wf_geometry_hits.argtypes = [p, p, p, i, p, i, i, d, p, i, p, p, p]
        self.lib.wf_geometry_resolve.argtypes = [i, p, p, p, p, i, p, p, p]
        self.lib.wf_geometry_medians.argtypes = [i, p, i, p, p]
        self.lib.wf_geometry_seams.argtypes = [i, i, p, p, d, p, p, p]

    def medians(self, values, starts):
        values = _array(values, np.float64).copy()
        starts = _array(starts, np.int64)
        if values.ndim != 1 or starts.ndim != 1:
            raise ValueError("expected grouped radii")
        result = np.empty(len(starts), np.float64)
        _check(
            self.lib.wf_geometry_medians(
                len(values), values.ctypes.data, len(starts), starts.ctypes.data, result.ctypes.data
            )
        )
        return result

    def seams(self, valid, xyz, occupied, max_jump):
        valid = _array(valid, np.bool_)
        if (
            valid.ndim != 2
            or xyz.shape != (*valid.shape, 3)
            or xyz.dtype != np.float64
            or not xyz.flags.writeable
        ):
            raise ValueError("expected writable float64 seam coordinates")
        coords = _array(xyz, np.float64)
        occupied = _array(occupied, np.bool_, (len(valid),))
        eligible = np.empty(len(valid), np.bool_)
        filled = np.empty(valid.shape, np.bool_)
        _check(
            self.lib.wf_geometry_seams(
                *valid.shape,
                valid.ctypes.data,
                occupied.ctypes.data,
                np.inf if max_jump is None else max_jump,
                coords.ctypes.data,
                eligible.ctypes.data,
                filled.ctypes.data,
            )
        )
        if coords is not xyz:
            xyz[...] = coords
        return np.flatnonzero(eligible).tolist(), filled

    def prepare(self, values, valid):
        a, shape = _tile(values)
        v = _array(valid, np.bool_, a.shape)
        mask = np.empty(a.shape, np.bool_)
        bounds = (C.c_double * 2)()
        active = C.c_int()
        _check(
            self.lib.wf_geometry_prepare(
                shape, a.ctypes.data, v.ctypes.data, mask.ctypes.data, bounds, C.byref(active)
            )
        )
        if not active.value:
            return None, np.inf, -np.inf
        return mask, bounds[0], bounds[1]

    def shift(self, values, valid, level):
        a, shape = _tile(values)
        v = _array(valid, np.bool_, a.shape)
        work = np.empty(a.shape, np.float32)
        _check(
            self.lib.wf_geometry_shift(
                shape, a.ctypes.data, v.ctypes.data, float(level), work.ctypes.data
            )
        )
        return work

    def vertices(self, values, vertices, low, level, origin, spacing):
        a, shape = _tile(values)
        v = _triples(vertices, np.float64)
        low = _array(low, np.int64, (3,))
        origin = _array(origin, np.float64, (3,))
        spacing = _array(spacing, np.float64, (3,))
        kind = np.empty(len(v), np.uint8)
        coord = np.empty(v.shape, np.int64)
        position = np.empty_like(v)
        world = np.empty_like(v)
        _check(
            self.lib.wf_geometry_vertices(
                shape,
                a.ctypes.data,
                low.ctypes.data,
                float(level),
                origin.ctypes.data,
                spacing.ctypes.data,
                v.ctypes.data,
                len(v),
                kind.ctypes.data,
                coord.ctypes.data,
                position.ctypes.data,
                world.ctypes.data,
            )
        )
        return kind, coord, position, world

    def hits(self, vertices, faces, u, w, nth: int, eps: float):
        """Emit accepted samples in face/row/column order, even across chunks."""
        v = _triples(vertices, np.float64)
        f = _triples(faces, np.int64)
        u = _array(u, np.float64, (len(v),))
        w = _array(w, np.float64, (len(v),))
        if not 1 <= nth <= 65536:
            raise ValueError("invalid angular resolution")
        cursor = (C.c_int64 * 2)()
        count = C.c_int64()
        indices, points = [], []
        capacity = min(_HITS, max(256, 8 * len(f)))
        while cursor[0] < len(f):
            ids = np.empty((capacity, 3), np.int64)
            xyz = np.empty((capacity, 3), np.float64)
            _check(
                self.lib.wf_geometry_hits(
                    v.ctypes.data,
                    u.ctypes.data,
                    w.ctypes.data,
                    len(v),
                    f.ctypes.data,
                    len(f),
                    nth,
                    eps,
                    cursor,
                    capacity,
                    ids.ctypes.data,
                    xyz.ctypes.data,
                    C.byref(count),
                )
            )
            if count.value:
                if count.value < capacity:
                    # Do not retain the full allocation for sparse or tiny turns.
                    ids.resize((count.value, 3))
                    xyz.resize((count.value, 3))
                indices.append(ids)
                points.append(xyz)
            capacity = _HITS
        if not indices:
            return None
        if len(indices) == 1:
            return (*indices[0].T, points[0])
        merged = np.concatenate(indices)
        del indices
        return (*merged.T, np.concatenate(points))

    def resolve(self, node, order, radius, ranks, reference, points):
        points = _triples(points, np.float64)
        shape = (len(points),)
        node = _array(node, np.int64, shape)
        order = _array(order, np.int64, shape)
        radius = _array(radius, np.float64, shape)
        ranks = _array(ranks, np.float64, shape)
        reference = _array(reference, np.float64)
        if reference.ndim != 1:
            raise ValueError("invalid spiral reference profile")
        xyz = np.full((len(reference), 3), np.nan)
        _check(
            self.lib.wf_geometry_resolve(
                len(points),
                node.ctypes.data,
                order.ctypes.data,
                radius.ctypes.data,
                ranks.ctypes.data,
                len(reference),
                reference.ctypes.data,
                points.ctypes.data,
                xyz.ctypes.data,
            )
        )
        return xyz


@cache
def _load(path: Path) -> Geometry:
    return Geometry(path)


def configured() -> Geometry | None:
    library = os.environ.get("WF_GEOMETRY_LIBRARY")
    if library is None:
        return None
    path = Path(library).resolve(strict=True)
    engine = _load(path)
    # dlopen can keep using the first mapping when the file is replaced.
    if engine.stamp != _stamp(path):
        raise RuntimeError("WF_GEOMETRY_LIBRARY changed, restart the process")
    return engine


def identity() -> dict:
    engine = configured()
    if engine is None:
        return {}
    return {
        "native_geometry": dict(
            abi=_ABI, library_sha256=engine.sha256, adapter_sha256=file_sha(__file__)
        )
    }


def for_recipe(recipe) -> Geometry | None:
    """Require the parent's chosen binary on every independent spiral worker."""
    contract = recipe.get("numeric_contract")
    if contract is not None and contract.get("native_geometry") != identity().get(
        "native_geometry"
    ):
        raise ValueError("native geometry differs from spiral recipe")
    return configured()
