"""FP64 grid operators from the matching, trusted libwf_solver."""

import ctypes as ct
import math
import sys
import weakref
from collections.abc import Sequence
from pathlib import Path

from . import EngineError
from ._native import number as _number

XYZ = tuple[float, float, float]
Shape = tuple[int, int, int]
Stencil = tuple[tuple[int, float], ...]
_Size = ct.c_size_t
_Doubles = ct.POINTER(ct.c_double)
_Triple = ct.c_double * 3
_Shape = _Size * 3
_EDGE_WEIGHTS, _GRADIENT, _ADJOINT, _MATVEC, _DIAGONAL, _RHS = range(6)


class _Geometry(ct.Structure):
    _fields_ = [
        ("shape", _Shape),
        ("origin", _Triple),
        ("spacing", _Triple),
        ("support", ct.POINTER(ct.c_bool)),
        ("support_size", _Size),
    ]


class _Stencil(ct.Structure):
    _fields_ = [("indices", _Size * 8), ("coefficients", ct.c_double * 8)]


def _load(path: str | Path) -> ct.CDLL:
    try:
        lib = ct.CDLL(str(Path(path).resolve(strict=True)))
        ptr = ct.c_void_p
        error = ct.POINTER(ct.c_char)
        geometry = ct.POINTER(_Geometry)
        lib.wf_grid_create_v1.argtypes = [
            ct.POINTER(_Size),
            _Doubles,
            _Size,
            ct.POINTER(_Size),
            _Size,
            ct.c_double,
            ct.POINTER(ptr),
            error,
        ]
        lib.wf_grid_destroy_v1.argtypes = [ptr]
        lib.wf_grid_destroy_v1.restype = None
        lib.wf_grid_apply_v1.argtypes = [
            ptr,
            ct.c_int,
            _Doubles,
            _Size,
            _Doubles,
            _Doubles,
            _Size,
            error,
        ]
        lib.wf_grid_stencil_v1.argtypes = [
            geometry,
            _Doubles,
            ct.c_int,
            ct.POINTER(_Stencil),
            error,
        ]
        lib.wf_grid_sample_v1.argtypes = [
            geometry,
            _Doubles,
            _Size,
            _Doubles,
            _Size,
            _Doubles,
            ct.POINTER(ct.c_uint8),
            _Size,
            error,
        ]
    except (OSError, AttributeError) as exc:
        raise EngineError(
            f"cannot load the native v1 grid operators from {path}"
        ) from exc
    return lib


def _shape(shape: Shape, minimum: int) -> Shape:
    shape = tuple(shape)
    if len(shape) != 3 or any(type(d) is not int or d < minimum for d in shape):
        raise ValueError(f"expected three grid dimensions >= {minimum}")
    if math.prod(shape) > sys.maxsize // ct.sizeof(ct.c_double):
        raise ValueError("oversized grid")
    return shape


def _triple(values: XYZ) -> XYZ:
    xyz = tuple(map(_number, values))
    if len(xyz) != 3:
        raise ValueError("expected an XYZ triple")
    return xyz


def _buffer(values: Sequence[float], count: int):
    if len(values) != count:
        raise ValueError("incorrect grid input length")
    data = tuple(map(_number, values))
    if len(data) != count:
        raise ValueError("grid input length changed")
    return (ct.c_double * count)(*data)


def _triples(values: Sequence[XYZ]):
    data = tuple(v for p in values for v in _triple(p))
    return (ct.c_double * len(data))(*data)


def _call(function, *args, allow_missing: bool = False) -> bool:
    error = ct.create_string_buffer(256)
    status = function(*args, error)
    if status == 2 and allow_missing:
        return False
    if status:
        raise EngineError(error.value.decode("utf-8", errors="replace"))
    return True


class GridOperator:
    """Unanchored field operator with a reusable native weight and pair cache."""

    def __init__(
        self,
        shape_zyx: Shape,
        weights: Sequence[float],
        *,
        pairs: Sequence[tuple[int, int]] = (),
        pair_weight: float = 0.0,
        library: str | Path,
    ):
        shape = _shape(shape_zyx, 1)
        self._nodes = math.prod(shape)
        self._edges = sum(self._nodes - self._nodes // d for d in shape)
        indices = tuple(i for a, b in pairs for i in (a, b))
        if any(type(i) is not int or not 0 <= i < self._nodes for i in indices):
            raise ValueError("pair outside grid")
        self._lib = _load(library)
        handle = ct.c_void_p()
        _call(
            self._lib.wf_grid_create_v1,
            _Shape(*shape),
            _buffer(weights, self._nodes),
            self._nodes,
            (_Size * len(indices))(*indices),
            len(indices),
            _number(pair_weight),
            ct.byref(handle),
        )
        # The pointer object remains live throughout each ctypes call, including
        # concurrent reads while the GIL is released. Keep the CDLL alive too.
        weakref.finalize(handle, self._lib.wf_grid_destroy_v1, handle.value)
        self._handle = handle

    def _apply(self, operation: int, data=None, spacing=None) -> tuple[float, ...]:
        count = self._edges if operation in (_GRADIENT, _EDGE_WEIGHTS) else self._nodes
        out = (ct.c_double * count)()
        _call(
            self._lib.wf_grid_apply_v1,
            self._handle,
            operation,
            data,
            0 if data is None else len(data),
            spacing,
            out,
            count,
        )
        return tuple(out)

    @property
    def edge_weights(self) -> tuple[float, ...]:
        return self._apply(_EDGE_WEIGHTS)

    def gradient(self, field: Sequence[float]) -> tuple[float, ...]:
        return self._apply(_GRADIENT, _buffer(field, self._nodes))

    def adjoint(self, flux: Sequence[float]) -> tuple[float, ...]:
        return self._apply(_ADJOINT, _buffer(flux, self._edges))

    def matvec(self, field: Sequence[float]) -> tuple[float, ...]:
        return self._apply(_MATVEC, _buffer(field, self._nodes))

    def diagonal(self) -> tuple[float, ...]:
        return self._apply(_DIAGONAL)

    def rhs(self, target_xyz: Sequence[XYZ], spacing_xyz: XYZ) -> tuple[float, ...]:
        return self._apply(_RHS, _triples(target_xyz), _Triple(*_triple(spacing_xyz)))


class PhysicalGrid:
    """Trilinear sampling in physical XYZ coordinates with optional nodal support."""

    def __init__(
        self,
        shape_zyx: Shape,
        origin_xyz: XYZ,
        spacing_xyz: XYZ,
        *,
        support: Sequence[bool] | None = None,
        library: str | Path,
    ):
        shape = _shape(shape_zyx, 2)
        origin = _triple(origin_xyz)
        spacing = _triple(spacing_xyz)
        if (
            any(d - 1 > 2**53 for d in shape)
            or not all(math.isfinite(x) for x in origin + spacing)
            or min(spacing) <= 0
        ):
            raise ValueError("invalid physical grid")
        self._nodes = math.prod(shape)
        mask = None
        if support is not None:
            items = tuple(support)
            if len(items) != self._nodes or any(type(v) is not bool for v in items):
                raise ValueError("support must contain one boolean per node")
            mask = (ct.c_bool * self._nodes)(*items)
        self._geometry = _Geometry(
            _Shape(*shape),
            _Triple(*origin),
            _Triple(*spacing),
            mask,
            self._nodes if mask is not None else 0,
        )
        self._lib = _load(library)

    def _stencil(self, point: XYZ, constraint: bool) -> Stencil | None:
        out = _Stencil()
        if not _call(
            self._lib.wf_grid_stencil_v1,
            ct.byref(self._geometry),
            _Triple(*_triple(point)),
            int(constraint),
            ct.byref(out),
            allow_missing=True,
        ):
            return None
        return tuple(zip(out.indices, out.coefficients, strict=True))

    def point_stencil(self, point_xyz: XYZ) -> Stencil | None:
        return self._stencil(point_xyz, False)

    def constraint_stencil(self, point_xyz: XYZ) -> Stencil | None:
        return self._stencil(point_xyz, True)

    def sample(
        self, field: Sequence[float], points_xyz: Sequence[XYZ]
    ) -> tuple[float | None, ...]:
        data = _buffer(field, self._nodes)
        xyz = _triples(points_xyz)
        count = len(xyz) // 3
        if not count:
            return ()
        values = (ct.c_double * count)()
        valid = (ct.c_uint8 * count)()
        _call(
            self._lib.wf_grid_sample_v1,
            ct.byref(self._geometry),
            data,
            self._nodes,
            xyz,
            len(xyz),
            values,
            valid,
            count,
        )
        return tuple(
            value if ok else None for value, ok in zip(values, valid, strict=True)
        )

    def interpolate(self, field: Sequence[float], point_xyz: XYZ) -> float | None:
        return self.sample(field, (point_xyz,))[0]
