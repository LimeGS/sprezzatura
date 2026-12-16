"""Host bindings for the native two-level scientific Schwarz solver.

The buffer API uses the standard library. The NumPy adapter also offers SciPy
CSR exchange. Matrix construction, factorization, iteration, restriction,
interpolation and step decisions run in the native library.
"""

from __future__ import annotations

import ctypes as ct
import math
import operator
import sys
import time
import weakref
from array import array
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, Any, NamedTuple

from . import EngineError
from ._engine import library
from .energy import _request
from .field import _bind_rows, _Doubles, _Indices, _indices, _Input, _real, _Size

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    _Vector = NDArray[np.float64]
    _BoolArray = NDArray[np.bool_]
else:
    _Vector = Any
    _BoolArray = Any

INDEX_CODE = "Q" if ct.sizeof(_Size) == 8 else "I"
_Mask = ct.POINTER(ct.c_uint8)
_Shape = _Size * 3
_Norms = ct.c_double * 2


class CoarseCSR(NamedTuple):
    """Owned CSR buffers. Indices have native size_t width and values are doubles."""

    indptr: array
    indices: array
    data: array


def _buffer(value: Any, ctype: Any, name: str) -> Any:
    """Pin a writable input through the C call or copy a read-only view."""
    source = memoryview(value)
    formats = ("d",) if ctype is ct.c_double else ("I", "L", "Q", "N")
    native = "<" if sys.byteorder == "little" else ">"
    code = source.format
    if code.startswith(("@", "=", native)):
        code = code[1:]
    if (
        source.ndim != 1
        or not source.c_contiguous
        or source.itemsize != ct.sizeof(ctype)
        or code not in formats
    ):
        raise ValueError(f"invalid native coarse {name} buffer")
    vector = ctype * len(source)
    if not len(source):
        # An empty array can expose an unaligned sentinel address.
        return vector()
    if source.readonly:
        return vector.from_buffer_copy(source)
    pinned = vector.from_buffer(source)
    if ct.addressof(pinned) % ct.alignment(ctype):
        raise ValueError(f"misaligned native coarse {name} buffer")
    return pinned


class _Box(ct.Structure):
    _fields_ = [("lo", _Shape), ("hi", _Shape)]

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(b - a for a, b in zip(self.lo, self.hi))


class _Exterior(ct.Structure):
    _fields_ = [
        ("count", _Size),
        ("rows", _Indices),
        ("nodes", _Indices),
        ("free_nodes", _Mask),
        ("coefficients", _Doubles),
    ]


class _Job(ct.Structure):
    _fields_ = [
        ("origin", _Shape),
        ("core", _Box),
        ("field", ct.POINTER(_Input)),
        ("reference", ct.POINTER(_Input)),
        ("exterior", ct.POINTER(_Exterior)),
    ]


_Provider = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, _Size, ct.POINTER(_Job))


class _Setup(ct.Structure):
    _fields_ = [
        ("active", _Size),
        ("nnz", _Size),
        ("dropped", _Size),
        ("iterative", ct.c_int),
    ]


class _Result(ct.Structure):
    _fields_ = [("iterations", _Size), ("converged", ct.c_int), ("step", ct.c_double)]


@cache
def _bindings(lib: ct.CDLL) -> ct.CDLL:
    ptr, box = ct.c_void_p, ct.POINTER(_Box)
    argtypes = {
        "create": [_Indices, _Size, ct.POINTER(ptr), _Indices],
        "prolong": [ptr, box, _Indices, _Doubles, _Size, _Doubles, _Size],
        "window": [ptr, box, _Indices],
        "restrict": [
            ptr,
            box,
            _Size,
            _Doubles,
            _Mask,
            _Doubles,
            _Doubles,
            _Size,
            _Doubles,
        ],
        "reduce": [ptr, box, _Doubles, _Size, _Doubles, _Doubles, _Size, _Doubles],
        "add": [ptr, _Indices, box, ct.POINTER(_Input), _Mask, ct.POINTER(_Exterior)],
        "pass": [
            ptr,
            _Size,
            _Size,
            ct.c_int,
            _Provider,
            ptr,
            _Doubles,
            _Size,
            _Doubles,
        ],
        "seal": [ptr, _Indices],
        "export": [ptr, _Size, _Size, _Indices, _Indices, _Doubles],
        "import": [ptr, _Size, _Size, _Indices, _Indices, _Doubles],
        "factor": [ptr, _Size, ct.c_double, ct.POINTER(_Setup)],
        "solve": [ptr, _Doubles, _Size, ct.c_int, _Doubles, ct.POINTER(_Result)],
        "guard": [
            ct.c_double,
            ct.c_double,
            _Doubles,
            _Mask,
            _Size,
            _Size,
            ct.c_double,
            ct.c_int,
            _Size,
            _Doubles,
            ct.POINTER(ct.c_int),
        ],
    }
    for name, args in argtypes.items():
        fn = getattr(lib, f"wf_coarse_{name}_v1")
        fn.argtypes = [*args, ct.POINTER(ct.c_char)]
        fn.restype = ct.c_int
    lib.wf_coarse_destroy_v1.argtypes = [ptr]
    lib.wf_coarse_destroy_v1.restype = None
    return lib


def _call(fn: Any, *args: Any) -> None:
    err = ct.create_string_buffer(256)
    if fn(*args, err):
        raise EngineError(
            err.value.decode("utf-8", errors="replace")
            or "native coarse operation failed"
        )


def _index(value: Any) -> int:
    if (
        isinstance(value, bool)
        or getattr(getattr(value, "dtype", None), "kind", None) == "b"
    ):
        raise ValueError("invalid coarse index")
    n = operator.index(value)
    if not 0 <= n <= sys.maxsize:
        raise ValueError("invalid coarse index")
    return n


def _triple(values: Any) -> ct.Array[ct.c_size_t]:
    xyz = tuple(map(_index, values))
    if len(xyz) != 3:
        raise ValueError("expected three ZYX indices")
    return _Shape(*xyz)


def _mask(value: Any, shape: tuple[int, ...]) -> _BoolArray:
    import numpy as np

    result = np.require(value, requirements=["A", "C"])
    if result.dtype != np.bool_ or result.shape != shape:
        raise ValueError("free mask must match the coarse input")
    return result


class CoarseSpace:
    """One C++ Galerkin operator and solver per field run. Workers only restrict."""

    def __init__(self, shape: Any, factor: int):
        self._lib = _bindings(library())
        self._handle = ct.c_void_p()
        self._shape: ct.Array[ct.c_size_t] = _triple(shape)
        dims = _Shape()
        _call(
            self._lib.wf_coarse_create_v1,
            self._shape,
            _index(factor),
            ct.byref(self._handle),
            dims,
        )
        weakref.finalize(self, self._lib.wf_coarse_destroy_v1, self._handle)
        self.coarse_shape = tuple(dims)
        self.size = math.prod(dims)
        self.assembled = False
        self.info: dict[str, Any] | None = None
        self.last: dict[str, Any] | None = None

    def _box(self, lo: Any, hi: Any) -> _Box:
        box = _Box(_triple(lo), _triple(hi))
        if not all(a < b <= n for a, b, n in zip(box.lo, box.hi, self._shape)):
            raise ValueError("invalid coarse crop")
        return box

    def _prolong(
        self, box: _Box | None, coords: Any, correction: _Vector, shape: tuple[int, ...]
    ) -> _Vector:
        import numpy as np

        # Do not rescan the global vector for every crop. Native interpolation
        # checks each value it uses, including an exterior sample.
        data = np.require(correction, requirements=["C", "A"])
        if data.shape != (self.size,) or data.dtype != np.float64:
            raise ValueError("invalid coarse correction")
        out = np.empty(shape)
        _call(
            self._lib.wf_coarse_prolong_v1,
            self._handle,
            box,
            coords,
            data.ctypes.data_as(_Doubles),
            self.size,
            out.ctypes.data_as(_Doubles),
            out.size,
        )
        return out

    def prolong_nodes(self, zyx: Any, correction: _Vector) -> _Vector:
        coords = _indices(zyx, "coarse points", max(self._shape))
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("expected N x 3 ZYX points")
        return self._prolong(
            None, coords.ctypes.data_as(_Indices), correction, (len(coords),)
        )

    def prolong_box(self, lo: Any, hi: Any, correction: _Vector) -> _Vector:
        box = self._box(lo, hi)
        return self._prolong(box, None, correction, box.shape)

    def restrict(
        self,
        lo: Any,
        hi: Any,
        values: _Vector,
        free: Any,
        reference: _Vector | None = None,
    ) -> tuple[_Box, _Vector, ct.Array[ct.c_double]]:
        import numpy as np

        box = self._box(lo, hi)
        data = _real(values, "coarse residual", box.shape)
        mask = _mask(free, box.shape)
        ref = (
            _real(reference, "reference residual", box.shape)
            if reference is not None
            else None
        )
        count = _Size()
        _call(self._lib.wf_coarse_window_v1, self._handle, box, ct.byref(count))
        part = np.empty(count.value)
        norms = _Norms()
        _call(
            self._lib.wf_coarse_restrict_v1,
            self._handle,
            box,
            data.size,
            data.ctypes.data_as(_Doubles),
            mask.ctypes.data_as(_Mask),
            ref.ctypes.data_as(_Doubles) if ref is not None else None,
            part.ctypes.data_as(_Doubles),
            part.size,
            norms,
        )
        return box, part, norms

    def reduce(
        self,
        rhs: _Vector,
        norm: float,
        reference: float,
        item: tuple[_Box, _Vector, ct.Array[ct.c_double]],
    ) -> tuple[float, float]:
        import numpy as np

        box, part, norms = item
        if (
            rhs.shape != (self.size,)
            or rhs.dtype != np.float64
            or not rhs.flags.carray
            or part.dtype != np.float64
            or not (part.flags.c_contiguous and part.flags.aligned)
        ):
            raise ValueError("invalid coarse reduction buffers")
        totals = _Norms(norm, reference)
        _call(
            self._lib.wf_coarse_reduce_v1,
            self._handle,
            box,
            part.ctypes.data_as(_Doubles),
            part.size,
            norms,
            rhs.ctypes.data_as(_Doubles),
            rhs.size,
            totals,
        )
        return totals[0], totals[1]

    def _exterior(self, field: _Input, exterior: Any) -> _Exterior | None:
        if exterior is None:
            return None
        else:
            row, node, flags, coeff = exterior
            row = _indices(row, "exterior rows", field.rows)
            node = _indices(node, "exterior nodes", math.prod(self._shape))
            if row.ndim != 1 or node.shape != row.shape:
                raise ValueError("invalid exterior row and node shapes")
            flags = _mask(flags, row.shape)
            coeff = _real(coeff, "exterior coefficients", row.shape)
            ext = _Exterior(
                row.size,
                row.ctypes.data_as(_Indices),
                node.ctypes.data_as(_Indices),
                flags.ctypes.data_as(_Mask),
                coeff.ctypes.data_as(_Doubles),
            )
            ext.owners = (row, node, flags, coeff)
            return ext

    def pass_blocks(
        self,
        count: int,
        workers: int,
        rhs: _Vector,
        spacing: Any,
        provider: Callable[[int], tuple[Any, ...] | None],
        *,
        assemble: bool,
        need_reference: bool,
        cold_reference: bool,
    ) -> tuple[float, float] | None:
        """Run the ordered worker queue. Call the provider only on the caller thread."""
        import numpy as np

        if rhs.shape != (self.size,) or rhs.dtype != np.float64 or not rhs.flags.carray:
            raise ValueError("invalid coarse rhs")
        failure: BaseException | None = None
        # Keep buffers alive until the next request. C++ takes a complete
        # snapshot before it launches work or calls the provider again.
        owners: list[Any] = []

        @_Provider
        def load(_context: Any, block: int, out: Any) -> int:
            nonlocal failure
            try:
                owners.clear()
                item = provider(block)
                if item is None:
                    return 1
                (
                    lo,
                    low,
                    high,
                    target,
                    weights,
                    declared,
                    values,
                    rows,
                    reference_rows,
                    exterior,
                ) = item
                field = _request(values, declared, target, weights, spacing, rows)
                ext = self._exterior(field, exterior)
                job = _Job(_triple(lo), self._box(low, high), ct.pointer(field))
                owners.extend((field, ext))
                if ext is not None:
                    job.exterior = ct.pointer(ext)
                if cold_reference:
                    job.reference = job.field
                elif need_reference:
                    ref = _Input(nodes=field.nodes)
                    _, ref_buffers = _bind_rows(
                        ref, reference_rows, tuple(field.shape_zyx), False
                    )
                    owners.extend((ref, ref_buffers))
                    job.reference = ct.pointer(ref)
                out[0] = job
                return 0
            except BaseException as exc:  # noqa: BLE001 - re-raise on this thread after the worker join
                failure = exc
                return -1

        totals = _Norms()
        error = ct.create_string_buffer(256)
        status = self._lib.wf_coarse_pass_v1(
            self._handle,
            _index(count),
            _index(workers),
            assemble,
            load,
            None,
            rhs.ctypes.data_as(_Doubles),
            rhs.size,
            totals,
            error,
        )
        owners.clear()
        if failure is not None:
            raise failure
        if status == 2:
            return None
        if status:
            raise EngineError(
                error.value.decode("utf-8", "replace") or "coarse pass failed"
            )
        return totals[0], totals[1]

    def add_block(
        self,
        lo: Any,
        low: Any,
        high: Any,
        weights: Any,
        free: Any,
        rows: Any,
        *,
        exterior: Any = None,
    ) -> None:
        data = _real(weights, "coarse weights")
        mask = _mask(free, data.shape)
        field = _Input(
            shape_zyx=_triple(data.shape),
            nodes=data.size,
            weights=data.ctypes.data_as(_Doubles),
        )
        _, owners = _bind_rows(field, rows, data.shape, False)
        ext = self._exterior(field, exterior)
        _call(
            self._lib.wf_coarse_add_v1,
            self._handle,
            _triple(lo),
            self._box(low, high),
            field,
            mask.ctypes.data_as(_Mask),
            ext,
        )
        del owners

    def export_csr(self) -> CoarseCSR:
        """Seal and copy the full operator into independent standard-library arrays."""
        count = _Size()
        _call(self._lib.wf_coarse_seal_v1, self._handle, ct.byref(count))
        csr = CoarseCSR(
            array(INDEX_CODE, [0]) * (self.size + 1),
            array(INDEX_CODE, [0]) * count.value,
            array("d", [0.0]) * count.value,
        )
        _call(
            self._lib.wf_coarse_export_v1,
            self._handle,
            self.size,
            count,
            _buffer(csr.indptr, _Size, "offsets"),
            _buffer(csr.indices, _Size, "columns"),
            _buffer(csr.data, ct.c_double, "values"),
        )
        return csr

    def import_csr(self, indptr: Any, indices: Any, data: Any) -> None:
        """Restore one canonical CSR matrix into a new space. C++ owns its copy."""
        offsets = _buffer(indptr, _Size, "offsets")
        columns = _buffer(indices, _Size, "columns")
        values = _buffer(data, ct.c_double, "values")
        if len(offsets) != self.size + 1 or len(columns) != len(values):
            raise ValueError("invalid coarse CSR shape")
        _call(
            self._lib.wf_coarse_import_v1,
            self._handle,
            self.size,
            len(values),
            offsets,
            columns,
            values,
        )

    @property
    def matrix(self) -> Any:
        try:
            from scipy.sparse import csr_matrix
        except ModuleNotFoundError as exc:
            if exc.name not in {"numpy", "scipy"}:
                raise
            raise ImportError(
                "install sprezzatura[sparse] or use export_csr()"
            ) from exc

        offsets, columns, data = self.export_csr()
        return csr_matrix((data, columns, offsets), shape=(self.size, self.size))

    @matrix.setter
    def matrix(self, matrix: Any) -> None:
        if matrix.format != "csr" or matrix.shape != (self.size, self.size):
            raise ValueError("invalid coarse operator shape or format")
        data = _real(matrix.data, "coarse operator")
        offsets = _indices(matrix.indptr, "coarse offsets", data.size + 1)
        columns = _indices(matrix.indices, "coarse columns", self.size)
        self.import_csr(offsets, columns, data)

    def setup(self, direct_limit: int, floor: float) -> None:
        started = time.perf_counter()
        info = _Setup()
        _call(
            self._lib.wf_coarse_factor_v1,
            self._handle,
            _index(direct_limit),
            floor,
            info,
        )
        self.info = {
            "size": info.active,
            "nnz": info.nnz,
            "dropped": info.dropped,
            "method": "amg-pcg" if info.iterative else "direct",
            "floor": floor,
            "setup_s": time.perf_counter() - started,
        }

    def solve(self, rhs: _Vector, energy: bool) -> tuple[_Vector, float]:
        import numpy as np

        data = _real(rhs, "coarse rhs", (self.size,))
        correction = np.empty(self.size)
        step = self._solve(
            data.ctypes.data_as(_Doubles), correction.ctypes.data_as(_Doubles), energy
        )
        return correction, step

    def solve_buffer(self, rhs: Any, energy: bool) -> tuple[array, float]:
        """Solve with native double buffers. The caller owns the result."""
        data = _buffer(rhs, ct.c_double, "rhs")
        if len(data) != self.size or not all(map(math.isfinite, data)):
            raise ValueError("invalid coarse rhs")
        correction = array("d", [0.0]) * self.size
        out = _buffer(correction, ct.c_double, "correction")
        return correction, self._solve(data, out, energy)

    def _solve(self, data: Any, correction: Any, energy: bool) -> float:
        if getattr(getattr(energy, "dtype", None), "kind", None) == "b":
            if energy.ndim != 0:
                raise ValueError("expected a scalar coarse energy flag")
            energy = bool(energy)
        flag = operator.index(energy)
        if flag not in (0, 1):
            raise ValueError("invalid coarse energy flag")
        result = _Result()
        _call(
            self._lib.wf_coarse_solve_v1,
            self._handle,
            data,
            self.size,
            flag,
            correction,
            result,
        )
        assert self.info is not None
        self.last = (
            {"iterations": result.iterations, "converged": bool(result.converged)}
            if self.info["method"] == "amg-pcg"
            else None
        )
        return result.step

    def guard(
        self,
        norm: float,
        reference: float,
        history: list[dict[str, Any]],
        divergence: int,
        rtol: float,
        local: bool | str,
        halo: int,
    ) -> tuple[float | None, bool]:
        import numpy as np

        ratios = np.asarray(
            [row.get("relative_residual") for row in history], dtype=np.float64
        )
        flags = np.asarray(
            [bool(row.get("local_step_active")) for row in history], dtype=np.uint8
        )
        if ratios.shape != (len(history),):
            raise ValueError("invalid coarse history")
        relative = ct.c_double()
        active = ct.c_int()
        _call(
            self._lib.wf_coarse_guard_v1,
            norm,
            reference,
            ratios.ctypes.data_as(_Doubles),
            flags.ctypes.data_as(_Mask),
            len(history),
            _index(divergence),
            rtol,
            2 if local == "auto" else int(local),
            _index(halo),
            ct.byref(relative),
            ct.byref(active),
        )
        return None if math.isnan(relative.value) else relative.value, bool(
            active.value
        )
