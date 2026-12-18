"""Host-side C++ stencil restrictions for the scientific field engine."""

from __future__ import annotations

import ctypes as ct
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np

from . import EngineError
from ._engine import library

if TYPE_CHECKING:
    from numpy.typing import NDArray

_Int = ct.c_int64
_Size = ct.c_size_t
_Index = ct.POINTER(_Int)
_Error = ct.POINTER(ct.c_char)
_Double = ct.POINTER(ct.c_double)


@dataclass(frozen=True)
class NodeReadPlan:
    shape: tuple[int, int, int]
    chunk: int
    result_shape: tuple[int, ...]
    keys: tuple[tuple[int, int, int], ...]
    starts: NDArray[np.int64]
    order: NDArray[np.int64]
    local: NDArray[np.int64]

    @property
    def nbytes(self) -> int:
        return (
            self.starts.nbytes
            + self.order.nbytes
            + self.local.nbytes
            + 1024
            + 256 * len(self.keys)
        )


class QuadraticConstraints(Protocol):
    matrix: Any
    weights: NDArray[np.float64]
    targets: NDArray[np.float64]
    groups: NDArray[np.int64]


class UnreliableGauge(ValueError):
    """An absolute response cannot be resolved at the requested precision."""


class _Source(ct.Structure):
    _fields_ = [
        ("shape", _Int * 3),
        ("rows", _Size),
        ("width", _Size),
        ("nodes", _Index),
        ("original", _Double),
        ("coefficients", _Double),
        ("weights", _Double),
        ("targets", _Double),
        ("groups", _Index),
        ("postings", _Size),
        ("posted_nodes", _Index),
        ("posted_rows", _Index),
    ]


class _View(ct.Structure):
    _fields_ = [
        ("rows", _Size),
        ("nnz", _Size),
        ("exterior", _Size),
        ("source_rows", _Index),
        ("indptr", _Index),
        ("indices", _Index),
        ("data", _Double),
        ("weights", _Double),
        ("targets", _Double),
        ("groups", _Index),
        ("outside_rows", _Index),
        ("outside_slots", _Index),
        ("outside_nodes", _Index),
        ("outside_coefficients", _Double),
    ]


class _Layout(ct.Structure):
    _fields_ = [
        ("rows", _Size),
        ("nnz", _Size),
        ("exterior", _Size),
        ("indptr", _Index),
        ("groups", _Index),
        ("exterior_rows", _Index),
    ]


@cache
def _bind(lib: ct.CDLL) -> ct.CDLL:
    lib.wf_stencil_fold_v1.argtypes = [
        _Int,
        _Size,
        _Size,
        _Index,
        _Double,
        _Double,
        _Error,
    ]
    lib.wf_stencil_fold_v1.restype = ct.c_int
    lib.wf_node_plan_v1.argtypes = [
        _Index,
        _Int,
        _Index,
        _Size,
        _Index,
        _Index,
        _Index,
        _Index,
        ct.POINTER(_Size),
        _Error,
    ]
    lib.wf_node_plan_v1.restype = ct.c_int
    lib.wf_stencil_plan_create_v1.argtypes = [
        ct.POINTER(_Source),
        _Index,
        _Index,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_View),
        _Error,
    ]
    lib.wf_stencil_plan_create_v1.restype = ct.c_int
    lib.wf_stencil_plan_free_v1.argtypes = [ct.c_void_p]
    lib.wf_stencil_plan_free_v1.restype = None
    lib.wf_stencil_targets_v1.argtypes = [
        _Size,
        _Size,
        _Double,
        _Size,
        _Index,
        _Double,
        _Double,
        _Double,
        _Error,
    ]
    lib.wf_stencil_targets_v1.restype = ct.c_int
    lib.wf_constraint_gauge_v1.argtypes = [
        _Size,
        _Size,
        _Size,
        _Index,
        _Double,
        _Double,
        _Index,
        ct.POINTER(ct.c_int),
        _Error,
    ]
    lib.wf_constraint_gauge_v1.restype = ct.c_int
    fp32 = getattr(lib, "wf_constraint_gauge_fp32_v1", None)
    if fp32 is not None:
        fp32.argtypes = lib.wf_constraint_gauge_v1.argtypes
        fp32.restype = ct.c_int
    lib.wf_stencil_stack_v1.argtypes = [
        ct.POINTER(_Layout),
        ct.POINTER(_Layout),
        _Index,
        _Index,
        _Index,
        _Error,
    ]
    lib.wf_stencil_stack_v1.restype = ct.c_int
    return lib


def _indices(array: NDArray[np.int64]):
    return array.ctypes.data_as(_Index)


def _triple(values: tuple[int, ...]):
    if len(values) != 3 or any(not 0 <= int(v) < 2**63 for v in values):
        raise ValueError("expected three nonnegative ZYX indices")
    return (_Int * 3)(*values)


def prepare_nodes(
    shape: tuple[int, int, int], chunk: int, indices: NDArray[np.integer]
) -> NodeReadPlan:
    """Compile the chunk-local gather once, without retaining field values."""
    if indices.dtype.kind not in "iu" or not 0 < chunk < 2**63:
        raise ValueError("invalid field indices or chunk")
    flat = np.require(indices, dtype=np.int64, requirements=["C", "A"])
    n = flat.size
    keys = np.empty((n, 3), np.int64)
    starts = np.empty(n + 1, np.int64)
    order = np.empty(n, np.int64)
    local = np.empty(n, np.int64)
    chunks = _Size()
    error = ct.create_string_buffer(256)
    if _bind(library()).wf_node_plan_v1(
        _triple(shape),
        chunk,
        _indices(flat),
        n,
        _indices(keys),
        _indices(starts),
        _indices(order),
        _indices(local),
        ct.byref(chunks),
        error,
    ):
        raise ValueError(error.value.decode())
    groups = tuple((int(z), int(y), int(x)) for z, y, x in keys[: chunks.value])
    arrays = tuple(
        np.frombuffer(v.tobytes(), dtype=np.int64)
        for v in (starts[: chunks.value + 1], order, local)
    )
    # A loaded historical store checks the concrete plan type on readback.
    plan = getattr(sys.modules.get("field_store"), "NodeReadPlan", NodeReadPlan)
    return plan(shape, chunk, indices.shape, groups, *arrays)


def _doubles(array: NDArray[np.float64]):
    return array.ctypes.data_as(_Double)


def _buffer(data: Any, shape: tuple[int, ...], dtype: type) -> NDArray[Any]:
    if (
        not isinstance(data, np.ndarray)
        or data.shape != shape
        or data.dtype != dtype
        or not data.flags.aligned
        or not data.flags.c_contiguous
    ):
        raise ValueError("incompatible stencil archive buffer")
    return data


def _integers(values):
    raw = np.asarray(values)
    if raw.dtype.kind not in "iu" or (
        raw.dtype.kind == "u" and raw.size and int(raw.max()) >= 2**63
    ):
        raise ValueError("integer coordinates/groups in int64 range required")
    if not isinstance(values, np.ndarray) and any(
        isinstance(x, (bool, np.bool_)) for x in np.asarray(values, dtype=object).flat
    ):
        raise ValueError("integer coordinates/groups required")
    return np.require(raw, np.int64, ["C", "A"])


class StencilConstraints:
    """Immutable source slots and their exact native reduction."""

    _postings = None

    def __init__(
        self, nodes, coefficients, shape_zyx, *, weights=1, targets=0, groups=None
    ):
        from .field import _real

        shape = _integers(shape_zyx)
        if (
            shape.shape != (3,)
            or np.any(shape < 1)
            or math.prod(map(int, shape)) >= 2**63
        ):
            raise ValueError("invalid stencil grid")
        self.shape = tuple(map(int, shape))
        nodes = _integers(nodes)
        if nodes.ndim != 2 or not nodes.shape[1]:
            raise ValueError("invalid stencil node inventory")
        n, width = nodes.shape
        original = _real(coefficients, "stencil coefficients", nodes.shape)
        weights = np.broadcast_to(_real(weights, "stencil weights"), (n,))
        targets = np.broadcast_to(_real(targets, "stencil targets"), (n,))
        groups = np.full(n, -1, np.int64) if groups is None else _integers(groups)
        if groups.shape != (n,) or np.any(groups < -1) or np.any(weights < 0):
            raise ValueError("invalid stencil weights/groups")
        folded = np.empty_like(original, order="C")
        error = ct.create_string_buffer(256)
        if _bind(library()).wf_stencil_fold_v1(
            math.prod(self.shape),
            n,
            width,
            _indices(nodes),
            _doubles(original),
            _doubles(folded),
            error,
        ):
            raise ValueError(error.value.decode())
        (
            self._nodes,
            self._original_coeff,
            self._coeff,
            self._weights,
            self._targets,
            self._groups,
        ) = (
            np.frombuffer(a.tobytes(), a.dtype).reshape(a.shape)
            for a in (nodes, original, folded, weights, targets, groups)
        )

    def restrict(self, lo, hi, reader):
        return restrict(self, lo, hi, reader)

    def constant_gauge(self, precision):
        return constant_gauge(self, precision)


def _archive(source: StencilConstraints) -> _Source:
    rows, width = source._nodes.shape
    shape = rows, width
    result = _Source(
        _triple(source.shape),
        rows,
        width,
        _indices(_buffer(source._nodes, shape, np.int64)),
        _doubles(_buffer(source._original_coeff, shape, np.float64)),
        _doubles(_buffer(source._coeff, shape, np.float64)),
        _doubles(_buffer(source._weights, (rows,), np.float64)),
        _doubles(_buffer(source._targets, (rows,), np.float64)),
        _indices(_buffer(source._groups, (rows,), np.int64)),
    )
    if source._postings is not None:
        nodes, posting_rows = source._postings
        result.postings = nodes.size
        result.posted_nodes = _indices(_buffer(nodes, (nodes.size,), np.int64))
        result.posted_rows = _indices(_buffer(posting_rows, (nodes.size,), np.int64))
    return result


@dataclass(frozen=True)
class _CSR:
    shape: tuple[int, int]
    indptr: NDArray[np.int64]
    indices: NDArray[np.int64]
    data: NDArray[np.float64]
    format = "csr"

    @property
    def nnz(self) -> int:
        return self.data.size


@dataclass(frozen=True)
class Rows:
    """Local CSR and exterior values at one solve's read boundary."""

    matrix: _CSR
    weights: NDArray[np.float64]
    targets: NDArray[np.float64]
    groups: NDArray[np.int64]
    _source_rows: NDArray[np.int64]
    _exterior: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]
    _exterior_values: NDArray[np.float64]

    def constant_gauge(self, precision: Any) -> bool:
        return constant_gauge(self, precision)

    def _structural_arrays(self) -> tuple[NDArray[Any], ...]:
        return (
            self.matrix.indptr,
            self.matrix.indices,
            self.matrix.data,
            self.weights,
            self.groups,
            self._source_rows,
            *self._exterior,
            self._exterior_values,
        )

    def validate_local_pairs(self, shape: tuple[int, ...], weight: float) -> None:
        """Validate a process-pool payload before exposing any buffers to the solver."""
        from .field import _bind_rows, _Input

        if self.matrix.shape[1] != math.prod(shape):
            raise ValueError("incorrect native pair domain")
        _bind_rows(_Input(nodes=math.prod(shape)), self, shape, False)
        n = self.matrix.shape[0]
        _layout(self)
        if (
            self.weights.dtype != np.float64
            or self.targets.dtype != np.float64
            or self.matrix.data.dtype != np.float64
            or self.matrix.indices.dtype != np.int64
            or np.any(self.weights != weight)
            or np.any(self.targets)
            or np.any(self.groups != -1)
            or not np.array_equal(self._source_rows, np.arange(n))
            or any(a.size for a in (*self._exterior, self._exterior_values))
        ):
            raise ValueError("CPU payload has inconsistent native pair rows")
        for array in (*self._structural_arrays(), self.targets):
            array.setflags(write=False)

    def with_targets(self, targets: NDArray[np.float64]) -> Rows:
        from .field import _real

        return replace(
            self,
            targets=_real(targets, "constraint targets", self.targets.shape).copy(),
        )


def constant_gauge(
    constraints: StencilConstraints | QuadraticConstraints | Rows,
    precision: Any = np.float64,
) -> bool:
    """Resolve the original offset using the requested iteration precision.

    A nonzero response lost to rounding cannot be replaced by an origin pin.
    Check before restricting rows to blocks with artificial boundary anchors.
    """
    if hasattr(constraints, "matrix"):
        csr = cast("QuadraticConstraints | Rows", constraints)
        matrix = csr.matrix
        n = matrix.shape[0]
        offsets = np.require(matrix.indptr, dtype=np.int64, requirements=["C", "A"])
        data = np.require(matrix.data, dtype=np.float64, requirements=["C", "A"])
        weights = np.require(csr.weights, dtype=np.float64, requirements=["C", "A"])
        groups = np.require(csr.groups, dtype=np.int64, requirements=["C", "A"])
        offset_ptr = _indices(_buffer(offsets, (n + 1,), np.int64))
    else:
        data = constraints._coeff
        n = data.shape[0]
        weights, groups = constraints._weights, constraints._groups
        offset_ptr = None
    return _gauge(precision, data, weights, groups, n, offset_ptr)


def _gauge(precision, data, weights, groups, n, offset_ptr=None):
    dtype = np.dtype(precision)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("native gauge precision must be float32 or float64")
    width = data.shape[1] if offset_ptr is None else 0
    _buffer(data, (n, width) if offset_ptr is None else (data.size,), np.float64)
    anchored = ct.c_int()
    error = ct.create_string_buffer(256)
    lib = _bind(library())
    try:
        gauge = (
            lib.wf_constraint_gauge_fp32_v1
            if dtype == np.float32
            else lib.wf_constraint_gauge_v1
        )
    except AttributeError as exc:
        raise EngineError("host engine lacks the FP32 gauge check") from exc
    if gauge(
        n,
        width,
        data.size,
        offset_ptr,
        _doubles(data),
        _doubles(_buffer(weights, (n,), np.float64)),
        _indices(_buffer(groups, (n,), np.int64)),
        ct.byref(anchored),
        error,
    ):
        message = error.value.decode()
        if "gauge is not representable reliably" in message:
            raise UnreliableGauge(message)
        raise ValueError(message)
    return bool(anchored.value)


def _copy(pointer: Any, count: int, dtype: type = np.int64) -> NDArray[Any]:
    # Immutable, Python-owned buffers survive both eviction and destruction of
    # the temporary C++ plan. No method retains a pointer into the archive.
    return np.frombuffer(ct.string_at(pointer, 8 * count), dtype=dtype)


class _Template:
    def __init__(self, view: _View, width: int, columns: int):
        rows, outside = view.rows, view.exterior
        self.width = width
        self.source = _copy(view.source_rows, rows)
        self.matrix = _CSR(
            (rows, columns),
            _copy(view.indptr, rows + 1),
            _copy(view.indices, view.nnz),
            _copy(view.data, view.nnz, np.float64),
        )
        self.weights = _copy(view.weights, rows, np.float64)
        self.targets = _copy(view.targets, rows, np.float64)
        self.groups = _copy(view.groups, rows)
        self.slots = _copy(view.outside_slots, outside)
        self.nodes = _copy(view.outside_nodes, outside)
        self.coefficients = _copy(view.outside_coefficients, outside, np.float64)
        self.exterior = _copy(view.outside_rows, outside), self.nodes, self.coefficients
        self.gather_plan: NodeReadPlan | None = None
        self.nbytes = 4096 + sum(
            a.nbytes
            for a in (
                self.source,
                self.matrix.indptr,
                self.matrix.indices,
                self.matrix.data,
                self.weights,
                self.targets,
                self.groups,
                self.slots,
                *self.exterior,
            )
        )

    def restrict(self, reader: Callable) -> Rows:
        from .field import _real

        values = np.empty(0)
        if self.nodes.size:
            # Snapshot even when a callback reuses a mutable buffer. The
            # energy guard must see exactly this call's physical exterior.
            plan = self.gather_plan
            store = getattr(reader, "_plan_store", None)
            if (
                plan is not None
                and store is not None
                and (store.shape, store.chunk) == (plan.shape, plan.chunk)
            ):
                raw = reader(self.nodes, plan=plan)
            else:
                raw = reader(self.nodes)
            values = _real(raw, "exterior node values", self.nodes.shape).copy(
                order="C"
            )
        # A prefetched template crossed a process boundary. Validate the
        # slot and value buffers together before passing their raw pointers.
        rows = self.matrix.shape[0]
        count = self.nodes.size
        shifted = np.empty(rows, np.float64)
        error = ct.create_string_buffer(256)
        if _bind(library()).wf_stencil_targets_v1(
            rows,
            self.width,
            _doubles(_buffer(self.targets, (rows,), np.float64)),
            count,
            _indices(_buffer(self.slots, (count,), np.int64)),
            _doubles(_buffer(self.coefficients, (count,), np.float64)),
            _doubles(_buffer(values, (count,), np.float64)),
            _doubles(shifted),
            error,
        ):
            raise ValueError(error.value.decode())
        return Rows(
            self.matrix,
            self.weights,
            shifted,
            self.groups,
            self.source,
            self.exterior,
            values,
        )


def _build(
    source: StencilConstraints, low: NDArray[np.int64], high: NDArray[np.int64]
) -> _Template | None:
    lib = _bind(library())
    request = _archive(source)
    handle = ct.c_void_p()
    view = _View()
    error = ct.create_string_buffer(256)
    if lib.wf_stencil_plan_create_v1(
        ct.byref(request),
        _triple(tuple(low)),
        _triple(tuple(high)),
        ct.byref(handle),
        ct.byref(view),
        error,
    ):
        raise ValueError(error.value.decode())
    try:
        if not view.rows:
            return None
        return _Template(view, request.width, math.prod(map(int, high - low)))
    finally:
        lib.wf_stencil_plan_free_v1(handle)


def restrict(
    source: StencilConstraints, lo: Sequence[int], hi: Sequence[int], reader: Callable
) -> Rows | None:
    """Use the provider's geometry cache without retaining live field values."""
    plan = prepare(source, lo, hi, reader)
    return None if plan is None else plan.restrict(reader)


def prepare(
    source: StencilConstraints,
    lo: Sequence[int],
    hi: Sequence[int],
    reader: Callable | None = None,
) -> _Template | None:
    """Compile static geometry for reuse by a disk-backed pair catalog."""
    cached = getattr(source, "_prepare", None)
    if cached is not None:
        return cached(lo, hi, reader, _build)
    low, high = _integers(lo), _integers(hi)
    if low.shape != (3,) or high.shape != (3,):
        raise ValueError("restriction bounds outside grid")
    return _build(source, low, high)


def _layout(rows: Rows) -> _Layout:
    n = rows.matrix.shape[0]
    m = rows._exterior[0].size
    return _Layout(
        n,
        rows.matrix.nnz,
        m,
        _indices(_buffer(rows.matrix.indptr, (n + 1,), np.int64)),
        _indices(_buffer(rows.groups, (n,), np.int64)),
        _indices(_buffer(rows._exterior[0], (m,), np.int64)),
    )


def combine(first: Rows | None, second: Rows | None) -> Rows | None:
    """Stack independent fibre and model providers, preserving live exterior values."""
    if first is None or second is None:
        return first if second is None else second
    if first.matrix.shape[1] != second.matrix.shape[1]:
        raise ValueError("local constraints use different crop shapes")
    a, b = _layout(first), _layout(second)
    n = a.rows + b.rows
    indptr = np.empty(n + 1, np.int64)
    groups = np.empty(n, np.int64)
    outside = np.empty(a.exterior + b.exterior, np.int64)
    error = ct.create_string_buffer(256)
    if _bind(library()).wf_stencil_stack_v1(
        ct.byref(a),
        ct.byref(b),
        _indices(indptr),
        _indices(groups),
        _indices(outside),
        error,
    ):
        raise ValueError(error.value.decode())
    matrix = _CSR(
        (n, first.matrix.shape[1]),
        indptr,
        np.concatenate((first.matrix.indices, second.matrix.indices)),
        np.concatenate((first.matrix.data, second.matrix.data)),
    )
    return Rows(
        matrix,
        np.concatenate((first.weights, second.weights)),
        np.concatenate((first.targets, second.targets)),
        groups,
        np.arange(n, dtype=np.int64),
        (
            outside,
            np.concatenate((first._exterior[1], second._exterior[1])),
            np.concatenate((first._exterior[2], second._exterior[2])),
        ),
        np.concatenate((first._exterior_values, second._exterior_values)),
    )
