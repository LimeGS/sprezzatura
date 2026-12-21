"""Reusable FP64 sparse constraints with weighted group offsets eliminated."""

import ctypes as ct
import operator
import sys
import weakref
from array import array
from collections.abc import Sequence
from pathlib import Path

from . import EngineError
from ._native import number as _number

_Size = ct.c_size_t
_Ptr = ct.c_void_p
_Floats = ct.POINTER(ct.c_double)
_Indices = ct.POINTER(_Size)
_Error = ct.POINTER(ct.c_char)
_APPLY, _ADJOINT, _CENTER_WEIGHT, _MATVEC, _RHS, _DIAGONAL, _RESIDUAL, _ENERGY = range(
    8
)


def _load(path: str | Path) -> ct.CDLL:
    try:
        lib = ct.CDLL(str(Path(path).resolve(strict=True)))
        lib.wf_consensus_create_v1.argtypes = [
            _Size,
            _Size,
            _Size,
            _Indices,
            _Indices,
            _Floats,
            _Floats,
            _Floats,
            ct.POINTER(ct.c_int64),
            _Error,
        ]
        lib.wf_consensus_create_v1.restype = _Ptr
        lib.wf_consensus_restrict_v1.argtypes = [
            _Ptr,
            _Size,
            _Indices,
            _Size,
            _Floats,
            _Error,
        ]
        lib.wf_consensus_restrict_v1.restype = _Ptr
        lib.wf_consensus_eval_v1.argtypes = [
            _Ptr,
            ct.c_int,
            _Floats,
            _Size,
            _Floats,
            _Size,
            _Error,
        ]
        lib.wf_consensus_eval_v1.restype = ct.c_int
        lib.wf_consensus_free_v1.argtypes = [_Ptr]
        lib.wf_consensus_free_v1.restype = None
    except (AttributeError, OSError) as exc:
        raise EngineError(f"cannot load native consensus v1 from {path}") from exc
    return lib


def _integer(value: int, minimum: int = 0) -> int:
    if (
        isinstance(value, bool)
        or getattr(getattr(value, "dtype", None), "kind", "") == "b"
    ):
        raise TypeError("expected an integer index")
    n = operator.index(value)
    if not minimum <= n <= sys.maxsize:
        raise ValueError("index outside signed range")
    return n


def _doubles(values: Sequence[float]):
    data = array("d", map(_number, values))
    return (ct.c_double * len(data)).from_buffer(data)


def _indices(values: Sequence[int]):
    data = array("Q" if ct.sizeof(_Size) == 8 else "I", map(_integer, values))
    return (_Size * len(data)).from_buffer(data)


class ConsensusOperator:
    """One immutable native copy of a CSR matrix and its row metadata."""

    def __init__(
        self,
        nodes: int,
        indptr: Sequence[int],
        indices: Sequence[int],
        data: Sequence[float],
        weights: Sequence[float],
        targets: Sequence[float],
        groups: Sequence[int] | None = None,
        *,
        library: str | Path,
    ):
        nodes = _integer(nodes)
        offsets, columns = _indices(indptr), _indices(indices)
        coeffs, w, b = _doubles(data), _doubles(weights), _doubles(targets)
        rows = len(w)
        if len(offsets) != rows + 1 or len(columns) != len(coeffs) or len(b) != rows:
            raise ValueError("inconsistent CSR or row lengths")
        ids = array(
            "q",
            (-1 for _ in range(rows))
            if groups is None
            else (_integer(g, -1) for g in groups),
        )
        if len(ids) != rows:
            raise ValueError("expected one group ID per row")
        lib = _load(library)
        error = ct.create_string_buffer(256)
        address = lib.wf_consensus_create_v1(
            nodes,
            rows,
            len(columns),
            offsets,
            columns,
            coeffs,
            w,
            b,
            (ct.c_int64 * rows).from_buffer(ids),
            error,
        )
        self._adopt(lib, address, error, nodes, rows)

    @classmethod
    def from_constraints(
        cls, constraints, *, library: str | Path
    ) -> "ConsensusOperator":
        """Copy constraint rows that provide a CSR matrix without importing SciPy."""
        matrix = constraints.matrix
        if matrix.format != "csr" or matrix.shape[0] != len(constraints.weights):
            raise ValueError("expected constraints with a CSR matrix")
        return cls(
            matrix.shape[1],
            matrix.indptr,
            matrix.indices,
            matrix.data,
            constraints.weights,
            constraints.targets,
            constraints.groups,
            library=library,
        )

    def _adopt(self, lib, address, error, nodes, rows):
        if not address:
            raise EngineError(error.value.decode("utf-8", errors="replace"))
        handle = _Ptr(address)
        weakref.finalize(handle, lib.wf_consensus_free_v1, address)
        self._lib, self._handle = lib, handle
        self._nodes, self._rows = nodes, rows

    @property
    def shape(self) -> tuple[int, int]:
        return self._rows, self._nodes

    def restrict(
        self, local_nodes: Sequence[int], previous: Sequence[float]
    ) -> "ConsensusOperator":
        """Keep exterior rows in their groups and shift targets by exterior values."""
        ids, field = _indices(local_nodes), _doubles(previous)
        error = ct.create_string_buffer(256)
        address = self._lib.wf_consensus_restrict_v1(
            self._handle, len(ids), ids, len(field), field, error
        )
        local = object.__new__(ConsensusOperator)
        local._adopt(self._lib, address, error, len(ids), self._rows)
        return local

    def _evaluate(
        self, op: int, values: Sequence[float], count: int
    ) -> tuple[float, ...]:
        inputs = _doubles(values)
        out = (ct.c_double * count)()
        error = ct.create_string_buffer(256)
        if self._lib.wf_consensus_eval_v1(
            self._handle, op, inputs, len(inputs), out, count, error
        ):
            raise EngineError(error.value.decode("utf-8", errors="replace"))
        return tuple(out)

    def apply(self, field: Sequence[float]) -> tuple[float, ...]:
        return self._evaluate(_APPLY, field, self._rows)

    def adjoint(self, values: Sequence[float]) -> tuple[float, ...]:
        return self._evaluate(_ADJOINT, values, self._nodes)

    def center_weight(self, values: Sequence[float]) -> tuple[float, ...]:
        return self._evaluate(_CENTER_WEIGHT, values, self._rows)

    def matvec(self, field: Sequence[float]) -> tuple[float, ...]:
        return self._evaluate(_MATVEC, field, self._nodes)

    def rhs(self) -> tuple[float, ...]:
        return self._evaluate(_RHS, (), self._nodes)

    def diagonal(self) -> tuple[float, ...]:
        return self._evaluate(_DIAGONAL, (), self._nodes)

    def residual(
        self, field: Sequence[float], center_weights: Sequence[float] | None = None
    ) -> tuple[float, ...]:
        """Center each group without changing the operator or its energy weights."""
        if center_weights is None:
            return self._evaluate(_RESIDUAL, field, self._rows)
        try:
            residual = self._lib.wf_consensus_residual_v1
        except AttributeError as exc:
            raise EngineError(
                "rebuild the library for custom consensus centering"
            ) from exc
        residual.argtypes = [
            _Ptr,
            _Floats,
            _Size,
            _Floats,
            _Size,
            _Floats,
            _Size,
            _Error,
        ]
        residual.restype = ct.c_int
        values, weights = _doubles(field), _doubles(center_weights)
        out = (ct.c_double * self._rows)()
        error = ct.create_string_buffer(256)
        if residual(
            self._handle,
            values,
            len(values),
            weights,
            len(weights),
            out,
            len(out),
            error,
        ):
            raise EngineError(error.value.decode("utf-8", errors="replace"))
        return tuple(out)

    def energy(self, field: Sequence[float]) -> float:
        return self._evaluate(_ENERGY, field, 1)[0]
