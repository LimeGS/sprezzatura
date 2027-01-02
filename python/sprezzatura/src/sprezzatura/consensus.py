"""Reusable FP64 sparse constraints with weighted group offsets eliminated."""

import ctypes as ct
import operator
import sys
import weakref
from array import array
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import EngineError
from ._native import number as _number

_Size = ct.c_size_t
_Ptr = ct.c_void_p
_Floats = ct.POINTER(ct.c_double)
_Indices = ct.POINTER(_Size)
_Groups = ct.POINTER(ct.c_int64)
_Error = ct.POINTER(ct.c_char)
_SIZE_CODE = "Q" if ct.sizeof(_Size) == 8 else "I"
_DOUBLE_SIZE = ct.sizeof(ct.c_double)
_EXACT_FLOAT_ARRAY_CODES = frozenset("fbBhHiI")
_INT64_ARRAY_CODES = frozenset("lLqQ")
_SIGNED_INT_ARRAY_CODES = frozenset("bhilq")
_UNSIGNED_INT_ARRAY_CODES = frozenset("BHILQ")
_APPLY, _ADJOINT, _CENTER_WEIGHT, _MATVEC, _RHS, _DIAGONAL, _RESIDUAL, _ENERGY = range(
    8
)


def _numpy():
    try:
        import numpy as np
    except ImportError:
        return None
    return np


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
            _Groups,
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


def _doubles_ndarray(np, values):
    if values.ndim != 1:
        raise ValueError("expected a 1D array")
    kind = values.dtype.kind
    if kind == "O":
        return None
    if kind not in ("f", "i", "u"):
        raise TypeError("expected a real scalar")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        arr = np.require(values, dtype=np.float64, requirements=["C", "A"])
        if kind == "f":
            if values.dtype.itemsize > 8 and not np.array_equal(
                values, arr.astype(values.dtype), equal_nan=True
            ):
                raise ValueError("floating point value loses precision in FP64")
        elif values.dtype.itemsize > 4 and values.size:
            limit = 18446744073709551616.0 if kind == "u" else 9223372036854775808.0
            if (arr >= limit).any() or (arr.astype(values.dtype) != values).any():
                raise ValueError("integer cannot be represented exactly as FP64")
    return arr.ctypes.data_as(_Floats), len(arr), arr


def _doubles(values: Sequence[float]):
    if isinstance(values, array):
        code = values.typecode
        if code == "d":
            return (ct.c_double * len(values)).from_buffer(values), len(values), values
        if code in _EXACT_FLOAT_ARRAY_CODES:
            np = _numpy()
            if np is not None:
                arr = np.asarray(values, dtype=np.float64)
                return arr.ctypes.data_as(_Floats), len(arr), arr
            data = array("d", values)
            return (ct.c_double * len(data)).from_buffer(data), len(data), data
        if code in _INT64_ARRAY_CODES:
            np = _numpy()
            if np is not None:
                return _doubles_ndarray(np, np.asarray(values))
        else:
            raise TypeError("expected a real scalar")
    else:
        np = _numpy()
        if np is not None and isinstance(values, np.ndarray):
            result = _doubles_ndarray(np, values)
            if result is not None:
                return result
    data = array("d", map(_number, values))
    return (ct.c_double * len(data)).from_buffer(data), len(data), data


def _indices_ndarray(np, values):
    if values.ndim != 1:
        raise ValueError("expected a 1D array")
    kind = values.dtype.kind
    if kind == "O":
        return None
    if kind not in ("i", "u"):
        raise TypeError("expected an integer index")
    if values.size:
        if kind == "i" and (values < 0).any():
            raise ValueError("index outside signed range")
        if (
            kind == "u"
            and values.dtype.itemsize >= ct.sizeof(_Size)
            and (values > np.uintp(sys.maxsize)).any()
        ):
            raise ValueError("index outside signed range")
        if (
            kind == "i"
            and values.dtype.itemsize > ct.sizeof(_Size)
            and (values > sys.maxsize).any()
        ):
            raise ValueError("index outside signed range")
    if values.dtype == np.dtype(np.intp):
        values = values.view(np.uintp)
    arr = np.require(values, dtype=np.uintp, requirements=["C", "A"])
    return arr.ctypes.data_as(_Indices), len(arr), arr


def _indices(values: Sequence[int]):
    if isinstance(values, array):
        code = values.typecode
        if (
            code not in _SIGNED_INT_ARRAY_CODES
            and code not in _UNSIGNED_INT_ARRAY_CODES
        ):
            raise TypeError("expected an integer index")
        if code == _SIZE_CODE:
            np = _numpy()
            if np is not None:
                view = np.asarray(values)
                if view.size and (view > np.uintp(sys.maxsize)).any():
                    raise ValueError("index outside signed range")
            elif values and max(values) > sys.maxsize:
                raise ValueError("index outside signed range")
            return (_Size * len(values)).from_buffer(values), len(values), values
        np = _numpy()
        if np is not None:
            return _indices_ndarray(np, np.asarray(values))
        if values:
            if code in _SIGNED_INT_ARRAY_CODES and min(values) < 0:
                raise ValueError("index outside signed range")
            if max(values) > sys.maxsize:
                raise ValueError("index outside signed range")
        data = array(_SIZE_CODE, values)
        return (_Size * len(data)).from_buffer(data), len(data), data
    np = _numpy()
    if np is not None and isinstance(values, np.ndarray):
        result = _indices_ndarray(np, values)
        if result is not None:
            return result
    data = array(_SIZE_CODE, map(_integer, values))
    return (_Size * len(data)).from_buffer(data), len(data), data


def _groups_ndarray(np, values, rows: int):
    if values.ndim != 1:
        raise ValueError("expected a 1D array")
    kind = values.dtype.kind
    if kind == "O":
        return None
    if kind not in ("i", "u"):
        raise TypeError("expected an integer index")
    if values.size:
        if kind == "i" and (values < -1).any():
            raise ValueError("index outside signed range")
        if (
            kind == "u"
            and values.dtype.itemsize >= ct.sizeof(_Size)
            and (values > np.uint64(sys.maxsize)).any()
        ):
            raise ValueError("index outside signed range")
        if (
            kind == "i"
            and values.dtype.itemsize > ct.sizeof(_Size)
            and (values > sys.maxsize).any()
        ):
            raise ValueError("index outside signed range")
    if len(values) != rows:
        raise ValueError("expected one group ID per row")
    arr = np.require(values, dtype=np.int64, requirements=["C", "A"])
    return arr.ctypes.data_as(_Groups), arr


def _groups(groups: Sequence[int] | None, rows: int):
    np = _numpy()
    if groups is None:
        if np is not None:
            arr = np.full(rows, -1, dtype=np.int64)
            return arr.ctypes.data_as(_Groups), arr
        ids = array("q", [-1]) * rows
        return (ct.c_int64 * rows).from_buffer(ids), ids
    if isinstance(groups, array):
        code = groups.typecode
        if (
            code not in _SIGNED_INT_ARRAY_CODES
            and code not in _UNSIGNED_INT_ARRAY_CODES
        ):
            raise TypeError("expected an integer index")
        if code == "q":
            if np is not None:
                view = np.asarray(groups)
                if view.size and (view < -1).any():
                    raise ValueError("index outside signed range")
                if (
                    view.size
                    and view.dtype.itemsize > ct.sizeof(_Size)
                    and (view > sys.maxsize).any()
                ):
                    raise ValueError("index outside signed range")
            elif groups and (min(groups) < -1 or max(groups) > sys.maxsize):
                raise ValueError("index outside signed range")
            if len(groups) != rows:
                raise ValueError("expected one group ID per row")
            return (ct.c_int64 * rows).from_buffer(groups), groups
        if np is not None:
            return _groups_ndarray(np, np.asarray(groups), rows)
        if groups:
            if code in _SIGNED_INT_ARRAY_CODES and min(groups) < -1:
                raise ValueError("index outside signed range")
            if max(groups) > sys.maxsize:
                raise ValueError("index outside signed range")
        if len(groups) != rows:
            raise ValueError("expected one group ID per row")
        ids = array("q", groups)
        return (ct.c_int64 * rows).from_buffer(ids), ids
    if np is not None and isinstance(groups, np.ndarray):
        result = _groups_ndarray(np, groups, rows)
        if result is not None:
            return result
    ids = array("q", (_integer(g, -1) for g in groups))
    if len(ids) != rows:
        raise ValueError("expected one group ID per row")
    return (ct.c_int64 * rows).from_buffer(ids), ids


def _buffer_address(ptr: Any) -> int:
    return ct.cast(ptr, ct.c_void_p).value or 0


def _check_no_alias(
    out_addr: int, out_count: int, inputs: tuple[tuple[Any, int], ...]
) -> None:
    out_bytes = out_count * _DOUBLE_SIZE
    if out_bytes == 0:
        return
    out_end = out_addr + out_bytes
    for in_ptr, in_count in inputs:
        in_bytes = in_count * _DOUBLE_SIZE
        if in_bytes == 0:
            continue
        in_addr = _buffer_address(in_ptr)
        if in_addr < out_end and out_addr < in_addr + in_bytes:
            raise ValueError("out buffer must not alias input buffer")


def _out_buffer(out: Any, count: int, *inputs: tuple[Any, int]):
    if isinstance(out, array):
        if out.typecode != "d":
            raise TypeError("out must be a float64 numpy.ndarray or array('d')")
        if len(out) != count:
            raise ValueError(f"out must have length {count}")
        _check_no_alias(out.buffer_info()[0], count, inputs)
        return (ct.c_double * count).from_buffer(out)
    np = _numpy()
    if np is not None and isinstance(out, np.ndarray):
        if out.dtype != np.dtype(np.float64):
            raise TypeError("out must have float64 dtype")
        if out.ndim != 1:
            raise ValueError("out must be a 1D array")
        if len(out) != count:
            raise ValueError(f"out must have length {count}")
        if not out.flags.c_contiguous or not out.flags.aligned:
            raise ValueError("out must be C-contiguous and aligned")
        if not out.flags.writeable:
            raise ValueError("out must be writable")
        _check_no_alias(out.ctypes.data, count, inputs)
        return out.ctypes.data_as(_Floats)
    raise TypeError("out must be a float64 numpy.ndarray or array('d')")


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
        offsets, n_offsets, _off_owner = _indices(indptr)
        columns, n_columns, _col_owner = _indices(indices)
        coeffs, n_coeffs, _coef_owner = _doubles(data)
        w, rows, _w_owner = _doubles(weights)
        b, n_b, _b_owner = _doubles(targets)
        if n_offsets != rows + 1 or n_columns != n_coeffs or n_b != rows:
            raise ValueError("inconsistent CSR or row lengths")
        group_ids, _g_owner = _groups(groups, rows)
        lib = _load(library)
        error = ct.create_string_buffer(256)
        address = lib.wf_consensus_create_v1(
            nodes,
            rows,
            n_columns,
            offsets,
            columns,
            coeffs,
            w,
            b,
            group_ids,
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
        ids, n_ids, _ids_owner = _indices(local_nodes)
        field, n_field, _field_owner = _doubles(previous)
        error = ct.create_string_buffer(256)
        address = self._lib.wf_consensus_restrict_v1(
            self._handle, n_ids, ids, n_field, field, error
        )
        local = object.__new__(ConsensusOperator)
        local._adopt(self._lib, address, error, n_ids, self._rows)
        return local

    def _evaluate(
        self, op: int, values: Sequence[float], count: int, *, out: Any = None
    ) -> Any:
        inputs, n_inputs, _in_owner = _doubles(values)
        if out is None:
            out_buf = (ct.c_double * count)()
            out_ptr: Any = out_buf
        else:
            out_buf = None
            out_ptr = _out_buffer(out, count, (inputs, n_inputs))
        error = ct.create_string_buffer(256)
        if self._lib.wf_consensus_eval_v1(
            self._handle, op, inputs, n_inputs, out_ptr, count, error
        ):
            raise EngineError(error.value.decode("utf-8", errors="replace"))
        return out if out is not None else tuple(out_buf)

    def apply(self, field: Sequence[float], *, out: Any = None) -> Any:
        return self._evaluate(_APPLY, field, self._rows, out=out)

    def adjoint(self, values: Sequence[float], *, out: Any = None) -> Any:
        return self._evaluate(_ADJOINT, values, self._nodes, out=out)

    def center_weight(self, values: Sequence[float], *, out: Any = None) -> Any:
        return self._evaluate(_CENTER_WEIGHT, values, self._rows, out=out)

    def matvec(self, field: Sequence[float], *, out: Any = None) -> Any:
        return self._evaluate(_MATVEC, field, self._nodes, out=out)

    def rhs(self, *, out: Any = None) -> Any:
        return self._evaluate(_RHS, (), self._nodes, out=out)

    def diagonal(self, *, out: Any = None) -> Any:
        return self._evaluate(_DIAGONAL, (), self._nodes, out=out)

    def residual(
        self,
        field: Sequence[float],
        center_weights: Sequence[float] | None = None,
        *,
        out: Any = None,
    ) -> Any:
        """Center each group without changing the operator or its energy weights."""
        if center_weights is None:
            return self._evaluate(_RESIDUAL, field, self._rows, out=out)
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
        values, n_values, _v_owner = _doubles(field)
        weights, n_weights, _w_owner = _doubles(center_weights)
        if out is None:
            out_buf = (ct.c_double * self._rows)()
            out_ptr: Any = out_buf
        else:
            out_buf = None
            out_ptr = _out_buffer(
                out, self._rows, (values, n_values), (weights, n_weights)
            )
        error = ct.create_string_buffer(256)
        if residual(
            self._handle,
            values,
            n_values,
            weights,
            n_weights,
            out_ptr,
            self._rows,
            error,
        ):
            raise EngineError(error.value.decode("utf-8", errors="replace"))
        return out if out is not None else tuple(out_buf)

    def energy(self, field: Sequence[float]) -> float:
        inputs, n_inputs, _in_owner = _doubles(field)
        out = ct.c_double()
        error = ct.create_string_buffer(256)
        if self._lib.wf_consensus_eval_v1(
            self._handle, _ENERGY, inputs, n_inputs, ct.byref(out), 1, error
        ):
            raise EngineError(error.value.decode("utf-8", errors="replace"))
        return out.value
