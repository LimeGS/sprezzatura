"""Borrow owned contiguous arrays for one synchronous C++ block operation."""

from __future__ import annotations

import ctypes as ct
from functools import cache
from typing import Any

import numpy as np

from . import EngineError
from ._engine import library

_Size = ct.c_size_t
_Point = _Size * 3
_Ptr = ct.c_void_p
_Count = ct.POINTER(_Size)


class _Geometry(ct.Structure):
    _fields_ = [
        ("shape", _Point),
        ("chunk", _Size),
        ("visit_count", _Size),
        ("visit", _Ptr),
        ("stamp", ct.c_int64),
        ("zero_gauge", ct.c_int),
    ]


class Progress(ct.Structure):
    """Candidate checkpoint cursor. Install it only after a successful commit."""

    _fields_ = [
        ("sweep", _Size),
        ("next_block", _Size),
        ("nonconverged", _Size),
        ("damped", _Size),
        ("largest_change", ct.c_double),
        ("minimum_step", ct.c_double),
        ("anchors_checked", ct.c_int),
    ]


@cache
def _configure(lib: ct.CDLL) -> ct.CDLL:
    geom = ct.POINTER(_Geometry)
    for name, types in (
        ("wf_prepare_crop_v1", [geom, _Point, _Point, _Size, _Ptr, _Ptr, _Ptr, _Ptr]),
        ("wf_exterior_v1", [geom, _Size, _Ptr, _Ptr, _Ptr, _Count, _Ptr, _Ptr]),
        ("wf_apply_exterior_v1", [_Size, _Ptr, _Size, _Ptr, _Ptr]),
        ("wf_gather_fixed_v1", [_Size, _Ptr, _Ptr, _Size, _Ptr, _Ptr, _Size, _Ptr]),
        (
            "wf_record_block_v1",
            [
                ct.POINTER(Progress),
                _Size,
                _Size,
                _Size,
                _Size,
                ct.c_int,
                ct.c_int,
                ct.c_double,
                ct.c_double,
            ],
        ),
    ):
        fn = getattr(lib, name)
        fn.argtypes = [*types, ct.POINTER(ct.c_char)]
        fn.restype = ct.c_int
    return lib


def _call(name: str, *args: Any) -> None:
    error = ct.create_string_buffer(256)
    if getattr(_configure(library()), name)(*args, error):
        raise EngineError(error.value.decode("utf-8", errors="replace"))


def _pointer(
    a: np.ndarray | None, n: int, dtype: type = np.float64, *, writable: bool = False
) -> int | None:
    if a is None:
        return None
    if (
        a.dtype != dtype
        or a.size != n
        or not a.flags.c_contiguous
        or not a.flags.aligned
        or (writable and not a.flags.writeable)
    ):
        raise ValueError("invalid native block buffer")
    return a.ctypes.data


def gather_fixed(
    out: np.ndarray,
    indices: np.ndarray | None,
    values: np.ndarray,
    local: np.ndarray,
    order: np.ndarray,
) -> None:
    """Read one chunk of dense or sparse fixed data into caller-owned memory."""
    n = values.size
    _call(
        "wf_gather_fixed_v1",
        n,
        _pointer(indices, n, np.int64),
        _pointer(values, n),
        local.size,
        _pointer(local, local.size, np.int64),
        _pointer(order, local.size, np.int64),
        out.size,
        _pointer(out, out.size, writable=True),
    )


class Blocks:
    """Common geometry shared with the sweep plan, including changing visit stamps."""

    def __init__(
        self,
        shape: tuple[int, int, int],
        chunk: int,
        visit: np.ndarray,
        zero_gauge: bool,
    ):
        self._shape = _Point(*shape)
        self._chunk = chunk
        self._visit = visit
        self._zero = zero_gauge

    def _geometry(self, stamp: int | None) -> _Geometry:
        return _Geometry(
            self._shape,
            self._chunk,
            self._visit.size,
            _pointer(self._visit, self._visit.size, np.int64),
            -1 if stamp is None else stamp,
            self._zero,
        )

    def prepare(
        self,
        lo: np.ndarray,
        hi: np.ndarray,
        current: np.ndarray,
        declared: np.ndarray | None,
        stamp: int,
        space: Any,
        correction: np.ndarray | None,
    ) -> np.ndarray:
        """Apply pending updates in place and return the local Dirichlet data."""
        interpolated = (
            None if correction is None else space.prolong_box(lo, hi, correction)
        )
        geometry = self._geometry(None if correction is None else stamp)
        fixed = np.empty_like(current)
        n = current.size
        _call(
            "wf_prepare_crop_v1",
            ct.byref(geometry),
            _Point(*lo),
            _Point(*hi),
            n,
            _pointer(declared, n),
            _pointer(interpolated, n),
            _pointer(current, n, writable=True),
            _pointer(fixed, n, writable=True),
        )
        return fixed

    def exterior(
        self,
        flat: np.ndarray,
        values: np.ndarray,
        declared: np.ndarray | None,
        stamp: int | None,
        space: Any,
        correction: np.ndarray | None,
    ) -> np.ndarray:
        """Resolve anchors before asking the coarse operator for pending nodes."""
        nodes = np.require(flat, np.int64, requirements=["C", "A"])
        n = nodes.size
        geometry = self._geometry(stamp)
        count = _Size()
        capacity = 0 if stamp is None else n
        indices = np.empty(capacity, np.int64)
        zyx = np.empty((capacity, 3), np.int64)
        _call(
            "wf_exterior_v1",
            ct.byref(geometry),
            n,
            nodes.ctypes.data,
            _pointer(declared, n),
            _pointer(values, n, writable=True),
            ct.byref(count),
            indices.ctypes.data,
            zyx.ctypes.data,
        )
        if count.value:
            delta = space.prolong_nodes(zyx[: count.value], correction)
            _call(
                "wf_apply_exterior_v1",
                n,
                values.ctypes.data,
                count.value,
                indices.ctypes.data,
                _pointer(delta, count.value),
            )
        return values


def advance(
    previous: dict[str, Any],
    sweep: int,
    block: int,
    blocks: int,
    first_exact: int,
    anchors_checked: bool,
    stats: dict[str, Any],
    solved: dict[str, Any],
    policy: str,
) -> Progress:
    info = solved["solver"]
    progress = Progress(
        previous["sweep"],
        previous["next_block"],
        previous.get("nonconverged_solves", 0),
        stats["damped"],
        previous["sweep_max_update"],
        stats["minimum"],
        anchors_checked,
    )
    _call(
        "wf_record_block_v1",
        ct.byref(progress),
        sweep,
        block,
        blocks,
        first_exact,
        bool(info["converged"]),
        policy == "continue" and info.get("reason") == "maxiter",
        solved["change"],
        solved["step"],
    )
    return progress
