"""FFI for the native block scheduler. Callbacks run on the caller thread."""

from __future__ import annotations

import ctypes as ct
import weakref
from collections.abc import Callable
from enum import IntEnum
from functools import cache
from typing import Any

import numpy as np

from . import EngineError
from ._engine import library

_I = ct.c_int64
_Ints = ct.POINTER(_I)
_Reals = ct.POINTER(ct.c_double)
_Handle = ct.c_void_p
_Error = ct.POINTER(ct.c_char)
_Event = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_int, _I, _I, _I, _I)


class _Action(IntEnum):
    STOP = 0
    POLICY = 1
    BEGIN = 2
    PREPARE = 3
    REFRESH = 4
    SUBMIT = 5
    COLLECT = 6
    COMMIT = 7


@cache
def _bind(lib: ct.CDLL) -> ct.CDLL:
    def bind(name: str, *types: Any) -> None:
        fn = getattr(lib, f"wf_plan_{name}_v1")
        fn.argtypes = [_Handle, *types, _Error]
        fn.restype = ct.c_int

    try:
        lib.wf_plan_create_v1.argtypes = [
            _Ints,
            _I,
            _I,
            _Ints,
            _I,
            ct.c_int,
            ct.c_int,
            _Ints,
            _Ints,
            ct.c_size_t,
            ct.POINTER(_Handle),
            _Error,
        ]
        lib.wf_plan_create_v1.restype = ct.c_int
        lib.wf_plan_destroy_v1.argtypes = [_Handle]
        lib.wf_plan_destroy_v1.restype = None
        bind("bounds", _Ints, _Ints)
        bind("cursor", _I, _I, _I)
        bind(
            "coupling",
            ct.c_int,
            ct.c_size_t,
            ct.c_size_t,
            _Ints,
            _Reals,
            _Reals,
            _Ints,
            ct.POINTER(ct.c_uint),
        )
        bind("hazard", _I, _I, _Ints, ct.c_size_t, ct.POINTER(ct.c_int))
        bind("run", _I, _I, _I, _I, ct.c_uint, ct.c_int, _Event, ct.c_void_p)
    except AttributeError as exc:
        raise EngineError("host library lacks the native block scheduler") from exc
    return lib


def _call(function: Any, *args: Any) -> None:
    error = ct.create_string_buffer(256)
    if function(*args, error):
        raise ValueError(error.value.decode("utf-8", "replace"))


def _int64(value: int) -> int:
    if type(value) is not int or not 0 <= value < 1 << 63:
        raise ValueError("plan setting outside signed indexing capacity")
    return value


def _buffer(array: np.ndarray, dtype: type) -> Any:
    if array.dtype != dtype:
        raise ValueError("unexpected plan buffer dtype")
    data = np.require(array, requirements=["C", "A"])
    return data.ctypes.data_as(_Ints if dtype is np.int64 else _Reals)


class Plan:
    """One traversal with a C++-owned schedule and a shared timestamp table."""

    def __init__(
        self,
        keys: np.ndarray,
        shape: tuple[int, ...],
        chunk: int,
        halo: int,
        partial: bool,
        colours: int,
    ):
        if keys.ndim != 2 or keys.shape[1] != 3 or not len(keys):
            raise ValueError("order must contain Nx3 integer chunk keys")
        if len(shape) != 3 or not all(_int64(d) for d in shape) or not _int64(chunk):
            raise ValueError("invalid block geometry")
        if colours not in (0, 8):
            raise ValueError("invalid colour setting")
        self._lib = _bind(library())
        self.ordered = np.empty(keys.shape, np.int64)
        self.visit = np.empty(tuple((d - 1) // chunk + 1 for d in shape), np.int64)
        handle = _Handle()
        _call(
            self._lib.wf_plan_create_v1,
            (_I * 3)(*shape),
            chunk,
            _int64(halo),
            _buffer(keys, np.int64),
            len(keys),
            bool(partial),
            colours,
            _buffer(self.ordered, np.int64),
            _buffer(self.visit, np.int64),
            self.visit.size,
            ct.byref(handle),
        )
        # The plan writes new stamps during a guarded batch. Pin the storage
        # for the handle's lifetime, even if the Python owner is collected.
        weakref.finalize(handle, self._lib.wf_plan_destroy_v1, handle.value)
        self._handle = handle
        self._visitor = self.visit
        self.ordered.flags.writeable = self.visit.flags.writeable = False

    def bounds(self, key: np.ndarray) -> np.ndarray:
        if key.shape != (3,):
            raise ValueError("expected a ZYX chunk key")
        result = np.empty((4, 3), np.int64)
        _call(
            self._lib.wf_plan_bounds_v1,
            self._handle,
            _buffer(key, np.int64),
            _buffer(result, np.int64),
        )
        return result

    def validate_cursor(self, budget: int, sweep: int, block: int) -> None:
        _call(
            self._lib.wf_plan_cursor_v1,
            self._handle,
            _int64(budget),
            _int64(sweep),
            _int64(block),
        )

    def coupled(self, stencil: Any | None) -> int:
        """A missing stencil denotes a custom provider with opaque dependencies."""
        mask = ct.c_uint()
        if stencil is None:
            buffers = (1, 0, 0, None, None, None, None)
        else:
            nodes = stencil._nodes
            rows, width = nodes.shape
            if (
                stencil._coeff.shape != nodes.shape
                or stencil._groups.shape != (rows,)
                or stencil._weights.shape != (rows,)
            ):
                raise ValueError("invalid stencil layout")
            buffers = (
                0,
                rows,
                width,
                _buffer(nodes, np.int64),
                _buffer(stencil._coeff, np.float64),
                _buffer(stencil._weights, np.float64),
                _buffer(stencil._groups, np.int64),
            )
        _call(self._lib.wf_plan_coupling_v1, self._handle, *buffers, ct.byref(mask))
        return mask.value

    def _hazard(self, first: int, block: int, reads: list[np.ndarray]) -> bool:
        hazard = ct.c_int()
        for nodes in reads:
            _call(
                self._lib.wf_plan_hazard_v1,
                self._handle,
                first,
                block,
                _buffer(nodes, np.int64),
                nodes.size,
                ct.byref(hazard),
            )
            if hazard.value:
                return True
        return False

    def run(
        self,
        budget: int,
        sweep: int,
        block: int,
        workers: int,
        coupled: int,
        *,
        stop: Callable[[], bool],
        policy: Callable[[], bool] | None,
        begin: Callable[[int, int], bool | None],
        prepare: Callable[[int, int, int, list[np.ndarray] | None], bool],
        refresh: Callable[[int], None],
        submit: Callable[[int], None],
        collect: Callable[[int], None],
        commit: Callable[[int, int], None],
    ) -> bool:
        """Return True on completion or False after a controlled stop."""
        failure: BaseException | None = None

        @_Event
        def dispatch(
            _context: Any, event: int, current: int, i: int, stamp: int, first: int
        ) -> int:
            nonlocal failure
            try:
                action = _Action(event)
                if action == _Action.STOP:
                    return int(stop())
                if action == _Action.POLICY:
                    assert policy is not None
                    return int(policy())
                if action == _Action.BEGIN:
                    active = begin(current, i)
                    return 1 if active is None else 2 * int(active)
                if action == _Action.PREPARE:
                    reads: list[np.ndarray] | None = [] if first < i else None
                    if not prepare(current, i, stamp, reads):
                        return 1
                    if reads and self._hazard(first, i, reads):
                        return 2
                elif action == _Action.REFRESH:
                    refresh(i)
                elif action == _Action.SUBMIT:
                    submit(i)
                elif action == _Action.COLLECT:
                    collect(i)
                elif action == _Action.COMMIT:
                    commit(current, i)
                return 0
            except BaseException as exc:  # noqa: BLE001 - re-raised after crossing the C ABI
                # ctypes otherwise logs and swallows callback exceptions.
                failure = exc
                return -1

        if not 0 <= coupled <= 255:
            raise ValueError("invalid coupled colour mask")
        error = ct.create_string_buffer(256)
        status = self._lib.wf_plan_run_v1(
            self._handle,
            _int64(budget),
            _int64(sweep),
            _int64(block),
            _int64(workers),
            coupled,
            policy is not None,
            dispatch,
            None,
            error,
        )
        if failure is not None:
            raise failure
        if status == 2:
            return False
        if status:
            raise EngineError(error.value.decode("utf-8", "replace"))
        return True
