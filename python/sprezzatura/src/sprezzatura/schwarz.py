"""Resident binary64 Schwarz-preconditioned flexible CG on the host engine."""

from __future__ import annotations

import ctypes as ct
import math
import time
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import EngineError
from ._engine import library
from .field import _POLICIES, _bind_pairs, _Doubles, _Input, _pair_weight, _real

_Size = ct.c_size_t
_Callback = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, _Size, ct.c_double)
_History = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, _Size, _Doubles)
_REASONS = ("converged", "maxiter", "breakdown", "field_accuracy")


class _Settings(ct.Structure):
    _fields_ = [
        ("chunk", _Size),
        ("halo", _Size),
        ("coarse_factor", _Size),
        ("direct_coarse_limit", _Size),
        ("local_maxiter", _Size),
        ("local_rtol", ct.c_double),
        ("field_atol", ct.c_double),
        ("coarse_kind", ct.c_int),
        ("preconditioner", ct.c_int),
        ("restricted", ct.c_int),
        ("reuse_local", ct.c_int),
    ]


class _Report(ct.Structure):
    _fields_ = [
        ("iterations", _Size),
        ("sweeps", _Size),
        ("tiles", _Size),
        ("local_solves", _Size),
        ("local_iterations", _Size),
        ("nonconverged", _Size),
        ("coarse_size", _Size),
        ("coarse_nnz", _Size),
        ("relative_residual", ct.c_double),
        ("residual_norm", ct.c_double),
        ("residual_scale", ct.c_double),
        ("field_residual_norm", ct.c_double),
        ("field_residual_upper", ct.c_double),
        ("field_error_bound", ct.c_double),
        ("local_rtol", ct.c_double),
        ("local_seconds", ct.c_double),
        ("coarse_seconds", ct.c_double),
        ("reason", ct.c_int),
        ("coarse_iterative", ct.c_int),
    ]


def _run(
    problem: _Input,
    settings: _Settings,
    field: NDArray[np.float64],
    callback: Callable[[dict[str, Any]], None] | None,
    progress: Callable[[dict[str, Any]], int | None] | None,
) -> tuple[_Report, list[float]]:
    watch = callback is not None or progress is not None
    try:
        solve = (
            library().wf_schwarz_solve_history_v1
            if not watch
            else library().wf_schwarz_solve_v1
        )
    except AttributeError as exc:
        raise EngineError("host library lacks native Schwarz solver v1") from exc
    solve.argtypes = [
        ct.POINTER(_Input),
        ct.POINTER(_Settings),
        _Doubles,
        _Size,
        ct.POINTER(_Report),
        _Callback if watch else _History,
        ct.c_void_p,
        ct.POINTER(ct.c_char),
    ]
    solve.restype = ct.c_int
    history: list[float] = []
    failures: list[BaseException] = []

    @_History
    def receive(_: Any, count: int, values: Any) -> int:
        try:
            if not values or not 0 < count <= problem.maxiter + 1:
                raise EngineError("incompatible native Schwarz history")
            history.extend(values[:count])
        except BaseException as exc:  # noqa: BLE001 - re-raise after crossing the C ABI
            failures.append(exc)
            return 1
        return 0

    @_Callback
    def report(_: Any, iteration: int, relative: float) -> int:
        try:
            history.append(relative)
            event = {"iteration": iteration, "relative_residual": relative}
            if progress is not None:
                decision = progress(event)
                if decision is not None and not isinstance(decision, int):
                    raise TypeError("progress must return an integer or None")
                return int(bool(decision))
            if callback is not None and iteration:
                callback(event)
        except BaseException as exc:  # noqa: BLE001 - re-raise after crossing the C ABI
            failures.append(exc)
            return 1
        return 0

    error = ct.create_string_buffer(256)
    state = _Report()
    status = solve(
        ct.byref(problem),
        ct.byref(settings),
        field.ctypes.data_as(_Doubles),
        problem.nodes,
        ct.byref(state),
        report if watch else receive,
        None,
        error,
    )
    if failures:
        raise failures[0]
    if status:
        raise EngineError(
            error.value.decode("utf-8", "replace") or "native Schwarz solve failed"
        )
    if (
        state.reason not in range(len(_REASONS))
        or not state.iterations <= state.sweeps <= problem.maxiter
        or state.local_solves != state.tiles * state.sweeps
        or len(history) != state.iterations + 1
        or not np.isfinite(field).all()
    ):
        raise EngineError("incompatible native Schwarz response")
    history[-1] = state.relative_residual
    return state, history


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def solve_schwarz(
    target_xyz: ArrayLike,
    weights: ArrayLike,
    spacing_xyz: ArrayLike = (1, 1, 1),
    pairs: ArrayLike | None = None,
    lam: float | None = None,
    fixed: ArrayLike | None = None,
    *,
    chunk: int,
    halo: int,
    coarse_factor: int | None = 8,
    coarse_kind: Literal["trilinear", "aggregation"] = "trilinear",
    rtol: float = 1e-6,
    maxiter: int = 50,
    field_atol: float | None = None,
    local_rtol: float | None = None,
    local_maxiter: int = 4000,
    local_preconditioner: Literal["jacobi", "amg", "geometric", "auto"] = "amg",
    device: str = "cpu",
    initial: ArrayLike | None = None,
    direct_coarse_limit: int = 200_000,
    restricted: bool = False,
    reuse_local: bool = True,
    callback: Callable[[dict[str, Any]], None] | None = None,
    progress: Callable[[dict[str, Any]], int | None] | None = None,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Solve a resident field using one eight-colour sweep per flexible CG step.

    The host engine builds the local preconditioners and the optional
    Galerkin coarse space. A callback receives completed outer iterations.
    Alternatively, progress receives iteration zero and each completed step.
    Return a nonzero integer to abort the in-memory solve without a result.
    """
    start = time.perf_counter()
    if str(device) != "cpu":
        raise ValueError("native Schwarz requires the CPU")
    for value, minimum in (
        (chunk, 1),
        (halo, 0),
        (maxiter, 0),
        (local_maxiter, 0),
        (direct_coarse_limit, 0),
        (2 if coarse_factor is None else coarse_factor, 2),
    ):
        if type(value) is not int or not minimum <= value <= np.iinfo(np.uintp).max:
            raise ValueError("invalid Schwarz size or iteration limit")
    if type(restricted) is not bool or type(reuse_local) is not bool:
        raise ValueError("restricted and reuse_local must be boolean")
    if callback is not None and not callable(callback):
        raise ValueError("callback must be callable")
    if progress is not None and (not callable(progress) or callback is not None):
        raise ValueError("provide only one callable: progress or callback")
    if coarse_kind not in ("trilinear", "aggregation") or local_preconditioner not in (
        "jacobi",
        "amg",
        "geometric",
        "auto",
    ):
        raise ValueError("invalid Schwarz coarse space or local preconditioner")
    rtol = float(_real(rtol, "rtol", ()))
    lam = _pair_weight(pairs, lam)
    if field_atol is not None:
        field_atol = float(_real(field_atol, "field_atol", ()))
    local_rtol = (
        max(math.ulp(0.0), rtol / 100)
        if local_rtol is None
        else float(_real(local_rtol, "local_rtol", ()))
    )
    if (
        rtol <= 0
        or local_rtol <= 0
        or lam < 0
        or (field_atol is not None and field_atol <= 0)
    ):
        raise ValueError("Schwarz tolerances must be positive and lam nonnegative")
    target = _real(target_xyz, "target_xyz")
    if target.ndim != 4 or target.shape[3] != 3 or not target.size:
        raise ValueError("target_xyz must have nonempty shape (Z, Y, X, 3)")
    shape = target.shape[:3]
    if not halo and max(shape) > chunk:
        raise ValueError("a positive halo is required between multiple owned cores")
    weight = _real(weights, "weights", shape)
    spacing = _real(spacing_xyz, "spacing_xyz", (3,))
    if (weight <= 0).any() or (spacing <= 0).any():
        raise ValueError("weights and spacing_xyz must be positive")
    try:
        anchors = (
            np.full(shape, np.nan)
            if fixed is None
            else _real(fixed, "fixed", shape, allow_nan=True)
        )
    except ValueError as exc:
        if field_atol is not None:
            raise ValueError(
                f"field_atol requires declared fixed exactly in float64 ({exc})"
            ) from exc
        raise
    count = int(np.count_nonzero(np.isfinite(anchors)))
    gauge: dict[str, Any]
    if count:
        if callback is not None or progress is not None:
            anchors = anchors.copy()  # Used again for the SDK postcondition.
        gauge = {"kind": "fixed", "count": count}
    else:
        if fixed is not None:
            anchors = anchors.copy()
        anchors.flat[0] = 0
        gauge = {"kind": "zero", "flat_index": 0, "value": 0.0}
    problem = _Input(
        shape_zyx=shape,
        nodes=weight.size,
        spacing_xyz=tuple(spacing),
        target_xyz=target.ctypes.data_as(_Doubles),
        weights=weight.ctypes.data_as(_Doubles),
        fixed=anchors.ctypes.data_as(_Doubles),
        pair_weight=lam,
        rtol=rtol,
        maxiter=maxiter,
        device=-1,
    )
    if initial is not None:
        guess = _real(initial, "initial", shape)
        problem.initial = guess.ctypes.data_as(_Doubles)
    _bind_pairs(problem, pairs)
    settings = _Settings(
        chunk,
        halo,
        coarse_factor or 0,
        direct_coarse_limit,
        local_maxiter,
        local_rtol,
        field_atol or 0,
        coarse_kind == "aggregation",
        _POLICIES[local_preconditioner],
        restricted,
        reuse_local,
    )
    field = np.full(shape, np.nan)
    state, history = _run(problem, settings, field, callback, progress)
    if not np.all(np.isnan(anchors) | (field == anchors)):
        raise EngineError("native Schwarz result violates a fixed value")
    gate = field_atol is not None
    return field, {
        "backend": "native",
        "kernel": "native-cpu-v1",
        "device": "cpu",
        "dtype": "float64",
        "rtol": rtol,
        "maxiter": maxiter,
        "converged": state.reason == 0,
        "reason": _REASONS[state.reason],
        "convergence_criterion": "residual_and_field_error_bound"
        if gate
        else "residual",
        "iterations": state.iterations,
        "sweeps": state.sweeps,
        "relative_residual": _finite(state.relative_residual),
        "residual_norm": _finite(state.residual_norm),
        "residual_scale": _finite(state.residual_scale),
        "field_residual_norm": _finite(state.field_residual_norm) if gate else None,
        "field_residual_upper": _finite(state.field_residual_upper) if gate else None,
        "field_atol": field_atol,
        "field_error_bound": _finite(state.field_error_bound) if gate else None,
        "max_anchor_error": 0.0 if gate else None,
        "residual_history": [_finite(v) for v in history],
        "gauge": gauge,
        "tiles": state.tiles,
        "chunk": chunk,
        "halo": halo,
        "coarse": None
        if not state.coarse_size
        else {
            "kind": coarse_kind,
            "factor": coarse_factor,
            "size": state.coarse_size,
            "nnz": state.coarse_nnz,
            "method": "amg-pcg" if state.coarse_iterative else "direct",
            "setup_s": state.coarse_seconds,
        },
        "local": {
            "local_solves": state.local_solves,
            "local_iterations": state.local_iterations,
            "local_seconds": state.local_seconds,
            "nonconverged": state.nonconverged,
            "preconditioner": local_preconditioner,
            "rtol": state.local_rtol,
            "maxiter": local_maxiter,
        },
        "elapsed_s": time.perf_counter() - start,
    }
