"""CPU FP64 native profiled Huber and lower-bound relation solves."""

from __future__ import annotations

import ctypes as ct
import math
import time
from functools import cache
from typing import TYPE_CHECKING, Any

from . import EngineError
from ._engine import library
from .energy import _request
from .field import (
    _POLICIES,
    _bind_rows,
    _Doubles,
    _host,
    _Indices,
    _indices,
    _Input,
    _Preconditioner,
    _real,
    _Report,
    _Size,
    error_text,
    library_digest,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class _Iteration(ct.Structure):
    _fields_ = [
        ("weight_change", ct.c_double),
        ("relative_residual", ct.c_double),
        ("active", _Size),
        ("measured", ct.c_int),
    ]


class _Result(ct.Structure):
    _fields_ = [
        ("inner", _Report),
        ("preconditioner", _Preconditioner),
        ("iterations", _Size),
        ("norm", ct.c_double),
        ("scale", ct.c_double),
        ("field_norm", ct.c_double),
        ("upper", ct.c_double),
        ("bound", ct.c_double),
        ("converged", ct.c_int),
        ("zero_gauge", ct.c_int),
    ]


@cache
def _bind(lib: ct.CDLL) -> Any:
    try:
        fn = lib.wf_relations_solve_v1
    except AttributeError as exc:
        raise EngineError("host library lacks native relation solver v1") from exc
    fn.argtypes = [
        ct.POINTER(_Input),
        ct.POINTER(_Input),
        ct.c_double,
        ct.c_double,
        _Size,
        ct.c_int,
        _Doubles,
        _Size,
        _Doubles,
        _Size,
        ct.POINTER(_Iteration),
        _Size,
        ct.POINTER(_Result),
        ct.POINTER(ct.c_char),
    ]
    fn.restype = ct.c_int
    return fn


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _positive(value: Any, name: str) -> float:
    result = float(_real(value, name, ()))
    if result <= 0:
        raise ValueError(f"positive {name} required")
    return result


def _grid_terms(
    request: _Input,
    shape: tuple[int, ...],
    pins: Any,
    pairs: Any,
    lam: float,
    reference: Any,
    reference_weight: Any,
) -> dict[str, Any]:
    import numpy as np

    request.pair_weight = float(_real(lam, "lam", ()))
    if request.pair_weight < 0:
        raise ValueError("lam must be nonnegative")
    if pairs is not None:
        raw = np.asarray(_host(pairs))
        if raw.shape not in ((0,), (0, 2)):
            if raw.ndim != 2 or raw.shape[1] != 2:
                raise ValueError("pairs must have shape (M, 2)")
            edge = _indices(raw, "pairs", request.nodes)
            request.pair_count = len(edge)
            request.pairs = edge.ctypes.data_as(_Indices)
            request.owners.append(edge)
    ref = None if reference is None else _real(reference, "reference", shape)
    penalty = _real(reference_weight, "reference_weight")
    if penalty.shape not in ((), shape) or (penalty < 0).any():
        raise ValueError("reference_weight must be a nonnegative scalar or ZYX array")
    positive = int(np.count_nonzero(penalty))
    if positive:
        if ref is None:
            raise ValueError("positive reference_weight requires reference")
        nodal = penalty if penalty.ndim else np.full(shape, float(penalty))
        request.reference = ref.ctypes.data_as(_Doubles)
        request.reference_weight = nodal.ctypes.data_as(_Doubles)
        request.owners.extend((ref, nodal))
    count = int(np.count_nonzero(np.isfinite(pins)))
    if count:
        return {"kind": "fixed", "count": count}
    if positive:
        return (
            {"kind": "reference", "weighting": "nodal", "count": positive}
            if penalty.ndim
            else {"kind": "reference", "weight": float(penalty)}
        )
    return {"kind": "constraints"}


def solve_with_relations(
    target: Any,
    weights: Any,
    spacing: Any = (1, 1, 1),
    constraints: Any = None,
    separation: Any = None,
    robust_delta: float | None = None,
    outer_iterations: int = 20,
    *,
    pairs: Any = None,
    lam: float = 3.0,
    fixed: Any = None,
    reference: Any = None,
    reference_weight: Any = 0.0,
    initial: Any = None,
    device: Any = "cpu",
    rtol: float = 1e-5,
    maxiter: int = 4000,
    dtype: str = "float64",
    prepared: Any = None,
    return_tensor: bool = False,
    preconditioner: str = "jacobi",
    field_atol: float | None = None,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Solve the entire IRLS/active-set loop and check the original score in C++.

    Relations must provide declared CSR matrices. Strict field-error bounds
    require a persistent quadratic anchor or a translation-invariant objective.
    Read info["converged"] before using the field.
    """
    import numpy as np

    start = time.perf_counter()
    if str(device) != "cpu" or dtype != "float64":
        raise ValueError("native relations require CPU and dtype='float64'")
    if prepared is not None or return_tensor is not False:
        raise ValueError("native relations do not support prepared or return_tensor")
    if preconditioner not in _POLICIES:
        raise ValueError(
            "native relations require jacobi, amg, spectral, geometric or auto"
        )
    if type(outer_iterations) is not int or not 1 <= outer_iterations <= np.iinfo(
        np.intp
    ).max // ct.sizeof(_Iteration):
        raise ValueError("invalid outer iterations")
    if (
        not isinstance(maxiter, (int, np.integer))
        or isinstance(maxiter, bool)
        or not 0 <= int(maxiter) <= np.iinfo(np.uintp).max
    ):
        raise ValueError("maxiter must be a nonnegative size_t")
    for term in (constraints, separation):
        if term is not None and not hasattr(term, "matrix"):
            raise ValueError("native relation rows must provide a CSR matrix")
    tolerance = _positive(rtol, "rtol")
    delta = 0.0 if robust_delta is None else _positive(robust_delta, "robust_delta")
    if constraints is None:
        delta = 0.0
    atol = 0.0 if field_atol is None else _positive(field_atol, "field_atol")
    weight = _real(weights, "weights")
    shape = weight.shape
    if weight.ndim != 3 or not weight.size or (weight <= 0).any():
        raise ValueError("positive ZYX weights required")
    guess = np.zeros(shape) if initial is None else _real(initial, "initial", shape)
    pins = (
        np.full(shape, np.nan)
        if fixed is None
        else _real(fixed, "fixed", shape, allow_nan=True)
    )
    if target is None:
        raise ValueError("missing relation target")
    request = _request(guess, pins, target, weight, spacing, constraints, tolerance)
    request.maxiter = int(maxiter)
    request.device = -1
    gauge = _grid_terms(request, shape, pins, pairs, lam, reference, reference_weight)
    lower = _Input(nodes=request.nodes)
    _, lower.owners = _bind_rows(lower, separation, shape, False)
    if separation is not None and (np.asarray(separation.groups) >= 0).any():
        raise ValueError("separation cannot have consensus groups")

    output = np.full(shape, np.nan)
    factors = np.full(request.rows, np.nan)
    report = _Result()
    history = (_Iteration * outer_iterations)()
    error = ct.create_string_buffer(256)
    digest = library_digest("cpu", probe=False)
    if _bind(library())(
        ct.byref(request),
        None if separation is None else ct.byref(lower),
        delta,
        atol,
        outer_iterations,
        _POLICIES[preconditioner],
        output.ctypes.data_as(_Doubles),
        output.size,
        factors.ctypes.data_as(_Doubles),
        factors.size,
        history,
        len(history),
        ct.byref(report),
        error,
    ):
        raise EngineError(
            error.value.decode(errors="replace") or "native relation solve failed"
        )
    inner = report.inner
    if report.zero_gauge:
        gauge = {"kind": "zero", "flat_index": 0, "value": 0.0}
    if (
        not 1 <= report.iterations <= outer_iterations
        or not history[report.iterations - 1].measured
        or inner.iterations > maxiter
        or not math.isfinite(inner.residual_scale)
        or inner.residual_scale <= 0
        or not math.isfinite(report.scale)
        or report.scale <= 0
        or not math.isfinite(report.norm)
        or not np.isfinite(output).all()
        or not np.all(np.isnan(pins) | (output == pins))
        or (report.zero_gauge and output.flat[0] != 0)
        or not np.all((factors > 0) & (factors <= 1))
    ):
        raise EngineError("incompatible native relation response")
    steps = [
        {
            "iteration": i + 1,
            "weight_change": item.weight_change,
            "active_separation": item.active,
            "stationary_relative_residual": _finite(item.relative_residual)
            if item.measured
            else None,
        }
        for i, item in enumerate(history[: report.iterations])
    ]
    relative = history[report.iterations - 1].relative_residual
    nonlinear = separation is not None or (delta > 0 and constraints is not None)
    criterion = "nonlinear_relative_residual" if nonlinear else "residual"
    accepted = bool(report.converged)
    if accepted != bool(
        inner.converged
        and (not nonlinear or relative <= tolerance)
        and (not atol or report.bound <= atol)
    ):
        raise EngineError("inconsistent native relation convergence")
    inner_reason = "converged" if inner.converged else "maxiter"
    reason = inner_reason
    if inner.converged and not report.converged:
        reason = (
            "field_accuracy"
            if atol and (not nonlinear or relative <= tolerance)
            else "outer_iteration_limit"
        )
    metadata: dict[str, Any] = {"kind": preconditioner}
    pc = report.preconditioner
    if preconditioner == "auto":
        metadata["kind"] = "spectral" if pc.spectral_kind else "jacobi"
    if preconditioner in ("amg", "geometric"):
        metadata.update(
            dtype="float64",
            setup="native",
            smoother="chebyshev",
            projected_groups=bool(pc.projected_groups),
        )
    elif metadata["kind"] == "spectral":
        kinds = {1: "point", 2: "faces", 3: "all_fixed"}
        metadata.update(kind=kinds[pc.spectral_kind], alpha=pc.alpha)
    info: dict[str, Any] = {
        "converged": accepted,
        "reason": reason,
        "iterations": inner.iterations,
        "gauge": gauge,
        "residual_norm": report.norm,
        "residual_scale": report.scale,
        "relative_residual": _finite(relative),
        "convergence_criterion": criterion,
        "inner_converged": bool(inner.converged),
        "inner_reason": inner_reason,
        "inner_residual_norm": inner.residual_norm,
        "inner_residual_scale": inner.residual_scale,
        "inner_relative_residual": _finite(inner.residual_norm / inner.residual_scale),
        "outer_converged": accepted,
        "outer_history": steps,
        "separation_violations": steps[-1]["active_separation"],
        "robust_factors": factors.tolist(),
        "preconditioner": preconditioner,
        "preconditioner_metadata": metadata,
        "backend": "native",
        "device": "cpu",
        "dtype": "float64",
        "kernel": "native-cpu-v1",
        "library_sha256": digest,
        "elapsed_s": time.perf_counter() - start,
        "limitation": "Soft order penalties and numerical convergence do not certify physical identity.",
    }
    if atol:
        info.update(
            field_atol=atol,
            field_residual_norm=_finite(report.field_norm),
            field_error_bound=_finite(report.bound),
            field_residual_upper=_finite(report.upper),
            max_anchor_error=0.0,
        )
        if nonlinear:
            info.update(
                field_anchor_error=0.0,
                convergence_criterion="nonlinear_residual_and_field_error_bound",
            )
    return output, info


@cache
def _bind_robust(lib: ct.CDLL) -> Any:
    try:
        fn = lib.wf_robust_weights_v1
    except AttributeError as exc:
        raise EngineError("host library lacks native robust weights v1") from exc
    fn.argtypes = [
        ct.POINTER(_Input),
        _Doubles,
        _Size,
        ct.c_double,
        _Doubles,
        _Size,
        _Doubles,
        _Doubles,
        _Size,
        ct.POINTER(ct.c_char),
    ]
    fn.restype = ct.c_int
    return fn


def robust_weights(
    x: Any,
    constraints: Any,
    robust_delta: float = 1.0,
    *,
    center_weights: Any = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate profiled Huber weights of the constraint rows at field x without a solve.

    constraints supplies the CSR observation rows as for solve_with_relations.
    Returns (effective, factors), one value per row, as wf_robust_weights_v1.
    center_weights, one nonnegative value per row, selects weighted profiled
    centers; absolute rows (group -1) are never centered.
    """
    import numpy as np

    field = _real(x, "x")
    if field.ndim != 3 or not field.size:
        raise ValueError("expected a nonempty ZYX field")
    if constraints is None or not hasattr(constraints, "matrix"):
        raise ValueError("native relation rows must provide a CSR matrix")
    delta = _positive(robust_delta, "robust_delta")
    request = _Input(shape_zyx=field.shape, nodes=field.size, device=-1)
    _, owners = _bind_rows(request, constraints, field.shape, False)
    rows = int(request.rows)
    centers = None
    if center_weights is not None:
        centers = _real(center_weights, "center_weights", (rows,))
        if (centers < 0).any():
            raise ValueError("center_weights must be nonnegative")
    effective = np.full(rows, np.nan)
    factors = np.full(rows, np.nan)
    error = ct.create_string_buffer(256)
    lib = library()
    failed = _bind_robust(lib)(
        ct.byref(request),
        field.ctypes.data_as(_Doubles),
        field.size,
        delta,
        None if centers is None else centers.ctypes.data_as(_Doubles),
        0 if centers is None else centers.size,
        effective.ctypes.data_as(_Doubles),
        factors.ctypes.data_as(_Doubles),
        rows,
        error,
    )
    del owners
    if failed:
        raise EngineError(error_text(lib, error) or "native robust weights failed")
    return effective, factors
