"""Host binding for the small-grid exact saved-field verifier."""

from __future__ import annotations

import ctypes as ct
import math
from typing import TYPE_CHECKING

from . import EngineError
from ._engine import library
from ._native import number
from .field import _Doubles, _Groups, _Indices, _indices, _real

if TYPE_CHECKING:
    from constraint_templates import StencilConstraints
    from numpy.typing import ArrayLike


class _Input(ct.Structure):
    _fields_ = [
        ("shape_zyx", ct.c_size_t * 3),
        ("nodes", ct.c_size_t),
        ("spacing_xyz", ct.c_double * 3),
        ("rtol", ct.c_double),
        ("target_xyz", _Doubles),
        ("weights", _Doubles),
        ("saved", _Doubles),
        ("fixed", _Doubles),
        ("rows", ct.c_size_t),
        ("width", ct.c_size_t),
        ("indices", _Indices),
        ("coefficients", _Doubles),
        ("row_weights", _Doubles),
        ("targets", _Doubles),
        ("groups", _Groups),
    ]


class _Report(ct.Structure):
    _fields_ = [
        ("residual_norm", ct.c_double),
        ("reference_norm", ct.c_double),
        ("relative_residual", ct.c_double),
        ("converged", ct.c_int),
        ("zero_reference", ct.c_int),
    ]


def _display(norm: float) -> float | None:
    return norm if math.isfinite(norm) else None


def verify(
    target: ArrayLike,
    weights: ArrayLike,
    spacing: ArrayLike,
    values: ArrayLike,
    fixed: ArrayLike,
    constraints: StencilConstraints | None,
    rtol: float,
) -> tuple[float | None, float | None, float | None, bool, bool]:
    """Measure free equations and compare squared norms before rounding.

    The caller separately compares the saved anchors with their declarations.
    Preserve the original stencil rows, including all members of each group.
    """
    import numpy as np

    saved = _real(values, "saved field")
    if saved.ndim != 3 or not 0 < saved.size <= 4096:
        raise ValueError("expected a small ZYX grid for exact verification")
    shape = saved.shape
    pitches = _real(spacing, "spacing", (3,))
    gradients = _real(target, "target", (*shape, 3))
    weight = _real(weights, "weights", shape)
    prescribed = _real(fixed, "fixed", shape, allow_nan=True)
    request = _Input(
        shape_zyx=shape,
        nodes=saved.size,
        spacing_xyz=tuple(pitches),
        rtol=number(rtol),
        target_xyz=gradients.ctypes.data_as(_Doubles),
        weights=weight.ctypes.data_as(_Doubles),
        saved=saved.ctypes.data_as(_Doubles),
        fixed=prescribed.ctypes.data_as(_Doubles),
    )
    if constraints is not None:
        indices = _indices(constraints._nodes, "stencil nodes", saved.size)
        if (
            constraints.shape != shape
            or indices.ndim != 2
            or not indices.shape[1]
            or indices.size > 8192
        ):
            raise ValueError("invalid stencil for exact verification")
        rows, width = indices.shape
        coeff = _real(constraints._coeff, "stencil coefficients", indices.shape)
        penalties = _real(constraints._weights, "stencil weights", (rows,))
        targets = _real(constraints._targets, "stencil targets", (rows,))
        groups = np.require(constraints._groups, requirements=["C", "A"])
        if groups.shape != (rows,) or groups.dtype != np.dtype(np.int64):
            raise ValueError("expected signed 64-bit stencil group IDs")
        request.rows, request.width = rows, width
        request.indices = indices.ctypes.data_as(_Indices)
        request.coefficients = coeff.ctypes.data_as(_Doubles)
        request.row_weights = penalties.ctypes.data_as(_Doubles)
        request.targets = targets.ctypes.data_as(_Doubles)
        request.groups = groups.ctypes.data_as(_Groups)

    run = library().wf_exact_verify_v1
    run.argtypes = [ct.POINTER(_Input), ct.POINTER(_Report), ct.POINTER(ct.c_char)]
    run.restype = ct.c_int
    result = _Report()
    error = ct.create_string_buffer(256)
    if run(ct.byref(request), ct.byref(result), error):
        raise EngineError(error.value.decode("utf-8", errors="replace"))
    return (
        _display(result.residual_norm),
        _display(result.reference_norm),
        _display(result.relative_residual),
        bool(result.converged),
        bool(result.zero_reference),
    )
