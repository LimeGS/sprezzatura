"""In-process FP64 field solves using the explicit CPU or CUDA library."""

from __future__ import annotations

import ctypes as ct
import math
import os
import re
import time
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from . import EngineError, _sha
from ._native import number

if TYPE_CHECKING:
    import numpy as np
    from constraint_templates import StencilConstraints
    from field_constraints import QuadraticConstraints
    from numpy.typing import ArrayLike, NDArray
    from torch import Tensor
    from torch import device as TorchDevice

    Operand = ArrayLike | Tensor


class FieldInfo(TypedDict):
    """JSON-compatible receipt for a native Jacobi PCG solve."""

    converged: bool
    convergence_criterion: Literal["residual"]
    iterations: int
    relative_residual: float | None
    residual_norm: float
    residual_scale: float
    gauge: dict[str, str | int | float]
    reason: Literal["converged", "maxiter"]
    dtype: Literal["float64"]
    preconditioner: Literal["jacobi"]
    preconditioner_metadata: dict[str, Literal["jacobi"]]
    backend: Literal["native"]
    device: str
    kernel: Literal["native-cpu-v1", "native-cuda-v1"]
    library_sha256: str
    elapsed_s: float


_Size = ct.c_size_t
_Indices = ct.POINTER(_Size)
_Doubles = ct.POINTER(ct.c_double)
_Groups = ct.POINTER(ct.c_int64)


class _Input(ct.Structure):
    """wf_field_input_v1 from engine/include/wf/field.h."""

    _fields_ = [
        ("shape_zyx", _Size * 3),
        ("nodes", _Size),
        ("spacing_xyz", ct.c_double * 3),
        ("target_xyz", _Doubles),
        ("weights", _Doubles),
        ("fixed", _Doubles),
        ("initial", _Doubles),
        ("reference", _Doubles),
        ("reference_weight", _Doubles),
        ("pair_count", _Size),
        ("pairs", _Indices),
        ("pair_weight", ct.c_double),
        ("rows", _Size),
        ("nnz", _Size),
        ("indptr", _Indices),
        ("indices", _Indices),
        ("data", _Doubles),
        ("row_weights", _Doubles),
        ("targets", _Doubles),
        ("groups", _Groups),
        ("rtol", ct.c_double),
        ("maxiter", _Size),
        ("device", ct.c_int),
    ]


class _Report(ct.Structure):
    _fields_ = [
        ("iterations", _Size),
        ("residual_norm", ct.c_double),
        ("residual_scale", ct.c_double),
        ("converged", ct.c_int),
    ]


def _run(lib: ct.CDLL, request: _Input, output: Any) -> _Report:
    report = _Report()
    error = ct.create_string_buffer(256)
    if lib.wf_field_solve_v1(
        ct.byref(request), output, request.nodes, ct.byref(report), error
    ):
        raise EngineError(
            error.value.decode("utf-8", errors="replace") or "native field solve failed"
        )
    norm, scale = report.residual_norm, report.residual_scale
    if (
        not math.isfinite(norm)
        or norm < 0
        or not math.isfinite(scale)
        or scale <= 0
        or report.iterations > request.maxiter
        or report.converged != int(norm <= request.rtol * scale)
        or (not report.converged and report.iterations != request.maxiter)
    ):
        raise EngineError("incompatible native field response")
    return report


@cache
def _probe(lib: ct.CDLL, ordinal: int) -> None:
    # The two libraries export the same symbol. Exercise one free equation
    # on the requested device after admission and before the first solve.
    request = _Input(
        shape_zyx=(1, 1, 2),
        nodes=2,
        spacing_xyz=(1, 1, 1),
        target_xyz=(ct.c_double * 6)(1, 0, 0, 1, 0, 0),
        weights=(ct.c_double * 2)(1, 1),
        fixed=(ct.c_double * 2)(7, math.nan),
        rtol=1e-12,
        maxiter=1,
        device=ordinal,
    )
    output = (ct.c_double * 2)()
    if not _run(lib, request, output).converged or output[:] != [7, 8]:
        raise EngineError("native field device probe failed")


def _stamp(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@cache
def _identity(path: Path) -> tuple[tuple[int, ...], str]:
    return _stamp(path), _sha(path)


@cache
def _load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.wf_field_solve_v1.argtypes = [
        ct.POINTER(_Input),
        _Doubles,
        _Size,
        ct.POINTER(_Report),
        ct.POINTER(ct.c_char),
    ]
    lib.wf_field_solve_v1.restype = ct.c_int
    return lib


def _ordinal(device: str | TorchDevice) -> int:
    name = str(device)
    if name == "cpu":
        return -1
    match = re.fullmatch(r"cuda(?::(0|[1-9][0-9]*))?", name)
    if not match or (index := int(match[1] or 0)) > 2**31 - 1:
        raise ValueError("device must be cpu, cuda or cuda:<nonnegative int32>")
    return index


def _library(ordinal: int, probe: bool) -> tuple[ct.CDLL | None, str]:
    key = "WF_SOLVER_LIBRARY" if ordinal < 0 else "WF_CUDA_LIBRARY"
    configured = os.environ.get(key)
    if not configured:
        raise EngineError(f"set {key} to the matching native field library")
    try:
        path = Path(configured).resolve(strict=True)
        if not path.is_file():
            raise EngineError(f"{key} must name a file")
        stamp, digest = _identity(path)
        lib = _load(path) if probe else None
        # A dynamic loader can reuse the old mapping after a file replacement.
        if _stamp(path) != stamp:
            raise EngineError(
                f"{key} changed since identification, restart the process"
            )
    except (AttributeError, OSError, ValueError) as exc:
        raise EngineError(
            f"cannot load native field v1 from {key}={configured}"
        ) from exc
    if lib is not None:
        _probe(lib, ordinal)
    return lib, digest


def library_digest(device: str | TorchDevice, *, probe: bool = True) -> str:
    """Return the library SHA-256. Use probe=False before device admission.

    With probing disabled this reads the file without loading any shared object.
    Only the default device probe establishes that a matching backend can run.
    """
    if type(probe) is not bool:
        raise ValueError("probe must be boolean")
    return _library(_ordinal(device), probe)[1]


def _host(value: Any) -> Any:
    if hasattr(value, "detach"):
        if value.is_complex():
            raise ValueError("field operands must be real")
        cpu = value.detach().cpu()
        # Widening is exact and supports floating types NumPy cannot view.
        return (cpu.double() if cpu.is_floating_point() else cpu).numpy()
    return value


def _real(
    value: Operand,
    name: str,
    shape: tuple[int, ...] | None = None,
    *,
    allow_nan: bool = False,
) -> NDArray[np.float64]:
    import numpy as np

    value = _host(value)
    try:
        # A mixed sequence can lose a large integer during dtype inference.
        if isinstance(value, (list, tuple)):

            def scalar(item: Any) -> float:
                if isinstance(item, np.generic):
                    if item.dtype.kind not in "iuf":
                        raise TypeError("expected a real NumPy scalar")
                    # Wider NaNs never compare equal after conversion. The
                    # finiteness check below admits them only in fixed.
                    if item.dtype.kind == "f" and np.isnan(item):
                        return math.nan
                elif not isinstance(item, (int, float)):
                    raise TypeError("expected an integer or floating-point scalar")
                return number(item)

            items = np.asarray(value, dtype=object)
            source = np.fromiter(map(scalar, items.flat), dtype=np.float64).reshape(
                items.shape
            )
        else:
            source = np.asarray(value)
        if source.dtype.kind not in "iuf":
            raise ValueError("real numeric data required")
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            result = np.require(source, dtype=np.float64, requirements=["C", "A"])
            if (
                source.dtype.kind in "iu" or source.dtype.itemsize > 8
            ) and not np.array_equal(
                source, result.astype(source.dtype), equal_nan=True
            ):
                raise ValueError("precision loss")
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(
            f"{name} requires integers or floating-point values exactly representable in float64"
        ) from exc
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    invalid = np.isinf(result).any() if allow_nan else not np.isfinite(result).all()
    if invalid:
        raise ValueError(f"{name} contains nonfinite values")
    return result


def _indices(value: Operand, name: str, limit: int) -> NDArray[np.uintp]:
    import numpy as np

    source = np.asarray(_host(value))
    if source.dtype.kind not in "iu" or (source < 0).any() or (source >= limit).any():
        raise ValueError(f"{name} requires integer indices in [0, {limit})")
    return np.require(source, dtype=np.uintp, requirements=["C", "A"])


def _no_exterior(nodes: NDArray[np.int64]) -> NDArray[np.float64]:
    raise ValueError("full-grid stencil restriction requested exterior nodes")


def _bind_rows(
    request: _Input, constraints: Any, shape: tuple[int, ...], need_gauge: bool
) -> tuple[bool, tuple[NDArray[Any], ...]]:
    """Keep array owners alive after assigning their pointers to the structure."""
    import numpy as np

    if constraints is None:
        return False, ()
    if not hasattr(constraints, "matrix"):
        if getattr(constraints, "shape", None) != shape or not callable(
            getattr(constraints, "restrict", None)
        ):
            raise ValueError(
                "expected matching QuadraticConstraints or StencilConstraints"
            )
        constraints = constraints.restrict((0, 0, 0), shape, _no_exterior)
        if constraints is None:
            return False, ()
    if not all(hasattr(constraints, key) for key in ("weights", "targets", "groups")):
        raise ValueError("constraint rows require weights, targets and groups")
    matrix = constraints.matrix
    if (
        getattr(matrix, "format", None) != "csr"
        or len(matrix.shape) != 2
        or matrix.shape[1] != request.nodes
    ):
        raise ValueError("expected a CSR constraint matrix matching the grid")
    rows, nnz = matrix.shape[0], len(matrix.data)
    offsets = _indices(matrix.indptr, "indptr", nnz + 1)
    columns = _indices(matrix.indices, "indices", request.nodes)
    if (
        offsets.shape != (rows + 1,)
        or offsets[0] != 0
        or offsets[-1] != nnz
        or (offsets[1:] < offsets[:-1]).any()
        or columns.shape != (nnz,)
    ):
        raise ValueError("invalid CSR constraint offsets or indices")
    # A cached SciPy canonical-format flag can be stale after an index edit.
    unordered = columns[1:] <= columns[:-1]
    starts = offsets[1:-1]
    unordered[starts[(starts > 0) & (starts < nnz)] - 1] = False
    if unordered.any():
        raise ValueError("CSR columns must be sorted and distinct within each row")
    data = _real(matrix.data, "constraint coefficients", (nnz,))
    weights = _real(constraints.weights, "constraint weights", (rows,))
    targets = _real(constraints.targets, "constraint targets", (rows,))
    labels = np.asarray(constraints.groups)
    if (
        labels.shape != (rows,)
        or labels.dtype.kind not in "iu"
        or (labels < -1).any()
        or (labels > np.iinfo(np.int64).max).any()
        or (weights < 0).any()
    ):
        raise ValueError("invalid constraint weights or groups")
    groups = np.require(labels, dtype=np.int64, requirements=["C", "A"])
    if groups.size and groups.max() >= rows:
        groups = groups.copy()
        use = groups >= 0
        groups[use] = np.unique(groups[use], return_inverse=True)[1]
    request.rows, request.nnz = rows, nnz
    request.indptr = offsets.ctypes.data_as(_Indices)
    request.indices = columns.ctypes.data_as(_Indices)
    request.data = data.ctypes.data_as(_Doubles)
    request.row_weights = weights.ctypes.data_as(_Doubles)
    request.targets = targets.ctypes.data_as(_Doubles)
    request.groups = groups.ctypes.data_as(_Groups)
    # Use Core's exact witness check only if there is no stronger anchor.
    if need_gauge and not callable(getattr(constraints, "constant_gauge", None)):
        raise ValueError("unanchored constraint provider needs constant_gauge")
    anchored = need_gauge and bool(constraints.constant_gauge(np.float64))
    return anchored, (offsets, columns, data, weights, targets, groups)


def solve_field(
    target_xyz: Operand,
    weights: Operand,
    spacing_xyz: Operand = (1, 1, 1),
    pairs: Operand | None = None,
    lam: float = 3.0,
    fixed: Operand | None = None,
    reference: Operand | None = None,
    reference_weight: Operand = 0.0,
    initial: Operand | None = None,
    device: str | TorchDevice = "cpu",
    rtol: float = 1e-5,
    maxiter: int | np.integer[Any] = 4000,
    constraints: QuadraticConstraints | StencilConstraints | None = None,
    *,
    dtype: Literal["float64"] = "float64",
    prepared: None = None,
    return_tensor: Literal[False] = False,
    preconditioner: Literal["jacobi"] = "jacobi",
    kernel: None = None,
    field_atol: None = None,
) -> tuple[NDArray[np.float64], FieldInfo]:
    """Solve a nonperiodic ZYX grid and report the true free residual.

    This native interface supports FP64 Jacobi PCG and returns a host array.
    Read info["converged"] before using the result. Budget exhaustion returns
    the current iterate. Invalid requests and backend failures raise.
    """
    start = time.perf_counter()
    if dtype != "float64" or preconditioner != "jacobi":
        raise ValueError("native field solves require float64 and jacobi")
    if (
        prepared is not None
        or return_tensor is not False
        or kernel is not None
        or field_atol is not None
    ):
        raise ValueError(
            "native solves do not support prepared, return_tensor, kernel or field_atol"
        )
    ordinal = _ordinal(device)
    try:
        import numpy as np
    except ImportError as exc:
        raise EngineError("install NumPy to use the field solver") from exc
    if (
        not isinstance(maxiter, (int, np.integer))
        or isinstance(maxiter, bool)
        or not 0 <= int(maxiter) <= np.iinfo(np.uintp).max
    ):
        raise ValueError("maxiter must be a nonnegative size_t")
    tolerance = float(_real(rtol, "rtol", ()))
    strength = float(_real(lam, "lam", ()))
    if tolerance <= 0 or strength < 0:
        raise ValueError("rtol must be positive and lam nonnegative")
    target = _real(target_xyz, "target_xyz")
    if target.ndim != 4 or target.shape[3] != 3 or not target.size:
        raise ValueError("target_xyz must have nonempty shape (Z, Y, X, 3)")
    shape = target.shape[:3]
    weight = _real(weights, "weights", shape)
    spacing = _real(spacing_xyz, "spacing_xyz", (3,))
    if (weight <= 0).any() or (spacing <= 0).any():
        raise ValueError("weights and spacing_xyz must be positive")
    request = _Input(
        shape_zyx=shape,
        nodes=weight.size,
        spacing_xyz=tuple(spacing),
        target_xyz=target.ctypes.data_as(_Doubles),
        weights=weight.ctypes.data_as(_Doubles),
        pair_weight=strength,
        rtol=tolerance,
        maxiter=int(maxiter),
        device=ordinal,
    )
    if initial is not None:
        guess = _real(initial, "initial", shape)
        request.initial = guess.ctypes.data_as(_Doubles)
    if pairs is not None:
        raw = np.asarray(_host(pairs))
        if raw.shape not in ((0,), (0, 2)):
            if raw.ndim != 2 or raw.shape[1] != 2:
                raise ValueError("pairs must have shape (M, 2)")
            edges = _indices(raw, "pairs", weight.size)
            request.pair_count = len(edges)
            request.pairs = edges.ctypes.data_as(_Indices)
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

    anchors = (
        np.full(shape, np.nan)
        if fixed is None
        else _real(fixed, "fixed", shape, allow_nan=True)
    )
    count = int(np.count_nonzero(np.isfinite(anchors)))
    anchored, row_buffers = _bind_rows(
        request, constraints, shape, not (count or positive)
    )
    gauge: dict[str, str | int | float]
    if count:
        gauge = {"kind": "fixed", "count": count}
    elif positive:
        gauge = (
            {"kind": "reference", "weighting": "nodal", "count": positive}
            if penalty.ndim
            else {"kind": "reference", "weight": float(penalty)}
        )
    elif anchored:
        gauge = {"kind": "constraints"}
    else:
        if fixed is not None:
            anchors = anchors.copy()
        anchors.flat[0] = 0
        gauge = {"kind": "zero", "flat_index": 0, "value": 0.0}
    request.fixed = anchors.ctypes.data_as(_Doubles)
    lib, digest = _library(ordinal, probe=True)
    assert lib is not None
    field = np.full(shape, np.nan)
    report = _run(lib, request, field.ctypes.data_as(_Doubles))
    del row_buffers
    if not np.isfinite(field).all() or not np.all(
        np.isnan(anchors) | (field == anchors)
    ):
        raise EngineError("native field is nonfinite or violates an anchor")
    relative = report.residual_norm / report.residual_scale
    info: FieldInfo = {
        "converged": bool(report.converged),
        "convergence_criterion": "residual",
        "iterations": report.iterations,
        "relative_residual": relative if math.isfinite(relative) else None,
        "residual_norm": report.residual_norm,
        "residual_scale": report.residual_scale,
        "gauge": gauge,
        "reason": "converged" if report.converged else "maxiter",
        "dtype": "float64",
        "preconditioner": "jacobi",
        "preconditioner_metadata": {"kind": "jacobi"},
        "backend": "native",
        "device": "cpu" if ordinal < 0 else f"cuda:{ordinal}",
        "kernel": "native-cpu-v1" if ordinal < 0 else "native-cuda-v1",
        "library_sha256": digest,
        "elapsed_s": time.perf_counter() - start,
    }
    return field, info
