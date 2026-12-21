"""In-process field solves using the explicit CPU or CUDA library."""

from __future__ import annotations

import ctypes as ct
import math
import os
import re
import time
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypedDict

from . import EngineError, _sha
from ._native import number

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray
    from torch import Tensor
    from torch import device as TorchDevice

    from .restrict import QuadraticConstraints, StencilConstraints

    Operand = ArrayLike | Tensor


Precision = Literal["float64", "float32"]


class _CertificateInfo(TypedDict, total=False):
    field_atol: float
    field_error_bound: float | None
    field_residual_upper: float | None
    field_residual_norm: float | None
    max_anchor_error: float


class FieldInfo(_CertificateInfo):
    """JSON-compatible receipt for a native PCG solve."""

    converged: bool
    convergence_criterion: Literal["residual", "residual_and_field_error_bound"]
    iterations: int
    relative_residual: float | None
    residual_norm: float
    residual_scale: float
    gauge: dict[str, str | int | float]
    reason: Literal["converged", "maxiter", "field_accuracy"]
    dtype: Precision
    preconditioner: Literal["jacobi", "spectral", "amg", "geometric", "auto"]
    preconditioner_metadata: dict[str, str | float | bool]
    backend: Literal["native"]
    device: str
    kernel: Literal["native-cpu-v1", "native-cuda-v1"]
    library_sha256: str
    elapsed_s: float


_Size = ct.c_size_t
_Indices = ct.POINTER(_Size)
_Doubles = ct.POINTER(ct.c_double)
_Groups = ct.POINTER(ct.c_int64)
_Points = ct.POINTER(ct.c_uint32)
CELL_NONE = 2**32 - 1
"""Absent point in FieldCells.first and FieldCells.second (WF_FIELD_CELL_NONE)."""


class FieldCells(NamedTuple):
    """Compact 2x2x2 cell description of the constraint rows (wf_field_cells_v1).

    base holds the lower corner node of each point and weights its eight
    coefficients (shape (points, 8)). Row i equals point first[i] minus point
    second[i]; CELL_NONE in first leaves the row in CSR form only and CELL_NONE
    in second omits the subtracted point. CUDA Jacobi solves only.
    """

    base: Any
    weights: Any
    first: Any
    second: Any


class _Cells(ct.Structure):
    _fields_ = [
        ("points", ct.c_size_t),
        ("base", _Points),
        ("weights", ct.POINTER(ct.c_double)),
        ("rows", ct.c_size_t),
        ("first", _Points),
        ("second", _Points),
    ]


class _CudaIdentity(ct.Structure):
    _fields_ = [
        ("uuid", ct.c_ubyte * 16),
        ("major", ct.c_int),
        ("minor", ct.c_int),
        ("runtime_version", ct.c_int),
        ("driver_version", ct.c_int),
    ]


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


class _Preconditioner(ct.Structure):
    _fields_ = [
        ("spectral_kind", ct.c_int),
        ("projected_groups", ct.c_int),
        ("alpha", ct.c_double),
    ]


class _Accuracy(ct.Structure):
    _fields_ = [
        ("factor", ct.c_double),
        ("residual_upper", ct.c_double),
        ("error_upper", ct.c_double),
        ("threshold", ct.c_double),
        ("nominal", ct.c_double),
        ("accepted", ct.c_int),
    ]


_POLICIES = {"jacobi": 0, "amg": 1, "spectral": 2, "geometric": 3, "auto": 4}


def solver_profile(
    name: Literal["native-v1", "python-v1"],
    method: Literal["pcg", "relations", "schwarz"],
) -> dict[str, Any]:
    """Read resident defaults from the host SDK. Pass the result as solver keyword arguments."""
    from ._engine import library
    from .schwarz import _Settings

    if name not in ("native-v1", "python-v1") or method not in (
        "pcg",
        "relations",
        "schwarz",
    ):
        raise ValueError("invalid resident solver profile or method")
    try:
        select = library().wf_solver_profile_v1
    except AttributeError as exc:
        raise EngineError("host library lacks resident solver profiles") from exc
    select.argtypes = [
        ct.c_char_p,
        ct.c_char_p,
        ct.POINTER(_Input),
        ct.POINTER(ct.c_int),
        ct.POINTER(_Settings),
    ]
    select.restype = ct.c_int
    field, policy, local = _Input(), ct.c_int(), _Settings()
    if select(
        name.encode(),
        method.encode(),
        ct.byref(field),
        ct.byref(policy),
        ct.byref(local),
    ):
        raise EngineError("host rejected solver profile")
    result: dict[str, Any] = {"rtol": field.rtol, "maxiter": field.maxiter}
    preconditioner = next(k for k, v in _POLICIES.items() if v == policy.value)
    if method == "schwarz":
        result.update(
            local_preconditioner=preconditioner,
            local_rtol=local.local_rtol,
            local_maxiter=local.local_maxiter,
            chunk=local.chunk,
            halo=local.halo,
            coarse_factor=local.coarse_factor or None,
            coarse_kind="aggregation" if local.coarse_kind else "trilinear",
            direct_coarse_limit=local.direct_coarse_limit,
            restricted=bool(local.restricted),
            reuse_local=bool(local.reuse_local),
        )
    else:
        result["preconditioner"] = preconditioner
    return result


def _run(
    lib: ct.CDLL,
    request: _Input,
    output: Any,
    policy: Literal["jacobi", "spectral", "amg", "geometric", "auto"] = "jacobi",
    field_atol: float | None = None,
    accuracy: _Accuracy | None = None,
    *,
    dtype: Precision = "float64",
    cells: _Cells | None = None,
) -> tuple[_Report, dict[str, str | float | bool]]:
    report = _Report()
    error = ct.create_string_buffer(256)
    details = _Preconditioner()
    if cells is not None:
        name = (
            "wf_field_solve_cells_fp32_v1"
            if dtype == "float32"
            else "wf_field_solve_cells_v1"
        )
        try:
            run = getattr(lib, name)
        except AttributeError as exc:
            raise EngineError(f"native field library lacks {name}") from exc
        run.argtypes = [
            ct.POINTER(_Input),
            ct.POINTER(_Cells),
            _Doubles,
            _Size,
            ct.POINTER(_Report),
            ct.POINTER(ct.c_char),
        ]
        run.restype = ct.c_int
        failed = run(
            ct.byref(request),
            ct.byref(cells),
            output,
            request.nodes,
            ct.byref(report),
            error,
        )
    elif field_atol is not None:
        if accuracy is None:
            raise EngineError("missing field certification buffer")
        try:
            run = lib.wf_field_solve_certified_v1
        except AttributeError as exc:
            raise EngineError(
                "host library lacks field accuracy certification"
            ) from exc
        run.argtypes = [
            ct.POINTER(_Input),
            ct.c_int,
            ct.c_double,
            _Doubles,
            _Size,
            ct.POINTER(_Report),
            ct.POINTER(_Preconditioner),
            ct.POINTER(_Accuracy),
            ct.POINTER(ct.c_char),
        ]
        run.restype = ct.c_int
        failed = run(
            ct.byref(request),
            _POLICIES[policy],
            field_atol,
            output,
            request.nodes,
            ct.byref(report),
            ct.byref(details),
            ct.byref(accuracy),
            error,
        )
    elif policy == "jacobi":
        try:
            run = (
                lib.wf_field_solve_fp32_v1
                if dtype == "float32"
                else lib.wf_field_solve_v1
            )
        except AttributeError as exc:
            raise EngineError(f"native field library lacks {dtype} Jacobi") from exc
        failed = run(ct.byref(request), output, request.nodes, ct.byref(report), error)
    else:
        try:
            run = lib.wf_field_solve_preconditioned_v1
        except AttributeError as exc:
            raise EngineError("host library lacks CPU field preconditioners") from exc
        run.argtypes = [
            ct.POINTER(_Input),
            ct.c_int,
            _Doubles,
            _Size,
            ct.POINTER(_Report),
            ct.POINTER(_Preconditioner),
            ct.POINTER(ct.c_char),
        ]
        run.restype = ct.c_int
        failed = run(
            ct.byref(request),
            _POLICIES[policy],
            output,
            request.nodes,
            ct.byref(report),
            ct.byref(details),
            error,
        )
    if failed:
        raise EngineError(error_text(lib, error) or "native field solve failed")
    norm, scale = report.residual_norm, report.residual_scale
    threshold = request.rtol * scale
    if field_atol is not None and accuracy is not None:
        if accuracy.factor:
            threshold = min(threshold, field_atol / accuracy.factor)
        if (
            not all(
                x >= 0
                for x in (
                    accuracy.factor,
                    accuracy.error_upper,
                    accuracy.residual_upper,
                    accuracy.nominal,
                )
            )
            or accuracy.threshold != threshold
            or accuracy.accepted
            != int(bool(report.converged) and accuracy.error_upper <= field_atol)
        ):
            raise EngineError("incompatible native field accuracy response")
    if (
        not math.isfinite(norm)
        or norm < 0
        or not math.isfinite(scale)
        or scale <= 0
        or report.iterations > request.maxiter
        or report.converged != int(norm <= threshold)
        or (not report.converged and report.iterations != request.maxiter)
    ):
        raise EngineError("incompatible native field response")
    if policy == "auto":
        policy = "spectral" if details.spectral_kind else "jacobi"
    metadata: dict[str, str | float | bool] = {"kind": policy}
    if policy == "spectral":
        kind = {1: "point", 2: "faces", 3: "all_fixed"}.get(details.spectral_kind)
        if not kind or not math.isfinite(details.alpha) or details.alpha <= 0:
            raise EngineError("invalid native spectral response")
        metadata.update(kind=kind, alpha=details.alpha)
    elif policy in ("amg", "geometric"):
        if details.spectral_kind or details.projected_groups not in (0, 1):
            raise EngineError("invalid native AMG response")
        metadata.update(
            dtype="float64",
            setup="native",
            smoother="damped-jacobi" if request.device >= 0 else "chebyshev",
            projected_groups=bool(details.projected_groups),
        )
    return report, metadata


@cache
def _probe(lib: ct.CDLL, ordinal: int, dtype: Precision) -> None:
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
    if not _run(lib, request, output, dtype=dtype)[0].converged or output[:] != [7, 8]:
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
    fp32 = getattr(lib, "wf_field_solve_fp32_v1", None)
    if fp32 is not None:
        fp32.argtypes = lib.wf_field_solve_v1.argtypes
        fp32.restype = ct.c_int
    return lib


def _ordinal(device: str | TorchDevice) -> int:
    name = str(device)
    if name == "cpu":
        return -1
    match = re.fullmatch(r"cuda(?::(0|[1-9][0-9]*))?", name)
    if not match or (index := int(match[1] or 0)) > 2**31 - 1:
        raise ValueError("device must be cpu, cuda or cuda:<nonnegative int32>")
    return index


def _library(
    ordinal: int, probe: bool, dtype: Precision = "float64"
) -> tuple[ct.CDLL | None, str]:
    if dtype not in ("float32", "float64"):
        raise ValueError("native field dtype must be float32 or float64")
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
        _probe(lib, ordinal, dtype)
    return lib, digest


def _bind_cells(
    cells: FieldCells, nodes: int, rows: int
) -> tuple[_Cells, tuple[Any, ...]]:
    import numpy as np

    def points(value: Any, name: str, length: int | None) -> NDArray[np.uint32]:
        raw = np.asarray(_host(value))
        if (
            raw.ndim != 1
            or raw.dtype.kind not in "iu"
            or (length is not None and len(raw) != length)
        ):
            raise ValueError(f"cells.{name} must be a one-dimensional integer array")
        if raw.size and (raw.min() < 0 or raw.max() > CELL_NONE):
            raise ValueError(f"cells.{name} must hold uint32 values")
        return np.ascontiguousarray(raw, dtype=np.uint32)

    base = points(cells.base, "base", None)
    if base.size and int(base.max()) >= nodes:
        raise ValueError("cells.base must name grid nodes")
    weight = _real(cells.weights, "cells.weights", (len(base), 8))
    first = points(cells.first, "first", rows)
    second = points(cells.second, "second", rows)
    view = _Cells(
        points=len(base),
        base=base.ctypes.data_as(_Points),
        weights=weight.ctypes.data_as(_Doubles),
        rows=rows,
        first=first.ctypes.data_as(_Points),
        second=second.ctypes.data_as(_Points),
    )
    return view, (base, weight, first, second)


def error_text(lib: ct.CDLL, buffer: Any) -> str:
    """Expand a 256-byte error buffer with wf_last_error_v1 when both describe one failure."""
    text = buffer.value.decode("utf-8", errors="replace")
    full = getattr(lib, "wf_last_error_v1", None)
    if text and full is not None:
        full.argtypes = []
        full.restype = ct.c_char_p
        whole = (full() or b"").decode("utf-8", errors="replace")
        if whole.startswith(text):
            return whole
    return text


def cuda_identity(device: str | TorchDevice = "cuda:0") -> dict[str, Any]:
    """Describe the physical device behind a visible CUDA ordinal (WF_CUDA_LIBRARY).

    Calls wf_cuda_get_identity_v1 without a field solve.
    """
    ordinal = _ordinal(device)
    if ordinal < 0:
        raise ValueError("cuda_identity requires a CUDA device")
    lib, digest = _library(ordinal, probe=False)
    del lib
    configured = os.environ["WF_CUDA_LIBRARY"]
    loaded = _load(Path(configured).resolve(strict=True))
    try:
        query = loaded.wf_cuda_get_identity_v1
    except AttributeError as exc:
        raise EngineError("WF_CUDA_LIBRARY lacks wf_cuda_get_identity_v1") from exc
    query.argtypes = [ct.c_int, ct.POINTER(_CudaIdentity), ct.POINTER(ct.c_char)]
    query.restype = ct.c_int
    result = _CudaIdentity()
    error = ct.create_string_buffer(256)
    if query(ordinal, ct.byref(result), error):
        raise EngineError(error_text(loaded, error) or "CUDA identity query failed")
    return {
        "device": f"cuda:{ordinal}",
        "uuid": bytes(result.uuid).hex(),
        "compute_capability": [result.major, result.minor],
        "runtime_version": result.runtime_version,
        "driver_version": result.driver_version,
        "library_sha256": digest,
    }


def library_digest(
    device: str | TorchDevice, *, probe: bool = True, dtype: Precision = "float64"
) -> str:
    """Return the library SHA-256. Use probe=False before device admission.

    With probing disabled this reads the file without loading any shared object.
    A device probe exercises Jacobi at the requested precision.
    """
    if type(probe) is not bool:
        raise ValueError("probe must be boolean")
    return _library(_ordinal(device), probe, dtype)[1]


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
        if hasattr(constraints, "_prepare") and hasattr(constraints, "_coeff"):
            from .restrict import restrict

            constraints = restrict(constraints, (0, 0, 0), shape, _no_exterior)
        else:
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
    anchored = False
    if need_gauge:
        if not callable(getattr(constraints, "constant_gauge", None)):
            raise ValueError("unanchored constraint provider needs constant_gauge")
        from .restrict import constant_gauge

        anchored = constant_gauge(constraints)
    return anchored, (offsets, columns, data, weights, targets, groups)


def _bind_pairs(request: _Input, pairs: Any) -> None:
    import numpy as np

    if pairs is None or (isinstance(pairs, (list, tuple)) and not pairs):
        return
    raw = np.asarray(_host(pairs))
    if raw.shape != (0,) and (raw.ndim != 2 or raw.shape[1] != 2):
        raise ValueError("pairs must have shape (M, 2)")
    edges = _indices(raw, "pairs", request.nodes)
    if len(edges):
        request.pair_count = len(edges)
        request.pairs = edges.ctypes.data_as(_Indices)
        request.pair_owner = edges


def _pair_weight(pairs: Any, lam: float | None) -> float:
    if lam is None:
        return 3.0
    if pairs is None:
        raise ValueError("lam requires pairs")
    return float(_real(lam, "lam", ()))


def _reference_terms(reference: Any, weight: Any, shape: tuple[int, ...]):
    if (reference is None) != (weight is None):
        raise ValueError("reference and reference_weight must be supplied together")
    ref = None if reference is None else _real(reference, "reference", shape)
    penalty = _real(0.0 if weight is None else weight, "reference_weight")
    if penalty.shape not in ((), shape) or (penalty < 0).any():
        raise ValueError("reference_weight must be a nonnegative scalar or ZYX array")
    return ref, penalty


def solve_field(
    target_xyz: Operand,
    weights: Operand,
    spacing_xyz: Operand = (1, 1, 1),
    pairs: Operand | None = None,
    lam: float | None = None,
    fixed: Operand | None = None,
    reference: Operand | None = None,
    reference_weight: Operand | None = None,
    initial: Operand | None = None,
    device: str | TorchDevice = "cpu",
    rtol: float = 1e-5,
    maxiter: int | np.integer[Any] = 4000,
    constraints: QuadraticConstraints | StencilConstraints | None = None,
    *,
    dtype: Precision = "float64",
    prepared: None = None,
    return_tensor: Literal[False] = False,
    preconditioner: Literal[
        "jacobi", "spectral", "amg", "geometric", "auto"
    ] = "jacobi",
    kernel: None = None,
    field_atol: float | None = None,
    cells: FieldCells | None = None,
) -> tuple[NDArray[np.float64], FieldInfo]:
    """Solve a nonperiodic ZYX grid and report the true free residual.

    Jacobi runs on CPU and CUDA. dtype="float32" uses FP32 iterations,
    FP64 setup and true residual checks. The field always uses float64
    storage to preserve exact hard values. CUDA supports Jacobi or FP64 geometric.
    On CPU, auto selects spectral for a uniform grid with one anchor and
    no additional constraints. Geometric uses a trilinear V-cycle.
    Spectral requires a point gauge, all six faces prescribed or all fixed.
    On CPU field_atol also requires an absolute error certificate.
    Read info["converged"] before using the result. Budget exhaustion returns
    the current iterate. Invalid requests and backend failures raise.
    cells describes the constraint rows as 2x2x2 cell stencils for CUDA
    Jacobi; the CSR rows of constraints stay the definition of every row.
    """
    start = time.perf_counter()
    if dtype not in ("float32", "float64") or preconditioner not in (
        "jacobi",
        "amg",
        "spectral",
        "auto",
        "geometric",
    ):
        raise ValueError(
            "native fields require float32 or float64 and jacobi, amg, spectral, auto or geometric"
        )
    if dtype == "float32" and (preconditioner != "jacobi" or field_atol is not None):
        raise ValueError("native float32 requires jacobi without field_atol")
    if prepared is not None or return_tensor is not False or kernel is not None:
        raise ValueError(
            "native solves do not support prepared, return_tensor or kernel"
        )
    ordinal = _ordinal(device)
    if field_atol is not None:
        if ordinal >= 0:
            raise ValueError("native field_atol requires a CPU solve")
        field_atol = float(_real(field_atol, "field_atol", ()))
        if field_atol <= 0:
            raise ValueError("field_atol must be positive")
    if ordinal >= 0 and preconditioner not in ("jacobi", "geometric"):
        raise ValueError("native CUDA field solves require jacobi or geometric")
    if cells is not None and preconditioner != "jacobi":
        raise ValueError("cell rows require jacobi")
    if cells is not None and (ordinal < 0 or constraints is None):
        raise ValueError("cells require a CUDA device and constraints")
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
    strength = _pair_weight(pairs, lam)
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
    _bind_pairs(request, pairs)
    ref, penalty = _reference_terms(reference, reference_weight, shape)
    positive = int(np.count_nonzero(penalty))
    if positive:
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
    cell_request, cell_owners = (
        (None, ()) if cells is None else _bind_cells(cells, weight.size, request.rows)
    )
    lib, digest = _library(ordinal, probe=True, dtype=dtype)
    assert lib is not None
    field = np.full(shape, np.nan)
    accuracy = _Accuracy() if field_atol is not None else None
    report, metadata = _run(
        lib,
        request,
        field.ctypes.data_as(_Doubles),
        preconditioner,
        field_atol,
        accuracy,
        dtype=dtype,
        cells=cell_request,
    )
    del row_buffers, cell_owners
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
        "dtype": dtype,
        "preconditioner": preconditioner,
        "preconditioner_metadata": metadata,
        "backend": "native",
        "device": "cpu" if ordinal < 0 else f"cuda:{ordinal}",
        "kernel": "native-cpu-v1" if ordinal < 0 else "native-cuda-v1",
        "library_sha256": digest,
        "elapsed_s": time.perf_counter() - start,
    }
    if field_atol is not None and accuracy is not None:
        info["field_atol"] = field_atol
        info["convergence_criterion"] = "residual_and_field_error_bound"
        info["field_error_bound"] = (
            accuracy.error_upper if math.isfinite(accuracy.error_upper) else None
        )
        info["field_residual_upper"] = (
            accuracy.residual_upper if math.isfinite(accuracy.residual_upper) else None
        )
        info["field_residual_norm"] = (
            accuracy.nominal if math.isfinite(accuracy.nominal) else None
        )
        info["max_anchor_error"] = 0.0
        if report.converged and not accuracy.accepted:
            info["converged"] = False
            info["reason"] = "field_accuracy"
    return field, info
