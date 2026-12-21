"""Native field postprocessing, residuals and stored-field enclosures."""

from __future__ import annotations

import ctypes as ct
import math
from functools import cache
from typing import TYPE_CHECKING, Any

from . import EngineError
from ._engine import library
from .field import _bind_rows, _Doubles, _Groups, _Input, _ordinal, _real, _Size

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

_Bytes = ct.POINTER(ct.c_uint8)
_Triple = _Size * 3


class _Box(ct.Structure):
    _fields_ = [(name, _Triple) for name in ("grid", "origin", "begin", "end")]


class _Rows(ct.Structure):
    _fields_ = [
        ("rows", _Size),
        ("width", _Size),
        ("nodes", _Groups),
        ("groups", _Groups),
        ("coefficients", _Doubles),
        ("weights", _Doubles),
        ("targets", _Doubles),
        ("exterior_count", _Size),
        ("exterior", _Groups),
        ("exterior_values", _Doubles),
    ]


class _Reactions(ct.Structure):
    _fields_ = [
        ("count", _Size),
        ("keys", _Groups),
        ("current", _Doubles),
        ("reference", _Doubles),
    ]


class _Update(ct.Structure):
    _fields_ = [
        ("step", ct.c_double),
        ("change", ct.c_double),
        ("normal_upper", ct.c_double),
        ("lossless_upper", ct.c_double),
        ("decision", ct.c_int),
        ("has_exact", ct.c_int),
    ]


class _Check(ct.Structure):
    _fields_ = [
        ("norm", ct.c_double),
        ("reference_norm", ct.c_double),
        ("upper", ct.c_double),
        ("lower", ct.c_double),
        ("anchor_error", ct.c_double),
        ("anchors", _Size),
        ("converged", ct.c_int),
    ]


@cache
def _bind(lib: ct.CDLL) -> ct.CDLL:
    ptr = ct.POINTER
    for name, args in (
        (
            "finish",
            [
                ptr(_Input),
                ptr(_Box),
                ptr(_Rows),
                ct.c_int,
                ct.c_int,
                _Doubles,
                _Bytes,
                _Doubles,
                _Size,
                ptr(_Update),
            ],
        ),
        ("residual", [ptr(_Input), _Bytes, _Doubles, _Size]),
        ("keys", [ptr(_Rows), _Groups, _Size, ptr(_Size)]),
        ("reaction", [ptr(_Rows), _Groups, _Size, _Doubles, _Doubles]),
        (
            "check_crop",
            [ptr(_Input), ptr(_Input), ptr(_Box), ptr(_Reactions), ptr(_Check)],
        ),
    ):
        fn = getattr(lib, f"wf_energy_{name}_v1")
        fn.argtypes = [*args, ptr(ct.c_char)]
        fn.restype = ct.c_int
    return lib


def _call(name: str, *args: Any) -> None:
    error = ct.create_string_buffer(256)
    fn = getattr(_bind(library()), f"wf_energy_{name}_v1")
    if fn(*args, error):
        raise EngineError(
            error.value.decode(errors="replace") or "native field energy failed"
        )


def _request(
    values: Any,
    fixed: Any,
    target: Any = None,
    weights: Any = None,
    spacing: Any = None,
    rows: Any = None,
    rtol: float = 0.0,
) -> _Input:
    current = _real(values, "current")
    if current.ndim != 3 or not current.size:
        raise ValueError("expected a nonempty ZYX field")
    shape = current.shape
    field = _Input(
        shape_zyx=shape,
        nodes=current.size,
        initial=current.ctypes.data_as(_Doubles),
        rtol=rtol,
    )
    # ctypes structure assignment may not preserve NumPy's pointer owners.
    owners = [current]
    if fixed is not None:
        pins = _real(fixed, "fixed", shape, allow_nan=True)
        owners.append(pins)
        field.fixed = pins.ctypes.data_as(_Doubles)
    if target is not None:
        g = _real(target, "target", (*shape, 3))
        w = _real(weights, "weights", shape)
        field.target_xyz = g.ctypes.data_as(_Doubles)
        field.weights = w.ctypes.data_as(_Doubles)
        field.spacing_xyz[:] = _real(spacing, "spacing", (3,))
        owners.extend((g, w))
        _, row_owners = _bind_rows(field, rows, shape, False)
        owners.extend(row_owners)
    field.owners = owners
    return field


def _slots(stencil: Any, rows: Any = None) -> _Rows:
    import numpy as np

    selected = rows._source_rows if rows is not None else slice(None)
    nodes, groups, coeff, weights, targets = [
        np.require(data[selected], dtype=dtype, requirements=["C", "A"])
        for data, dtype in (
            (stencil._nodes, np.int64),
            (stencil._groups, np.int64),
            (stencil._coeff, np.float64),
            (stencil._weights, np.float64),
            (stencil._targets, np.float64),
        )
    ]
    if (
        nodes.ndim != 2
        or coeff.shape != nodes.shape
        or any(a.shape != (len(nodes),) for a in (groups, weights, targets))
    ):
        raise ValueError("invalid native energy stencils")
    result = _Rows(
        *nodes.shape,
        nodes.ctypes.data_as(_Groups),
        groups.ctypes.data_as(_Groups),
        coeff.ctypes.data_as(_Doubles),
        weights.ctypes.data_as(_Doubles),
        targets.ctypes.data_as(_Doubles),
    )
    result.owners = [nodes, groups, coeff, weights, targets]
    if rows is not None:
        exterior = np.require(
            rows._exterior[1], dtype=np.int64, requirements=["C", "A"]
        )
        values = _real(rows._exterior_values, "exterior", exterior.shape)
        result.exterior_count = exterior.size
        result.exterior = exterior.ctypes.data_as(_Groups)
        result.exterior_values = values.ctypes.data_as(_Doubles)
        result.owners.extend((exterior, values))
    return result


def _box(shape: Any, lo: Any, owned: Any) -> _Box:
    import numpy as np

    def triple(x: Any) -> tuple[int, ...]:
        out = tuple(x)
        if len(out) != 3 or any(
            not isinstance(i, (int, np.integer))
            or not 0 <= int(i) <= np.iinfo(np.intp).max
            for i in out
        ):
            raise ValueError("expected nonnegative ZYX coordinates")
        return tuple(map(int, out))

    if any(s.step not in (None, 1) for s in owned):
        raise ValueError("expected a contiguous owned box")
    return _Box(
        triple(shape),
        triple(lo),
        triple(s.start for s in owned),
        triple(s.stop for s in owned),
    )


def current_residual(
    target: Any,
    weights: Any,
    spacing: Any,
    rows: Any,
    values: Any,
    mask: Any,
    device: Any,
) -> NDArray[np.float64]:
    """Evaluate b - A x on CPU in FP64. Pass device='cpu' for this host check."""
    import numpy as np

    if _ordinal(device) != -1:
        raise ValueError("current_residual requires device='cpu'")
    field = _request(values, None, target, weights, spacing, rows)
    pinned = np.require(mask, requirements=["C", "A"])
    if pinned.dtype != np.bool_ or pinned.shape != tuple(field.shape_zyx):
        raise ValueError("expected boolean mask matching the field")
    out = np.empty(pinned.shape, dtype=np.float64)
    _call(
        "residual",
        field,
        pinned.ctypes.data_as(_Bytes),
        out.ctypes.data_as(_Doubles),
        out.size,
    )
    return out


def finish_core(
    job: dict[str, Any],
    rows: Any,
    proposal: Any,
    shape: Any,
    spacing: Any,
    *,
    guard: bool,
    damp: bool,
    corrected: bool,
    observe: bool,
) -> dict[str, Any]:
    """Prepare a commitment, including the exact mask and decoded change."""
    import numpy as np

    operands = (job["target"], job["weights"], spacing, rows) if guard else ()
    field = _request(job["current"], job["fixed_values"], *operands)
    box = _box(shape, job["lo"], job["owned"])
    original = job["guard_rows"]
    slots = _slots(original, rows) if original is not None else None
    dims = tuple(b - a for a, b in zip(box.begin, box.end))
    core = _real(proposal, "proposal", dims).copy()
    exact = np.empty(dims, bool)
    delta = np.empty_like(core)
    result = _Update()
    _call(
        "finish",
        field,
        box,
        slots,
        int(guard),
        int(damp),
        core.ctypes.data_as(_Doubles),
        exact.ctypes.data_as(_Bytes),
        delta.ctypes.data_as(_Doubles),
        core.size,
        result,
    )
    record = None
    if guard:
        normal, lossless = result.normal_upper, result.lossless_upper
        decisions = {
            1: ("ordinary_codec", normal),
            2: ("lossless_proposal", lossless),
            3: ("retained_feasible_core", 0.0),
        }
        decision, bound = decisions[result.decision]
        record = {
            "scope": "declared_conditional_rows"
            if rows is not None and original is None
            else "original_rows",
            "baseline": "feasible_field_with_pending_coarse"
            if corrected
            else "feasible_field",
            "normal_change_upper": normal if math.isfinite(normal) else None,
            "lossless_change_upper": lossless if math.isfinite(lossless) else None,
            "decision": decision,
            "change_upper": bound,
        }
    return {
        "core": core,
        "exact_mask": exact if result.has_exact else None,
        "change": result.change,
        "delta": delta if observe else None,
        "step": result.step,
        "guard": record,
    }


class Verification:
    """Accumulate nominal residuals and enclosing norms over owned crops."""

    def __init__(self, shape: Any, stencil: Any, saved: Any, reference: Any):
        import numpy as np

        self.shape = shape
        self.state = _Check()
        self.reactions = _Reactions()
        if stencil is None:
            return
        rows = _slots(stencil)
        keys = np.empty(rows.rows * rows.width, np.int64)
        count = _Size()
        _call("keys", rows, keys.ctypes.data_as(_Groups), keys.size, ct.byref(count))
        if not count.value:
            return
        keys = keys[: count.value].copy()
        keys.setflags(write=False)
        self._owners = [keys]
        self.reactions.count = len(keys)
        self.reactions.keys = keys.ctypes.data_as(_Groups)
        for name, reader in (("current", saved), ("reference", reference)):
            values = _real(reader(keys), name, keys.shape)
            bounds = np.empty((len(keys), 2), np.float64)
            _call(
                "reaction",
                rows,
                self.reactions.keys,
                len(keys),
                values.ctypes.data_as(_Doubles),
                bounds.ctypes.data_as(_Doubles),
            )
            self._owners.append(bounds)
            setattr(self.reactions, name, bounds.ctypes.data_as(_Doubles))

    def check(
        self,
        lo: Any,
        owned: Any,
        target: Any,
        weights: Any,
        spacing: Any,
        values: Any,
        fixed: Any,
        rows: Any,
        reference_rows: Any,
        rtol: float,
    ) -> None:
        field = _request(values, fixed, target, weights, spacing, rows, rtol)
        # Share the same grid observations. The two providers see different
        # exterior values and thus may produce different conditional targets.
        reference = _Input.from_buffer_copy(field)
        if reference_rows is None:
            reference.rows = reference.nnz = 0
        else:
            _, reference.owners = _bind_rows(
                reference, reference_rows, tuple(field.shape_zyx), False
            )
        _call(
            "check_crop",
            field,
            reference,
            _box(self.shape, lo, owned),
            self.reactions,
            self.state,
        )
