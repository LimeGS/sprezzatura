"""Provider adapter for native verification of a decoded scientific field."""

from __future__ import annotations

import ctypes as ct
import math
from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np

from . import EngineError
from ._engine import library
from .blocks import gather_fixed
from .energy import _request
from .field import _bind_rows, _host, _Input
from .restrict import prepare_nodes, restrict

_Size = ct.c_size_t
_Point = _Size * 3
_Bits = ct.POINTER(ct.c_uint8)


class _Norm(ct.Structure):
    _fields_ = [
        ("free_nodes", _Size),
        ("observed_nodes", _Size),
        ("norm", ct.c_double),
        ("rhs_norm", ct.c_double),
    ]


class _State(ct.Structure):
    _fields_ = [
        ("shape", _Point),
        ("chunk", _Size),
        ("rtol", ct.c_double),
        ("gauge_offset", ct.c_double),
        ("use_offset", ct.c_int),
        ("completed", _Size),
        ("total", _Norm),
        ("fixed_error", ct.c_double),
        ("storage_error", ct.c_double),
        ("relative", ct.c_double),
        ("converged", ct.c_int),
    ]


@cache
def _bind(lib: ct.CDLL) -> ct.CDLL:
    ptr = ct.POINTER
    lib.wf_global_next_v1.argtypes = [
        ptr(_State),
        ptr(_Size),
        ptr(_Size),
        ptr(_Size),
        ptr(ct.c_char),
    ]
    lib.wf_global_next_v1.restype = ct.c_int
    lib.wf_global_add_v1.argtypes = [
        ptr(_State),
        ptr(_Input),
        ptr(_Input),
        _Bits,
        _Size,
        ptr(_Norm),
        ptr(ct.c_char),
    ]
    lib.wf_global_add_v1.restype = ct.c_int
    return lib


def verify(
    shape: tuple[int, int, int],
    chunk: int,
    spacing: np.ndarray,
    read: Callable,
    observations: Callable,
    anchors: Callable,
    constraints: Callable | None,
    rtol: float,
    stop: Callable | None,
    gauge_offset: float | None,
    regions: list | None,
) -> dict[str, Any]:
    """Run the CLI's streamed free-equation check with C++ residuals and norms."""
    from block_solver import validate_observations
    from constraint_templates import StencilConstraints

    if (
        not 0 < chunk < 2**63
        or len(shape) != 3
        or any(not 1 < n < 2**63 for n in shape)
    ):
        raise ValueError("invalid native verification grid")
    spacing = np.array(spacing, dtype=np.float64, copy=True)
    state = _State(shape, chunk, rtol, gauge_offset or 0.0, gauge_offset is not None)
    lib = _bind(library())
    error = ct.create_string_buffer(256)

    def exterior(nodes: np.ndarray, reference: bool) -> np.ndarray:
        indices = np.asarray(nodes)
        if indices.ndim != 1:
            raise ValueError("expected a flat node list")
        plan = prepare_nodes(shape, chunk, indices)
        result = np.empty(indices.shape)
        for key, a, b in zip(plan.keys, plan.starts[:-1], plan.starts[1:]):
            low = np.asarray(key, np.int64) * chunk
            high = low + np.minimum(np.asarray(shape) - low, chunk)
            source = np.nan_to_num(anchors(low, high)) if reference else read(low, high)
            values = np.require(source, np.float64, requirements=["C", "A"])
            if values.shape != tuple(high - low) or not np.isfinite(values).all():
                raise ValueError("finite field required")
            gather_fixed(result, None, values, plan.local[a:b], plan.order[a:b])
        return result

    def rows(lo: np.ndarray, hi: np.ndarray, reference: bool) -> Any:
        if constraints is None:
            return None

        def reader(nodes):
            return exterior(nodes, reference)

        if getattr(constraints, "__func__", None) is StencilConstraints.restrict:
            return restrict(constraints.__self__, lo, hi, reader)
        provider = getattr(constraints, "native", constraints)
        value = provider(lo, hi, reader)
        # A caller may reuse the target buffer when we request the reference.
        return (
            value.with_targets(value.targets)
            if value is not None and not reference
            else value
        )

    key, low, high = _Point(), _Point(), _Point()
    while True:
        status = lib.wf_global_next_v1(state, key, low, high, error)
        if status == 2:
            break
        if status:
            raise EngineError(error.value.decode("utf-8", "replace"))
        if stop and stop():
            return {
                "status": "PAUSED",
                "global_converged": False,
                "physical_acceptance": False,
            }
        lo, hi = np.array(low, dtype=np.int64), np.array(high, dtype=np.int64)
        crop = tuple(hi - lo)
        # Exterior restrictions may call both providers again before the C++
        # reduction. Keep the current crop independent of their scratch buffers.
        values = np.array(read(lo, hi), dtype=np.float64, copy=True, order="C")
        if values.shape != crop or not np.isfinite(values).all():
            raise ValueError("finite field required")
        target, weights, observed, _ = validate_observations(observations(lo, hi), crop)
        support = np.require(_host(observed), dtype=np.bool_, requirements=["C", "A"])
        pins = anchors(lo, hi)
        if constraints is not None:
            pins = np.array(pins, copy=True, order="C")
        current = _request(values, pins, target, weights, spacing, rows(lo, hi, False))
        reference = _Input.from_buffer_copy(current)
        reference.rows = reference.nnz = 0
        _, reference.owners = _bind_rows(reference, rows(lo, hi, True), crop, False)
        region = _Norm()
        if lib.wf_global_add_v1(
            state,
            current,
            reference,
            support.ctypes.data_as(_Bits),
            support.size,
            region,
            error,
        ):
            raise EngineError(error.value.decode("utf-8", "replace"))
        if regions is not None and len(regions) < 64:
            try:
                regions.append(
                    {
                        "core_zyx": list(key),
                        "residual_l2": region.norm,
                        "rhs_l2": region.rhs_norm,
                        "free_nodes": region.free_nodes,
                        "observed_nodes": region.observed_nodes,
                    }
                )
            except Exception:  # noqa: BLE001 - optional telemetry must never invalidate a solve
                regions.clear()
                regions = None

    return {
        "status": "VERIFIED" if state.converged else "NONCONVERGED",
        "global_converged": bool(state.converged),
        "physical_acceptance": False,
        "residual_l2": state.total.norm,
        "rhs_l2": state.total.rhs_norm,
        "relative_residual": state.relative if 0 <= state.relative < math.inf else None,
        "rtol": rtol,
        "fixed_max_error": state.fixed_error,
        "fixed_storage_max_error": state.storage_error,
        "gauge_codec_offset": gauge_offset,
        "free_nodes": state.total.free_nodes,
        "observed_nodes": state.total.observed_nodes,
        "total_nodes": math.prod(shape),
        "norm": "global free-node normal equations; fixed-node RHS elimination",
        "verification_kernel": "native-host-fp64-v1",
    }
