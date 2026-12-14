"""Independent residuals of decoded owned cores, with original stencil reactions."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from fractions import Fraction
from types import MethodType
from typing import Any

import numpy as np
import scipy.linalg as la
import torch

from constraint_templates import StencilConstraints
from field_accuracy import flux_norm_bounds
from field_block_coarse import (
    _current_residual,
    _exact_residual_squared,
    _interval_box,
    _sqrt_fraction,
    _stencil_flux_intervals,
)
from field_constraints import QuadraticConstraints
from field_solver import _FieldOperator


def _declared_stencil(provider: object) -> Any:
    if isinstance(provider, MethodType) and provider.__func__ is StencilConstraints.restrict:
        return provider.__self__
    return getattr(provider, "verification_stencil", None)


def _verification_stencil(provider: object, shape: tuple[int, ...]) -> StencilConstraints | None:
    """Freeze a custom provider's complete, original objective before opening the store."""
    source = _declared_stencil(provider)
    if source is None:
        return None
    if type(source) is not StencilConstraints or source.shape != shape:
        raise ValueError("provider verification stencil must be a StencilConstraints on this grid")
    snapshot = StencilConstraints(
        source._nodes,
        source._original_coeff,
        shape,
        weights=source._weights,
        targets=source._targets,
        groups=source._groups,
    )
    if snapshot.digest != source.digest:
        raise ValueError("provider verification stencil changed")
    return snapshot


def _same_csr(a, b):
    return (
        a.format == b.format == "csr"
        and a.shape == b.shape
        and np.array_equal(a.indptr, b.indptr)
        and np.array_equal(a.indices, b.indices)
        and np.array_equal(a.data, b.data)
    )


def _check_provider(
    provider: object,
    stencil: StencilConstraints,
    lo: np.ndarray,
    hi: np.ndarray,
    read: Callable[..., Any],
    rows: Any,
    native: bool,
) -> None:
    """Check each actual conditional equation against the pinned global rows.

    Exterior subtraction rounds locally, so comparisons use the provider's
    restriction backend. The convergence decision uses the original slots.
    """
    source = _declared_stencil(provider)
    if type(source) is not StencilConstraints or source.shape != stencil.shape or source.digest != stencil.digest:
        raise ValueError("provider verification stencil changed")
    # Both restriction adapters accept integer sequences. Reject fractional crop bounds.
    start, stop = tuple(map(operator.index, lo)), tuple(map(operator.index, hi))
    if native and type(rows) is not QuadraticConstraints and callable(getattr(provider, "native", None)):
        from sprezzatura.restrict import restrict

        expected: Any = restrict(stencil, start, stop, read)
    else:
        expected = stencil.restrict(start, stop, read)
    if rows is None and expected is None:
        return
    if (
        type(rows) is not type(expected)
        or not _same_csr(rows.matrix, expected.matrix)
        or not np.array_equal(rows.targets, expected.targets)
        or not np.array_equal(rows.weights, expected.weights)
        or not np.array_equal(rows.groups, expected.groups)
    ):
        raise ValueError("provider rows differ from the verification stencil")
    if type(rows) is QuadraticConstraints:
        if (
            not _same_csr(rows.members, expected.members)
            or not np.array_equal(rows.group_sum, expected.group_sum)
            or not np.array_equal(rows.diagonal, expected.diagonal)
        ):
            raise ValueError("provider operator differs from the verification stencil")
    elif not np.array_equal(rows._exterior_values, expected._exterior_values) or any(
        not np.array_equal(a, b) for a, b in zip(rows._exterior, expected._exterior, strict=True)
    ):
        raise ValueError("provider exterior differs from the verification stencil")


def _outside(nodes, shape, chunk, visit):
    return visit[tuple(axis // chunk for axis in np.unravel_index(nodes, shape))] < 0


def _owned_rows(stencil, shape, chunk, visit):
    """Keep every group touching the subdomain, including its remote, constant-only rows."""
    if stencil is None:
        return None, np.empty(0, np.int64)
    nodes, coeff, weights, targets, groups = stencil.canonical_rows()
    active = (weights[:, None] > 0) & (coeff != 0)
    outside = _outside(nodes, shape, chunk, visit)
    keep = np.any(active & ~outside, axis=1)
    keep |= (weights > 0) & (groups >= 0) & np.isin(groups, groups[keep])
    if not keep.any():
        return None, np.empty(0, np.int64)
    remote = np.unique(nodes[keep[:, None] & active & outside])
    if not keep.all():
        stencil = StencilConstraints(
            nodes[keep],
            coeff[keep],
            shape,
            weights=weights[keep],
            targets=targets[keep],
            groups=groups[keep],
        )
    return stencil, remote


def _exact_norms(target, weights, spacing, values, fixed, stencil, rtol, native):
    if native:
        from sprezzatura.exact import verify

        return verify(target, weights, spacing, values, fixed, stencil, rtol)
    squared = _exact_residual_squared(target, weights, spacing, values, fixed, stencil)
    ref_squared = _exact_residual_squared(target, weights, spacing, np.nan_to_num(fixed), fixed, stencil)
    relative = _sqrt_fraction(squared / ref_squared) if ref_squared else None
    converged = squared <= Fraction(float(rtol)) ** 2 * ref_squared
    return _sqrt_fraction(squared), _sqrt_fraction(ref_squared), relative, converged, ref_squared == 0


class _Enclosure:
    """Accumulate nominal norms and outward grid-plus-stencil bounds over disjoint cores."""

    def __init__(self, shape, stencil, saved_nodes, reference_nodes, native):
        self.shape = shape
        self.stencil = stencil
        self.saved_nodes = saved_nodes
        self.reference_nodes = reference_nodes
        self.norm = self.reference = self.upper = self.lower = 0.0
        self.ends = self.native = None
        if native:
            from sprezzatura.energy import Verification

            self.native = Verification(shape, stencil, saved_nodes, reference_nodes)
        elif stencil is not None:
            try:
                self.ends = _stencil_flux_intervals(stencil, saved_nodes, reference_nodes)
            except ArithmeticError:
                self.upper = math.inf

    def add(self, lo, hi, owned, target, weights, spacing, values, fixed, rtol, device):
        rows = ref_rows = None
        if self.stencil is not None:
            if self.native is not None:
                from sprezzatura.restrict import restrict

                rows = restrict(self.stencil, lo, hi, self.saved_nodes)
                ref_rows = restrict(self.stencil, lo, hi, self.reference_nodes)
            else:
                rows = self.stencil.restrict(lo, hi, self.saved_nodes)
                ref_rows = self.stencil.restrict(lo, hi, self.reference_nodes)
        if self.native is not None:
            self.native.check(lo, owned, target, weights, spacing, values, fixed, rows, ref_rows, rtol)
            return

        mask = np.isfinite(fixed)
        anchored = np.where(mask, fixed, 0.0)
        selected = np.ones(mask.shape, bool)
        selected[owned] = mask[owned]
        operator = _FieldOperator(torch.as_tensor(weights, dtype=torch.float64), None, 0.0)
        current_interval = ref_interval = None
        if self.ends is not None:
            current_interval = _interval_box(self.ends[0], self.ends[1], lo, hi, self.shape)
            ref_interval = _interval_box(self.ends[0], self.ends[2], lo, hi, self.shape)
        # Enclose errors before cancellation, even if the nominal FP64 residual is zero.
        _, upper = flux_norm_bounds(
            operator, target, spacing, values, selected, nodal_weights=weights, added_interval=current_interval
        )
        lower, _ = flux_norm_bounds(
            operator, target, spacing, anchored, selected, nodal_weights=weights, added_interval=ref_interval
        )
        if upper:
            self.upper = math.nextafter(math.hypot(self.upper, upper), math.inf)
        if lower:
            self.lower = max(0.0, math.nextafter(math.hypot(self.lower, lower), -math.inf))
        r = _current_residual(target, weights, spacing, rows, values, mask, device)
        self.norm = math.hypot(self.norm, la.norm(r[owned].ravel(), check_finite=False))
        r0 = _current_residual(target, weights, spacing, ref_rows, anchored, mask, device)
        self.reference = math.hypot(self.reference, la.norm(r0[owned].ravel(), check_finite=False))

    def result(self, rtol):
        if self.native is not None:
            check = self.native.state
            return check.norm, check.reference_norm, check.upper, check.lower, bool(check.converged)
        threshold = max(0.0, math.nextafter(rtol * self.lower, -math.inf))
        return self.norm, self.reference, self.upper, self.lower, math.isfinite(self.upper) and self.upper <= threshold


def _finite(value):
    return value if value is not None and math.isfinite(value) else None


def _verify_checkpoint(
    report,
    *,
    store,
    shape,
    ordered,
    bounds,
    partial,
    visit,
    stencil,
    spacing,
    rtol,
    device,
    native,
    exact_nodes,
    exact_slots,
    begin,
    inputs,
    declared_nodes,
    reference_nodes,
    check_provider,
):
    """Check persisted values after the last sweep, without altering the checkpoint."""
    store.flush(wait=True)
    if not begin(0):
        report.update(status="interrupted", checked_blocks=0)
        return False
    # Revalidate durable bytes even if a warm reader already holds the decoded chunk.
    labels = store.verify().manifest["chunks"]
    if len(labels) != len(ordered) or any("-".join(map(str, key)) not in labels for key in ordered):
        raise ValueError("saved checkpoint does not contain exactly the owned cores")
    del labels
    saved_nodes = store.nodes
    remote = boundary = None
    if partial:
        stencil, remote = _owned_rows(stencil, shape, store.chunk, visit)
        boundary = declared_nodes(remote) if remote.size else np.empty(0)
        if not np.isfinite(boundary).all():
            report.update(available=False, status="missing_exterior_values")
            return True

        def saved_nodes(flat):
            # Keep even an incorrectly stored owned anchor visible in the residual.
            # Only unowned nodes are external Dirichlet data.
            outside = _outside(flat, shape, store.chunk, visit)
            result = store.nodes(flat)
            result[outside] = boundary[np.searchsorted(remote, flat[outside])]
            return result

    exact = math.prod(shape) <= exact_nodes and (stencil is None or stencil._nodes.size <= exact_slots)
    if exact:
        # Unvisited nodes are eliminated. A one-node halo suffices for every
        # owned grid edge. Remote constraints receive their exact boundary data.
        full_target, full_weights = np.zeros((*shape, 3)), np.ones(shape)
        full_values, full_fixed = np.zeros(shape), np.zeros(shape)
        if partial:
            full_values.flat[remote] = full_fixed.flat[remote] = boundary
    else:
        enclosure = _Enclosure(shape, stencil, saved_nodes, reference_nodes, native)

    anchors, anchor_error = 0, 0.0
    for block, key in enumerate(ordered):
        if block and not begin(block):
            report.update(status="interrupted", checked_blocks=block)
            return False
        low, high, lo, hi = bounds(key)
        owned = tuple(slice(int(a), int(b)) for a, b in zip(low - lo, high - lo))
        target, weights, declared = inputs(lo, hi)
        values = store.read(lo, hi)
        if partial:
            outside = visit[np.ix_(*(np.arange(a, b) // store.chunk for a, b in zip(lo, hi)))] < 0
            if not np.isfinite(declared[outside]).all():
                report.update(available=False, status="missing_exterior_values")
                return True
            if outside.any():
                # A crop and a remote group can refer to the same unowned
                # endpoint. They must name one Dirichlet value for that node.
                remote_ids = np.ravel_multi_index(tuple(v + a for v, a in zip(np.nonzero(outside), lo)), shape)
                if not np.array_equal(declared[outside], declared_nodes(remote_ids)):
                    raise ValueError("inconsistent exterior fixed values across verification windows")
            values[outside] = declared[outside]
        if check_provider is not None:
            check_provider(lo, hi)
        fixed_core = np.isfinite(declared[owned])
        if fixed_core.any():
            anchors += int(fixed_core.sum())
            anchor_error = max(
                anchor_error, float(np.max(abs(values[owned][fixed_core] - declared[owned][fixed_core])))
            )
        if exact:
            if partial:
                # Copy only unowned halo samples here. Every owned value and
                # observation is taken from its own core exactly once.
                crop = tuple(map(slice, lo, hi))
                for result, source in (
                    (full_target, target),
                    (full_weights, weights),
                    (full_fixed, declared),
                    (full_values, values),
                ):
                    result[crop][outside] = source[outside]
            box = tuple(map(slice, low, high))
            full_target[box], full_weights[box] = target[owned], weights[owned]
            full_values[box], full_fixed[box] = values[owned], declared[owned]
        else:
            enclosure.add(lo, hi, owned, target, weights, spacing, values, declared, rtol, device)

    if exact:
        norm, reference, relative, converged, zero_reference = _exact_norms(
            full_target, full_weights, spacing, full_values, full_fixed, stencil, rtol, native
        )
        status, arithmetic = "measured", "exact_binary_inputs"
    else:
        norm, reference, upper, lower, converged = enclosure.result(rtol)
        relative = norm / reference if reference else None
        zero_reference = None
        status = (
            "precision_limited"
            if not converged and (reference == 0 or (relative is not None and relative <= rtol))
            else "measured"
        )
        arithmetic = "outward_enclosure"
        report.update(residual_norm_upper=_finite(upper), reference_norm_lower=_finite(lower))
    report.update(
        status=status,
        scope="saved_owned_free_node_equations" if partial else "saved_field_free_node_equations",
        arithmetic=arithmetic,
        residual_norm=_finite(norm),
        reference_norm=_finite(reference),
        relative_residual=_finite(relative),
        zero_reference=zero_reference,
        rtol=rtol,
        checked_blocks=len(ordered),
        anchors=anchors,
        max_anchor_error=_finite(anchor_error),
        converged=converged and anchor_error == 0.0,
    )
    return True
