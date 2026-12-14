"""Local crop solve and the independent reference guards for the decoded core."""

import contextlib
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from field_store import BlockStore


def _energy_step(job, rows, delta, where, spacing, residual):
    """The energy-optimal length, clipped to [0, 1], of the committed core update.

    The crop is solved with its halo free, but only the core is committed: the halo
    part of the minimiser is dropped. With stiff pair rows across the core face that
    truncated update can raise the energy (PHerc0175A, November 2026: the residual of
    a 34.56 um field rose from sweep 6 on). Along the committed direction ``d`` the
    energy changes by ``-a r.d + a^2/2 d.Ad``; ``a = r.d / d.Ad`` minimises it, and
    ``a <= 1`` keeps the step inside the solve. Two crop residuals give ``r`` and ``Ad``.
    A full step that lowers the energy (``a >= 1/2``) is kept as is: only blocks whose
    committed update would raise the energy are shortened.
    """
    owned, current = job["owned"], job["current"]
    mask = np.isfinite(job["fixed_values"])
    values = np.where(mask, job["fixed_values"], current)
    moved = values.copy()
    moved[owned] += delta
    r = residual(job["target"], job["weights"], spacing, rows, values, mask, str(where))
    r_moved = residual(job["target"], job["weights"], spacing, rows, moved, mask, str(where))
    d = delta.astype(np.float64)
    slope = float(np.sum(r[owned] * d))
    curvature = float(np.sum((r - r_moved)[owned] * d))

    if not (curvature > 0 and math.isfinite(slope)):
        return 0.0
    if 2.0 * slope >= curvature:  # The full update lowers the energy: keep it.
        return 1.0
    return max(slope / curvature, 0.0)


def _guard_decoded(job, rows, core, exact_mask, spacing, corrected, energy_upper):
    # The published core is substituted directly. Reconstructing it by adding
    # a rounded displacement could give different binary64 endpoint values.
    owned = job["owned"]
    fixed = job["fixed_values"]
    start = np.where(np.isfinite(fixed), fixed, job["current"])
    end = start.copy()
    original = job["guard_rows"]
    conditional = rows if original is None else None

    def upper(values):
        end[owned] = values
        return energy_upper(job["target"], job["weights"], spacing, start, end, owned, conditional, original)

    record = dict(
        scope="declared_conditional_rows" if rows is not None and original is None else "original_rows",
        baseline="feasible_field_with_pending_coarse" if corrected else "feasible_field",
        normal_change_upper=None,
        lossless_change_upper=None,
    )
    try:
        decoded = BlockStore.preview_core(core, exact_mask)
    except ValueError:
        decoded = None  # The ordinary codec cannot represent this candidate.
    if decoded is not None:
        bound = upper(decoded)
        record["normal_change_upper"] = bound if math.isfinite(bound) else None
        if bound <= 0:
            return core, exact_mask, decoded, dict(record, decision="ordinary_codec", change_upper=bound)

    # If rounding spoiled a descent direction, preserve the proposal itself
    # when it passes. A tie or an indefinite interval keeps the feasible baseline.
    exact_mask = np.ones(core.shape, bool)
    if np.isfinite(core).all() and (decoded is None or not np.array_equal(core, decoded)):
        bound = upper(core)
        record["lossless_change_upper"] = bound if math.isfinite(bound) else None
        if bound <= 0:
            return core, exact_mask, core, dict(record, decision="lossless_proposal", change_upper=bound)
    baseline = start[owned].copy()
    return baseline, exact_mask, baseline, dict(record, decision="retained_feasible_core", change_upper=0.0)


@dataclass(frozen=True, slots=True, kw_only=True)
class _LocalSolver:
    """No checkpoint access. Each caller supplies its current guard and observer policy."""

    device: str
    local_devices: Sequence[str] | None
    local_rows: Callable[..., Any]
    worker_state: threading.local
    local_workers: int
    dtype: str
    preconditioner: str
    maxiter: int
    rtol: float
    kernel: str
    native_solver: dict[str, str] | None
    shape: tuple[int, ...]
    spacing: np.ndarray
    halo: int
    solve_native: Callable[..., Any] | None
    solve_field: Callable[..., Any]
    to_numpy: Callable[..., Any]
    native_device: Callable[[str], str]
    residual: Callable[..., Any]
    upper: Callable[..., Any]

    def local_device(self, slot):
        """The device of local solve worker ``slot`` (round robin over ``local_devices``)."""
        return self.device if not self.local_devices else self.local_devices[slot % len(self.local_devices)]

    def solve(self, job, slot, *, corrected: bool, observe: bool, guarded: bool):
        """The local solve of a prepared block; safe on a worker thread (own CUDA stream).

        Returns the owned core and everything the commit needs, so the crop arrays can go.
        """
        selected = self.local_device(slot)
        where = self.native_device(selected) if self.native_solver is not None else torch.device(selected)
        with contextlib.ExitStack() as context:
            if (
                isinstance(where, torch.device)
                and where.type == "cuda"
                and (self.local_workers > 1 or self.local_devices)
            ):
                streams = getattr(self.worker_state, "streams", None)
                if streams is None:
                    streams = self.worker_state.streams = {}
                if where not in streams:
                    streams[where] = torch.cuda.Stream(where)
                context.enter_context(torch.cuda.device(where))
                context.enter_context(torch.cuda.stream(streams[where]))
            rows = job["rows"]
            if job["rows_reader"] is not None:
                rows = self.local_rows(job["lo"], job["hi"], job["rows_reader"])
            arguments = dict(
                constraints=rows,
                fixed=job["fixed_values"],
                initial=job["current"],
                device=str(where) if self.native_solver is not None or self.local_devices else self.device,
                dtype=self.dtype,
                preconditioner=self.preconditioner,
                rtol=self.rtol,
                maxiter=self.maxiter,
            )
            owned = job["owned"]
            if self.native_solver is not None:
                if self.solve_native is None:
                    raise RuntimeError("missing adapter for the selected native solver")
                result, solver = self.solve_native(job["target"], job["weights"], self.spacing, **arguments)
                solver.setdefault("adapter_sha256", self.native_solver["adapter_sha256"])
                # The local kernel signs the local solve. The scheduler and
                # host engine are bound separately to the sweep identity.
                expected = {
                    name: self.native_solver[name] for name in ("backend", "kernel", "adapter_sha256", "library_sha256")
                }
                expected.update(device=str(where), dtype=self.dtype, preconditioner=self.preconditioner)
                if any(solver.get(k) != v for k, v in expected.items()) or "kernel_fallback" in solver:
                    raise RuntimeError("native solver receipt differs from the selected implementation")
                if (
                    not isinstance(result, np.ndarray)
                    or result.shape != job["current"].shape
                    or result.dtype != np.float64
                ):
                    raise RuntimeError("invalid native solver crop")
                # A colour batch retains just the owned cores until its ordered commits.
                from sprezzatura.energy import finish_core

                output = finish_core(
                    job,
                    rows,
                    result[owned],
                    self.shape,
                    self.spacing,
                    guard=guarded,
                    damp=self.halo > 1,
                    corrected=corrected,
                    observe=observe,
                )
                return dict(output, solver=solver, owned_observed=self.to_numpy(job["observed"][owned]).copy(order="C"))
            else:
                result, solver = self.solve_field(
                    job["target"],
                    job["weights"],
                    self.spacing,
                    **arguments,
                    kernel=self.kernel,
                    return_tensor=True,
                    prepared=job["prepared"],
                )
                core = self.to_numpy(result[owned])
        del result
        delta = core - job["current"][owned]
        step = 1.0
        if guarded and self.halo > 1 and delta.any():
            # The step is measured from the start values with anchors applied, so an
            # anchor's own jump to its fixed value is never scaled.
            fixed_owned = job["fixed_values"][owned]
            start = np.where(np.isfinite(fixed_owned), fixed_owned, job["current"][owned])
            move = np.where(np.isfinite(fixed_owned), 0.0, core - start)
            if move.any():
                step = _energy_step(
                    job, rows, move, where if self.local_devices else self.device, self.spacing, self.residual
                )
            if step != 1.0:
                core = (start + step * move).astype(core.dtype, copy=False)
                delta = core - job["current"][owned]
        # The local dtype can itself round prescribed values. Restore the original
        # declarations before encoding, including for float32 solves.
        declared = job["fixed_values"][owned]
        anchor = np.isfinite(declared)
        if anchor.any():
            core = np.array(core, dtype=np.float64, copy=True)
            core[anchor] = declared[anchor]
            delta = core - job["current"][owned]
        exact_mask = anchor if anchor.any() else None
        guard = None
        if guarded:
            core, exact_mask, decoded, guard = _guard_decoded(
                job, rows, core, exact_mask, self.spacing, corrected, self.upper
            )
            if guard["decision"] == "retained_feasible_core":
                step = 0.0
            delta = decoded - job["current"][owned]
        return dict(
            core=core,
            guard=guard,
            step=step,
            delta=delta if observe else None,
            change=float(np.max(abs(delta))),
            solver=solver,
            owned_observed=self.to_numpy(job["observed"][owned]).copy(order="C"),
            exact_mask=exact_mask,
        )
