"""Validate a durable block cursor and prepare the next atomic publication."""

import hashlib
import math
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from field_store import BlockStore


@dataclass(frozen=True, slots=True)
class _Cursor:
    sweep: int
    next_block: int
    maximum: float
    nonconverged: int
    anchors_checked: bool
    first_exact_sweep: int
    completed: list[dict[str, Any]]
    seen: dict[str, str]
    progress: dict[str, Any]


def restore_cursor(
    store: BlockStore, manifest: dict[str, Any], sweeps: int, blocks: int, batch_starts: list[int], native_plan: Any
) -> _Cursor:
    """Never allow a partial colour, forged anchor count or truncated sweep history."""
    progress = manifest["progress"]
    if not progress:
        progress = dict(sweep=1, next_block=0, sweep_max_update=0.0, completed_sweeps=[], source_receipts={})
        store.save_progress(progress)
    nonconverged = progress.get("nonconverged_solves", 0)
    if type(nonconverged) is not int or nonconverged < 0:
        raise ValueError("invalid persisted nonconverged solve count")
    first_sweep = _index(progress.get("sweep"), 1)
    first_block = _index(progress.get("next_block"))
    if native_plan is not None:
        native_plan.validate_cursor(sweeps, first_sweep, first_block)
    else:
        if first_sweep > sweeps or first_block > blocks:
            raise ValueError("checkpoint cursor exceeds run budget")
        if first_block not in batch_starts:
            raise ValueError("checkpoint cursor lies inside a colour batch")
    maximum = progress.get("sweep_max_update")
    completed, seen = progress.get("completed_sweeps"), progress.get("source_receipts")
    if (
        type(maximum) not in (int, float)
        or not math.isfinite(maximum)
        or maximum < 0
        or not isinstance(completed, list)
        or not isinstance(seen, dict)
        or len(completed) != first_sweep - int(first_block < blocks)
    ):
        raise ValueError("invalid persisted sweep statistics/source receipts")
    # Older checkpoints only measured their last chunk. A full rewrite or a
    # verification pass is required before claiming exactness for all stored chunks.
    anchors_checked = progress.get("exact_anchors_on_committed_chunks", not manifest["chunks"])
    first_exact_sweep = progress.get("first_exact_sweep", first_sweep + int(first_block > 0))
    if native_plan is not None:
        if (
            type(first_exact_sweep) is not int
            or not 1 <= first_exact_sweep <= first_sweep + 1
            or type(anchors_checked) is not bool
            or nonconverged > np.iinfo(np.uintp).max
        ):
            raise ValueError("invalid native checkpoint counters")
    for i, value in enumerate(completed, 1):
        if (
            not isinstance(value, dict)
            or value.get("sweep") != i
            or value.get("cores") != blocks
            or type(value.get("max_core_update")) not in (int, float)
            or not math.isfinite(value["max_core_update"])
            or value["max_core_update"] < 0
        ):
            raise ValueError("invalid completed sweep statistics")
    if any(
        not isinstance(k, str) or not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for k, v in seen.items()
    ):
        raise ValueError("invalid persisted source receipts")

    return _Cursor(
        first_sweep, first_block, maximum, nonconverged, anchors_checked, first_exact_sweep, completed, seen, progress
    )


def _index(value: object, minimum: int = 0) -> int:
    # Stored JSON numbers have to be integers, not booleans or decimals.
    if type(value) is not int or value < minimum:
        raise ValueError("integer run setting outside bounds")
    return value


def record_update(
    advice_state, solved, owned_observed, core, job, key, block, shape, block_started, boundary_s, block_boundary_start
):
    """Accumulate diagnostics without retaining the crop or a solved update."""
    telemetry_started = time.perf_counter()
    delta = solved.pop("delta")
    assert advice_state is not None and block_started is not None
    if solved["guard"] is not None:
        advice_state["measurement_scope"] = "decoded_owned_observed"
    selected = delta[owned_observed]
    square_sum = float(np.sum(selected * selected, dtype=np.float64))
    cumulative = advice_state["observed_sum_sq"] + square_sum
    if not math.isfinite(cumulative):
        raise ArithmeticError("nonfinite advisory sum of squares")
    advice_state["observed_sum_sq"] = cumulative
    advice_state["observed_count"] += int(selected.size)
    if selected.size:
        local_max = float(np.max(abs(selected)))
        advice_state["observed_max_update"] = max(advice_state["observed_max_update"] or 0.0, local_max)
        # One representative per block, bounded deterministic rank.
        ij = np.asarray(np.unravel_index(int(owned_observed.argmax()), core.shape)) + job["low"]
        rank = hashlib.sha256(key.astype("<i8").tobytes()).hexdigest()
        candidate = dict(node=int(np.ravel_multi_index(tuple(ij), shape)), rank=rank)
        advice_state["candidates"] = sorted(advice_state["candidates"] + [candidate], key=lambda value: value["rank"])[
            :32
        ]
    advice_state["next_block"] = block + 1
    advice_state["control_s"] += time.perf_counter() - telemetry_started
    advice_state["work_s"] += time.perf_counter() - block_started - (boundary_s - block_boundary_start)


def pending_progress(
    *,
    sweep,
    block,
    blocks,
    solved,
    progress,
    nonconverged,
    nonconvergence_policy,
    maximum,
    first_exact_sweep,
    anchors_checked,
    local_steps,
    guard_requested,
    completed,
    seen,
    coarse_factor,
    advance,
):
    """Compute the next record without making it visible before the matching core commit."""
    change, solver = solved["change"], solved["solver"]
    if advance is not None:
        cursor = advance(
            progress,
            sweep,
            block,
            blocks,
            first_exact_sweep,
            anchors_checked,
            local_steps,
            solved,
            nonconvergence_policy,
        )
        maximum = cursor.largest_change
        local_steps.update(minimum=cursor.minimum_step, damped=cursor.damped)
        next_block, next_nonconverged = cursor.next_block, cursor.nonconverged
        anchors_checked = bool(cursor.anchors_checked)
    else:
        block_converged = bool(solver["converged"])
        if not block_converged and (nonconvergence_policy != "continue" or solver.get("reason") != "maxiter"):
            raise RuntimeError("conditional block did not converge")
        maximum = max(maximum, change)
        if block == 0:
            local_steps.update(minimum=1.0, damped=0)
        local_steps["minimum"] = min(local_steps["minimum"], solved["step"])
        local_steps["damped"] += solved["step"] < 1.0
        next_block, next_nonconverged = block + 1, nonconverged + (not block_converged)
        if next_block == blocks and sweep >= first_exact_sweep:
            anchors_checked = True
    next_completed = list(completed)
    if block + 1 == blocks:
        stats = dict(sweep=sweep, cores=blocks, max_core_update=maximum)
        if guard_requested:  # Advisory: a resume inside the sweep restarts the count.
            stats.update(
                local_step_active=local_steps["active"],
                min_local_step=local_steps["minimum"],
                damped_local_steps=local_steps["damped"],
            )
        if coarse_factor is not None:
            opened = progress.get("coarse") or {}
            stats.update(relative_residual=opened.get("relative_residual"), coarse_s=opened.get("seconds"))
        next_completed.append(stats)
    # The store verifies exact anchor round trips before publishing this progress.
    pending = dict(
        sweep=sweep,
        next_block=next_block,
        sweep_max_update=maximum,
        completed_sweeps=next_completed,
        source_receipts=seen,
        nonconverged_solves=next_nonconverged,
        solver=dict(solver, scope="pre_encoding_local_solve"),
        core_max_update=change,
        **({"local_energy_guard": solved["guard"]} if solved["guard"] is not None else {}),
        decoded_fixed_value_error_max=0.0 if anchors_checked else None,
        exact_anchors_on_committed_chunks=anchors_checked,
        first_exact_sweep=first_exact_sweep,
        global_converged=False,
        physical_acceptance=False,
        **{k: progress[k] for k in ("coarse", "coarse_operator") if k in progress},
    )

    return pending
