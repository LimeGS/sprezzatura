"""Coarse numerical pass. The coordinator alone loads providers and publishes generations."""

import math
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.linalg as la

# Local solves stop at ``rtol``, so the relative residual of a sweep levels off a few times above
# it (6-9x on the test problems) and wobbles there by roundoff. Rises at or below this multiple
# of ``rtol`` are that floor, not divergence.
_DIVERGENCE_RTOL_FACTOR = 100.0


def reduce_level(
    space,
    rhs,
    provide: Callable,
    count,
    *,
    store,
    spacing,
    native,
    need_reference,
    cold_reference,
    assemble,
    coarse_workers,
    device,
    residual: Callable,
) -> tuple[float, float] | None:
    """Accumulate P^T r in traversal order. None means cancellation before a full reduction."""
    norm = norm0 = 0.0
    if native:

        def native_crop(block):
            supplied = provide(block)
            if supplied is None:
                return None
            lo, hi, low, high, target, weights, declared, rows, reference_rows, exterior = supplied
            values = np.zeros_like(declared) if cold_reference else store.read(lo, hi)
            return lo, low, high, target, weights, declared, values, rows, reference_rows, exterior

        totals = space.pass_blocks(
            count,
            coarse_workers,
            rhs,
            spacing,
            native_crop,
            assemble=assemble,
            need_reference=need_reference,
            cold_reference=cold_reference,
        )
        if totals is None:
            return None
        norm, norm0 = totals
    else:

        def residual_part(lo, hi, low, high, target, weights, declared, mask, rows, reference_rows):
            """Owned-core residual norms and ``P^T r`` of one block; pure, thread-safe."""
            values = np.where(mask, declared, 0.0 if cold_reference else store.read(lo, hi))
            r = residual(target, weights, spacing, rows, values, mask, device)
            owned = tuple(slice(int(a), int(b)) for a, b in zip(low - lo, high - lo))
            r_core = r[owned]
            block_norm = float(la.norm(r_core.ravel(), check_finite=False))
            block_reference = 0.0
            if cold_reference:
                block_reference = block_norm
            elif need_reference:
                # Upgrade an older checkpoint in the current pass, even if free nodes have changed.
                anchored = np.where(mask, declared, 0.0)
                r0 = residual(target, weights, spacing, reference_rows, anchored, mask, device)
                block_reference = float(la.norm(r0[owned].ravel(), check_finite=False))
            window, part = space.restrict_box_part(low, high, r_core, ~mask[owned])
            return block_norm, block_reference, window, part

        def reduce(item):
            """Add one block's part in block order; assemble its operator rows if needed."""
            nonlocal norm, norm0
            lo, low, high, weights, mask, rows, exterior, job = item
            block_norm, block_norm0, window, part = job.result() if workers else job
            norm = math.hypot(norm, block_norm)
            norm0 = math.hypot(norm0, block_norm0)
            rhs.reshape(space.coarse_shape)[window] += part
            if assemble:
                space.add_block(lo, low, high, weights, ~mask, rows, exterior=exterior)

        # Providers (observations, fixed values, constraint rows) are called here, in block
        # order: they may cache per caller. Workers only compute on the arrays they get.
        workers = coarse_workers if coarse_workers > 1 and count > 1 else 0
        pool = ThreadPoolExecutor(workers, thread_name_prefix="coarse-residual") if workers else None
        inflight: deque = deque()
        try:
            for block in range(count):
                supplied = provide(block)
                if supplied is None:
                    return None
                lo, hi, low, high, target, weights, declared, rows, reference_rows, exterior = supplied
                del supplied
                mask = np.isfinite(declared)
                arguments = (lo, hi, low, high, target, weights, declared, mask, rows, reference_rows)
                job = pool.submit(residual_part, *arguments) if pool else residual_part(*arguments)
                inflight.append((lo, low, high, weights, mask, rows, exterior, job))
                del target, weights, declared, mask, rows, reference_rows, exterior, arguments, job
                while inflight and (len(inflight) > 2 * workers or inflight[0][-1].done()):
                    reduce(inflight.popleft())
            while inflight:
                reduce(inflight.popleft())
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            inflight.clear()

    return norm, norm0


def solve_level(
    space,
    rhs,
    norm,
    reference_norm,
    history_rows,
    *,
    native,
    coarse_divergence_sweeps,
    rtol,
    local_step,
    halo,
    coarse_step,
):
    """Guard divergence and compute one damped correction without touching the checkpoint."""
    if native:
        relative, local_active = space.guard(
            norm,
            reference_norm,
            history_rows,
            coarse_divergence_sweeps,
            rtol,
            local_step,
            halo,
        )
        solve_started = time.perf_counter()
        correction, step = space.solve(rhs, coarse_step)
    else:
        relative = norm / reference_norm if reference_norm else None
        if coarse_divergence_sweeps and relative is not None:
            history = [s.get("relative_residual") for s in history_rows]
            tail = history[-coarse_divergence_sweeps:] + [relative]
            if (
                len(tail) == coarse_divergence_sweeps + 1
                and None not in tail
                and all(b > a for a, b in zip(tail, tail[1:]))
                and tail[-1] > _DIVERGENCE_RTOL_FACTOR * rtol
            ):
                raise RuntimeError(
                    f"coarse Schwarz diverging: relative residual rose {coarse_divergence_sweeps} sweeps "
                    f"in a row ({', '.join(f'{v:.4g}' for v in tail)}); the checkpoint keeps the last sweep"
                )
        history = [s.get("relative_residual") for s in history_rows]
        local_active = local_step is True or (
            local_step == "auto"
            and halo > 1
            and (
                any(s.get("local_step_active") for s in history_rows)
                or (relative is not None and bool(history) and history[-1] is not None and relative > history[-1])
            )
        )
        solve_started = time.perf_counter()
        correction = space.solve(rhs)
        step = 1.0
        if coarse_step:
            # Energy-optimal step along P e with the assembled operator; 1 for an exact solve.
            curvature = float(correction @ (space.matrix @ correction))
            slope = float(rhs @ correction)
            step = min(max(slope / curvature, 0.0), 1.0) if curvature > 0 else 0.0
            correction = correction * step
    solve_s = time.perf_counter() - solve_started

    return correction, step, relative, local_active, solve_s
