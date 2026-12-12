"""Bounded completion evidence, distinct from scientific publication."""

from __future__ import annotations

import math
from datetime import timezone

from .field_progress import integer, number


def project_result(reader, *, attempt, config, checkpoint, status, verification, now):
    if (
        reader.disabled
        or not attempt
        or attempt.state != "EXITED"
        or attempt.exit_code != 0
        or not attempt.ended_at
        or (attempt.supervisor or {}).get("stop_requested")
    ):
        return None
    created = attempt.created_at.replace(tzinfo=timezone.utc).timestamp()
    ended = attempt.ended_at.replace(tzinfo=timezone.utc).timestamp()
    measured = reader.modified.get("GLOBAL_RESIDUAL.json", 0)
    if not created <= measured <= ended or verification.get("checkpoint_sha256") != reader.sha256.get(
        "field/CHECKPOINT.json"
    ):
        return None
    converged = verification.get("global_converged")
    if type(converged) is not bool or verification.get("status") != ("VERIFIED" if converged else "NONCONVERGED"):
        return None
    identity, progress = checkpoint.get("identity"), checkpoint.get("progress")
    if not isinstance(identity, dict) or not isinstance(progress, dict):
        return None
    shape, chunk, sweeps = checkpoint.get("shape"), checkpoint.get("chunk"), integer(identity.get("sweeps"))
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or not all(integer(n) and n <= 2**31 for n in shape)
        or not integer(chunk)
        or chunk > 2**31
        or not sweeps
        or sweeps > 2**20
    ):
        return None
    blocks = math.prod((n + chunk - 1) // chunk for n in shape)
    completed = progress.get("completed_sweeps")
    if (
        blocks * sweeps > 2**40
        or progress.get("sweep") != sweeps
        or progress.get("next_block") != blocks
        or not isinstance(completed, list)
        or len(completed) != sweeps
        or any(
            not isinstance(row, dict) or row.get("sweep") != i or row.get("cores") != blocks
            for i, row in enumerate(completed, 1)
        )
        or status.get("failed_solve")
        or status.get("status") != "SWEEP_BUDGET_REACHED"
    ):
        return None
    residual, rhs, relative, rtol = (
        number(verification.get(k)) for k in ("residual_l2", "rhs_l2", "relative_residual", "rtol")
    )
    if None in (residual, rhs, relative, rtol) or not rtol or rtol != identity.get("rtol"):
        return None
    if number(verification.get("fixed_storage_max_error")) != 0:
        return None
    if converged != (residual <= rtol * rhs) or converged != (relative <= rtol):
        return None
    backend = verification.get("solver_backend")
    backend = backend if isinstance(backend, dict) else {}

    def text(value):
        return value[:200] if isinstance(value, str) else None

    def vector(value):
        return (
            value
            if isinstance(value, list)
            and len(value) == 3
            and all(type(n) in (int, float) and math.isfinite(n) and abs(n) <= 1e30 for n in value)
            else None
        )

    publication = reader.read("FIELD.json") if converged else {}
    ready = bool(
        converged
        and publication.get("status") == "FIELD_READY"
        and publication.get("global_converged") is True
        and publication.get("checkpoint_sha256") == verification["checkpoint_sha256"]
    )
    rows = [
        ("Execution", "Completed successfully"),
        ("Global convergence", "Reached" if converged else "Not reached"),
        ("Field readiness", "Published · globally verified (reported)" if ready else "Not qualified for publication"),
        ("Relative residual", relative),
        ("Relative target (rtol)", rtol),
        ("Residual L2", residual),
        ("RHS L2", rhs),
        ("Absolute target (rtol × RHS L2)", rtol * rhs),
        ("Fixed storage max error", number(verification.get("fixed_storage_max_error"))),
        ("Completed / target sweeps", f"{sweeps} / {sweeps}"),
        ("Committed block solves", blocks * sweeps),
        ("Blocks per sweep", blocks),
        ("Grid shape (ZYX)", shape),
        ("Grid spacing (XYZ, µm)", vector(identity.get("spacing_xyz"))),
        ("Grid origin (XYZ, µm)", vector(identity.get("origin_xyz"))),
        ("Grid nodes", math.prod(shape)),
        ("Free nodes", integer(verification.get("free_nodes"))),
        ("Observed nodes", integer(verification.get("observed_nodes"))),
        ("Stored field payload (bytes)", integer(status.get("stored_bytes"))),
        ("Precision", text(backend.get("dtype") or identity.get("dtype"))),
        ("Device", text(backend.get("device") or identity.get("device"))),
        ("GPU", text(backend.get("gpu_name"))),
        ("Max iterations per block", integer(identity.get("maxiter"))),
        ("Chunk", chunk),
        ("Halo", integer(identity.get("halo"))),
        ("Solver elapsed (s)", number(status.get("elapsed_s"))),
        ("Verification time (s)", None),
        ("Checkpoint SHA-256", reader.sha256.get("field/CHECKPOINT.json")),
    ]
    return dict(
        execution_finished=True,
        global_converged=converged,
        ready=ready,
        completed_sweeps=sweeps,
        sweep_budget=sweeps,
        completed_solves=blocks * sweeps,
        blocks_per_sweep=blocks,
        specs=[dict(label=k, value=v) for k, v in rows],
    )
