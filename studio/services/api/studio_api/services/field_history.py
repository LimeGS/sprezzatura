"""Bounded sweep observations; never compute residuals from a mutable field."""

from __future__ import annotations

import math
from datetime import timezone

from sqlalchemy import select

from ..models import Attempt
from .field_progress import integer, number


def digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def measurement(result, attempt, observed_at, generations, blocks, rtol):
    if (
        not isinstance(result, dict)
        or result.get("execution_finished") is not True
        or attempt.state != "EXITED"
        or attempt.exit_code != 0
        or not attempt.ended_at
        or (attempt.supervisor or {}).get("stop_requested")
    ):
        return None
    specs = result.get("specs")
    if (
        not isinstance(specs, list)
        or len(specs) > 64
        or any(not isinstance(row, dict) or not isinstance(row.get("label"), str) for row in specs)
    ):
        return None
    values = {row["label"]: row.get("value") for row in specs}
    if len(values) != len(specs):
        return None
    sha, sweep = values.get("Checkpoint SHA-256"), integer(result.get("completed_sweeps"))
    if (
        not digest(sha)
        or generations.get(sha) != sweep
        or not sweep
        or result.get("sweep_budget") != sweep
        or result.get("blocks_per_sweep") != blocks
        or result.get("completed_solves") != sweep * blocks
    ):
        return None
    residual, rhs, relative, target = (
        number(values.get(key)) for key in ("Residual L2", "RHS L2", "Relative residual", "Relative target (rtol)")
    )
    converged = result.get("global_converged")
    if (
        None in (residual, rhs, relative, target)
        or not target
        or target != rtol
        or type(converged) is not bool
        or number(values.get("Fixed storage max error")) != 0
        or converged != (relative <= target)
        or converged != (residual <= target * rhs)
        or not math.isclose(relative, residual / rhs if rhs else 0, rel_tol=1e-9, abs_tol=1e-15)
    ):
        return None
    created = attempt.created_at.replace(tzinfo=timezone.utc).timestamp()
    ended = attempt.ended_at.replace(tzinfo=timezone.utc).timestamp()
    if number(observed_at) is None or not created <= observed_at <= ended + 60:
        return None
    return dict(
        relative_residual=relative,
        residual_l2=residual,
        rhs_l2=rhs,
        rtol=target,
        global_converged=converged,
        checkpoint_sha256=sha,
        sweep_budget=sweep,
        attempt_id=attempt.id,
        attempt_no=attempt.attempt_no,
        observed_at=observed_at,
    )


def project(session, run, attempt, reader, checkpoint, field):
    progress = checkpoint.get("progress")
    blocks, budget = field["blocks_per_sweep"], field["sweeps"]
    sha = reader.sha256.get("field/CHECKPOINT.json")
    if not isinstance(progress, dict) or not blocks or not budget or not digest(sha):
        return None
    completed = progress.get("completed_sweeps")
    sweep, cursor = integer(progress.get("sweep")), integer(progress.get("next_block"))
    if (
        not isinstance(completed, list)
        or len(completed) > budget
        or not sweep
        or sweep > budget
        or cursor is None
        or cursor > blocks
        or len(completed) > (sweep - 1) + (cursor == blocks)
        or any(
            not isinstance(row, dict) or integer(row.get("sweep")) != i or integer(row.get("cores")) != blocks
            for i, row in enumerate(completed, 1)
        )
    ):
        return None
    rows = [
        dict(sweep=row["sweep"], cores=blocks, max_core_update=number(row.get("max_core_update")), verification=None)
        for row in completed[-256:]
    ]
    generations = {sha: budget}
    extensions = checkpoint.get("sweep_extensions", [])
    previous, ancestors = None, {}
    if isinstance(extensions, list) and len(extensions) <= 256:
        for extension in extensions:
            if not isinstance(extension, dict):
                break
            start, end = integer(extension.get("from")), integer(extension.get("to"))
            ancestor = extension.get("previous_checkpoint_sha256")
            if (
                not start
                or end is None
                or start >= end
                or end > budget
                or not digest(ancestor)
                or ancestor in ancestors
                or (previous is not None and previous != start)
            ):
                break
            ancestors[ancestor], previous = start, end
        else:
            if previous == budget:
                generations.update(ancestors)
    identity = checkpoint.get("identity")
    rtol = number(identity.get("rtol")) if isinstance(identity, dict) else None
    sources = []
    if attempt and len(generations) > 1:
        # shortcut: inspect the latest 32 prior attempts; add pagination if longer histories are needed.
        prior = session.scalars(
            select(Attempt)
            .where(Attempt.run_id == run.id, Attempt.attempt_no < attempt.attempt_no)
            .order_by(Attempt.attempt_no.desc())
            .limit(32)
        )
        for old in prior:
            if (old.compiled or {}).get("output_path") != (attempt.compiled or {}).get("output_path"):
                continue
            snapshot = (old.supervisor or {}).get("monitoring")
            if not isinstance(snapshot, dict) or not isinstance(snapshot.get("stages"), list):
                continue
            stage = next((s for s in snapshot["stages"] if isinstance(s, dict) and s.get("id") == "field"), {})
            saved = stage.get("field_monitor")
            if isinstance(saved, dict):
                sources.append((saved.get("result"), old, snapshot.get("generated_at")))
    if attempt:
        sources.insert(0, (field.get("result"), attempt, reader.modified.get("GLOBAL_RESIDUAL.json")))
    measured = {}
    for result, source, observed_at in sources:
        value = measurement(result, source, observed_at, generations, blocks, rtol)
        if value is not None:
            measured.setdefault(value["sweep_budget"], value)
    for row in rows:
        row["verification"] = measured.get(row["sweep"])
    return dict(
        checkpoint_sha256=sha,
        sweep_budget=budget,
        blocks_per_sweep=blocks,
        completed_sweeps=len(completed),
        omitted_sweeps=max(0, len(completed) - len(rows)),
        rows=rows,
    )
