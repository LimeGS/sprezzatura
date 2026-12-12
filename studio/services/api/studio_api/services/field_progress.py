"""Read-only field phases for runtimes without optional progress sidecars."""

from __future__ import annotations

import math
import os
import sqlite3
import stat
import time
from collections import OrderedDict
from threading import Lock

from ..errors import ApiError
from ..storage import secure_join

_samples = OrderedDict()
_sample_lock = Lock()


def sample(key, phase, completed, total, now, active):
    """Attempt-scoped, bounded observations; restart/unknown counts reset the baseline."""
    if key is None:
        return None, None, None
    with _sample_lock:
        previous = _samples.pop(key, None)
        if not active or completed is None:
            return None, None, None
        rate = eta = advanced = None
        if previous and previous[0] == phase and completed >= previous[1] and 0 < now - previous[2] <= 60:
            elapsed = now - previous[2]
            advanced = previous[3]
            if completed > previous[1]:
                advanced = now
                if elapsed >= 1:
                    rate = (completed - previous[1]) / elapsed
                    eta = max(0, total - completed) / rate if total is not None else None
        _samples[key] = (phase, completed, now, advanced)
        while len(_samples) > 256:
            _samples.popitem(last=False)
        return rate, eta, advanced


def integer(value):
    return value if type(value) is int and 0 <= value <= 2**40 else None


def number(value):
    return value if type(value) in (int, float) and 0 <= value <= 1e30 and math.isfinite(value) else None


def catalog(reader):
    """Count the small committed-curve index; never scan pair payloads."""
    relative = "pairs/pairs.sqlite"
    try:
        lexical = reader.root / relative
        if lexical.is_symlink() or lexical.parent.is_symlink():
            raise ValueError("catalog symlink")
        path = secure_join(reader.root, relative)
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("catalog is not regular")
            # Do not create SHM sidecars or ignore uncheckpointed WAL state.
            if stream.read(100)[18:20] == b"\x02\x02":
                raise ValueError("WAL catalog observation unavailable")
        deadline = time.monotonic() + 0.05
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.025) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA cache_size=-256")
            db.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
            for table in ("done", "pairs"):
                row = db.execute("SELECT type,sql FROM sqlite_master WHERE name=?", (table,)).fetchone()
                if not row or row[0] != "table" or "VIRTUAL" in (row[1] or "").upper():
                    raise ValueError("expected plain catalog table")
            done = db.execute("SELECT count(*) FROM done").fetchone()[0]
            last = db.execute("SELECT max(id) FROM pairs").fetchone()[0]
        current = path.stat()
        if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
            raise ValueError("catalog replaced while observed")
        reader.modified[relative] = current.st_mtime
        return integer(done), integer(last)
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError, RuntimeError, sqlite3.Error, ApiError):
        reader.diagnostics.append(f"{relative}: field counters unavailable within read-only budget.")
        return None, None


COARSE_STEPS = ("coarse-residual", "coarse-solve", "coarse-apply")


def schwarz(status, status_current, config):
    """Two-level Schwarz state from field/STATUS.json; None for one-level block runs."""
    coarse = status.get("coarse") if status_current else None
    coarse = coarse if isinstance(coarse, dict) else {}
    factor = integer(coarse.get("factor"))
    if factor is None:
        factor = integer(config.get("field_coarse_factor"))
    if not factor or factor > 2**20:
        return None
    phase = status.get("phase") if status_current else None
    stage = coarse.get("stage")
    stage = f"coarse-{stage}" if stage in ("residual", "solve", "apply") else stage
    details = {
        key: value
        for key in ("size", "nnz", "setup_s", "residual_norm", "relative_residual", "solve_s", "seconds")
        if (value := number(coarse.get(key))) is not None
    }
    details.update({key: value for key in ("sweep", "next_block") if (value := integer(coarse.get(key))) is not None})
    if isinstance(coarse.get("method"), str):
        details["method"] = coarse["method"][:80]
    if stage in COARSE_STEPS or stage == "done":
        details["stage"] = stage
    # The producer may omit `phase`; the coarse stage of the current sweep then says where the sweep is.
    current_sweep = details.get("sweep") is not None and details.get("sweep") == integer(status.get("sweep"))
    if isinstance(phase, str):
        step = (
            phase
            if phase in ("coarse-residual", "coarse-solve")
            else "tiles"
            if status.get("status") == "RUNNING"
            else None
        )
    else:
        # The correction is added as each tile is read, so `apply` is the tile pass of that sweep.
        step = (
            stage
            if current_sweep and stage in ("coarse-residual", "coarse-solve")
            else "tiles"
            if current_sweep and stage in ("coarse-apply", "done")
            else None
        )
    history = []
    completed = status.get("completed_sweeps") if status_current else None
    if isinstance(completed, list):
        for row in completed[-256:]:
            if isinstance(row, dict) and integer(row.get("sweep")):
                history.append(
                    dict(
                        sweep=row["sweep"],
                        relative_residual=number(row.get("relative_residual")),
                        coarse_s=number(row.get("coarse_s")),
                    )
                )
    return dict(coarse_factor=factor, step=step, coarse=details, residual_history=history)


MEMORY_TIERS = ("disk", "field", "all")


def text(value, limit=300):
    return value[:limit] if isinstance(value, str) else None


def memory(status, status_current):
    """Memory tier the CLI chose for the field build; absent unless the CLI chose one."""
    value = status.get("memory") if status_current else None
    if not isinstance(value, dict) or value.get("tier") not in MEMORY_TIERS:
        return None
    result = dict(
        tier=value["tier"],
        requested=value.get("requested") if value.get("requested") in ("auto", *MEMORY_TIERS) else None,
        source=value.get("source")
        if value.get("source") in ("MemAvailable", "cgroup", "sysconf", "given", "unknown")
        else None,
        checkpoint=value.get("checkpoint") if value.get("checkpoint") in ("block", "sweep") else None,
        warning=text(value.get("warning")),
        note=text(value.get("note")),
    )
    for key in (
        "available_bytes",
        "reserve_bytes",
        "usable_bytes",
        "field_bytes",
        "observation_bytes",
        "field_cache_bytes",
        "observation_cache_bytes",
    ):
        result[key] = integer(value.get(key))
    fraction = number(value.get("observations_cached_fraction"))
    result["observations_cached_fraction"] = fraction if fraction is not None and fraction <= 1 else None
    return result


def checkpoint_policy(status, status_current):
    """How often the on-disk checkpoint advances and what a crash would lose right now."""
    value = status.get("checkpoint_policy") if status_current else None
    if not isinstance(value, dict) or value.get("policy") not in ("block", "sweep"):
        return None
    result = dict(policy=value["policy"], running=value.get("running") if type(value.get("running")) is bool else None)
    for key in ("pending_chunks", "flushes", "chunks", "bytes"):
        result[key] = integer(value.get(key))
    for key in ("seconds", "last_s"):
        result[key] = number(value.get(key))
    return result


def project(reader, stage, config, checkpoint, status, *, sample_key=None, now=None, attempt=None):
    if reader.disabled:
        return None
    progress = checkpoint.get("progress")
    progress = progress if isinstance(progress, dict) else {}
    published = reader.read("pairs/PAIRS.json")
    fibres = reader.read("FIBRES.json")
    verification = reader.read("GLOBAL_RESIDUAL.json")
    if reader.modified.get("GLOBAL_RESIDUAL.json", 0) < reader.modified.get("field/CHECKPOINT.json", 0):
        verification = {}
    from .field_results import project_result

    result = project_result(
        reader, attempt=attempt, config=config, checkpoint=checkpoint, status=status, verification=verification, now=now
    )
    done, last = catalog(reader)
    total_curves = integer(fibres.get("count"))
    if done is not None and total_curves is not None and done > total_curves:
        done = None
    shape, chunk = checkpoint.get("shape"), checkpoint.get("chunk")
    blocks = None
    if (
        isinstance(shape, list)
        and len(shape) == 3
        and all(integer(n) and n <= 2**31 for n in shape)
        and integer(chunk)
        and chunk <= 2**31
    ):
        blocks = math.prod((n + chunk - 1) // chunk for n in shape)
        if blocks > 2**40:
            blocks = None
    chunks = checkpoint.get("chunks")
    initialized = len(chunks) if isinstance(chunks, dict) else None
    if initialized is not None and blocks is not None and initialized > blocks:
        initialized = None
    solver = progress.get("solver")
    solver = solver if isinstance(solver, dict) else {}
    init_done = progress.get("initialization_done") is True or bool(solver)
    sweep, next_block = integer(progress.get("sweep")), integer(progress.get("next_block"))
    identity = checkpoint.get("identity")
    sweeps = integer(identity.get("sweeps")) if isinstance(identity, dict) else None
    if not sweeps or sweeps > 2**20:
        sweeps = integer(config.get("sweeps", 4))
    visits = planned = None
    if blocks is not None and sweeps and sweeps <= 2**20:
        planned = blocks * sweeps
        if planned > 2**40:
            planned = None
        if sweep and sweep <= sweeps and next_block is not None and next_block <= blocks:
            visits = (sweep - 1) * blocks + next_block
    status_current = reader.modified.get("field/STATUS.json", 0) >= reader.modified.get("field/CHECKPOINT.json", 0)
    solve_done = (status_current and status.get("status") == "SWEEP_BUDGET_REACHED") or (
        planned is not None and visits == planned
    )
    bounded = bool(config.get("bounded_preparation")) or bool(published)
    catalog_done = isinstance(published.get("sha256"), str) and len(published["sha256"]) == 64
    current = (
        "catalog"
        if bounded and not catalog_done
        else "initialization"
        if not init_done
        else "solve"
        if not solve_done
        else "verification"
    )
    active = stage["state"] == "running"
    phases = []
    rows = (
        ("catalog", "Pair catalog", done, total_curves, "curves", catalog_done or not bounded),
        ("initialization", "Field initialization", initialized, blocks, "blocks", init_done),
        ("solve", "Field sweeps", visits, planned, "block solves", solve_done),
        (
            "verification",
            "Global verification",
            None,
            None,
            "checks",
            bool(verification) and verification.get("status") != "PAUSED",
        ),
    )
    for key, label, completed, total, unit, complete in rows:
        state = "complete" if complete else ("running" if active else "interrupted") if key == current else "pending"
        if key == "catalog" and not bounded:
            state = "not_required"
        if (
            key == current
            and status_current
            and (status.get("status") in ("FAILED", "RESOURCE_UNAVAILABLE") or status.get("failed_solve"))
        ):
            state = "failed"
        phases.append(dict(id=key, label=label, state=state, completed=completed, total=total, unit=unit))
    latest = {
        key: value
        for key in ("iterations", "relative_residual", "residual_norm")
        if (value := number(solver.get(key))) is not None
    }
    global_converged = verification.get("global_converged")
    current_phase = next(p for p in phases if p["id"] == current)
    rate, eta, advanced = sample(
        sample_key,
        current,
        current_phase["completed"],
        current_phase["total"],
        now if now is not None else time.time(),
        active,
    )
    return dict(
        phase=current,
        phases=phases,
        result=result,
        last_pair_id=last,
        sweep=sweep,
        sweeps=sweeps,
        blocks_per_sweep=blocks,
        latest_solver=latest,
        rate_per_second=rate,
        eta_seconds=eta,
        last_progress_at=advanced,
        active_block=integer(status.get("active_block")),
        schwarz=schwarz(status, status_current, config),
        memory=memory(status, status_current),
        checkpoint_policy=checkpoint_policy(status, status_current),
        verification=dict(
            global_converged=global_converged if type(global_converged) is bool else None,
            residual_l2=number(verification.get("residual_l2")),
            rhs_l2=number(verification.get("rhs_l2")),
        ),
        updated_at=max(reader.modified.values(), default=None),
    )
