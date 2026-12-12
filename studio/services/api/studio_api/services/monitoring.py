"""Bounded, observational projection of CLI progress; never an admission receipt."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import stat
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..errors import ApiError
from ..models import Attempt, Run
from ..settings import settings
from ..storage import secure_join

LABELS = {
    "prepare": "CT & prediction preparation",
    "fibres": "Fibres",
    "field": "Field calculation",
    "mesh": "Mesh extraction",
    "flatten": "Flattening",
    "original": "Original flattening",
    "surfaces": "Surface extraction & rendering",
    "tifxyz": "TIFXYZ export",
}
ACTIVE = {"CLAIMED", "RUNNING"}
MAX_JSON = 1 << 20


def number(value):
    return value if type(value) in (float, int) and 0 <= value <= 1e30 and math.isfinite(value) else None


def timestamp(value):
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc).timestamp() if value.tzinfo is None else value.timestamp()
    return number(value)


def selected_attempt(session: Session, run: Run, attempt_id: str | None = None) -> Attempt | None:
    if attempt_id:
        attempt = session.get(Attempt, attempt_id)
        if attempt is None or attempt.run_id != run.id:
            raise ApiError(404, "ATTEMPT_NOT_FOUND", "attempt not found for this run")
        return attempt
    return session.scalar(select(Attempt).where(Attempt.run_id == run.id).order_by(Attempt.attempt_no.desc()).limit(1))


class Metadata:
    def __init__(self, root: Path, *, disabled: bool = False):
        self.root = root
        self.disabled = disabled
        self.diagnostics: list[str] = (
            ["Historical progress snapshot unavailable; current output belongs to a newer attempt."] if disabled else []
        )
        self.modified: dict[str, float] = {}
        self.sha256: dict[str, str] = {}

    def read(self, relative: str) -> dict:
        if self.disabled:
            return {}
        try:
            path = secure_join(self.root, relative)
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_JSON:
                    raise ValueError("not bounded regular metadata")
                raw = stream.read(MAX_JSON + 1)
                if len(raw) > MAX_JSON:
                    raise ValueError("metadata too large")
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("expected metadata object")
            self.modified[relative] = info.st_mtime
            self.sha256[relative] = hashlib.sha256(raw).hexdigest()
            return value
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, ApiError, RuntimeError):
            self.diagnostics.append(f"{relative}: metadata unavailable or invalid; progress is not verified.")
            return {}

    def count(self, relative: str, table: str) -> int | None:
        if self.disabled:
            return None
        # Only fixed internal catalogs, never fibre blobs or payload directories.
        try:
            path = secure_join(self.root, relative)
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("not a regular catalog")
            with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.05) as db:
                db.execute("PRAGMA query_only=ON")
                db.execute("PRAGMA trusted_schema=OFF")
                calls = 0

                def budget():
                    nonlocal calls
                    calls += 1
                    return calls > 100

                db.set_progress_handler(budget, 1000)
                row = db.execute("SELECT type,sql FROM sqlite_master WHERE name=?", (table,)).fetchone()
                if not row or row[0] != "table" or "VIRTUAL" in (row[1] or "").upper():
                    raise ValueError("not a plain table")
                result = db.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
            self.modified[relative] = info.st_mtime
            return result
        except FileNotFoundError:
            return None
        except (OSError, ValueError, sqlite3.Error, ApiError, RuntimeError):
            self.diagnostics.append(f"{relative}: catalog progress unavailable within read budget.")
            return None


def grid_blocks(value: dict) -> int | None:
    shape, chunk = value.get("shape"), value.get("chunk")
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or any(type(n) is not int or not 0 < n <= 2**31 for n in shape)
        or type(chunk) is not int
        or chunk <= 0
    ):
        return None
    return math.prod((n + chunk - 1) // chunk for n in shape)


def numeric_fields(value: dict, keys: tuple[str, ...]) -> dict:
    if not isinstance(value, dict):
        return {}
    return {key: n for key in keys if (n := number(value.get(key))) is not None}


def preparation_cycles(reader: Metadata) -> dict:
    identity = reader.read("coarse/IDENTITY.json")
    method = identity.get("sampling")
    shape = identity.get("native_shape")
    if isinstance(method, dict) and method.get("algorithm") == "pooled-cell-moments-v1":
        saved = reader.read("coarse/calibration-progress.json")
        finished, total = saved.get("next_batch"), saved.get("total_batches")
        if type(finished) is not int or type(total) is not int or not 0 <= finished <= total <= 2**40:
            return {}
        counters = dict(
            exact_calibration=1,
            calibration_cycles_completed=finished,
            calibration_cycles_min=total,
            calibration_cycles_max=total,
            calibration_complete=int(bool(reader.read("coarse/CALIBRATION.json"))),
        )
        grid = identity.get("grid")
        tiles = (
            grid_blocks(dict(shape=grid.get("shape_zyx"), chunk=identity.get("chunk")))
            if isinstance(grid, dict)
            else None
        )
        if tiles is not None and identity["chunk"] <= 64:
            done = reader.count("coarse/maps/tiles.sqlite", "tiles")
            done = done if done is not None and 0 <= done <= tiles else 0
            counters.update(
                coarse_tiles_total=tiles,
                coarse_tiles_completed=done,
                preparation_cycles_completed=finished + done,
                preparation_cycles_min=total + tiles,
                preparation_cycles_max=total + tiles,
            )
        return counters
    if not isinstance(method, dict) or method.get("algorithm") != "stratified-cartesian-calibration-v1":
        return {}
    budgets = method.get("axis_budgets")
    if (
        budgets != [16, 32, 64]
        or method.get("replicates") != 2
        or not isinstance(shape, list)
        or len(shape) != 3
        or any(type(n) is not int or not 0 < n <= 2**31 for n in shape)
    ):
        return {}
    saved = reader.read("coarse/calibration-progress.json")
    index, repeat, z = (saved.get(k, 0) for k in ("budget_index", "repeat", "next_z"))
    if (
        any(type(n) is not int for n in (index, repeat, z))
        or not 0 <= index <= 3
        or not 0 <= repeat <= 2
        or not 0 <= z <= min(shape[0], budgets[min(index, 2)])
    ):
        return {}
    batches = [math.ceil(min(shape[0], budget) / 8) for budget in budgets]
    finished = sum(2 * n for n in batches[:index])
    if index < 3:
        finished += repeat * batches[index] + math.ceil(z / 8)
    maximum = sum(2 * n for n in batches)
    if finished > maximum:
        return {}
    counters = dict(
        calibration_cycles_completed=finished,
        calibration_cycles_min=sum(2 * n for n in batches[: max(2, index + 1)]),
        calibration_cycles_max=maximum,
        calibration_axis_budget=budgets[min(index, 2)],
        calibration_replicate=min(repeat + 1, 2),
        calibration_batch=min(z // 8 + 1, batches[min(index, 2)]),
        calibration_batches_per_replicate=batches[min(index, 2)],
        calibration_complete=int(bool(reader.read("coarse/CALIBRATION.json"))),
    )
    grid = identity.get("grid")
    total = (
        grid_blocks(dict(shape=grid.get("shape_zyx"), chunk=identity.get("chunk"))) if isinstance(grid, dict) else None
    )
    if total is not None:
        counters["coarse_tiles_total"] = total
        done = reader.count("coarse/maps/tiles.sqlite", "tiles")
        if done is not None and done <= total:
            counters["coarse_tiles_completed"] = done
        # For tiles <=64, sample_oriented makes exactly one four-channel pass per tile.
        if identity["chunk"] <= 64:
            calibrated = counters["calibration_complete"]
            counters["preparation_cycles_min"] = (
                finished if calibrated else counters["calibration_cycles_min"]
            ) + total
            counters["preparation_cycles_max"] = (finished if calibrated else maximum) + total
            counters["preparation_cycles_completed"] = finished + (done if done is not None and done <= total else 0)
    return counters


def monitoring(session: Session, run: Run, attempt_id: str | None = None) -> dict:
    now = datetime.now(timezone.utc).timestamp()
    attempt = selected_attempt(session, run, attempt_id)
    latest = selected_attempt(session, run)
    historical = bool(attempt and latest and attempt.id != latest.id)
    if historical and (snapshot := (attempt.supervisor or {}).get("monitoring")):
        stages = []
        for stage in snapshot.get("stages", []):
            stage = {**stage}
            if stage.get("state") == "running":
                stage["state"] = "interrupted"
            if isinstance(stage.get("progress"), dict):
                stage["progress"] = {**stage["progress"], "rate_per_second": None, "eta_seconds": None}
            stages.append(stage)
        return {**snapshot, "stages": stages, "historical": True, "resources_stale": True}
    root = settings().data_root / "workspaces" / run.id
    compiled = (attempt.compiled or {}) if attempt else {}
    output = Path(compiled.get("output_path") or root / "cli-output")
    # Compiled output is server-owned but can refer to an earlier retry; never follow arbitrary roots.
    try:
        output = secure_join(settings().data_root, str(output.relative_to(settings().data_root)))
    except (ValueError, ApiError, RuntimeError):
        raise ApiError(409, "MONITOR_OUTPUT_UNAVAILABLE", "output is outside the managed workspace") from None
    reader = Metadata(output, disabled=historical)
    sidecar_reader = Metadata(root)
    from .runtime_progress import parse as parse_progress

    observed = parse_progress(sidecar_reader.read(f"progress/{attempt.id}.json"), attempt, now) if attempt else None
    saved = reader.read("RUN.json") if attempt else {}
    config = {**(run.frozen_request or {}), **(saved.get("config") if isinstance(saved.get("config"), dict) else {})}
    plan = saved.get("plan") if isinstance(saved.get("plan"), dict) else {}
    records = saved.get("stages") if isinstance(saved.get("stages"), dict) else {}
    active = saved.get("active_stage")
    names = plan.get("stages")
    if not isinstance(names, list) or not names or any(not isinstance(n, str) for n in names):
        if run.operation_id in {"wf.run", "wf.resume", "wf.demo"}:
            names = ["prepare", "fibres", "field"]
            if config.get("until") not in names:
                names += (
                    ["mesh", "original"]
                    if config.get("flattening_method") == "original"
                    else ["surfaces"]
                    if config.get("surface_output") == "native"
                    else ["tifxyz"]
                    if config.get("surface_output") == "tifxyz"
                    else ["mesh", "original" if config.get("flattening_method") == "original" else "flatten"]
                )
        else:
            names = list(records) or ([active] if isinstance(active, str) else ["operation"])
    names = list(dict.fromkeys(names))[:32]
    until = config.get("until")
    if until in names:
        names = names[: names.index(until) + 1]
    for name in records:
        if name not in names and len(names) < 32:
            names.append(name)
    if isinstance(active, str) and active not in names:
        names.append(active)
    is_active = bool(attempt and attempt.state in ACTIVE and run.state in {"RUNNING", "DISPATCHED", "STOP_REQUESTED"})
    fresh = bool(attempt and reader.modified.get("RUN.json", 0) >= timestamp(attempt.created_at))
    if not fresh:
        active = None
    if not saved and not historical and names == ["operation"] and attempt:
        active = "operation"
    if observed and is_active and observed["status"] == "running":
        active = observed["stage"]
        if active not in names:
            names.insert(0, active)
    inputs = {
        "lasagna": "imported"
        if config.get("lasagna_input")
        else "not requested"
        if config.get("prediction") == "classical"
        else "calculated",
        "fibres": "imported" if config.get("fibres") else "calculated",
    }
    if run.operation_id == "wf.prepared_surfaces":
        inputs = {"lasagna": "not required", "fibres": "not required"}
    stages = []
    for name in names:
        record = records.get(name) if isinstance(records.get(name), dict) else None
        stage = dict(
            id=name,
            label=LABELS.get(name, name.replace("_", " ").capitalize()),
            state="complete"
            if record is not None
            else (
                "running"
                if is_active
                and (observed and observed["status"] == "running" or saved.get("status", "RUNNING") == "RUNNING")
                else "interrupted"
            )
            if name == active
            else "pending",
            mode=inputs["fibres"] if name == "fibres" else "calculated",
            seconds=None,
            counters={},
            checkpoint=None,
            detail="Progress unavailable until the runtime reports it.",
            progress_inherited=False,
        )
        if record:
            stage["seconds"] = number(record.get("seconds"))
            stage["detail"] = "CLI stage recorded. Scientific qualification is reported separately."
        if name == active and not record and saved.get("status", "RUNNING") == "RUNNING":
            started = timestamp(saved.get("updated"))
            end = now if is_active else (timestamp(attempt.ended_at) if attempt else None)
            if started is not None and end is not None and started <= end:
                stage["seconds"] = end - started
        if name == "prepare":
            stage["detail"] = (
                "Lasagna reused from imported input; CT/prediction preparation still runs."
                if inputs["lasagna"] == "imported"
                else "Lasagna / CT preparation and prediction; internal inference progress may be unavailable."
            )
            meta = reader.read("maps/TILES.json")
            total = grid_blocks(meta)
            done = reader.count("maps/tiles.sqlite", "tiles")
            if total is not None and done is not None and done <= total:
                stage["counters"] = {"tiles_completed": done, "tiles_total": total}
            cycles = preparation_cycles(reader)
            if cycles:
                stage["counters"].update(cycles)
                exact = bool(cycles.get("exact_calibration"))
                stage["phase"] = (
                    "Coarse maps"
                    if cycles["calibration_complete"]
                    else "Exact calibration"
                    if exact
                    else "Sampled calibration"
                )
                stage["detail"] = (
                    "Exact weighted cell moments; each batch verifies all four channels. Coarse maps and final validation follow."
                    if exact
                    else "Each calibration cycle reads grad_mag, nx, ny and cos. Calibration may expand from 16 to 32 to 64 samples per axis. Coarse maps and final validation follow."
                )
                stage["progress_inherited"] = bool(
                    attempt
                    and reader.modified.get("coarse/calibration-progress.json", now) < timestamp(attempt.created_at)
                )
        elif name == "fibres":
            receipt = reader.read("FIBRES.json")
            if stage["mode"] == "imported":
                imported = reader.read("fibres/IMPORT.json").get("input")
                total = imported.get("block_count") if isinstance(imported, dict) else None
                done = reader.count("fibres/fibres.sqlite", "done")
                if type(total) is int and total > 0 and done is not None and 0 <= done <= total:
                    complete = (
                        receipt.get("status") == "FIBRES_READY"
                        and isinstance(receipt.get("afv_sha256"), str)
                        and len(receipt["afv_sha256"]) == 64
                    )
                    stage["counters"].update(
                        source_blocks_completed=done,
                        source_blocks_total=total,
                        input_validation_complete=1,
                        final_validation_complete=int(complete),
                    )
                    pieces = reader.count("fibres/fibres.sqlite", "curves")
                    if pieces is not None:
                        stage["counters"]["retained_pieces"] = pieces
                    stage["phase"] = (
                        "Complete"
                        if complete
                        else "Checking AFV support"
                        if done < total
                        else "Final validation & publication"
                    )
                    stage["progress_inherited"] = bool(
                        attempt and reader.modified.get("fibres/fibres.sqlite", 0) < timestamp(attempt.created_at)
                    )
                else:
                    stage["phase"] = "Validating AFV input"
                stage["detail"] = (
                    "Validate AFV input, check source blocks against Lasagna support, then validate and publish fibre products. Counts are committed blocks, not fibres or elapsed-time percentages."
                )
            else:
                done = reader.count("fibres/fibres.sqlite", "done")
                if done is not None:
                    stage["counters"] = {"tiles_completed": done}
            stage["counters"].update(numeric_fields(receipt, ("count",)))
        elif name == "field":
            checkpoint = reader.read("field/CHECKPOINT.json")
            progress = checkpoint.get("progress")
            progress = progress if isinstance(progress, dict) else {}
            counters = numeric_fields(
                progress, ("sweep", "next_block", "iterations", "residual", "relative_residual", "nonconverged_solves")
            )
            status = reader.read("field/STATUS.json")
            failed = status.get("failed_solve")
            if isinstance(failed, dict):
                counters.update({f"failed_{k}": v for k, v in numeric_fields(failed, ("sweep", "block")).items()})
                counters.update(
                    {
                        f"failed_{k}": v
                        for k, v in numeric_fields(failed.get("solver"), ("iterations", "relative_residual")).items()
                    }
                )
                diagnostic = failed.get("solver")
                reason = diagnostic.get("reason") if isinstance(diagnostic, dict) else None
                stage["detail"] = f"Local solve failed: {str(reason)[:80]}. Last committed cursor retained."
            elif counters.get("nonconverged_solves", 0) > 0:
                stage["detail"] = (
                    "Local tolerance not reached in some committed solves. Completion and global convergence are separate."
                )
            counters.update(
                numeric_fields(progress, ("core_max_update", "sweep_max_update", "decoded_fixed_value_error_max"))
            )
            solver = numeric_fields(progress.get("solver"), ("iterations", "relative_residual", "residual_norm"))
            counters.update(
                {
                    f"local_solver_{key}" if key == "iterations" else f"local_{key}": value
                    for key, value in solver.items()
                }
            )
            if "next_block" in counters:
                counters["blocks_in_sweep"] = counters.pop("next_block")
            total = grid_blocks(checkpoint)
            if total is not None:
                counters["blocks_per_sweep"] = total
            completed = progress.get("completed_sweeps")
            if isinstance(completed, list):
                counters["completed_sweeps"] = len(completed)
            stage["counters"] = counters
            if checkpoint:
                stage["progress_inherited"] = bool(
                    attempt and reader.modified.get("field/CHECKPOINT.json", 0) < timestamp(attempt.created_at)
                )
                stage["checkpoint"] = dict(
                    file="field/CHECKPOINT.json",
                    updated_at=reader.modified.get("field/CHECKPOINT.json"),
                    verified=False,
                    note="Observed metadata only; resumability is not verified.",
                )
            from .field_progress import project as project_field

            field_monitor = project_field(
                reader,
                stage,
                config,
                checkpoint,
                status,
                sample_key=(str(reader.root), attempt.id) if attempt else None,
                now=now,
                attempt=attempt
                if not run.stop_requested and saved.get("status") in {"PAUSED", "COMPLETE", "FIELD_READY"}
                else None,
            )
            if field_monitor is not None:
                from .field_history import project as project_history

                field_monitor["sweep_history"] = project_history(
                    session, run, attempt, reader, checkpoint, field_monitor
                )
                stage["field_monitor"] = field_monitor
                stage["phase"] = next(p["label"] for p in field_monitor["phases"] if p["id"] == field_monitor["phase"])
                if not status.get("failed_solve") and not counters.get("nonconverged_solves"):
                    stage["detail"] = (
                        "Observed committed field work, including retained work. Scheduled sweeps are not global convergence."
                    )
                if field_monitor.get("result"):
                    stage.update(
                        state="complete",
                        phase="Finished",
                        detail="Requested field work completed successfully. Numerical convergence and field readiness are separate.",
                    )
                    end = timestamp(attempt.ended_at)
                    field_monitor["result"]["specs"].extend(
                        [
                            dict(
                                label="Attempt duration (s)",
                                value=max(0, end - timestamp(attempt.started_at)) if attempt.started_at else None,
                            ),
                            dict(
                                label="Total elapsed including pauses (s)",
                                value=max(0, end - timestamp(run.created_at)),
                            ),
                        ]
                    )
                    from .field_continue import availability

                    field_monitor["result"]["continuation"] = availability(
                        session, run, reader, field_monitor["result"]
                    )
        elif name == "surfaces":
            status = reader.read("surfaces/STATUS.json")
            stage["counters"] = numeric_fields(status, ("active_level", "elapsed_s", "aggregate_rss_bytes"))
            detail = status.get("progress") if isinstance(status.get("progress"), dict) else {}
            keys = (
                "completed",
                "total",
                "iterations",
                "vertices",
                "faces",
                "seconds",
                "elapsed_s",
                "source_faces",
                "face_cursor",
                "mapped_area",
                "source_area",
                "render_tiles",
                "scratch_bytes",
                "next_tile",
                "total_tiles",
            )
            stage["counters"].update(numeric_fields(detail, keys))
            stage["counters"].update(numeric_fields(detail.get("mesh_progress"), keys))
            if isinstance(status.get("phase"), str):
                stage["phase"] = status["phase"][:80]
        elif name == "operation":
            stage["label"] = run.operation_id.removeprefix("wf.").replace("_", " ").capitalize()
            stage["phase"] = (
                "Processing " + stage["label"]
                if attempt and attempt.state == "RUNNING"
                else "Starting " + stage["label"]
            )
            stage["detail"] = (
                "Operation phase only until measured counters are reported; heartbeat is not work advancement."
            )
            candidates = {
                "wf.prepared_mesh": ("STATUS.json", "mesh/STATUS.json"),
                "wf.mesh": ("meshes/STATUS.json",),
                "wf.prepared_surfaces": ("surfaces/STATUS.json", "STATUS.json"),
                "wf.tifxyz": ("tifxyz/STATUS.json", "STATUS.json"),
            }.get(run.operation_id, ("STATUS.json", "progress.json"))
            for relative in candidates:
                status = reader.read(relative)
                if not status:
                    continue
                detail = status.get("progress") if isinstance(status.get("progress"), dict) else status
                stage["counters"].update(
                    numeric_fields(
                        detail,
                        (
                            "next_tile",
                            "total_tiles",
                            "face_cursor",
                            "source_faces",
                            "completed",
                            "total",
                            "iterations",
                            "render_tiles",
                        ),
                    )
                )
                stage["phase"] = str(status.get("phase") or status.get("status") or stage["phase"])[:160]
                break
        if observed and observed["stage"] == name and not stage.get("field_monitor", {}).get("result"):
            stage.update(phase=observed["phase"], progress=observed, seconds=observed["elapsed_seconds"])
            stage["counters"].update(observed["counters"])
            stage["detail"] = (
                "Measured runtime phase; committed work and retained/rechecked/new counters are separate. Phase completion is not scientific publication."
            )
        if record and record.get("mode") == "reused":
            stage.update(
                mode="reused",
                progress_inherited=True,
                detail="Complete stage reused from a prior run; producer provenance retained. Scientific qualification is separate.",
            )
        if run.operation_id == "wf.prepared_mesh":
            from .mesh_progress import project as project_mesh

            stage["label"] = "Mesh extraction"
            mesh_monitor = project_mesh(
                reader, run, attempt, now=now, sample_key=(str(reader.root), attempt.id) if attempt else None
            )
            stage["mesh_monitor"] = mesh_monitor
            if mesh_monitor["completed"] is not None:
                stage["counters"]["tiles_completed"] = mesh_monitor["completed"]
            if mesh_monitor["total"] is not None:
                stage["counters"]["tiles_total"] = mesh_monitor["total"]
            if mesh_monitor["phase"] != "Starting":
                stage["phase"] = mesh_monitor["phase"]
            if mesh_monitor["finished"]:
                stage["state"] = "complete"
            elif mesh_monitor["phase"] == "Stopped":
                stage["state"] = "interrupted"
            elif is_active and stage["state"] == "pending":
                stage["state"] = "running"
            stage["detail"] = (
                "Extraction advances tile by tile; every tile adds to all requested levels. "
                "Per-mesh counts are final only when MESH.json is published."
            )
        stages.append(stage)
    heartbeat = timestamp(attempt.heartbeat_at) if attempt else None
    age = max(0, now - heartbeat) if heartbeat is not None else None
    created = timestamp(run.created_at)
    started = timestamp(attempt.started_at) if attempt else None
    ended = timestamp(attempt.ended_at) if attempt else None
    lifecycle_end = ended or (
        timestamp(run.updated_at) if run.state not in {"QUEUED", "DISPATCHED", "RUNNING", "STOP_REQUESTED"} else None
    )
    telemetry = ((attempt.supervisor or {}).get("telemetry") or {}) if attempt else {}
    warnings = []
    if is_active and (age is None or age > settings().run_stale_seconds):
        warnings.append("Worker heartbeat overdue or not received. Check worker connectivity before intervening.")
    if run.stop_requested:
        warnings.append("Stop requested; waiting for cooperative shutdown. Force kill may lose unsaved work.")
    if fresh and saved.get("error"):
        warnings.append(str(saved["error"])[:2000])
    if attempt:
        followups = (attempt.supervisor or {}).get("followups") or {}
        if followups.get("status") == "failed":
            warnings.append("Flattening follow-up was not created: " + str(followups.get("reason"))[:300])
    # Rewriting metadata proves activity, not monotone advancement.
    last_progress = None
    last_activity = max(reader.modified.values(), default=None)
    if observed:
        last_progress = observed["advanced_at"]
        last_activity = observed["activity_at"]
    else:
        field = next((s.get("field_monitor") for s in stages if s["id"] == "field"), None)
        if field:
            last_progress = field["last_progress_at"]
    quiet_since = last_progress or (observed["phase_started_at"] if observed else started)
    if is_active and quiet_since and now - quiet_since > 300:
        warnings.append(
            "No progress metadata update for over 5 minutes. Quiet computation is not proof of a stall; inspect resources and logs."
        )
    return dict(
        generated_at=now,
        historical=historical,
        attempt_id=attempt.id if attempt else None,
        stages=stages,
        inputs=inputs,
        activity=next(
            (s["label"] for s in stages if s["state"] == "running"),
            (
                "Waiting for resumed runtime"
                if attempt and attempt.action == "resume" and not fresh
                else "Waiting for runtime progress"
            )
            if is_active
            else (attempt.state if historical else run.state).replace("_", " ").capitalize(),
        ),
        timing=dict(
            created_at=created,
            started_at=started,
            ended_at=ended,
            elapsed_seconds=max(0, (lifecycle_end or now) - created),
            attempt_seconds=max(0, (ended or now) - started) if started else None,
            queue_seconds=max(0, timestamp(attempt.created_at) - enqueued)
            if attempt and (enqueued := number((attempt.supervisor or {}).get("enqueued_at"))) is not None
            else None,
            claim_to_start_seconds=max(0, started - timestamp(attempt.created_at)) if started else None,
        ),
        heartbeat=dict(
            at=heartbeat, age_seconds=age, stale=is_active and (age is None or age > settings().run_stale_seconds)
        ),
        last_progress_at=last_progress,
        last_activity_at=last_activity,
        resources_stale=not isinstance(telemetry.get("sampled_at"), (int, float)) or now - telemetry["sampled_at"] > 30,
        resources=telemetry,
        warnings=warnings,
        diagnostics=reader.diagnostics + sidecar_reader.diagnostics,
        io=numeric_fields(saved.get("io"), ("requests", "bytes", "cache_hits", "read_bytes", "seconds")),
        progress_source="CLI metadata; not a verified scientific receipt",
    )
