"""Run lifecycle, durable actions and allowed-action computation."""

from __future__ import annotations

import base64
import codecs
import json
import math
import re
import struct
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session
from studio_adapters.recipes import RECIPES, get_recipe
from studio_adapters.registry import get_adapter
from studio_contracts.digests import digest

from ..audit import audit, emit, serialize_event
from ..errors import ApiError
from ..models import ActionRequest, Attempt, Event, Plan, Run
from ..schemas import RunCreate
from ..settings import Settings, settings
from .paths import run_directories, run_output_path
from .plans import (
    build_plan,
    frozen_request_for_run,
    request_digest,
    require_ready_plan,
    resolve_reuse_source,
    then_flatten_path,
)
from .stages import (
    STAGE_HOST_STATES,
    STAGE_OPERATIONS,
    reference_consumers,
    stage_operations,
    stage_parameter_schemas,
    stage_request,
)

TERMINAL_RUN_STATES = {
    "COMPLETED",
    "FAILED",
    "PARTIAL",
    "BLOCKED",
    "STOPPED",
    "CANCELLED",
    "RECONCILIATION_REQUIRED",
}
ACTIVE_RUN_STATES = {"DISPATCHED", "RUNNING", "STOP_REQUESTED"}

RESUME_OPERATION = {
    "wf.run": "wf.resume",
    "wf.prepared_build": "wf.prepared_resume",
    "wf.prepared_mesh": "wf.prepared_mesh",
    "wf.export_sheets": "wf.export_sheets",
    "wf.export_uvw": "wf.export_uvw",
    "wf.tifxyz": "wf.tifxyz",
    "wf.extract_range": "wf.extract_range",
    "wf.constant_sheet_flatten": "wf.constant_sheet_flatten",
}
RESUME_PASSTHROUGH = {"field_sweeps", "extra_surface_seconds", "offline"}
# Settable when resuming (payload.parameters); field_sweeps goes through additional_field_sweeps.
RESUME_OVERRIDES = {"extra_surface_seconds", "offline", "device", "set"}
# A run resumed by repeating its own command with --resume (export-sheets): only the
# time budget may change (CLI 2.0.1: export-sheets --resume --extra-surface-seconds).
SAME_OUTPUT_RESUME_OVERRIDES = {"extra_surface_seconds"}
RESUME_SET = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_-]*\s*=")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def resume_operation(operation_id: str, until: str | None = None) -> str | None:
    if operation_id == "wf.run" and until == "field":
        return "wf.field"
    return RESUME_OPERATION.get(operation_id)


def _run_dict(run: Run, *, attempt_count: int, latest: Attempt | None, native_only: bool) -> dict:
    return {
        "id": run.id,
        "project_id": run.project_id,
        "name": run.name,
        "operation_id": run.operation_id,
        "recipe_revision_id": run.recipe_revision_id,
        "state": run.state,
        "execution_state": run.execution_state,
        "requested_goal": run.requested_goal,
        "publication_state": run.publication_state,
        "numerical_state": run.numerical_state,
        "physical_review": run.physical_review,
        "revision": run.revision,
        "stop_requested": run.stop_requested,
        "created_by": run.created_by,
        "created_at": run.created_at.isoformat(),
        "updated_at": run.updated_at.isoformat(),
        "attempt_count": attempt_count,
        "latest_attempt": attempt_dict(latest) if latest else None,
        "allowed_actions": [],
        "stage_operations": [] if native_only else stage_operations(run.operation_id),
        "stage_parameters": {} if native_only else stage_parameter_schemas(run.operation_id),
        "resume_parameters": {} if native_only else resume_parameter_schemas(run),
    }


def run_page(session: Session, runs: Sequence[Run]) -> list[dict]:
    if not runs:
        return []
    run_ids = list(dict.fromkeys(run.id for run in runs))
    stats = (
        select(
            Attempt.run_id,
            func.count(Attempt.id).label("attempt_count"),
            func.max(Attempt.attempt_no).label("latest_no"),
        )
        .where(Attempt.run_id.in_(run_ids))
        .group_by(Attempt.run_id)
        .subquery()
    )
    latest_by_run: dict[str, tuple[int, Attempt]] = {
        attempt.run_id: (attempt_count, attempt)
        for attempt, attempt_count in session.execute(
            select(Attempt, stats.c.attempt_count).join(
                stats,
                (Attempt.run_id == stats.c.run_id) & (Attempt.attempt_no == stats.c.latest_no),
            )
        )
    }
    native_only = settings().native_only
    return [
        _run_dict(
            run,
            attempt_count=latest_by_run[run.id][0] if run.id in latest_by_run else 0,
            latest=latest_by_run[run.id][1] if run.id in latest_by_run else None,
            native_only=native_only,
        )
        for run in runs
    ]


def run_dict(session: Session, run: Run) -> dict:
    return run_page(session, [run])[0]


def attempt_dict(attempt: Attempt) -> dict:
    return {
        "id": attempt.id,
        "attempt_no": attempt.attempt_no,
        "action": attempt.action,
        "state": attempt.state,
        "worker_id": attempt.worker_id,
        "runtime_profile_id": attempt.runtime_profile_id,
        "compiled": attempt.compiled,
        "process_identity": attempt.process_identity,
        "reason": attempt.reason,
        "exit_code": attempt.exit_code,
        "observation": attempt.observation,
        "started_at": attempt.started_at.isoformat() if attempt.started_at else None,
        "ended_at": attempt.ended_at.isoformat() if attempt.ended_at else None,
        "heartbeat_at": attempt.heartbeat_at.isoformat() if attempt.heartbeat_at else None,
        "created_at": attempt.created_at.isoformat(),
    }


STAGING_RESERVATION_LEASE_SECONDS = 300.0


def lock_storage_admission(session):
    from sqlalchemy import text

    if session.get_bind().dialect.name == "sqlite":
        # A no-op write acquires SQLite's transaction-wide writer lock even before roots exist.
        session.execute(text("UPDATE storage_roots SET id=id WHERE 0"))
    else:
        session.execute(text("SELECT pg_advisory_xact_lock(1398035780, 1)"))


def acquire_storage_reservation(
    session: Session,
    *,
    project_id: str,
    bytes_required: int,
    path: Path,
    error_message: str,
    disk_usage_fn=None,
    lease_seconds: float | None = None,
):
    import shutil
    from datetime import timedelta

    from ..models import StorageReservation

    lease = STAGING_RESERVATION_LEASE_SECONDS if lease_seconds is None else lease_seconds
    usage = shutil.disk_usage if disk_usage_fn is None else disk_usage_fn
    lock_storage_admission(session)
    held = sum(session.scalars(select(StorageReservation.bytes).where(StorageReservation.state == "HELD")))
    available = usage(path).free - held
    if bytes_required > available:
        raise ApiError(409, "INSUFFICIENT_STORAGE", error_message)
    reservation = StorageReservation(
        project_id=project_id,
        run_id=None,
        bytes=int(bytes_required),
        state="HELD",
        expires_at=_now() + timedelta(seconds=lease),
    )
    session.add(reservation)
    session.commit()
    return reservation


def release_storage_reservation(session: Session, reservation_id: str | None, *, lock: bool = False) -> None:
    if not reservation_id:
        return
    from ..models import StorageReservation

    if lock:
        lock_storage_admission(session)
    row = session.get(StorageReservation, reservation_id)
    if row is not None and row.state == "HELD":
        row.state = "RELEASED"
        row.released_at = _now()


def cleanup_storage_reservation(reservation_id: str | None) -> None:
    if not reservation_id:
        return
    from ..db import session_scope

    with session_scope() as cleanup_session:
        release_storage_reservation(cleanup_session, reservation_id, lock=True)


class StorageLeaseRefresher:
    """Extend a temporary staging reservation only if a copy outlives half its lease."""

    def __init__(self, reservation_id: str, lease_seconds: float | None = None) -> None:
        import time

        self.reservation_id = reservation_id
        self.lease_seconds = STAGING_RESERVATION_LEASE_SECONDS if lease_seconds is None else lease_seconds
        self._next_refresh = time.monotonic() + (self.lease_seconds / 2.0)

    def __call__(self) -> None:
        import time
        from datetime import timedelta

        now_mono = time.monotonic()
        if now_mono < self._next_refresh:
            return
        from ..db import session_scope
        from ..models import StorageReservation

        with session_scope() as refresh_session:
            row = refresh_session.get(StorageReservation, self.reservation_id)
            if row is not None and row.state == "HELD":
                row.expires_at = _now() + timedelta(seconds=self.lease_seconds)
        self._next_refresh = time.monotonic() + (self.lease_seconds / 2.0)


def create_run(
    session: Session,
    *,
    project_id: str,
    actor: str,
    payload: RunCreate,
    config: Settings,
    correlation_id: str,
) -> tuple[Run, Plan]:
    lock_storage_admission(session)
    if payload.plan_id:
        plan = require_ready_plan(session, project_id, payload.plan_id)
        expected = request_digest(payload.recipe_id, payload.parameters, payload.input_revisions)
        if expected != plan.request_digest:
            raise ApiError(
                409,
                "PLAN_MISMATCH",
                "the request differs from the plan; validate a new plan",
            )
        revision = session.get(
            __import__("studio_api.models", fromlist=["RecipeRevision"]).RecipeRevision, plan.recipe_revision_id
        )
        if revision is None:
            raise ApiError(409, "PLAN_BROKEN", "the plan references a missing recipe revision")
        operation_id = revision.operation_id
    else:
        plan = build_plan(
            session,
            project_id=project_id,
            actor=actor,
            recipe_id=payload.recipe_id,
            parameters=payload.parameters,
            input_revisions=payload.input_revisions,
            config=config,
            correlation_id=correlation_id,
        )
        if plan.state != "READY":
            raise ApiError(
                422,
                "PREFLIGHT_FAILED",
                "the plan has blocking preflight errors",
                reason_details={"preflight": plan.payload.get("preflight")},
                operation_id=plan.payload.get("operation_id"),
            )
        operation_id = plan.payload["operation_id"]

    if reuse := plan.payload.get("reuse_source"):
        if resolve_reuse_source(session, project_id, reuse["run_id"]) != reuse:
            raise ApiError(409, "REUSE_SOURCE_CHANGED", "reuse source changed; validate a new plan")
    if session.scalar(select(Run).where(Run.project_id == project_id, Run.name == payload.name)) is not None:
        raise ApiError(409, "RUN_NAME_TAKEN", "a run with this name already exists in the project")

    run = Run(
        project_id=project_id,
        name=payload.name,
        recipe_revision_id=plan.recipe_revision_id,
        operation_id=operation_id,
        request=payload.model_dump(),
        workspace_rel="workspaces/<pending>",
        state="QUEUED",
        execution_state="QUEUED",
        requested_goal=(plan.payload.get("merged_parameters") or {}).get("until") or "operation",
        publication_state="PENDING",
        numerical_state="UNMEASURED",
        physical_review="UNVALIDATED",
        revision=1,
        created_by=actor,
    )
    session.add(run)
    session.flush()
    from .public_ct import register_for_parameters

    register_for_parameters(session, project_id, actor, plan.payload.get("merged_parameters") or {})
    run.workspace_rel = f"workspaces/{run.id}"
    directories = run_directories(run.id)
    run.frozen_request = frozen_request_for_run(plan, run)
    if plan.payload.get("workspace_policy") == "new" and directories["cli_output"].exists():
        raise ApiError(409, "OUTPUT_EXISTS", "the server-assigned output directory already exists")

    reservation_bytes = plan.payload.get("reservation_estimate_bytes")
    if reservation_bytes:
        import shutil

        from ..models import StorageReservation

        if plan.payload.get("storage"):
            held = sum(session.scalars(select(StorageReservation.bytes).where(StorageReservation.state == "HELD")))
            if int(reservation_bytes) > max(0, shutil.disk_usage(config.data_root).free - held):
                raise ApiError(409, "INSUFFICIENT_STORAGE", "Available storage changed; run a new preflight")
        session.add(
            StorageReservation(
                project_id=project_id,
                run_id=run.id,
                bytes=int(reservation_bytes),
                state="HELD",
                expires_at=None,
            )
        )
    emit(
        session,
        project_id=project_id,
        run_id=run.id,
        type="run.created",
        payload={"run": run.id, "recipe_id": payload.recipe_id, "operation_id": operation_id},
    )
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="run.create",
        object_type="run",
        object_id=run.id,
        detail={"recipe_id": payload.recipe_id, "plan_id": plan.id},
        correlation_id=correlation_id,
    )
    return run, plan


# ------------------------------------------------------------------ actions


def resume_parameters(run: Run) -> dict:
    extra = {
        key: value
        for key, value in (run.frozen_request or {}).items()
        if key in RESUME_PASSTHROUGH and value is not None
    }
    operation = resume_operation(run.operation_id, (run.frozen_request or {}).get("until"))
    if operation is None:
        raise ApiError(409, "RESUME_UNSUPPORTED", f"{run.operation_id} has no verified resume contract")
    if operation in {"wf.resume", "wf.field"}:
        if operation == "wf.field":
            extra = {key: value for key, value in extra.items() if key == "offline"}
        return {"run": str(run_output_path(run.id)), **extra}
    if operation == "wf.prepared_resume":
        source = run.frozen_request or {}
        from studio_adapters.native import OPTIONS

        keys = ("config", "output")
        if source.get("engine") == "native":
            keys += ("engine", *OPTIONS)
            source = {**source, **(source.get("__resume_parameters") or {})}
        return {key: source[key] for key in keys if source.get(key) is not None}
    return {**(run.frozen_request or {}), "resume": True}


def resume_override_names(run: Run) -> list[str]:
    """Resume flags a client may change when it resumes this run (the rest is frozen)."""
    operation = resume_operation(run.operation_id, (run.frozen_request or {}).get("until"))
    if operation in {"wf.resume", "wf.field"}:
        names = RESUME_OVERRIDES
    elif operation == "wf.prepared_resume" and (run.frozen_request or {}).get("engine") == "native":
        names = {"native_iterations"}
    elif operation is not None and operation == run.operation_id:
        names = SAME_OUTPUT_RESUME_OVERRIDES
    else:
        return []
    parameters = get_adapter(operation).contract["parameters"]
    return sorted(name for name in names if name in parameters)


def resume_parameter_schemas(run: Run) -> dict[str, dict]:
    from studio_adapters.base import _json_schema

    names = resume_override_names(run)
    if not names:
        return {}
    operation = resume_operation(run.operation_id, (run.frozen_request or {}).get("until"))
    parameters = get_adapter(operation).contract["parameters"]
    return {name: _json_schema(parameters[name]) for name in names}


RESUME_DEVICE = re.compile(r"^(cpu|mps|cuda(:\d+)?)$")


def resume_device_check(run: Run, device: object, session: Session | None) -> None:
    """``resume --device`` (CLI #135): the CLI moves a run to another device only before
    its field starts, never for bounded preparation, and only to a device it can use."""

    def refuse(code: str, message: str, status: int = 422) -> None:
        raise ApiError(status, code, message, field_path="payload.parameters.device")

    if type(device) is not str or not RESUME_DEVICE.match(device):
        refuse("INVALID_RESUME", "device must be cpu, cuda, cuda:N or mps")
    frozen = run.frozen_request or {}
    if device == frozen.get("device"):
        return  # The CLI changes nothing when the device is the saved one.
    if frozen.get("bounded_preparation"):
        refuse("RESUME_DEVICE_UNSUPPORTED", "device override is not available for bounded preparation runs", 409)
    output = Path(frozen.get("output") or run_output_path(run.id))
    try:
        stages = (json.loads((output / "RUN.json").read_text()).get("stages") or {}) if output.is_dir() else {}
    except (OSError, ValueError):
        stages = {}
    if "field" in stages or (output / "field").exists():
        refuse(
            "RESUME_DEVICE_AFTER_FIELD",
            "the field has started: the device is part of its checkpoint identity; clone the run instead",
            409,
        )
    if missing := [stage for stage in ("prepare", "fibres") if stage not in stages]:
        refuse(
            "RESUME_DEVICE_TOO_EARLY",
            "device override needs completed prepare and fibres stages; missing " + ", ".join(missing),
            409,
        )
    if session is not None and device != "cpu":
        from .capabilities import build_capabilities

        capabilities = build_capabilities(session)
        usable = capabilities.cuda_available if device.startswith("cuda") else capabilities.mps_available
        if not usable:
            refuse("ACCELERATOR_UNAVAILABLE", f"{device} is not usable in the CLI runtime", 409)


def resume_parameter_overrides(run: Run, request: dict, session: Session | None = None) -> dict:
    """Validate ``payload.parameters`` of a resume action against the resume command's parser."""
    overrides = request.get("parameters")
    if overrides is None:
        return {}
    if not isinstance(overrides, dict):
        raise ApiError(422, "INVALID_RESUME", "resume parameters must be an object", field_path="payload.parameters")
    allowed = resume_override_names(run)
    if unknown := sorted(set(overrides) - set(allowed)):
        raise ApiError(
            422,
            "RESUME_PARAMETER_NOT_ALLOWED",
            f"resuming this run accepts {allowed}; not {unknown}",
            field_path="payload.parameters",
        )
    from studio_adapters.generic import validate_parameters

    operation = resume_operation(run.operation_id, (run.frozen_request or {}).get("until"))
    request_parameters = {key: value for key, value in overrides.items() if value is not None}
    adapter = get_adapter(operation)
    if operation == "wf.prepared_resume" and (run.frozen_request or {}).get("engine") == "native":
        base = resume_parameters(run)
        limit = request_parameters.get("native_iterations", base["native_iterations"])
        if type(limit) is not int or limit < base["native_iterations"]:
            raise ApiError(422, "INVALID_RESUME", "Native iteration budget cannot decrease.")
    elif operation == run.operation_id:
        # Same command again with --resume: validate the whole request it will run.
        base = {key: value for key, value in resume_parameters(run).items() if key in adapter.contract["parameters"]}
    else:
        base = {name: str(run_output_path(run.id)) for name in adapter.contract.get("positionals", [])}
    checked = validate_parameters(adapter, {**base, **request_parameters})
    if not checked.ok:
        raise ApiError(422, "INVALID_RESUME", "; ".join(issue.message for issue in checked.errors))
    if "device" in request_parameters:
        resume_device_check(run, request_parameters["device"], session)
    settings = request_parameters.get("set")
    if settings is not None and not isinstance(settings, list):
        raise ApiError(422, "INVALID_RESUME", "set is a list of KEY=VALUE strings", field_path="payload.parameters.set")
    for index, item in enumerate(settings or []):
        if not isinstance(item, str) or not RESUME_SET.match(item):
            raise ApiError(
                422,
                "INVALID_RESUME",
                "set takes KEY=VALUE execution settings (memory, caches, CPU workers, disk reserve)",
                field_path=f"payload.parameters.set[{index}]",
            )
    value = request_parameters.get("extra_surface_seconds")
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
        raise ApiError(
            422,
            "INVALID_RESUME",
            "extra_surface_seconds must be a finite number of seconds, 0 or more",
            field_path="payload.parameters.extra_surface_seconds",
        )
    return request_parameters


def resume_route(run: Run) -> dict:
    operation = resume_operation(run.operation_id, (run.frozen_request or {}).get("until"))
    if operation is None:
        raise ApiError(409, "RESUME_UNSUPPORTED", f"{run.operation_id} has no verified resume contract")
    adapter = get_adapter(operation)
    return {"operation_id": operation, "route": "same-output", "adapter": type(adapter).__name__}


def allocate_retry_workspace(run: Run) -> Path:
    root = Path(run_output_path(run.id))
    index = 1
    while True:
        index += 1
        candidate = root.with_name(f"cli-output-{index}")
        if not candidate.exists():
            return candidate
        if index > 999:
            raise ApiError(409, "NO_RETRY_NAMESPACE", "could not allocate a disjoint retry output")


def check_recipe_role(recipe_id: str, role: str) -> None:
    try:
        recipe = get_recipe(recipe_id)
    except KeyError as error:
        raise ApiError(404, "RECIPE_NOT_FOUND", "recipe not found") from error
    if recipe.category == "admin" and role != "admin":
        raise ApiError(403, "ADMIN_REQUIRED", "This CLI operation requires a project administrator.")


_ADMIN_OPERATIONS = frozenset(recipe.operation_id for recipe in RECIPES.values() if recipe.category == "admin")
_DISPATCH_ACTIONS = frozenset({"clone", "retry", "resume", "stage"})


def allowed_actions_for(role: str, run: Run, adapter_supports_stop: bool | None = None) -> list[str]:
    if settings().native_only or role not in {"operator", "admin"}:
        return []
    actions: list[str] = []
    state = run.state
    supports_resume = resume_operation(run.operation_id) is not None
    if state in {"QUEUED"}:
        actions.append("cancel")
    if state in ACTIVE_RUN_STATES:
        if adapter_supports_stop is None:
            adapter_supports_stop = bool(get_adapter(run.operation_id).supports_stop)
        if adapter_supports_stop and not run.stop_requested:
            actions.append("stop")
        if run.stop_requested or state == "STOP_REQUESTED":
            actions.append("force_kill")
    if state in {"STOPPED", "PAUSED", "FAILED", "BLOCKED"}:
        if supports_resume:
            actions.append("resume")
        actions.append("retry")
    if state in {"STOPPED", "PAUSED", "FAILED", "BLOCKED", "PARTIAL", "COMPLETED", "CANCELLED"}:
        actions.append("clone")
    if state in STAGE_HOST_STATES and run.operation_id in STAGE_OPERATIONS:
        actions.append("stage")
    if state == "RECONCILIATION_REQUIRED":
        actions.append("mark_terminated")
    if role != "admin" and run.operation_id in _ADMIN_OPERATIONS:
        return [action for action in actions if action not in _DISPATCH_ACTIONS]
    return actions


def perform_action(
    session: Session,
    *,
    run: Run,
    principal,
    role: str,
    payload,
    config: Settings,
    correlation_id: str,
    idempotency_key: str | None,
) -> tuple[ActionRequest, bool]:
    if role != "admin" and run.operation_id in _ADMIN_OPERATIONS and payload.action in _DISPATCH_ACTIONS:
        raise ApiError(403, "ADMIN_REQUIRED", "This CLI operation requires a project administrator.")
    key = idempotency_key or digest(
        {"run": run.id, "revision": payload.expected_revision, "action": payload.action, "body": payload.payload}
    )
    digest_value = digest({"action": payload.action, "revision": payload.expected_revision, "payload": payload.payload})
    existing = session.scalar(
        select(ActionRequest).where(ActionRequest.run_id == run.id, ActionRequest.idempotency_key == key)
    )
    if existing is not None:
        if existing.request_digest != digest_value:
            raise ApiError(409, "IDEMPOTENCY_CONFLICT", "the same idempotency key was used with a different payload")
        return existing, True

    if session.get_bind().dialect.name == "sqlite":
        # Acquire SQLite write exclusion before refreshing and checking consuming attempts.
        session.execute(update(Run).where(Run.id == run.id).values(revision=Run.revision))
    session.refresh(run, with_for_update=True)
    if payload.expected_revision != run.revision:
        raise ApiError(
            409,
            "STALE_REVISION",
            "the run changed after the client observed it; refresh before acting",
            reason_details={"expected": payload.expected_revision, "current": run.revision},
            allowed_actions=allowed_actions_for(role, run),
        )
    allowed = allowed_actions_for(role, run)
    if payload.action not in allowed:
        raise ApiError(
            403 if role not in {"operator", "admin"} else 409,
            "ACTION_NOT_ALLOWED",
            f"{payload.action} is not allowed in state {run.state}",
            allowed_actions=allowed,
            operation_id=run.operation_id,
        )
    action = ActionRequest(
        run_id=run.id,
        action=payload.action,
        expected_revision=payload.expected_revision,
        idempotency_key=key,
        request_digest=digest_value,
        state="APPLIED",
        request=payload.payload,
        created_by=principal.subject,
    )
    session.add(action)
    session.flush()
    apply_action(session, run=run, action=action, role=role, config=config, correlation_id=correlation_id)
    run.revision += 1
    emit(
        session,
        project_id=run.project_id,
        run_id=run.id,
        type="run.action",
        payload={"action": payload.action, "state": run.state, "action_id": action.id},
    )
    audit(
        session,
        project_id=run.project_id,
        actor=principal.subject,
        action=f"run.{payload.action}",
        object_type="run",
        object_id=run.id,
        detail={"result_state": run.state},
        correlation_id=correlation_id,
    )
    session.flush()
    return action, False


def apply_action(
    session: Session,
    *,
    run: Run,
    action: ActionRequest,
    role: str,
    config: Settings,
    correlation_id: str,
) -> None:
    name = action.action
    if name in {"stop", "force_kill"} or name == "resume" and run.stop_requested:
        previous = session.scalar(
            select(Attempt).where(Attempt.run_id == run.id).order_by(Attempt.attempt_no.desc()).limit(1)
        )
        if previous:
            previous.supervisor = {**(previous.supervisor or {}), "stop_requested": True}
    if name == "resume" and "additional_field_sweeps" in (action.request or {}):
        from .field_continue import validate_additional

        validate_additional(action.request["additional_field_sweeps"])
    resume_overrides = resume_parameter_overrides(run, action.request or {}, session) if name == "resume" else {}
    if name in {"retry", "resume", "stage"}:
        if reference_consumers(session, run):
            raise ApiError(
                409, "RUN_REFERENCE_IN_USE", "a queued or active run reads this run's output; retry after it exits"
            )
        consumers = session.scalars(
            select(Run).where(
                Run.project_id == run.project_id, Run.state.in_(ACTIVE_RUN_STATES | {"RECONCILIATION_REQUIRED"})
            )
        )
        if any(
            (consumer.frozen_request or {}).get("__reuse_source", {}).get("run_id") == run.id for consumer in consumers
        ):
            raise ApiError(409, "REUSE_SOURCE_IN_USE", "an active run is consuming these stages; retry after it exits")
    if name == "cancel":
        run.state = "CANCELLED"
        run.execution_state = "CANCELLED"
        action.result = {"state": run.state}
        return
    if name == "stop":
        run.stop_requested = True
        run.state = "STOP_REQUESTED"
        run.execution_state = "STOP_REQUESTED"
        action.result = {"cooperative_stop": True, "stop_grace_seconds": config.stop_grace_seconds}
        return
    if name == "force_kill":
        run.stop_requested = True
        run.state = "STOP_REQUESTED"
        run.execution_state = "STOP_REQUESTED"
        action.result = {"force_kill_requested": True}
        return
    if name in {"resume", "retry", "requeue"}:
        import shutil

        from ..models import StorageReservation

        lock_storage_admission(session)
        if (run.frozen_request or {}).get("bounded_preparation"):
            from .prepared_assets import storage_bytes

            required = storage_bytes(run.frozen_request)
            held = sum(
                session.scalars(
                    select(StorageReservation.bytes).where(
                        StorageReservation.state == "HELD", StorageReservation.run_id != run.id
                    )
                )
            )
            if required > max(0, shutil.disk_usage(config.data_root).free - held):
                raise ApiError(409, "INSUFFICIENT_STORAGE", "Insufficient unreserved storage to resume or retry")
            if not session.scalar(
                select(StorageReservation).where(
                    StorageReservation.run_id == run.id, StorageReservation.state == "HELD"
                )
            ):
                session.add(
                    StorageReservation(
                        project_id=run.project_id, run_id=run.id, bytes=required, state="HELD", expires_at=None
                    )
                )
        if name == "resume":
            parameters = {**resume_parameters(run), **resume_overrides}
            if "additional_field_sweeps" in (action.request or {}):
                from .field_continue import prepare

                parameters["__field_continuation"] = prepare(session, run, action.request["additional_field_sweeps"])
            run.frozen_request = {**run.frozen_request, "__resume_parameters": parameters}
            run.frozen_request.pop("__stage", None)
            action.result = {"resume_parameters": "compiled at dispatch", "route": resume_route(run)}
        else:
            target = allocate_retry_workspace(run)
            run.frozen_request = {**run.frozen_request, "output": str(target)}
            if run.frozen_request.get("then_flatten"):
                # A retry writes a disjoint output; its chained flattening moves with it.
                run.frozen_request["then_flatten"] = then_flatten_path(target)
            run.frozen_request.pop("__resume_parameters", None)
            run.frozen_request.pop("__stage", None)
            action.result = {"new_output": str(target)}
        run.state = "QUEUED"
        run.execution_state = "QUEUED"
        run.stop_requested = False
        return
    if name == "stage":
        output = Path((run.frozen_request or {}).get("output") or run_output_path(run.id))
        stage = stage_request(run, action.request or {}, output)
        frozen = {**(run.frozen_request or {}), "__stage": stage}
        frozen.pop("__resume_parameters", None)
        run.frozen_request = frozen
        action.result = {"stage": stage["operation_id"], "route": "same-output"}
        run.state = "QUEUED"
        run.execution_state = "QUEUED"
        run.stop_requested = False
        return
    if name == "mark_terminated":
        run.state = "FAILED"
        run.execution_state = "LOST"
        action.result = {"reconciled": True, "note": "operator confirmed the worker process is not writing"}
        return
    if name == "clone":
        _clone_run(session, run, action, role)
        return
    if name == "export":
        action.result = {"status": "USE_EXPORT_RECIPE", "note": "exports are separate curated recipes"}
        return
    raise ApiError(422, "UNKNOWN_ACTION", f"unsupported action {name}")


def _clone_run(session: Session, run: Run, action: ActionRequest, role: str) -> None:
    index = 1
    base = f"{run.name} (clone)"
    name = base
    while session.scalar(select(Run).where(Run.project_id == run.project_id, Run.name == name)) is not None:
        index += 1
        name = f"{base} {index}"
    clone = Run(
        project_id=run.project_id,
        name=name,
        recipe_revision_id=run.recipe_revision_id,
        operation_id=run.operation_id,
        request=run.request,
        frozen_request={**run.frozen_request, "__clone_of": run.id},
        workspace_rel="workspaces/<pending>",
        state="QUEUED",
        execution_state="QUEUED",
        requested_goal=run.requested_goal,
        publication_state="PENDING",
        numerical_state="UNMEASURED",
        physical_review="UNVALIDATED",
        revision=1,
        created_by=action.created_by,
    )
    session.add(clone)
    session.flush()
    clone.workspace_rel = f"workspaces/{clone.id}"
    directories = run_directories(clone.id)
    frozen = dict(clone.frozen_request or {})
    for key, value in list(frozen.items()):
        if isinstance(value, str) and value.startswith(str(run_output_path(run.id))):
            frozen[key] = value.replace(str(run_output_path(run.id)), str(directories["cli_output"]), 1)
    frozen.pop("__resume_parameters", None)
    frozen.pop("__stage", None)
    clone.frozen_request = frozen
    action.result = {"clone_run_id": clone.id, "name": name}


# ------------------------------------------------------------------ queries


def list_events(session: Session, run_id: str, after_id: int = 0, limit: int = 200) -> list[dict]:
    events = list(
        session.scalars(
            select(Event).where(Event.run_id == run_id, Event.id > after_id).order_by(Event.id).limit(min(limit, 500))
        )
    )
    return [serialize_event(event) for event in events]


def run_log_paths(run: Run) -> dict[str, Path]:
    logs = run_directories(run.id)["logs"]
    return {"stdout": logs / "stdout.log", "stderr": logs / "stderr.log"}


RUNTIME_LOGS = {
    "lasagna": "lasagna-source/inference.log",
    "lasagna_bounded": "lasagna-bounded.log",
    "fibres": "fibres/upstream/generator.log",
    "surfaces": "surfaces/worker.log",
}


def child_log_offsets(output: Path) -> dict:
    import stat

    from ..storage import secure_join

    result = {}
    for name, relative in RUNTIME_LOGS.items():
        try:
            path = secure_join(output, relative)
            info = path.stat()
            result[name] = {"size": info.st_size, "inode": info.st_ino} if stat.S_ISREG(info.st_mode) else None
        except FileNotFoundError:
            result[name] = {"size": 0, "inode": None}
        except (OSError, ApiError, RuntimeError):
            result[name] = None
    return result


def read_log(
    run: Run,
    stream: str,
    offset: int,
    limit: int = 65536,
    *,
    attempt: Attempt | None = None,
    tail: bool = False,
    historical: bool = False,
    cursor: str | None = None,
) -> dict:
    from ..storage import secure_join

    if cursor is not None and (stream != "both" or offset or tail):
        raise ApiError(422, "INVALID_CURSOR", "Use a grouped log cursor without offset or tail")
    if stream == "both":
        names = ("stdout", "stderr", *RUNTIME_LOGS)
        scope = digest([run.id, attempt.id if attempt else None, names])[:32].encode()
        positions = struct.Struct(f"!{len(names)}Q")
        offsets = (offset,) * len(names)
        if cursor is not None:
            try:
                raw = base64.b64decode(cursor, altchars=b"-_", validate=True)
                if not raw.startswith(scope):
                    raise ValueError
                offsets = positions.unpack(raw[len(scope) :])
            except (ValueError, struct.error):
                raise ApiError(422, "INVALID_CURSOR", "Invalid cursor for this run and attempt") from None
        stride = max(1, limit // len(names))
        chunks = [
            read_log(run, name, pos, stride, attempt=attempt, tail=tail, historical=historical)
            for name, pos in zip(names, offsets)
        ]
        # Only files contribute bytes. Missing files retain their cursor for later reads.
        files = [c for c in chunks if "size" in c]
        for chunk in chunks:
            if "size" not in chunk and chunk["data"]:
                chunk.update(diagnostic=chunk["data"], data="", size=0)
        packed = positions.pack(*(c["next_offset"] for c in chunks))
        return {
            "stream": "both",
            "data": "\n\n".join(f"--- {c['stream']} ---\n{c['data']}" for c in chunks if c["data"]),
            "streams": {c["stream"]: c for c in chunks},
            "next_cursor": base64.urlsafe_b64encode(scope + packed).decode(),
            "attempt_id": attempt.id if attempt else None,
            "offset": sum(c["offset"] for c in files),
            "next_offset": sum(c["next_offset"] for c in files),
            "size": sum(c["size"] for c in files),
            "ordering": "grouped-by-stream",
            "updated_at": max((c.get("updated_at") or 0 for c in chunks), default=0),
        }
    paths = run_log_paths(run)
    path = paths.get(stream)
    if stream in RUNTIME_LOGS:
        if historical:
            return {
                "stream": stream,
                "offset": 0,
                "next_offset": 0,
                "data": "Historical child log cannot be isolated after a later attempt.",
            }
        output = (
            Path((attempt.compiled or {}).get("output_path") or run_output_path(run.id))
            if attempt
            else run_output_path(run.id)
        )
        try:
            output = secure_join(settings().data_root, str(output.relative_to(settings().data_root)))
            path = secure_join(output, RUNTIME_LOGS[stream])
        except (ValueError, ApiError):
            raise ApiError(409, "LOG_PATH_UNAVAILABLE", "runtime log is outside its workspace") from None
    if path is None:
        raise ApiError(422, "INVALID_STREAM", "stream must be stdout or stderr")
    if attempt and stream in {"stdout", "stderr"}:
        assigned = attempt.log_stdout if stream == "stdout" else attempt.log_stderr
        if historical and (not assigned or Path(assigned).parent == path.parent):
            return {
                "stream": stream,
                "offset": 0,
                "next_offset": 0,
                "data": "Legacy log is shared across attempts; historical output cannot be isolated.",
            }
        if assigned:
            logs = settings().data_root / "workspaces" / run.id / "logs"
            try:
                path = secure_join(logs, str(Path(assigned).relative_to(logs)))
            except (ValueError, ApiError):
                raise ApiError(409, "LOG_PATH_UNAVAILABLE", "attempt log is outside its workspace") from None
    path = secure_join(settings().data_root, str(path.relative_to(settings().data_root)))
    if not path.exists():
        return {"stream": stream, "offset": offset, "next_offset": offset, "data": ""}
    import os
    import stat

    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ApiError(409, "LOG_PATH_UNAVAILABLE", "log is not a regular file")
        size = info.st_size
        base = 0
        if stream in RUNTIME_LOGS and attempt:
            baseline = (attempt.supervisor or {}).get("child_log_offsets", {}).get(stream)
            if baseline:
                base = baseline["size"] if baseline.get("inode") == info.st_ino and size >= baseline["size"] else 0
            elif attempt.action == "resume":
                return {
                    "stream": stream,
                    "offset": 0,
                    "next_offset": 0,
                    "data": "Child log baseline unavailable; cannot attribute preserved output to this resumed attempt.",
                }
        start = max(0, size - min(limit, 1 << 20)) if tail else min(max(offset, 0), size)
        start = max(start, base)
        if tail and start > base:
            handle.seek(max(base, start - 3))
            prefix = handle.read(start - handle.tell() + 1)
            while len(prefix) > 1 and prefix[-1] & 0xC0 == 0x80:
                start -= 1
                prefix = prefix[:-1]
        handle.seek(start)
        data = handle.read(size - start if tail else min(limit, 1 << 20))
        # Finish the last UTF-8 scalar even when the requested page is one byte.
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        text = decoder.decode(data)
        while decoder.getstate()[0]:
            extra = handle.read(1)
            if not extra:
                if run.state in TERMINAL_RUN_STATES or historical:
                    text += decoder.decode(b"", final=True)
                else:
                    # A writer may have flushed only the first bytes of a scalar.
                    data = data[: -len(decoder.getstate()[0])]
                break
            if extra[0] & 0xC0 != 0x80:
                text += decoder.decode(b"", final=True)
                break
            text += decoder.decode(extra)
            data += extra
    return {
        "stream": stream,
        "offset": start,
        "next_offset": start + len(data),
        "size": size,
        "updated_at": info.st_mtime,
        "attempt_id": attempt.id if attempt else None,
        "data": text,
    }
