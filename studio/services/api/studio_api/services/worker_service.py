"""Worker registration, transactional claims, heartbeats and completion."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session
from studio_adapters.base import Capabilities
from studio_adapters.registry import get_adapter
from studio_adapters.scroll_receipts import SCROLL_OPERATIONS, scroll_gpus, verify_scroll_plan
from studio_contracts.digests import digest

from ..audit import emit
from ..errors import ApiError
from ..models import ActionRequest, Attempt, Run, Worker
from ..settings import Settings
from . import artifacts as artifacts_service
from .failure import diagnose_failure
from .paths import MODULE_OPERATIONS, mesh_output_path, run_output_path
from .runs import child_log_offsets, resume_operation

log = logging.getLogger(__name__)

INTERNAL_KEYS = {
    "__runtime_identity",
    "__resume_parameters",
    "__clone_of",
    "__reuse_source",
    "__mesh_source",
    "__stage",
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def register_worker(
    session: Session,
    *,
    name: str,
    hostname: str | None,
    capabilities: dict,
    bootstrap_token: str,
    config: Settings,
) -> tuple[Worker, str]:
    if not config.worker_token or not secrets.compare_digest(bootstrap_token, config.worker_token):
        raise ApiError(401, "WORKER_BOOTSTRAP_DENIED", "invalid worker bootstrap token")
    from .plans import get_adapter_identity

    identity = get_adapter_identity()
    if identity and (
        capabilities.get("runtime_identity") != identity or capabilities.get("cli_image") != identity["image"]
    ):
        raise ApiError(409, "WORKER_RUNTIME_MISMATCH", "Rebuild the worker and select the locked CLI image.")
    existing = session.scalar(select(Worker).where(Worker.name == name))
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    if existing is None:
        worker = Worker(
            name=name,
            token_hash=token_hash,
            status="ONLINE",
            hostname=hostname,
            capabilities=capabilities,
            last_heartbeat=_utcnow(),
            started_at=_utcnow(),
        )
        session.add(worker)
    else:
        worker = existing
        worker.token_hash = token_hash
        worker.status = "ONLINE"
        worker.hostname = hostname
        worker.capabilities = capabilities
        worker.last_heartbeat = _utcnow()
    session.flush()
    return worker, token


def _active_attempt(session: Session, run_id: str) -> Attempt | None:
    return session.scalar(select(Attempt).where(Attempt.run_id == run_id, Attempt.state.in_(("CLAIMED", "RUNNING"))))


def claim(session: Session, *, worker: Worker, config: Settings) -> dict | None:
    # Idle claim polling is a worker heartbeat; without it a healthy worker would
    # be marked offline by the scheduler once no attempt is running.
    worker.last_heartbeat = _utcnow()
    if worker.status != "ONLINE":
        worker.status = "ONLINE"
    dialect = session.get_bind().dialect.name
    if dialect == "sqlite":
        # Persist the heartbeat first: SQLite needs a write transaction to exclude donor retry races.
        session.flush()
    statement = select(Run).where(Run.state == "QUEUED").order_by(Run.created_at).limit(1)
    if dialect == "postgresql":
        statement = statement.with_for_update(skip_locked=True)
    run = session.scalar(statement)
    if run is None:
        return None
    if _active_attempt(session, run.id) is not None:
        run.state = "RECONCILIATION_REQUIRED"
        run.execution_state = "RECONCILIATION_REQUIRED"
        emit(
            session,
            project_id=run.project_id,
            run_id=run.id,
            type="run.reconciliation_required",
            payload={"reason": "queued run still has an active attempt"},
        )
        return None

    from ..errors import ApiError
    from .plans import get_adapter_identity, resolve_inputs, resolve_reuse_source, verify_module_bindings

    identity = get_adapter_identity()
    if identity and (
        (worker.capabilities or {}).get("runtime_identity") != identity
        or (worker.capabilities or {}).get("cli_image") != identity["image"]
    ):
        raise ApiError(409, "WORKER_RUNTIME_MISMATCH", "Register a worker for the current CLI image.")

    try:
        from .prepared_assets import expand_request

        if (run.frozen_request or {}).get("__runtime_identity") != identity:
            raise ApiError(409, "RUN_RUNTIME_CHANGED", "The runtime changed. Validate a new plan before dispatch.")
        _, effective_inputs = expand_request(
            session,
            run.project_id,
            (run.request or {}).get("parameters") or {},
            (run.request or {}).get("input_revisions") or {},
        )
        resolved = resolve_inputs(session, run.project_id, effective_inputs)
        module_output = mesh_output_path(run) if run.operation_id in MODULE_OPERATIONS else None
        if module_output is not None:
            verify_module_bindings(
                run.operation_id,
                run.request or {},
                resolved,
                {k: v for k, v in run.frozen_request.items() if k not in INTERNAL_KEYS},
                str(module_output),
            )
        if source := (run.frozen_request or {}).get("__mesh_source"):
            from .mesh_extraction import check_frozen

            check_frozen(session, run.project_id, source)
        frozen_keys = run.frozen_request or {}
        if (
            not frozen_keys.get("__resume_parameters")
            and not frozen_keys.get("__stage")
            and (reuse := frozen_keys.get("__reuse_source"))
        ):
            if resolve_reuse_source(session, run.project_id, reuse["run_id"]) != reuse:
                raise ApiError(409, "REUSE_SOURCE_CHANGED", "reuse source changed; validate a new plan")
    except ApiError as error:
        run.state = run.execution_state = "BLOCKED"
        emit(
            session,
            project_id=run.project_id,
            run_id=run.id,
            type="run.blocked",
            payload={"errors": [{"code": error.code, "message": error.message}]},
        )
        return None

    resume_payload = (run.frozen_request or {}).get("__resume_parameters")
    stage = (run.frozen_request or {}).get("__stage")
    action = "resume" if resume_payload else ("retry" if (run.frozen_request or {}).get("__clone_of") else "start")
    if stage and not resume_payload:
        # A CLI command on this run's own output directory, as a new attempt.
        action = "stage"
        adapter = get_adapter(stage["operation_id"])
        parameters = dict(stage["parameters"])
        continuation = None
    elif resume_payload:
        operation_id = resume_operation(run.operation_id, (run.frozen_request or {}).get("until"))
        if operation_id is None:
            run.state = "BLOCKED"
            emit(
                session,
                project_id=run.project_id,
                run_id=run.id,
                type="run.blocked",
                payload={"reason": "no resume contract"},
            )
            return None
        adapter = get_adapter(operation_id)
        parameters = dict(resume_payload)
        continuation = parameters.pop("__field_continuation", None)
    else:
        adapter = get_adapter(run.operation_id)
        parameters = {k: v for k, v in (run.frozen_request or {}).items() if k not in INTERNAL_KEYS}
        continuation = None

    if run.operation_id == "wf.prepared_surfaces" or (run.frozen_request or {}).get("__mesh_source"):
        # Field geometry is baked into the frozen surface config; the operation
        # only accepts its own contract flags.
        parameters = {k: v for k, v in parameters.items() if k in adapter.contract["parameters"]}

    from .capabilities import build_capabilities, flattening_runtime, lasagna_runtime_issue, science_identity_issue
    from .monitoring import Metadata

    surface_operation = adapter.operation_id
    surface_parameters = parameters
    if resume_payload or stage:
        surface_parameters = {**(run.frozen_request or {}), **parameters}
        if surface_operation in {"wf.resume", "wf.flatten", "wf.assemble", "wf.render"}:
            # The CLI reads RUN.json on stage/resume; old receipts may predate Studio.
            state = Metadata(run_output_path(run.id)).read("RUN.json")
            if isinstance(saved_config := state.get("config"), dict):
                surface_parameters = {
                    **surface_parameters,
                    "surface_output": saved_config.get("surface_output", "atlas"),
                    "flattening_method": saved_config.get("flattening_method", "default"),
                }
            if surface_operation == "wf.resume" and state.get("preparation_only"):
                surface_operation = "wf.field"
    capabilities: Capabilities = build_capabilities(session)
    preflight = adapter.preflight(parameters, capabilities)
    surface_sha = None
    if preflight.ok:
        issue = science_identity_issue()
        if not issue:
            issue, surface_sha = flattening_runtime(surface_operation, surface_parameters)
        if issue or (issue := lasagna_runtime_issue(adapter.operation_id, parameters)):
            preflight.errors.append(issue)
    if not preflight.ok:
        run.state = "BLOCKED"
        run.execution_state = "BLOCKED"
        emit(
            session,
            project_id=run.project_id,
            run_id=run.id,
            type="run.blocked",
            payload={"errors": [issue.as_dict() for issue in preflight.errors]},
        )
        return None

    output = module_output or run_output_path(run.id)
    if adapter.workspace_policy == "new" and output.exists() and any(output.iterdir()):
        run.state = "BLOCKED"
        emit(
            session,
            project_id=run.project_id,
            run_id=run.id,
            type="run.blocked",
            payload={"reason": "the new-output directory already has content"},
        )
        return None

    last_no = session.scalar(select(func.max(Attempt.attempt_no)).where(Attempt.run_id == run.id)) or 0
    scroll_plan = None
    try:
        if adapter.operation_id == "wf.scroll_surface":
            producer = session.scalar(
                select(Attempt)
                .where(Attempt.run_id == run.id, Attempt.action.in_(["start", "retry"]))
                .order_by(Attempt.attempt_no.desc())
                .limit(1)
            )
            if (
                run.operation_id != "wf.scroll_plan"
                or parameters != {"plan": str(output)}
                or not producer
                or producer.state != "EXITED"
                or producer.exit_code != 0
            ):
                raise ValueError("missing scroll plan producer")
            original = (producer.observation or {}).get("receipts", {}).get("scroll_plan")
            scroll_plan = verify_scroll_plan(output, run.frozen_request, original)
            if (gpus := scroll_gpus(run.frozen_request)) is not None:
                parameters["gpus"] = gpus
        compiled = adapter.compile(parameters, digest({"run": run.id}))
        if identity:
            compiled.env["STUDIO_EXPECTED_CLI_ID"] = identity["image_id"]
        if parameters.get("engine") == "native" and adapter.operation_id in {"wf.prepared_build", "wf.prepared_resume"}:
            from studio_adapters.native import bind_config

            recipe = bind_config(resolved)
            raw = (json.dumps(recipe, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
            if (
                Path(parameters["config"]) != output.parent / "surface-run.json"
                or raw != Path(parameters["config"]).read_bytes()
            ):
                raise ValueError("Native input recipe changed. Revalidate the run.")
            compiled.env["STUDIO_NATIVE_INPUTS"] = json.dumps(
                {name: item["path"] for name, item in resolved.items() if name != "config"}
            )
            compiled.env["STUDIO_NATIVE_CONFIG_SHA256"] = hashlib.sha256(raw).hexdigest()
        if surface_sha:
            compiled.env["STUDIO_CUDA_SLIM_SHA256"] = surface_sha
        if (run.frozen_request or {}).get("__mesh_source"):
            from .mesh_extraction import compile_mesh

            compiled = compile_mesh(compiled, parameters)
        if continuation:
            from .field_continue import compile_continuation

            previous = session.scalar(
                select(Attempt).where(Attempt.run_id == run.id).order_by(Attempt.attempt_no.desc()).limit(1)
            )
            compiled = compile_continuation(compiled, continuation, output, previous.compiled if previous else {})
    except (ValueError, KeyError, ApiError, OSError) as error:
        run.state = "BLOCKED"
        emit(
            session,
            project_id=run.project_id,
            run_id=run.id,
            type="run.blocked",
            payload={"reason": f"compile failed: {error}"},
        )
        return None

    attempt = Attempt(
        run_id=run.id,
        attempt_no=last_no + 1,
        action=action,
        state="CLAIMED",
        worker_id=worker.id,
        compiled=compiled.to_dict(),
        process_identity={},
        fencing_token=secrets.token_hex(16),
    )
    logs = Path(run_output_path(run.id)).parent / "logs"
    if (worker.capabilities or {}).get("attempt_logs") is True or "STUDIO_NATIVE_INPUTS" in compiled.env:
        logs = logs / f"attempt-{last_no + 1}"
    attempt.log_stdout = str(logs / "stdout.log")
    attempt.log_stderr = str(logs / "stderr.log")
    attempt.supervisor = {
        "child_log_offsets": child_log_offsets(Path(compiled.output_path or output)),
        "enqueued_at": (
            run.updated_at.replace(tzinfo=timezone.utc) if run.updated_at.tzinfo is None else run.updated_at
        ).timestamp(),
    }
    if scroll_plan:
        attempt.supervisor["scroll_plan"] = scroll_plan
    session.add(attempt)
    session.flush()
    run.state = "DISPATCHED"
    run.execution_state = "DISPATCHED"
    run.stop_requested = False
    emit(
        session,
        project_id=run.project_id,
        run_id=run.id,
        attempt_id=attempt.id,
        type="run.dispatched",
        payload={"attempt": attempt.attempt_no, "action": action, "worker": worker.name},
    )
    session.flush()

    workspace = Path(run_output_path(run.id)).parent
    return {
        "run_id": run.id,
        "run_name": run.name,
        "attempt_id": attempt.id,
        "attempt_no": attempt.attempt_no,
        "action": action,
        "operation_id": adapter.operation_id,
        "workspace": str(workspace),
        "logs_path": str(logs),
        "output_path": compiled.output_path,
        "argv": compiled.argv,
        "env": {key: value for key, value in compiled.env.items() if not key.startswith("STUDIO_SECRET")},
        "modules": compiled.modules,
        "supports_stop": adapter.supports_stop,
        "stop_grace_seconds": config.stop_grace_seconds,
        "kill_after_seconds": config.kill_after_seconds,
        "fencing_token": attempt.fencing_token,
        "parameter_digest": compiled.parameter_digest,
    }


def _reattach(session: Session, attempt: Attempt, payload: dict) -> bool:
    """Return a stale attempt to RUNNING when its own process reports again.

    Reconciliation marks an attempt whose heartbeats stopped, for example
    while the API was being redeployed. The same worker, carrying the same
    fencing token, proves that the original process is still the only
    writer, provided no other attempt of the run has started since.
    """
    if attempt.state != "RECONCILIATION_REQUIRED" or not attempt.fencing_token:
        return False
    if payload.get("fencing_token") != attempt.fencing_token:
        return False
    run = session.get(Run, attempt.run_id)
    if run is None or run.state != "RECONCILIATION_REQUIRED":
        return False
    other = session.scalar(
        select(Attempt).where(
            Attempt.run_id == attempt.run_id,
            Attempt.id != attempt.id,
            Attempt.created_at > attempt.created_at,
        )
    )
    if other is not None:
        return False
    attempt.state = "RUNNING"
    run.state = "RUNNING"
    run.execution_state = "RUNNING"
    emit(
        session,
        project_id=run.project_id,
        run_id=run.id,
        attempt_id=attempt.id,
        type="run.reattached",
        payload={"reason": "the original worker process reported again with its fencing token"},
    )
    return True


def heartbeat(session: Session, *, worker: Worker, attempt_id: str, payload: dict) -> dict:
    attempt = session.get(Attempt, attempt_id)
    if attempt is None or attempt.worker_id != worker.id:
        raise ApiError(404, "ATTEMPT_NOT_FOUND", "attempt is not assigned to this worker")
    _reattach(session, attempt, payload)
    if attempt.state not in {"CLAIMED", "RUNNING"}:
        raise ApiError(409, "ATTEMPT_CLOSED", f"attempt is {attempt.state}")
    attempt.heartbeat_at = _utcnow()
    if attempt.state == "CLAIMED":
        attempt.state = "RUNNING"
        attempt.started_at = attempt.started_at or _utcnow()
        run = session.get(Run, attempt.run_id)
        if run:
            run.state = "RUNNING"
            run.execution_state = "RUNNING"
    attempt.process_identity = {
        **(attempt.process_identity or {}),
        **(payload.get("process_identity") or {}),
    }
    _store_telemetry(attempt, payload)
    worker.last_heartbeat = _utcnow()
    run = session.get(Run, attempt.run_id)
    force = (
        session.scalar(
            select(ActionRequest)
            .where(
                ActionRequest.run_id == attempt.run_id,
                ActionRequest.action == "force_kill",
                ActionRequest.state == "APPLIED",
            )
            .order_by(ActionRequest.created_at.desc())
        )
        is not None
    )
    return {
        "stop": bool(run.stop_requested) if run else False,
        "force_kill": force,
        "state": run.state if run else None,
        "fencing_token": attempt.fencing_token,
    }


def _store_telemetry(attempt: Attempt, payload: dict) -> None:
    from .monitoring import numeric_fields

    value = payload.get("telemetry")
    if not isinstance(value, dict):
        return
    telemetry = numeric_fields(
        value,
        (
            "sampled_at",
            "process_count",
            "cpu_percent",
            "cpu_seconds",
            "rss_bytes",
            "read_bytes",
            "write_bytes",
            "disk_free_bytes",
            "disk_total_bytes",
            "gpu_memory_bytes",
            "host_gpu_max_utilization_percent",
        ),
    )
    telemetry["scope"] = "process-group"
    telemetry["gpu_metrics_available"] = value.get("gpu_metrics_available") is True
    telemetry["process_metrics_available"] = value.get("process_metrics_available") is True
    attempt.supervisor = {**(attempt.supervisor or {}), "telemetry": telemetry}


def complete(
    session: Session,
    *,
    worker: Worker,
    attempt_id: str,
    exit_code: int | None,
    payload: dict,
    config: Settings,
) -> dict:
    attempt = session.get(Attempt, attempt_id)
    if attempt is None or attempt.worker_id != worker.id:
        raise ApiError(404, "ATTEMPT_NOT_FOUND", "attempt is not assigned to this worker")
    # A job that finished while the API was away still reports its result.
    _reattach(session, attempt, payload)
    if attempt.state not in {"CLAIMED", "RUNNING"}:
        return {"state": attempt.state, "idempotent": True}
    attempt.state = "KILLED" if payload.get("killed") else "EXITED"
    attempt.exit_code = exit_code
    attempt.ended_at = _utcnow()
    attempt.heartbeat_at = _utcnow()
    attempt.process_identity = {**(attempt.process_identity or {}), **(payload.get("process_identity") or {})}
    _store_telemetry(attempt, payload)
    run = session.get(Run, attempt.run_id)
    if run is None:
        raise ApiError(404, "RUN_NOT_FOUND", "run disappeared")
    if run.stop_requested:
        attempt.supervisor = {**(attempt.supervisor or {}), "stop_requested": True}
    adapter_operation = run.operation_id
    if attempt.action == "resume":
        adapter_operation = (
            resume_operation(run.operation_id, (run.frozen_request or {}).get("until")) or run.operation_id
        )
    elif attempt.action == "stage" and (stage := (run.frozen_request or {}).get("__stage")):
        adapter_operation = stage["operation_id"]
    adapter = get_adapter(adapter_operation)
    output = mesh_output_path(run, (attempt.compiled or {}).get("output_path"))
    frozen = run.frozen_request or {}
    if adapter_operation in {"wf.prepared_build", "wf.prepared_resume"} and frozen.get("engine") == "native":
        from studio_adapters.native import observe

        observation = observe(
            output, Path(attempt.log_stdout), Path(frozen["config"]), frozen["__runtime_identity"], exit_code
        )
    elif adapter_operation in MODULE_OPERATIONS or adapter_operation in SCROLL_OPERATIONS:
        observation = adapter.observe(
            output,
            {
                "status": "EXITED",
                "exit_code": exit_code,
                "killed": payload.get("killed"),
                "parameters": frozen,
                "scroll_plan": (attempt.supervisor or {}).get("scroll_plan"),
            },
        )
    else:
        observation = adapter.observe(output, {"status": "EXITED"})
    if (run.frozen_request or {}).get("__mesh_source"):
        from .mesh_extraction import observe_mesh

        observation = observe_mesh(observation, output, exit_code)
    recorded = artifacts_service.record_observation(
        session, run=run, attempt=attempt, observation=observation, exit_code=exit_code
    )
    from .monitoring import monitoring

    try:
        attempt.supervisor = {**(attempt.supervisor or {}), "monitoring": monitoring(session, run, attempt.id)}
    except Exception:
        # A missing monitoring snapshot cannot invalidate the scientific observation.
        log.warning("monitoring snapshot unavailable for run %s attempt %s", run.id, attempt.id, exc_info=True)
    if run.state in {"COMPLETED", "PARTIAL"}:
        artifacts_service.publish_run_bundle(session, run, attempt)
        if run.operation_id == "wf.prepared_mesh":
            from .flattening import schedule
            from .mesh_extraction import publish_mesh_assets

            publish_mesh_assets(session, run)
            schedule(session, run, attempt, settings=config, correlation_id=f"mesh-followup:{run.id}")
    reason = payload.get("stop_reason")
    if reason:
        attempt.supervisor = {**(attempt.supervisor or {}), "stop_reason": str(reason)[:64]}
    user_stop = run.stop_requested or reason in {None, "user", "force_kill"}
    if run.state in {"STOPPED", "STOP_REQUESTED"} or run.stop_requested or (payload.get("killed") and user_stop):
        run.state = "STOPPED"
        run.execution_state = "STOPPED"
    elif payload.get("killed"):
        # The worker paused the job because it lost the API or was shutting
        # down, and the grace period ran out. Nobody asked for a stop, so
        # ask a person to check the workspace before resuming.
        run.state = "RECONCILIATION_REQUIRED"
        run.execution_state = "RECONCILIATION_REQUIRED"
    failure = (
        diagnose_failure(output, attempt.log_stderr, exit_code)
        if exit_code not in (0, None) or payload.get("killed")
        else None
    )
    if failure:
        observed = {**(attempt.observation or {}), "failure": failure}
        # The adapter's own reason only says that no receipt came back.
        if run.state in {"FAILED", "EXITED_NO_RECEIPT", "RECONCILIATION_REQUIRED"}:
            observed["reason"] = failure["message"][:2000]
        attempt.observation = observed
    emit(
        session,
        project_id=run.project_id,
        run_id=run.id,
        attempt_id=attempt.id,
        type="run.finished",
        payload={
            "state": run.state,
            "execution_state": run.execution_state,
            "publication_state": run.publication_state,
            "numerical_state": run.numerical_state,
            "exit_code": exit_code,
            "stop_reason": reason,
            "failure": failure,
            **recorded,
        },
    )
    session.flush()
    return {
        "run_id": run.id,
        "attempt_state": attempt.state,
        "run_state": run.state,
        "publication_state": run.publication_state,
        "numerical_state": run.numerical_state,
        "artifacts_created": recorded["created"],
    }


def attempt_status(session: Session, *, worker: Worker, attempt_id: str) -> dict:
    attempt = session.get(Attempt, attempt_id)
    if attempt is None or attempt.worker_id != worker.id:
        raise ApiError(404, "ATTEMPT_NOT_FOUND", "attempt is not assigned to this worker")
    run = session.get(Run, attempt.run_id)
    return {
        "attempt_id": attempt.id,
        "attempt_state": attempt.state,
        "run_state": run.state if run else None,
        "stop_requested": bool(run.stop_requested) if run else False,
    }


def reconcile_stale(session: Session, config: Settings) -> list[str]:
    cutoff = _utcnow() - timedelta(seconds=config.run_stale_seconds)
    stale = list(
        session.scalars(
            select(Attempt).where(
                Attempt.state.in_(("CLAIMED", "RUNNING")),
                # A claim with no heartbeat yet is measured from its claim time.
                func.coalesce(Attempt.heartbeat_at, Attempt.created_at) < cutoff,
            )
        )
    )
    marked: list[str] = []
    for attempt in stale:
        run = session.get(Run, attempt.run_id)
        if run is None:
            attempt.state = "LOST"
            continue
        attempt.state = "RECONCILIATION_REQUIRED"
        run.state = "RECONCILIATION_REQUIRED"
        run.execution_state = "RECONCILIATION_REQUIRED"
        emit(
            session,
            project_id=run.project_id,
            run_id=run.id,
            attempt_id=attempt.id,
            type="run.reconciliation_required",
            payload={
                "reason": "worker heartbeat expired while the attempt may still be writing",
                "last_heartbeat": attempt.heartbeat_at.isoformat() if attempt.heartbeat_at else None,
            },
        )
        marked.append(run.id)
    return marked
