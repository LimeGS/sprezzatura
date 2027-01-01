"""Recipes, plans, runs, durable events and artifacts."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import APIRouter, Header, Query, Request, status
from fastapi.responses import FileResponse, Response, StreamingResponse
from sqlalchemy import func, select
from studio_adapters.recipes import get_recipe, validate_recipe
from studio_contracts.digests import digest

from ..auth import CurrentPrincipal, DbSession
from ..db import SessionLocal
from ..errors import ApiError
from ..models import ActionRequest, Artifact, Attempt, Experiment, ExperimentTrial, Run
from ..schemas import ActionCreate, CoverageRequest, PlanCreate, RecipeValidateRequest, RunCreate
from ..services import artifacts as artifacts_service
from ..services import idempotency
from ..services import plans as plans_service
from ..services import runs as runs_service
from ..services.capabilities import build_capabilities
from ..settings import settings
from .deps import (
    CorrelationId,
    OperatorProject,
    OptionalIdempotencyKey,
    ViewerProject,
    next_cursor,
    page_params,
)

router = APIRouter(tags=["execution"])


# ------------------------------------------------------------------ recipes


@router.post("/projects/{project_id}/recipes/validate")
def validate(payload: RecipeValidateRequest, context: ViewerProject, session: DbSession) -> dict:
    try:
        recipe = get_recipe(payload.recipe_id)
    except KeyError as error:
        raise ApiError(404, "RECIPE_NOT_FOUND", "recipe not found") from error
    capabilities = build_capabilities(session)
    parameters = {**recipe.defaults}
    parameters.update({key: value for key, value in payload.parameters.items() if value is not None})
    from ..services.plans import _input_metadata

    result = validate_recipe(
        recipe, parameters, capabilities, payload.inputs or _input_metadata(session, context.project.id, {})
    )
    return {
        "recipe_id": recipe.id,
        "operation_id": recipe.operation_id,
        "ok": result.ok,
        "errors": [issue.as_dict() for issue in result.errors],
        "warnings": [issue.as_dict() for issue in result.warnings],
        "runtime_requirements": result.runtime_requirements,
        "effective_defaults": result.effective_defaults,
    }


# ------------------------------------------------------------------ plans


@router.post("/projects/{project_id}/input-coverage")
def input_coverage(payload: CoverageRequest, context: ViewerProject, session: DbSession) -> dict:
    from ..services.coverage import input_coverage as calculate

    # Older clients send preview bounds. Only producer metadata determines coverage.
    for section, unknown in (
        (
            "parameters",
            payload.parameters.keys()
            - {"scroll", "scan", "level", "voxel_um", "lasagna_input", "fibres", "shape_zyx", "coverage"},
        ),
        ("input_revisions", payload.input_revisions.keys() - {"field", "source", "lasagna_input", "fibres"}),
    ):
        if unknown:
            key = f"{section}.{min(unknown)}"
            raise ApiError(422, "COVERAGE_INPUT_INVALID", f"Unknown coverage key: {key}", field_path=key)
    result = calculate(session, context.project.id, payload.parameters, payload.input_revisions)
    return {key: value for key, value in result.items() if key != "ct_source"}


@router.post("/projects/{project_id}/plans", status_code=status.HTTP_201_CREATED)
def create_plan(
    payload: PlanCreate,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: CorrelationId = None,
) -> dict:
    if settings().native_only:
        raise ApiError(
            409, "NATIVE_WORKFLOW_REQUIRED", "Submit a native recipe through the project engine runs endpoint."
        )
    runs_service.check_recipe_role(payload.recipe_id, context.role)
    plan = plans_service.build_plan(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        recipe_id=payload.recipe_id,
        parameters=payload.parameters,
        input_revisions=payload.input_revisions,
        config=settings(),
        correlation_id=x_correlation_id or "",
    )
    return plans_service.plan_dict(session, plan)


@router.get("/projects/{project_id}/plans/{plan_id}")
def get_plan(plan_id: str, context: ViewerProject, session: DbSession) -> dict:
    from ..models import Plan

    plan = session.get(Plan, plan_id)
    if plan is None or plan.project_id != context.project.id:
        raise ApiError(404, "PLAN_NOT_FOUND", "plan not found")
    return plans_service.plan_dict(session, plan)


# ------------------------------------------------------------------ runs


def _apply_run_payload_rules(payload: dict, run: Run, role: str) -> dict:
    payload["allowed_actions"] = runs_service.allowed_actions_for(role, run)
    if role not in {"operator", "admin"}:
        payload["frozen_request"] = None
        if payload.get("latest_attempt"):
            payload["latest_attempt"]["compiled"] = None
    else:
        payload["frozen_request"] = _redact_internal(run.frozen_request)
    return payload


def _run_payload(session: DbSession, run: Run, role: str) -> dict:
    return _apply_run_payload_rules(runs_service.run_dict(session, run), run, role)


def _redact_internal(value: dict) -> dict:
    return {key: item for key, item in (value or {}).items() if not key.startswith("__")}


@router.post("/projects/{project_id}/runs", status_code=status.HTTP_202_ACCEPTED)
def create_run(
    payload: RunCreate,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    idempotency_key: OptionalIdempotencyKey = None,
    x_correlation_id: CorrelationId = None,
) -> dict:
    if settings().native_only:
        raise ApiError(
            409, "NATIVE_WORKFLOW_REQUIRED", "Submit a native recipe through the project engine runs endpoint."
        )
    runs_service.check_recipe_role(payload.recipe_id, context.role)
    request_digest = digest(payload.model_dump())
    record = idempotency.begin(session, f"run.create:{context.project.id}", idempotency_key, request_digest)
    if record is not None and record.response:
        return record.response
    run, plan = runs_service.create_run(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        payload=payload,
        config=settings(),
        correlation_id=x_correlation_id or "",
    )
    response = _run_payload(session, run, context.role)
    response["plan_id"] = plan.id
    idempotency.store(session, record, response_code=202, response=response, resource_type="run", resource_id=run.id)
    return response


@router.get("/projects/{project_id}/runs")
def list_runs(
    context: ViewerProject,
    session: DbSession,
    state: str | None = None,
    operation_id: str | None = None,
    experiment_id: str | None = None,
    q: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    cursor: str | None = None,
) -> dict:
    limit, offset = page_params(limit, cursor)
    statement = select(Run).where(Run.project_id == context.project.id)
    if state:
        statement = statement.where(Run.state == state)
    if operation_id:
        statement = statement.where(Run.operation_id == operation_id)
    if experiment_id is not None:
        trials = (
            select(ExperimentTrial.run_id)
            .join(Experiment)
            .where(Experiment.id == experiment_id, Experiment.project_id == context.project.id)
        )
        statement = statement.where(Run.id.in_(trials))
    if q:
        statement = statement.where(func.lower(Run.name).like(f"%{q.lower()}%"))
    total = session.scalar(statement.with_only_columns(func.count(Run.id)))
    rows = list(session.scalars(statement.order_by(Run.created_at.desc(), Run.id).offset(offset).limit(limit + 1)))
    has_more = len(rows) > limit
    rows = rows[:limit]
    payloads = runs_service.run_page(session, rows)
    return {
        "runs": [
            _apply_run_payload_rules(payload, run, context.role) for payload, run in zip(payloads, rows, strict=True)
        ],
        "total": total or 0,
        "next_cursor": next_cursor(offset + limit) if has_more else None,
    }


@router.get("/projects/{project_id}/runs/{run_id}")
def get_run(run_id: str, context: ViewerProject, session: DbSession) -> dict:
    run = session.get(Run, run_id)
    if run is None or run.project_id != context.project.id:
        raise ApiError(404, "RUN_NOT_FOUND", "run not found")
    payload = _run_payload(session, run, context.role)
    attempts = list(
        session.scalars(select(Attempt).where(Attempt.run_id == run.id).order_by(Attempt.attempt_no.desc()))
    )
    payload["attempts"] = [
        runs_service.attempt_dict(attempt)
        if context.role in {"operator", "admin"}
        else {key: value for key, value in runs_service.attempt_dict(attempt).items() if key != "compiled"}
        for attempt in attempts
    ]
    actions = list(
        session.scalars(
            select(ActionRequest)
            .where(ActionRequest.run_id == run.id)
            .order_by(ActionRequest.created_at.desc())
            .limit(50)
        )
    )
    payload["actions"] = [
        {
            "id": action.id,
            "action": action.action,
            "state": action.state,
            "result": action.result,
            "created_by": action.created_by,
            "created_at": action.created_at.isoformat(),
        }
        for action in actions
    ]
    return payload


@router.get("/projects/{project_id}/runs/{run_id}/monitoring")
def run_monitoring(run_id: str, context: ViewerProject, session: DbSession, attempt_id: str | None = None) -> dict:
    from ..services.monitoring import monitoring

    run = session.get(Run, run_id)
    if run is None or run.project_id != context.project.id:
        raise ApiError(404, "RUN_NOT_FOUND", "run not found")
    return monitoring(session, run, attempt_id)


@router.get("/projects/{project_id}/runs/{run_id}/state")
def run_state(run_id: str, context: ViewerProject, session: DbSession) -> dict:
    run = session.get(Run, run_id)
    if run is None or run.project_id != context.project.id:
        raise ApiError(404, "RUN_NOT_FOUND", "run not found")
    return {
        "id": run.id,
        "state": run.state,
        "execution_state": run.execution_state,
        "requested_goal": run.requested_goal,
        "publication_state": run.publication_state,
        "numerical_state": run.numerical_state,
        "physical_review": run.physical_review,
        "revision": run.revision,
        "stop_requested": run.stop_requested,
        "allowed_actions": runs_service.allowed_actions_for(context.role, run),
    }


@router.post("/projects/{project_id}/runs/{run_id}/actions", status_code=status.HTTP_202_ACCEPTED)
def run_action(
    run_id: str,
    payload: ActionCreate,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    idempotency_key: OptionalIdempotencyKey = None,
    x_correlation_id: CorrelationId = None,
) -> dict:
    run = session.get(Run, run_id)
    if run is None or run.project_id != context.project.id:
        raise ApiError(404, "RUN_NOT_FOUND", "run not found")
    action, replayed = runs_service.perform_action(
        session,
        run=run,
        principal=principal,
        role=context.role,
        payload=payload,
        config=settings(),
        correlation_id=x_correlation_id or "",
        idempotency_key=idempotency_key,
    )
    return {
        "id": action.id,
        "run_id": action.run_id,
        "action": action.action,
        "state": action.state,
        "result": action.result,
        "replayed": replayed,
        "run_state": run.state,
        "run_revision": run.revision,
        "allowed_actions": runs_service.allowed_actions_for(context.role, run),
    }


@router.get("/projects/{project_id}/runs/{run_id}/actions")
def list_actions(run_id: str, context: ViewerProject, session: DbSession) -> dict:
    run = session.get(Run, run_id)
    if run is None or run.project_id != context.project.id:
        raise ApiError(404, "RUN_NOT_FOUND", "run not found")
    rows = list(
        session.scalars(
            select(ActionRequest).where(ActionRequest.run_id == run.id).order_by(ActionRequest.created_at.desc())
        )
    )
    return {
        "actions": [
            {
                "id": row.id,
                "action": row.action,
                "state": row.state,
                "expected_revision": row.expected_revision,
                "result": row.result,
                "created_by": row.created_by,
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ]
    }


def _poll_run_events(run_id: str, cursor: int, limit: int) -> tuple[list[dict], str | None, int | None]:
    with SessionLocal() as live:
        current = live.get(Run, run_id)
        events = runs_service.list_events(live, run_id, cursor, limit)
        if current is None:
            return events, None, None
        return events, current.state, current.revision


@router.get("/projects/{project_id}/runs/{run_id}/events")
def run_events(
    run_id: str,
    request: Request,
    context: ViewerProject,
    session: DbSession,
    after: Annotated[int, Query(ge=0)] = 0,
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> Response:
    run = session.get(Run, run_id)
    if run is None or run.project_id != context.project.id:
        raise ApiError(404, "RUN_NOT_FOUND", "run not found")
    try:
        resume_from = int(last_event_id) if last_event_id else after
    except ValueError:
        resume_from = after
    if "text/event-stream" not in request.headers.get("accept", ""):
        return Response(
            content=json.dumps(
                {"events": runs_service.list_events(session, run.id, resume_from, limit), "run_id": run.id}
            ),
            media_type="application/json",
        )

    async def stream():
        cursor = resume_from
        yield "retry: 2000\n\n"
        while True:
            if await request.is_disconnected():
                break
            events, state, revision = await anyio.to_thread.run_sync(_poll_run_events, run_id, cursor, limit)
            if events:
                for event in events:
                    cursor = event["id"]
                    yield f"id: {event['id']}\nevent: {event['type']}\ndata: {json.dumps(event)}\n\n"
            elif state is not None:
                yield ": keepalive\n\n"
            if len(events) == limit:
                continue
            if state is not None and state in runs_service.TERMINAL_RUN_STATES:
                yield (
                    f"event: terminal\ndata: {json.dumps({'run_id': run_id, 'state': state, 'revision': revision})}\n\n"
                )
                break
            await asyncio.sleep(1.0)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/projects/{project_id}/runs/{run_id}/logs")
def run_logs(
    run_id: str,
    context: ViewerProject,
    session: DbSession,
    stream: Annotated[str, Query(pattern="^(stdout|stderr|both|lasagna|lasagna_bounded|fibres|surfaces)$")] = "stdout",
    offset: Annotated[int, Query(ge=0, le=(1 << 63) - 1)] = 0,
    cursor: Annotated[str | None, Query(max_length=128)] = None,
    limit: Annotated[int, Query(ge=1, le=1 << 20)] = 65536,
    tail: bool = False,
    attempt_id: str | None = None,
) -> dict:
    run = session.get(Run, run_id)
    if run is None or run.project_id != context.project.id:
        raise ApiError(404, "RUN_NOT_FOUND", "run not found")
    from ..services.monitoring import selected_attempt

    attempt = selected_attempt(session, run, attempt_id)
    latest = selected_attempt(session, run)
    return runs_service.read_log(
        run,
        stream,
        offset,
        limit,
        attempt=attempt,
        tail=tail,
        historical=bool(attempt and latest and attempt.id != latest.id),
        cursor=cursor,
    )


# ------------------------------------------------------------------ artifacts


@router.get("/projects/{project_id}/artifacts")
def list_artifacts(
    context: ViewerProject,
    session: DbSession,
    run_id: str | None = None,
    kind: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
    cursor: str | None = None,
) -> dict:
    limit, offset = page_params(limit, cursor)
    statement = select(Artifact).where(Artifact.project_id == context.project.id)
    if run_id:
        statement = statement.where(Artifact.run_id == run_id)
    if kind:
        statement = statement.where(Artifact.kind == kind)
    rows = list(session.scalars(statement.order_by(Artifact.created_at.desc()).offset(offset).limit(limit + 1)))
    has_more = len(rows) > limit
    rows = rows[:limit]
    return {
        "artifacts": artifacts_service.artifact_page(session, rows),
        "next_cursor": next_cursor(offset + limit) if has_more else None,
    }


@router.get("/projects/{project_id}/artifacts/{artifact_id}")
def get_artifact(artifact_id: str, context: ViewerProject, session: DbSession) -> dict:
    artifact = session.get(Artifact, artifact_id)
    if artifact is None or artifact.project_id != context.project.id:
        raise ApiError(404, "ARTIFACT_NOT_FOUND", "artifact not found")
    return artifacts_service.artifact_dict(session, artifact)


@router.get("/projects/{project_id}/artifacts/{artifact_id}/render")
def render_artifact(artifact_id: str, context: ViewerProject, session: DbSession) -> Response:
    artifact = session.get(Artifact, artifact_id)
    if artifact is None or artifact.project_id != context.project.id:
        raise ApiError(404, "ARTIFACT_NOT_FOUND", "artifact not found")
    run = session.get(Run, artifact.run_id) if artifact.run_id else None
    if run is None:
        raise ApiError(409, "ARTIFACT_NO_RUN", "artifact is not attached to a run")
    payload, media_type = artifacts_service.render_artifact(artifact, run)
    return Response(content=payload, media_type=media_type, headers={"X-Content-Type-Options": "nosniff"})


@router.get("/projects/{project_id}/artifacts/{artifact_id}/download")
def download_artifact(artifact_id: str, context: ViewerProject, session: DbSession) -> FileResponse:
    artifact = session.get(Artifact, artifact_id)
    if artifact is None or artifact.project_id != context.project.id:
        raise ApiError(404, "ARTIFACT_NOT_FOUND", "artifact not found")
    run = session.get(Run, artifact.run_id) if artifact.run_id else None
    if run is None:
        raise ApiError(409, "ARTIFACT_NO_RUN", "artifact is not attached to a run")
    path = artifacts_service.artifact_path(artifact, run)
    return FileResponse(
        path,
        media_type="application/octet-stream",
        filename=Path(artifact.relative_path).name,
        headers={"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'"},
    )


@router.get("/projects/{project_id}/artifacts/{artifact_id}/array")
def artifact_array(
    artifact_id: str,
    context: ViewerProject,
    session: DbSession,
    level: str = "0",
) -> dict:
    artifact = session.get(Artifact, artifact_id)
    if artifact is None or artifact.project_id != context.project.id:
        raise ApiError(404, "ARTIFACT_NOT_FOUND", "artifact not found")
    run = session.get(Run, artifact.run_id) if artifact.run_id else None
    if run is None:
        raise ApiError(409, "ARTIFACT_NO_RUN", "artifact is not attached to a run")
    path = artifacts_service.artifact_path(artifact, run, allow_directory=True)
    return artifacts_service.array_info(path, level=level)


@router.get("/projects/{project_id}/artifacts/{artifact_id}/tiles")
def artifact_tile(
    artifact_id: str,
    context: ViewerProject,
    session: DbSession,
    level: str = "0",
    plane: Annotated[str, Query(pattern="^(xy|xz|yz)$")] = "xy",
    index: int = 0,
    y0: int = 0,
    y1: int = 256,
    x0: int = 0,
    x1: int = 256,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Response:
    artifact = session.get(Artifact, artifact_id)
    if artifact is None or artifact.project_id != context.project.id:
        raise ApiError(404, "ARTIFACT_NOT_FOUND", "artifact not found")
    run = session.get(Run, artifact.run_id) if artifact.run_id else None
    if run is None:
        raise ApiError(409, "ARTIFACT_NO_RUN", "artifact is not attached to a run")
    path = artifacts_service.artifact_path(artifact, run, allow_directory=True)
    if not path.is_dir():
        raise ApiError(422, "NOT_A_ZARR_STORE", "tile previews require a Zarr directory artifact")
    payload = artifacts_service.preview_tile(
        path, level=level, plane=plane, index=index, window=(y0, y1, x0, x1), vmin=vmin, vmax=vmax
    )
    return Response(
        content=payload,
        media_type="image/png",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=30"},
    )
