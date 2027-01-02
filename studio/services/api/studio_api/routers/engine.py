"""Publish project-owned inputs to the private Sprezzatura C++ queue."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from fastapi import APIRouter, Header, Query
from fastapi.responses import FileResponse
from pydantic import Field, JsonValue
from sprezzatura.worker import Operation, QueueError
from sqlalchemy import func, select

from ..auth import DbSession
from ..models import AuditEvent
from ..schemas import BaseModel
from ..services.engine import project_dir, queue, reopen, start
from ..storage import ProductResponse
from .deps import OperatorProject, ViewerProject

router = APIRouter(prefix="/projects/{project_id}/engine", tags=["engine"])
RequestKey = Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=200)]
RunId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Iterations = Annotated[int, Field(strict=True, ge=0, le=1_000_000)]
Stage = Literal["prepare", "field", "mesh", "flatten", "render"]
KeepSweeps = Annotated[int, Field(strict=True, ge=1, le=2**53 - 1)]


class StartEngine(BaseModel):
    operation: Operation = "run"
    recipe: dict[str, JsonValue]
    inputs: dict[str, str] = Field(max_length=256)
    source: dict[str, JsonValue] | None = None
    keep_sweeps: KeepSweeps | None = None
    iterations: Iterations | None = None
    until: Stage | None = None


class ContinueEngine(BaseModel):
    action: Literal["resume", "verify", "stop"]
    expected_attempt_id: RunId | None = None
    keep_sweeps: KeepSweeps | None = None
    iterations: Iterations | None = None
    until: Stage | None = None
    chunk: Annotated[int, Field(strict=True, ge=1, le=65536)] | None = None


@router.post("/runs", status_code=202)
def start_engine_run(
    payload: StartEngine, context: OperatorProject, session: DbSession, idempotency_key: RequestKey = None
) -> dict:
    """Queue a native recipe. Bind local data filenames to project revision IDs.

    Limit the compact UTF-8 body to 1048576 bytes. For recipe or source, use
    {"schema":"sprezzatura-revision-v1","revision_id":"…"} to select a verified
    project JSON file of at most 1048576 bytes.
    """
    return start(payload, context, session, idempotency_key)


MAX_RUN_SCAN = 500


@router.get("/runs")
def list_engine_runs(
    context: ViewerProject,
    session: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    cursor: RunId | None = None,
    status: Annotated[str | None, Query(max_length=64)] = None,
    q: Annotated[str | None, Query(max_length=200)] = None,
) -> dict:
    """List project jobs newest-first by submission recency. Supply next_cursor to read another page."""
    folder = project_dir(context.project.id)
    after_id: int | None = None
    if cursor:
        after_id = session.scalar(
            select(func.max(AuditEvent.id)).where(
                AuditEvent.project_id == context.project.id,
                AuditEvent.action == "engine.submit",
                AuditEvent.object_type == "engine_run",
                AuditEvent.object_id == cursor,
            )
        )
        if after_id is None:
            raise QueueError("ENGINE_INPUT", "Unknown run cursor for this project")

    status_filter = status.strip().upper() if status and status.strip() else None
    search_filter = q.strip().lower() if q and q.strip() else None
    batch_size = max(limit + 1, 50)
    max_db_scan = max(MAX_RUN_SCAN * 4, batch_size)
    items: list[dict] = []
    scanned = 0
    db_rows_scanned = 0
    last_scanned_run_id: str | None = None
    has_more_db = False
    scan_capped = False

    while len(items) <= limit and scanned < MAX_RUN_SCAN and db_rows_scanned < max_db_scan:
        latest_stmt = (
            select(func.max(AuditEvent.id).label("latest_id"))
            .where(
                AuditEvent.project_id == context.project.id,
                AuditEvent.action == "engine.submit",
                AuditEvent.object_type == "engine_run",
            )
            .group_by(AuditEvent.object_id)
        )
        if after_id is not None:
            latest_stmt = latest_stmt.having(func.max(AuditEvent.id) < after_id)
        latest = latest_stmt.subquery()
        page = (
            select(AuditEvent.object_id, AuditEvent.id, AuditEvent.created_at)
            .join(latest, AuditEvent.id == latest.c.latest_id)
            .order_by(AuditEvent.id.desc())
            .limit(batch_size + 1)
        )
        batch = session.execute(page).all()
        has_more_in_query = len(batch) > batch_size
        rows = batch[:batch_size]
        if not rows:
            has_more_db = False
            break
        for run_id, event_id, created_at in rows:
            if db_rows_scanned >= max_db_scan:
                scan_capped = True
                has_more_db = True
                break
            db_rows_scanned += 1
            after_id = event_id
            if not re.fullmatch("[0-9a-f]{32}", run_id) or not (folder / run_id / "current.json").is_file():
                continue
            if scanned >= MAX_RUN_SCAN:
                scan_capped = True
                has_more_db = True
                break
            scanned += 1
            last_scanned_run_id = run_id
            submitted_at = created_at.isoformat()
            stop_requested = False
            try:
                run = queue().status(folder / run_id)
                stop_requested = bool(run.get("stop_requested"))
                summary = {key: run[key] for key in ("run_id", "operation", "command", "status", "attempt_id")}
                summary["submitted_at"] = submitted_at
            except QueueError as error:
                if error.code != "ENGINE_RECEIPT":
                    raise
                summary = {"run_id": run_id, "status": "INVALID_RECEIPT", "submitted_at": submitted_at}
            summary_status = summary["status"].upper()
            if status_filter:
                matched = summary_status == status_filter or (
                    (status_filter == "STOP_REQUESTED" and stop_requested and summary_status in {"QUEUED", "RUNNING"})
                    or (status_filter == "STOPPED" and stop_requested and summary_status == "PAUSED")
                )
                if not matched:
                    continue
            if search_filter:
                haystack = (
                    summary["run_id"].lower(),
                    (summary.get("command") or "").lower(),
                    (summary.get("operation") or "").lower(),
                )
                if not any(search_filter in field for field in haystack):
                    continue
            items.append(summary)
            if len(items) > limit:
                break
        else:
            has_more_db = has_more_in_query
            if not has_more_in_query:
                break
            if scanned >= MAX_RUN_SCAN or db_rows_scanned >= max_db_scan:
                scan_capped = True
                break
            continue
        if len(items) > limit or scan_capped:
            break

    if len(items) > limit:
        next_cursor = items[limit - 1]["run_id"]
    elif scan_capped and has_more_db and last_scanned_run_id is not None:
        next_cursor = last_scanned_run_id
    else:
        next_cursor = None
    return {"runs": items[:limit], "next_cursor": next_cursor}


class EngineAttempt(BaseModel):
    attempt_id: RunId
    command: str
    submitted_at: str


class EngineAttempts(BaseModel):
    attempts: list[EngineAttempt]
    next_cursor: RunId | None


def _submissions(project_id: str, run_id: str):
    return select(AuditEvent).where(
        AuditEvent.project_id == project_id,
        AuditEvent.object_type == "engine_run",
        AuditEvent.object_id == run_id,
        AuditEvent.action == "engine.submit",
    )


@router.get("/runs/{run_id}/attempts")
def list_engine_attempts(
    run_id: RunId,
    context: ViewerProject,
    session: DbSession,
    cursor: RunId | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> EngineAttempts:
    """Return newest submissions first. Use each attempt ID to read its events."""
    query = _submissions(context.project.id, run_id)
    if cursor:
        previous = session.scalar(query.where(AuditEvent.detail["attempt_id"].as_string() == cursor))
        if previous is None:
            raise QueueError("ENGINE_INPUT", "Unknown attempt cursor for this run")
        query = query.where(AuditEvent.id < previous.id)
    rows = session.scalars(query.order_by(AuditEvent.id.desc()).limit(limit + 1)).all()
    if not rows and cursor is None:
        raise QueueError("ENGINE_NOT_FOUND", "Unknown native run")
    items = [
        EngineAttempt(
            attempt_id=row.detail["attempt_id"], command=row.detail["command"], submitted_at=row.created_at.isoformat()
        )
        for row in rows[:limit]
    ]
    return EngineAttempts(attempts=items, next_cursor=items[-1].attempt_id if len(rows) > limit else None)


class EngineEvent(BaseModel):
    event: str
    seq: int | None = None
    ts: str | None = None
    level: Literal["DEBUG", "INFO", "WARN", "ERROR", "CRITICAL"] | None = None
    component: str | None = None
    message: str | None = None
    elapsed_s: float | None = None
    stage: str | None = None
    done: int | None = None
    total: int | None = None
    residual: float | None = None
    exit_code: int | None = None


class EngineEvents(BaseModel):
    attempt_id: RunId
    status: str
    terminal: bool
    events: list[EngineEvent]
    next_cursor: int | None
    diagnostic: dict[str, str] | None


class EngineLogs(BaseModel):
    attempt_id: RunId
    status: str
    terminal: bool
    logs: list[EngineEvent]
    next_cursor: int | None
    diagnostic: dict[str, str] | None


class EngineAttemptReport(BaseModel):
    attempt_id: RunId
    status: str
    terminal: bool
    event_count: int
    stages: list[str]
    counts_by_level: dict[str, int]
    warnings: list[str]
    errors: list[str]
    elapsed_s: float | None
    exit_code: int | None
    diagnostic: dict[str, str] | None


@router.get("/runs/{run_id}/attempts/{attempt_id}/events")
def engine_attempt_events(
    run_id: RunId,
    attempt_id: RunId,
    context: ViewerProject,
    session: DbSession,
    cursor: Annotated[int, Query(ge=0, lt=2**63)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> EngineEvents:
    """Read public progress for one attempt. Poll next_cursor until it is null."""
    submission = session.scalar(
        _submissions(context.project.id, run_id).where(AuditEvent.detail["attempt_id"].as_string() == attempt_id)
    )
    if submission is None:
        raise QueueError("ENGINE_NOT_FOUND", "Unknown native attempt")
    page = queue().attempt_events(
        project_dir(context.project.id) / run_id, submission.detail, cursor=cursor, limit=limit
    )
    return EngineEvents(**page)


@router.get("/runs/{run_id}/attempts/{attempt_id}/logs")
def engine_attempt_logs(
    run_id: RunId,
    attempt_id: RunId,
    context: ViewerProject,
    session: DbSession,
    level: Annotated[Literal["DEBUG", "INFO", "WARN", "ERROR", "CRITICAL"] | None, Query()] = None,
    stage: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    component: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    heartbeats: Annotated[bool, Query()] = False,
    cursor: Annotated[int, Query(ge=0, lt=2**63)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> EngineLogs:
    """Read filtered structured logs for one attempt, excluding private host paths."""
    submission = session.scalar(
        _submissions(context.project.id, run_id).where(AuditEvent.detail["attempt_id"].as_string() == attempt_id)
    )
    if submission is None:
        raise QueueError("ENGINE_NOT_FOUND", "Unknown native attempt")
    page = queue().attempt_logs(
        project_dir(context.project.id) / run_id,
        submission.detail,
        level=level,
        stage=stage,
        component=component,
        heartbeats=heartbeats,
        cursor=cursor,
        limit=limit,
    )
    return EngineLogs(**page)


@router.get("/runs/{run_id}/attempts/{attempt_id}/report")
def engine_attempt_report(
    run_id: RunId,
    attempt_id: RunId,
    context: ViewerProject,
    session: DbSession,
) -> EngineAttemptReport:
    """Summarise an attempt's event log into stage progression, severities, warnings and errors."""
    submission = session.scalar(
        _submissions(context.project.id, run_id).where(AuditEvent.detail["attempt_id"].as_string() == attempt_id)
    )
    if submission is None:
        raise QueueError("ENGINE_NOT_FOUND", "Unknown native attempt")
    summary = queue().attempt_report(project_dir(context.project.id) / run_id, submission.detail)
    return EngineAttemptReport(**summary)


class EngineProduct(BaseModel):
    name: str
    format: Literal[
        "npy", "obj", "tif", "json", "html", "dzi", "png", "npz", "afv", "zarr", "csv", "tsv", "bin", "wfrows"
    ]
    stage: str
    bytes: int
    sha256: str


class EngineProducts(BaseModel):
    attempt_id: RunId
    partial: bool
    items: list[EngineProduct]
    next_cursor: str | None


@router.get("/runs/{run_id}/products")
def list_engine_products(
    run_id: RunId,
    context: ViewerProject,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    cursor: Annotated[str | None, Query(max_length=256)] = None,
) -> EngineProducts:
    """List committed products by attempt. A partial publication does not establish convergence."""
    page = queue().list_products(project_dir(context.project.id) / run_id, cursor=cursor, limit=limit)
    return EngineProducts(**page)


@router.get("/runs/{run_id}/products/{name}")
def download_engine_product(run_id: RunId, name: str, context: ViewerProject) -> FileResponse:
    """Download a published native product. Range requests support bounded MCP reads."""
    folder = project_dir(context.project.id) / run_id
    stream, expected = queue().open_product(folder, name)
    return ProductResponse(
        stream,
        filename=name,
        media_type="application/octet-stream",
        headers={"Cache-Control": "private, no-store", "ETag": f'"{expected}"', "X-Studio-Mesh-Binding": expected},
    )


@router.get("/runs/{run_id}")
def get_engine_run(run_id: RunId, context: ViewerProject) -> dict:
    """Read native queue state and the verified completion for this project."""
    return queue().status(project_dir(context.project.id) / run_id)


@router.post("/runs/{run_id}", status_code=202)
def continue_engine_run(
    run_id: RunId,
    payload: ContinueEngine,
    context: OperatorProject,
    session: DbSession,
    idempotency_key: RequestKey = None,
) -> dict:
    """Resume or verify a workspace, or request a stop with expected_attempt_id."""
    return reopen(run_id, payload, context, session, idempotency_key)
