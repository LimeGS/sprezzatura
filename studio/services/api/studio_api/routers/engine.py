"""Publish project-owned inputs to the private Sprezzatura C++ queue."""

from __future__ import annotations

import os
import re
from typing import Annotated, Literal

from fastapi import APIRouter, Header, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from sprezzatura.worker import Operation, QueueError
from sqlalchemy import select

from ..auth import DbSession
from ..models import AuditEvent
from ..services.engine import project_dir, queue, reopen, start
from .deps import OperatorProject, ViewerProject

router = APIRouter(prefix="/projects/{project_id}/engine", tags=["engine"])
RequestKey = Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=200)]
RunId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Iterations = Annotated[int, Field(strict=True, ge=0, le=1_000_000)]
Stage = Literal["prepare", "field", "mesh", "flatten", "render"]


class StartEngine(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: Operation = "run"
    recipe: dict[str, JsonValue]
    inputs: dict[str, str] = Field(min_length=1, max_length=256)
    source: dict[str, JsonValue] | None = None
    iterations: Iterations | None = None
    until: Stage | None = None


class ContinueEngine(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["resume", "verify"]
    iterations: Iterations | None = None
    until: Stage | None = None
    chunk: Annotated[int, Field(strict=True, ge=1, le=65536)] | None = None


@router.post("/runs", status_code=202)
def start_engine_run(
    payload: StartEngine, context: OperatorProject, session: DbSession, idempotency_key: RequestKey = None
) -> dict:
    """Queue a native recipe. Bind local data filenames to registered project revision IDs."""
    return start(payload, context, session, idempotency_key)


@router.get("/runs")
def list_engine_runs(
    context: ViewerProject, session: DbSession, limit: int = Query(25, ge=1, le=100), cursor: RunId | None = None
) -> dict:
    """List project jobs by run ID. Supply next_cursor to read another page."""
    folder = project_dir(context.project.id)
    query = (
        select(AuditEvent.object_id)
        .where(
            AuditEvent.project_id == context.project.id,
            AuditEvent.action == "engine.submit",
            AuditEvent.object_type == "engine_run",
        )
        .distinct()
        .order_by(AuditEvent.object_id)
    )
    ids = []
    while len(ids) <= limit:
        page = query.where(AuditEvent.object_id > cursor) if cursor else query
        batch = session.scalars(page.limit(limit + 1)).all()
        ids.extend(
            key for key in batch if re.fullmatch("[0-9a-f]{32}", key) and (folder / key / "current.json").is_file()
        )
        if len(batch) <= limit:
            break
        cursor = batch[-1]
    items = []
    for run_id in ids[:limit]:
        try:
            run = queue().status(folder / run_id)
            items.append({key: run[key] for key in ("run_id", "operation", "command", "status", "attempt_id")})
        except QueueError as error:
            if error.code != "ENGINE_RECEIPT":
                raise
            items.append({"run_id": run_id, "status": "INVALID_RECEIPT"})
    return {"runs": items, "next_cursor": ids[limit - 1] if len(ids) > limit else None}


class ProductResponse(FileResponse):
    """Keep the verified file open across range handling and disconnects."""

    def __init__(self, stream, **kwargs):
        self.stream = stream
        super().__init__(f"/dev/fd/{stream.fileno()}", stat_result=os.fstat(stream.fileno()), **kwargs)

    async def __call__(self, scope, receive, send):
        with self.stream:
            await super().__call__(scope, receive, send)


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
    """Resume or verify using the last signed-off workspace digest."""
    return reopen(run_id, payload, context, session, idempotency_key)
