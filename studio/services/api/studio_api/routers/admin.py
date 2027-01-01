"""Administration: runtime profiles, workers, model tools, archives, audit."""

from __future__ import annotations

import fcntl
import os
from typing import Annotated

from fastapi import APIRouter, Query, status
from sqlalchemy import select

from ..auth import CurrentPrincipal, DbSession
from ..errors import ApiError
from ..models import Archive, ModelTool, RestoreJob, RuntimeProfile, Worker
from ..schemas import ArchiveCreate, ModelToolCreate, RestoreCreate, RuntimeProfileCreate
from ..services import admin as admin_service
from ..settings import settings
from .deps import AdminProject, CorrelationId, ViewerProject, include_paths

router = APIRouter(tags=["admin"])


@router.get("/admin/runtimes")
def list_runtimes(session: DbSession, principal: CurrentPrincipal) -> dict:
    if not principal.is_admin:
        raise ApiError(403, "FORBIDDEN", "studio admin role required")
    rows = list(session.scalars(select(RuntimeProfile).order_by(RuntimeProfile.name)))
    return {"runtimes": [admin_service.runtime_dict(row) for row in rows]}


@router.post("/admin/runtimes", status_code=status.HTTP_201_CREATED)
def create_runtime(
    payload: RuntimeProfileCreate,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: CorrelationId = None,
) -> dict:
    if not principal.is_admin:
        raise ApiError(403, "FORBIDDEN", "studio admin role required")
    profile = admin_service.create_runtime_profile(
        session, actor=principal.subject, payload=payload, correlation_id=x_correlation_id or ""
    )
    return admin_service.runtime_dict(profile)


def native_worker_status(queue):
    """The C++ process holds an exclusive lease on the queue for its lifetime."""
    try:
        fd = os.open(queue, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return "OFFLINE"
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return "OFFLINE"
    except BlockingIOError:
        return "DRAINING" if (queue / "STOP").exists() else "ONLINE"
    finally:
        os.close(fd)


@router.get("/admin/workers")
def list_workers(session: DbSession, principal: CurrentPrincipal) -> dict:
    if not principal.is_admin:
        raise ApiError(403, "FORBIDDEN", "studio admin role required")
    rows = list(session.scalars(select(Worker).order_by(Worker.name)))
    workers = [admin_service.worker_dict(row) for row in rows]
    config = settings()
    if config.engine_sha256:
        workers.append(
            dict(
                id="native",
                name="Sprezzatura C++",
                status=native_worker_status(config.data_root / "engine/pending"),
                hostname=None,
                capabilities={"engine_sha256": config.engine_sha256},
                last_heartbeat=None,
                started_at=None,
            )
        )
    return {"workers": workers}


@router.get("/admin/model-tools")
def list_model_tools(session: DbSession, principal: CurrentPrincipal) -> dict:
    if not principal.is_admin:
        raise ApiError(403, "FORBIDDEN", "studio admin role required")
    rows = list(session.scalars(select(ModelTool).order_by(ModelTool.name, ModelTool.version)))
    return {"model_tools": [admin_service.model_tool_dict(row) for row in rows]}


@router.post("/admin/model-tools", status_code=status.HTTP_201_CREATED)
def create_model_tool(
    payload: ModelToolCreate,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: CorrelationId = None,
) -> dict:
    if not principal.is_admin:
        raise ApiError(403, "FORBIDDEN", "studio admin role required")
    tool = admin_service.create_model_tool(
        session, actor=principal.subject, payload=payload, correlation_id=x_correlation_id or ""
    )
    return admin_service.model_tool_dict(tool)


@router.get("/admin/audit")
def audit_events(
    session: DbSession,
    principal: CurrentPrincipal,
    project_id: str | None = None,
    after_id: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> dict:
    if not principal.is_admin:
        raise ApiError(403, "FORBIDDEN", "studio admin role required")
    return {"events": admin_service.audit_events(session, project_id=project_id, after_id=after_id, limit=limit)}


@router.get("/projects/{project_id}/archives")
def list_archives(context: ViewerProject, session: DbSession) -> dict:
    from ..services.job_progress import read_progress

    rows = list(
        session.scalars(
            select(Archive).where(Archive.project_id == context.project.id).order_by(Archive.created_at.desc())
        )
    )
    show_paths = include_paths(context.role)
    return {
        "archives": [
            {
                "id": row.id,
                **({"path": row.path} if show_paths else {}),
                "sha256": row.sha256,
                "bytes": row.bytes,
                "progress": read_progress(row.project_id, "archives", row.id),
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ]
    }


@router.post("/projects/{project_id}/archives", status_code=status.HTTP_201_CREATED)
def create_archive(
    payload: ArchiveCreate,
    context: AdminProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: CorrelationId = None,
) -> dict:
    from ..services.job_progress import read_progress

    archive = admin_service.create_archive(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        payload=payload,
        config=settings(),
        correlation_id=x_correlation_id or "",
    )
    return {
        "id": archive.id,
        "path": archive.path,
        "sha256": archive.sha256,
        "bytes": archive.bytes,
        "progress": read_progress(archive.project_id, "archives", archive.id),
        "created_at": archive.created_at.isoformat(),
    }


@router.post("/projects/{project_id}/archives/{archive_id}/restore", status_code=status.HTTP_202_ACCEPTED)
def create_restore(
    archive_id: str,
    payload: RestoreCreate,
    context: AdminProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: CorrelationId = None,
) -> dict:
    archive = session.get(Archive, archive_id)
    if archive is None or archive.project_id != context.project.id:
        raise ApiError(404, "ARCHIVE_NOT_FOUND", "archive not found")
    job = admin_service.create_restore_job(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        archive=archive,
        payload=payload,
        correlation_id=x_correlation_id or "",
    )
    return admin_service.restore_dict(job)


@router.get("/projects/{project_id}/restores")
def list_restores(context: ViewerProject, session: DbSession) -> dict:
    rows = list(
        session.scalars(
            select(RestoreJob).where(RestoreJob.project_id == context.project.id).order_by(RestoreJob.created_at.desc())
        )
    )
    return {"restores": [admin_service.restore_dict(row) for row in rows]}


@router.get("/projects/{project_id}/restores/{restore_id}")
def get_restore(restore_id: str, context: ViewerProject, session: DbSession) -> dict:
    job = session.get(RestoreJob, restore_id)
    if job is None or job.project_id != context.project.id:
        raise ApiError(404, "RESTORE_NOT_FOUND", "restore job not found")
    return admin_service.restore_dict(job)
