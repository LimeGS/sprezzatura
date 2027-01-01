"""Resources, revisions, imports and resumable uploads."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Header, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from sqlalchemy import String, cast, func, or_, select

from ..audit import audit
from ..auth import CurrentPrincipal, DbSession
from ..errors import ApiError
from ..models import Resource, ResourceLocation, ResourceRevision, UploadSession
from ..schemas import ImportCreate, ImportRootCreate, ResourcePatch, UploadInit
from ..services import artifacts as artifacts_service
from ..services import resources as resources_service
from ..settings import settings
from ..storage import secure_join
from .deps import AdminProject, CorrelationId, OperatorProject, ViewerProject, include_paths, next_cursor, page_params

router = APIRouter(tags=["resources"])


@router.get("/projects/{project_id}/import-roots")
def import_roots(context: OperatorProject, session: DbSession) -> dict:
    from ..services import import_roots as service

    root = service.authorization_root()
    return {
        "authorization_root": str(root) if root is not None else None,
        "roots": [service.root_dict(root) for root in service.list_roots(session, context.project.id)],
    }


@router.post("/projects/{project_id}/import-roots", status_code=status.HTTP_201_CREATED)
def authorize_import_root(
    payload: ImportRootCreate,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: CorrelationId = None,
) -> dict:
    from ..services import import_roots as service

    return service.root_dict(
        service.authorize(session, context.project.id, payload.path, principal.subject, x_correlation_id or "")
    )


@router.post("/projects/{project_id}/imports", status_code=status.HTTP_202_ACCEPTED)
def create_import(
    payload: ImportCreate,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: CorrelationId = None,
) -> dict:
    job = resources_service.create_import_job(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        payload=payload,
        config=settings(),
        correlation_id=x_correlation_id or "",
    )
    return resources_service.import_job_dict(session, job, include_paths=include_paths(context.role))


@router.get("/projects/{project_id}/imports")
def list_imports(
    context: ViewerProject,
    session: DbSession,
    state: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    cursor: str | None = None,
) -> dict:
    limit, offset = page_params(limit, cursor)
    from ..models import ImportJob

    statement = select(ImportJob).where(ImportJob.project_id == context.project.id)
    if state:
        statement = statement.where(ImportJob.state == state)
    total = session.scalar(statement.with_only_columns(func.count(ImportJob.id)))
    jobs = list(
        session.scalars(statement.order_by(ImportJob.created_at.desc(), ImportJob.id).offset(offset).limit(limit + 1))
    )
    has_more = len(jobs) > limit
    jobs = jobs[:limit]
    show_paths = include_paths(context.role)
    return {
        "imports": [resources_service.import_job_dict(session, job, include_paths=show_paths) for job in jobs],
        "total": total or 0,
        "next_cursor": next_cursor(offset + limit) if has_more else None,
    }


@router.get("/projects/{project_id}/imports/{import_id}")
def get_import(import_id: str, context: ViewerProject, session: DbSession) -> dict:
    from ..models import ImportJob

    job = session.get(ImportJob, import_id)
    if job is None or job.project_id != context.project.id:
        raise ApiError(404, "IMPORT_NOT_FOUND", "import not found")
    return resources_service.import_job_dict(session, job, include_paths=include_paths(context.role))


@router.post("/projects/{project_id}/uploads", status_code=status.HTTP_201_CREATED)
def begin_upload(
    payload: UploadInit, context: OperatorProject, session: DbSession, principal: CurrentPrincipal
) -> dict:
    if payload.expected_bytes > settings().max_upload_bytes:
        raise ApiError(413, "UPLOAD_TOO_LARGE", "upload exceeds the upload budget")
    upload = resources_service.begin_upload(
        session, project_id=context.project.id, actor=principal.subject, payload=payload
    )
    return resources_service.upload_dict(upload)


@router.get("/projects/{project_id}/uploads/{upload_id}")
def get_upload(upload_id: str, context: ViewerProject, session: DbSession) -> dict:
    upload = session.get(UploadSession, upload_id)
    if upload is None or upload.project_id != context.project.id:
        raise ApiError(404, "UPLOAD_NOT_FOUND", "upload not found")
    return resources_service.upload_dict(upload)


@router.put("/projects/{project_id}/uploads/{upload_id}/chunks")
async def append_chunk(
    upload_id: str,
    request: Request,
    context: OperatorProject,
    session: DbSession,
    x_upload_offset: Annotated[int, Header(alias="X-Upload-Offset", ge=0)],
) -> dict:
    upload = session.get(UploadSession, upload_id)
    if upload is None or upload.project_id != context.project.id:
        raise ApiError(404, "UPLOAD_NOT_FOUND", "upload not found")
    limit = min(8 << 20, settings().max_upload_bytes, upload.expected_bytes)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise ApiError(413, "CHUNK_TOO_LARGE", "chunk exceeds the upload budget")
        body.extend(chunk)
    await run_in_threadpool(resources_service.append_upload, session, upload, x_upload_offset, body)
    return resources_service.upload_dict(upload)


@router.post("/projects/{project_id}/uploads/{upload_id}/complete")
def complete_upload(upload_id: str, context: OperatorProject, session: DbSession) -> dict:
    upload = session.get(UploadSession, upload_id)
    if upload is None or upload.project_id != context.project.id:
        raise ApiError(404, "UPLOAD_NOT_FOUND", "upload not found")
    resources_service.finish_upload(session, upload)
    return resources_service.upload_dict(upload)


@router.get("/projects/{project_id}/resources")
def list_resources(
    context: ViewerProject,
    session: DbSession,
    q: str | None = None,
    kind: str | None = None,
    state: str | None = None,
    tag: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    cursor: str | None = None,
) -> dict:
    limit, offset = page_params(limit, cursor)
    statement = select(Resource).where(Resource.project_id == context.project.id)
    if kind:
        statement = statement.where(Resource.kind == kind)
    if state:
        statement = statement.where(Resource.status == state)
    if q:
        pattern = f"%{q.lower()}%"
        statement = statement.where(
            or_(
                func.lower(Resource.name).like(pattern),
                func.lower(Resource.kind).like(pattern),
                func.lower(Resource.id).like(pattern),
                func.lower(cast(Resource.tags, String)).like(pattern),
            )
        )
    if tag is not None:
        expand = func.json_each if session.get_bind().dialect.name == "sqlite" else func.jsonb_array_elements_text
        values = expand(Resource.tags).table_valued("value")
        statement = statement.where(select(1).select_from(values).where(values.c.value == tag).exists())
    rows = list(
        session.scalars(statement.order_by(Resource.created_at.desc(), Resource.id).offset(offset).limit(limit + 1))
    )
    has_more = len(rows) > limit
    rows = rows[:limit]
    return {
        "resources": resources_service.resource_page(session, rows, include_paths=include_paths(context.role)),
        "next_cursor": next_cursor(offset + limit) if has_more else None,
    }


@router.get("/projects/{project_id}/resources/{resource_id}")
def get_resource(resource_id: str, context: ViewerProject, session: DbSession) -> dict:
    resource = session.get(Resource, resource_id)
    if resource is None or resource.project_id != context.project.id:
        raise ApiError(404, "RESOURCE_NOT_FOUND", "resource not found")
    payload = resources_service.resource_dict(session, resource, include_paths=include_paths(context.role))
    latest = session.scalar(
        select(ResourceRevision)
        .where(ResourceRevision.resource_id == resource.id)
        .order_by(ResourceRevision.revision_no.desc())
    )
    payload["latest_revision"] = resources_service.revision_dict(session, latest) if latest else None
    if not include_paths(context.role):
        for location in (payload.get("latest_revision") or {}).get("locations") or []:
            location.pop("path", None)
    revisions = list(
        session.scalars(
            select(ResourceRevision)
            .where(ResourceRevision.resource_id == resource.id)
            .order_by(ResourceRevision.revision_no)
        )
    )
    payload["revisions"] = [
        {
            "id": item.id,
            "revision_no": item.revision_no,
            "content_sha256": item.content_sha256,
            "bytes": item.bytes,
            "created_at": item.created_at.isoformat(),
        }
        for item in revisions
    ]
    return payload


@router.patch("/projects/{project_id}/resources/{resource_id}")
def patch_resource(
    resource_id: str,
    payload: ResourcePatch,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
) -> dict:
    resource = session.get(Resource, resource_id)
    if resource is None or resource.project_id != context.project.id:
        raise ApiError(404, "RESOURCE_NOT_FOUND", "resource not found")
    if payload.name is not None:
        resource.name = payload.name
    if payload.tags is not None:
        resource.tags = payload.tags
    audit(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        action="resource.patch",
        object_type="resource",
        object_id=resource.id,
        detail={"name": payload.name, "tags": payload.tags},
    )
    return resources_service.resource_dict(session, resource, include_paths=include_paths(context.role))


@router.delete("/projects/{project_id}/resources/{resource_id}", status_code=status.HTTP_202_ACCEPTED)
def archive_resource(resource_id: str, context: AdminProject, session: DbSession, principal: CurrentPrincipal) -> dict:
    resource = session.get(Resource, resource_id)
    if resource is None or resource.project_id != context.project.id:
        raise ApiError(404, "RESOURCE_NOT_FOUND", "resource not found")
    resource.status = "ARCHIVED"
    audit(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        action="resource.archive",
        object_type="resource",
        object_id=resource.id,
        detail={},
    )
    return resources_service.resource_dict(session, resource, include_paths=include_paths(context.role))


@router.get("/projects/{project_id}/revisions/{revision_id}")
def get_revision(revision_id: str, context: ViewerProject, session: DbSession) -> dict:
    revision = session.get(ResourceRevision, revision_id)
    if revision is None:
        raise ApiError(404, "REVISION_NOT_FOUND", "revision not found")
    resource = session.get(Resource, revision.resource_id)
    if resource is None or resource.project_id != context.project.id:
        raise ApiError(403, "FORBIDDEN", "revision is not part of this project")
    payload = resources_service.revision_dict(session, revision)
    if not include_paths(context.role):
        for location in payload["locations"]:
            location.pop("path", None)
    return payload


def _managed_revision_path(session, revision: ResourceRevision) -> Path:
    location = session.scalar(
        select(ResourceLocation).where(
            ResourceLocation.revision_id == revision.id,
            ResourceLocation.is_managed.is_(True),
        )
    )
    if location is None:
        raise ApiError(
            409,
            "PREVIEW_REQUIRES_COPY",
            "only managed revisions can be previewed; copy the input into managed storage first",
        )
    return Path(location.path)


@router.get("/projects/{project_id}/revisions/{revision_id}/array")
def revision_array(
    revision_id: str,
    context: ViewerProject,
    session: DbSession,
    level: str = "0",
) -> dict:
    revision = session.get(ResourceRevision, revision_id)
    if revision is None:
        raise ApiError(404, "REVISION_NOT_FOUND", "revision not found")
    resource = session.get(Resource, revision.resource_id)
    if resource is None or resource.project_id != context.project.id:
        raise ApiError(403, "FORBIDDEN", "revision is not part of this project")
    return artifacts_service.array_info(_managed_revision_path(session, revision), level=level)


@router.get("/projects/{project_id}/revisions/{revision_id}/tiles")
def revision_tile(
    revision_id: str,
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
    revision = session.get(ResourceRevision, revision_id)
    if revision is None:
        raise ApiError(404, "REVISION_NOT_FOUND", "revision not found")
    resource = session.get(Resource, revision.resource_id)
    if resource is None or resource.project_id != context.project.id:
        raise ApiError(403, "FORBIDDEN", "revision is not part of this project")
    path = _managed_revision_path(session, revision)
    if not path.is_dir():
        raise ApiError(422, "NOT_A_ZARR_STORE", "tile previews require a Zarr directory revision")
    payload = artifacts_service.preview_tile(
        path, level=level, plane=plane, index=index, window=(y0, y1, x0, x1), vmin=vmin, vmax=vmax
    )
    return Response(
        content=payload,
        media_type="image/png",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=30"},
    )


@router.post("/projects/{project_id}/revisions/{revision_id}/verify")
def verify_revision(
    revision_id: str,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: CorrelationId = None,
) -> dict:
    revision = session.get(ResourceRevision, revision_id)
    if revision is None:
        raise ApiError(404, "REVISION_NOT_FOUND", "revision not found")
    resource = session.get(Resource, revision.resource_id)
    if resource is None or resource.project_id != context.project.id:
        raise ApiError(403, "FORBIDDEN", "revision is not part of this project")
    record = resources_service.verify_revision(session, revision, principal.subject, x_correlation_id or "")
    return {
        "id": record.id,
        "status": record.status,
        "method": record.method,
        "raw": record.raw,
        "created_at": record.created_at.isoformat(),
    }


@router.get("/projects/{project_id}/revisions/{revision_id}/lineage")
def revision_lineage(revision_id: str, context: ViewerProject, session: DbSession) -> dict:
    revision = session.get(ResourceRevision, revision_id)
    if revision is None:
        raise ApiError(404, "REVISION_NOT_FOUND", "revision not found")
    resource = session.get(Resource, revision.resource_id)
    if resource is None or resource.project_id != context.project.id:
        raise ApiError(403, "FORBIDDEN", "revision is not part of this project")
    return resources_service.lineage(session, context.project.id, revision_id)


VIEWER_DIRS = ("meshes", "flat", "renders", "surfaces")
VIEWER_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
VIEWER_MESH_SUFFIXES = {".obj"}
VIEWER_MAX_FILES = 300


def _viewer_files(root: Path, suffixes: set[str], limit: int) -> tuple[list[dict], bool]:
    found: list[dict] = []
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if path.is_symlink() or not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            if len(found) >= limit:
                return found, True
            found.append({"path": path.name, "bytes": path.stat().st_size})
    for directory in VIEWER_DIRS:
        base = root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_symlink() or not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            if len(found) >= limit:
                return found, True
            found.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size})
    return found, False


@router.get("/projects/{project_id}/runs/{run_id}/outputs")
def run_outputs(run_id: str, context: ViewerProject, session: DbSession) -> dict:
    from ..models import Run

    run = session.get(Run, run_id)
    if run is None or run.project_id != context.project.id:
        raise ApiError(404, "RUN_NOT_FOUND", "run not found")
    from ..services.paths import mesh_output_path

    root = mesh_output_path(run)
    sheets, sheets_truncated = _viewer_files(root, VIEWER_IMAGE_SUFFIXES, VIEWER_MAX_FILES)
    meshes, meshes_truncated = _viewer_files(root, VIEWER_MESH_SUFFIXES, VIEWER_MAX_FILES)
    return {
        "run_id": run.id,
        "output_root": str(root) if include_paths(context.role) else f"workspaces/{run.id}/cli-output",
        "exists": root.exists(),
        "sheets": sheets,
        "meshes": meshes,
        "truncated": sheets_truncated or meshes_truncated,
    }


@router.get("/projects/{project_id}/runs/{run_id}/outputs/file")
def run_output_file(
    run_id: str,
    context: ViewerProject,
    session: DbSession,
    path: Annotated[str, Query(min_length=1, max_length=400)],
) -> FileResponse:
    from ..models import Run

    run = session.get(Run, run_id)
    if run is None or run.project_id != context.project.id:
        raise ApiError(404, "RUN_NOT_FOUND", "run not found")
    from ..services.paths import mesh_output_path

    target = secure_join(mesh_output_path(run), path, must_exist=True)
    if target.is_symlink() or not target.is_file():
        raise ApiError(404, "NOT_FOUND", "output file not found")
    suffix = target.suffix.lower()
    if suffix == ".obj":
        media_type = "text/plain; charset=utf-8"
    elif suffix in VIEWER_IMAGE_SUFFIXES:
        media_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
    else:
        raise ApiError(415, "NOT_VIEWABLE", "only images and OBJ meshes can be viewed")
    return FileResponse(
        target,
        media_type=media_type,
        filename=target.name,
        headers={"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'"},
    )
