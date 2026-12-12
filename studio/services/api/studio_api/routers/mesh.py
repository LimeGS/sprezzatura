"""Mesh input catalog, metadata-only stream registration and the standalone flattener."""

from typing import Literal

from fastapi import APIRouter, Header, Query, status
from pydantic import BaseModel, ConfigDict, Field
from studio_contracts.digests import digest

from ..auth import CurrentPrincipal, DbSession
from ..services import flattening, idempotency, mesh_extraction
from ..settings import settings
from .deps import OperatorProject, ViewerProject, next_cursor, page_params

router = APIRouter(tags=["mesh"])


class MeshFlattenCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str = Field(min_length=1, max_length=200)
    # native: the CLI's default sheet route (render-ct); slim/lscm: experimental matrix lane.
    solver: Literal["native", "slim", "lscm"] = "native"
    scope: Literal["sheet", "patches"] = "sheet"


class MeshGeometryDeclare(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str = Field(min_length=1, max_length=400)
    geometry: dict


class MeshStreamCreate(BaseModel):
    url: str = Field(min_length=1, max_length=2048)
    name: str | None = Field(default=None, max_length=300)


@router.get("/projects/{project_id}/mesh-sources")
def list_mesh_sources(
    context: ViewerProject, session: DbSession, limit: int = Query(default=50, ge=1, le=100), cursor: str | None = None
):
    limit, offset = page_params(limit, cursor)
    values, more = mesh_extraction.sources(session, context.project.id, limit, offset)
    return {"sources": values, "next_cursor": next_cursor(offset + limit) if more else None}


@router.get("/projects/{project_id}/mesh-field-range")
def mesh_field_range(context: ViewerProject, session: DbSession, source_id: str = Query(min_length=1, max_length=400)):
    return mesh_extraction.field_range(session, context.project.id, source_id)


@router.post("/projects/{project_id}/mesh-streams", status_code=201)
def register_mesh_stream(payload: MeshStreamCreate, context: OperatorProject, session: DbSession):
    return mesh_extraction.register_stream(
        session, context.project.id, context.principal.subject, payload.url, payload.name
    )


@router.put("/projects/{project_id}/mesh-sources/geometry")
def declare_mesh_geometry(payload: MeshGeometryDeclare, context: OperatorProject, session: DbSession):
    """Save the geometry of a bare .npy field once; later extractions prefill it."""
    return mesh_extraction.declare_geometry(
        session, context.project.id, context.principal.subject, payload.source_id, payload.geometry
    )


@router.post("/projects/{project_id}/mesh-flatten", status_code=status.HTTP_202_ACCEPTED)
def flatten_mesh(
    payload: MeshFlattenCreate,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    x_correlation_id: str | None = Header(default=None),
):
    """Flatten the meshes of a finished extraction run as a separate export run."""
    from .execution import _run_payload

    record = idempotency.begin(
        session, f"mesh.flatten:{context.project.id}", idempotency_key, digest(payload.model_dump())
    )
    if record is not None and record.response:
        return record.response
    run = flattening.flatten_mesh_run(
        session,
        context.project.id,
        payload.run_id,
        payload.model_dump(include={"solver", "scope"}),
        actor=principal.subject,
        settings=settings(),
        correlation_id=x_correlation_id or "",
    )
    response = _run_payload(session, run, context.role)
    idempotency.store(session, record, response_code=202, response=response, resource_type="run", resource_id=run.id)
    return response
