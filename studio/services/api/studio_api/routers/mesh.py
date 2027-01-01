"""Mesh input catalog, metadata-only stream registration and native C++ flattening."""

from typing import Annotated, Literal

from fastapi import APIRouter, Query, status
from pydantic import Field

from ..auth import DbSession
from ..schemas import BaseModel
from ..services import flattening as flattening_service
from ..services import mesh_extraction
from .deps import OperatorProject, OptionalIdempotencyKey, ViewerProject, next_cursor, page_params

router = APIRouter(tags=["mesh"])


class MeshFlattenCreate(BaseModel):
    run_id: str | None = Field(default=None, min_length=32, max_length=32)
    product: str | None = Field(default=None, min_length=1, max_length=256)
    mesh_revision_id: str | None = Field(default=None, min_length=1, max_length=200)
    ct_revision_id: str | None = Field(default=None, min_length=1, max_length=200)
    flattening: Literal["cuda-slim", "fibre-slim", "slim", "lscm"] = "slim"
    pitch_um: float = Field(default=flattening_service.PITCH_UM, gt=0)
    offsets_um: list[float] | None = Field(default=None, max_length=1024)
    frame: str = Field(default="native/mesh", min_length=1, max_length=300)


class MeshGeometryDeclare(BaseModel):
    source_id: str = Field(min_length=1, max_length=400)
    geometry: dict


class MeshStreamCreate(BaseModel):
    url: str = Field(min_length=1, max_length=2048)
    name: str | None = Field(default=None, max_length=300)


@router.get("/projects/{project_id}/mesh-sources")
def list_mesh_sources(
    context: ViewerProject,
    session: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    cursor: str | None = None,
):
    limit, offset = page_params(limit, cursor)
    values, more = mesh_extraction.sources(session, context.project.id, limit, offset)
    return {"sources": values, "next_cursor": next_cursor(offset + limit) if more else None}


@router.get("/projects/{project_id}/mesh-field-range")
def mesh_field_range(
    context: ViewerProject, session: DbSession, source_id: Annotated[str, Query(min_length=1, max_length=400)]
):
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
    idempotency_key: OptionalIdempotencyKey = None,
):
    """Flatten a native C++ engine mesh product or registered .obj asset via sprezzatura."""
    return flattening_service.flatten_mesh_native(session, context, payload, idempotency_key=idempotency_key)
