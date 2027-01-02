"""Read-only mesh model discovery and source-bound display components."""

from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request

from ..auth import DbSession
from ..services import mesh_viewer
from .deps import ViewerProject, next_cursor, page_params

router = APIRouter(tags=["viewer"])


def authorized_run(session, project_id, run_id):
    return mesh_viewer.authorized_viewer_run(session, project_id, run_id)


@router.get("/projects/{project_id}/mesh-runs")
def list_mesh_runs(
    context: ViewerProject,
    session: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    cursor: str | None = None,
):
    """List legacy and native C++ runs available for read-only mesh inspection."""
    limit, offset = page_params(limit, cursor)
    runs, more = mesh_viewer.list_viewer_runs(session, context.project.id, limit, offset)
    return {"runs": runs, "next_cursor": next_cursor(offset + limit) if more else None}


@router.get("/projects/{project_id}/mesh-runs/{run_id}")
def get_mesh_run(run_id: str, context: ViewerProject, session: DbSession):
    """Fetch one authorized legacy or native C++ run summary for Mesh Viewer."""
    return mesh_viewer.get_viewer_run(session, context.project.id, run_id)


@router.get("/projects/{project_id}/runs/{run_id}/mesh-models")
def list_mesh_models(
    run_id: str,
    context: ViewerProject,
    session: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    cursor: str | None = None,
    mesh: str | None = None,
):
    limit, offset = page_params(limit, cursor)
    run = authorized_run(session, context.project.id, run_id)
    models, more = mesh_viewer.list_models(session, run, limit, offset, mesh)
    return {"models": models, "next_cursor": next_cursor(offset + limit) if more else None}


@router.get("/projects/{project_id}/runs/{run_id}/mesh-models/{model_id}")
def get_mesh_model(run_id: str, model_id: str, context: ViewerProject, session: DbSession):
    run = authorized_run(session, context.project.id, run_id)
    return mesh_viewer.public(mesh_viewer.resolve_model(session, run, model_id))


@router.get("/projects/{project_id}/runs/{run_id}/mesh-models/{model_id}/components/{part}")
def mesh_model_component(
    request: Request,
    run_id: str,
    model_id: str,
    part: Literal["geometry", "texture", "original"],
    context: ViewerProject,
    session: DbSession,
):
    run = authorized_run(session, context.project.id, run_id)
    return mesh_viewer.component(
        session,
        run,
        model_id,
        part,
        ranged="range" in request.headers,
        if_none_match=request.headers.get("if-none-match"),
    )
