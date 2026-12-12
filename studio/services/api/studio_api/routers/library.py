"""Bookmarks: durable named views over resources, runs and artifacts."""

from __future__ import annotations

from fastapi import APIRouter, status
from sqlalchemy import select

from ..auth import CurrentPrincipal, DbSession
from ..errors import ApiError
from ..models import Artifact, Bookmark, Resource, Run
from ..schemas import BookmarkCreate
from .deps import OperatorProject, ViewerProject

router = APIRouter(tags=["library"])

TARGETS = {"resource": Resource, "run": Run, "artifact": Artifact}


@router.get("/projects/{project_id}/bookmarks")
def list_bookmarks(context: ViewerProject, session: DbSession) -> dict:
    rows = list(
        session.scalars(
            select(Bookmark).where(Bookmark.project_id == context.project.id).order_by(Bookmark.created_at.desc())
        )
    )
    return {
        "bookmarks": [
            {
                "id": row.id,
                "name": row.name,
                "target_type": row.target_type,
                "target_id": row.target_id,
                "view": row.view,
                "version": row.version,
                "created_by": row.created_by,
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ]
    }


@router.post("/projects/{project_id}/bookmarks", status_code=status.HTTP_201_CREATED)
def create_bookmark(
    payload: BookmarkCreate,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
) -> dict:
    model = TARGETS[payload.target_type]
    target = session.get(model, payload.target_id)
    if target is None or getattr(target, "project_id", None) != context.project.id:
        raise ApiError(404, "TARGET_NOT_FOUND", "bookmark target not found in this project")
    bookmark = Bookmark(
        project_id=context.project.id,
        name=payload.name,
        target_type=payload.target_type,
        target_id=payload.target_id,
        view=payload.view,
        created_by=principal.subject,
    )
    session.add(bookmark)
    session.flush()
    return {
        "id": bookmark.id,
        "name": bookmark.name,
        "target_type": bookmark.target_type,
        "target_id": bookmark.target_id,
        "view": bookmark.view,
        "created_at": bookmark.created_at.isoformat(),
    }


@router.delete("/projects/{project_id}/bookmarks/{bookmark_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_bookmark(bookmark_id: str, context: OperatorProject, session: DbSession) -> None:
    bookmark = session.get(Bookmark, bookmark_id)
    if bookmark is None or bookmark.project_id != context.project.id:
        raise ApiError(404, "BOOKMARK_NOT_FOUND", "bookmark not found")
    session.delete(bookmark)
