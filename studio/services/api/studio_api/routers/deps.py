"""Shared router dependencies and pagination."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, Path

from ..auth import CurrentPrincipal, DbSession, require_project
from ..models import Project


@dataclass(frozen=True)
class ProjectContext:
    project: Project
    role: str
    principal: object


def project_dependency(minimum: str = "viewer"):
    def dependency(
        project_id: Annotated[str, Path(min_length=1)],
        session: DbSession,
        principal: CurrentPrincipal,
    ) -> ProjectContext:
        project, role = require_project(session, principal, project_id, minimum)
        return ProjectContext(project=project, role=role, principal=principal)

    return dependency


ViewerProject = Annotated[ProjectContext, Depends(project_dependency("viewer"))]
OperatorProject = Annotated[ProjectContext, Depends(project_dependency("operator"))]
AdminProject = Annotated[ProjectContext, Depends(project_dependency("admin"))]
CorrelationId = Annotated[str | None, Header()]
OptionalIdempotencyKey = Annotated[str | None, Header(alias="Idempotency-Key")]


def include_paths(role: str) -> bool:
    return role == "admin"


def page_params(limit: int = 50, cursor: str | None = None) -> tuple[int, int]:
    limit = max(1, min(int(limit), 200))
    offset = 0
    if cursor:
        try:
            offset = int(base64.urlsafe_b64decode(cursor.encode()).decode())
        except (ValueError, UnicodeDecodeError):
            offset = 0
    return limit, max(offset, 0)


def next_cursor(offset: int) -> str:
    return base64.urlsafe_b64encode(str(offset).encode()).decode()
