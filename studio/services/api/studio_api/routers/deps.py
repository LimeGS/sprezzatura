"""Shared router dependencies and pagination."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, Path

from ..auth import CurrentPrincipal, DbSession, Principal, require_project
from ..errors import ApiError
from ..models import Artifact, Project, Resource, ResourceRevision, Run


@dataclass(frozen=True)
class ProjectContext:
    project: Project
    role: str
    principal: Principal


@dataclass(frozen=True)
class RevisionContext:
    project: Project
    role: str
    principal: Principal
    resource: Resource
    revision: ResourceRevision


@dataclass(frozen=True)
class ArtifactContext:
    project: Project
    role: str
    principal: Principal
    artifact: Artifact


@dataclass(frozen=True)
class RunArtifactContext:
    project: Project
    role: str
    principal: Principal
    artifact: Artifact
    run: Run


def require_studio_admin(principal: CurrentPrincipal) -> Principal:
    if not principal.is_admin:
        raise ApiError(403, "FORBIDDEN", "studio admin role required")
    return principal


def project_dependency(minimum: str = "viewer"):
    def dependency(
        project_id: Annotated[str, Path(min_length=1)],
        session: DbSession,
        principal: CurrentPrincipal,
    ) -> ProjectContext:
        project, role = require_project(session, principal, project_id, minimum)
        return ProjectContext(project=project, role=role, principal=principal)

    return dependency


StudioAdmin = Annotated[Principal, Depends(require_studio_admin)]
ViewerProject = Annotated[ProjectContext, Depends(project_dependency("viewer"))]
OperatorProject = Annotated[ProjectContext, Depends(project_dependency("operator"))]
AdminProject = Annotated[ProjectContext, Depends(project_dependency("admin"))]


def revision_dependency(minimum: str = "viewer"):
    def dependency(
        project_id: Annotated[str, Path(min_length=1)],
        revision_id: str,
        session: DbSession,
        principal: CurrentPrincipal,
    ) -> RevisionContext:
        project, role = require_project(session, principal, project_id, minimum)
        revision = session.get(ResourceRevision, revision_id)
        if revision is None:
            raise ApiError(404, "REVISION_NOT_FOUND", "revision not found")
        resource = session.get(Resource, revision.resource_id)
        if resource is None or resource.project_id != project.id:
            raise ApiError(403, "FORBIDDEN", "revision is not part of this project")
        return RevisionContext(
            project=project,
            role=role,
            principal=principal,
            resource=resource,
            revision=revision,
        )

    return dependency


ViewerRevision = Annotated[RevisionContext, Depends(revision_dependency("viewer"))]
OperatorRevision = Annotated[RevisionContext, Depends(revision_dependency("operator"))]


def viewer_artifact(
    artifact_id: str,
    context: ViewerProject,
    session: DbSession,
) -> ArtifactContext:
    artifact = session.get(Artifact, artifact_id)
    if artifact is None or artifact.project_id != context.project.id:
        raise ApiError(404, "ARTIFACT_NOT_FOUND", "artifact not found")
    return ArtifactContext(
        project=context.project,
        role=context.role,
        principal=context.principal,
        artifact=artifact,
    )


ViewerArtifact = Annotated[ArtifactContext, Depends(viewer_artifact)]


def viewer_run_artifact(
    context: ViewerArtifact,
    session: DbSession,
) -> RunArtifactContext:
    run = session.get(Run, context.artifact.run_id) if context.artifact.run_id else None
    if run is None:
        raise ApiError(409, "ARTIFACT_NO_RUN", "artifact is not attached to a run")
    return RunArtifactContext(
        project=context.project,
        role=context.role,
        principal=context.principal,
        artifact=context.artifact,
        run=run,
    )


ViewerRunArtifact = Annotated[RunArtifactContext, Depends(viewer_run_artifact)]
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
