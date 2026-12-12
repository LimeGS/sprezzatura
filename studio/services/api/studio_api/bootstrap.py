"""First-run bootstrap for local development and single-node installs."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import Membership, Project
from .settings import Settings


def seed_default_project(session: Session, config: Settings) -> Project | None:
    if config.env != "dev":
        return None
    existing = session.scalar(select(Project).where(Project.slug == "default"))
    if existing is not None:
        return existing
    project = Project(
        slug="default",
        name="Default project",
        description="Local development project created at first start.",
        created_by=config.dev_user,
    )
    session.add(project)
    session.flush()
    session.add(Membership(project_id=project.id, subject=config.dev_user, role="admin"))
    session.flush()
    return project
