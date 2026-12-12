"""Project-scoped read-only imports beneath the configured dataset root."""

import os
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..audit import audit
from ..errors import ApiError
from ..models import ImportRoot
from ..settings import Settings, settings
from ..storage import secure_import_path


def authorization_root() -> Path | None:
    return settings().import_authorization_root


def _folder(requested: str) -> Path:
    lexical = Path(requested)
    if not lexical.is_absolute() or ".." in lexical.parts or "\x00" in requested:
        raise ApiError(422, "IMPORT_FOLDER_PATH", "Choose an absolute dataset folder without parent traversal")
    root = authorization_root()
    if root is None:
        raise ApiError(
            409,
            "IMPORT_FOLDER_DISABLED",
            "Folder authorization is off; the administrator sets STUDIO_IMPORT_AUTHORIZATION_ROOT to enable it",
        )
    boundary = root.absolute()
    if boundary.is_symlink() or lexical == boundary:
        raise ApiError(403, "IMPORT_FOLDER_BOUNDARY", "Authorize a dataset folder, not the entire disk")
    _, path = secure_import_path([boundary], requested)
    if path == boundary.resolve() or not path.is_dir() or not os.access(path, os.R_OK | os.X_OK):
        raise ApiError(422, "IMPORT_FOLDER_UNREADABLE", "Choose an existing folder readable by Studio")
    return path


def list_roots(session: Session, project_id: str) -> list[ImportRoot]:
    return list(
        session.scalars(select(ImportRoot).where(ImportRoot.project_id == project_id).order_by(ImportRoot.path))
    )


def root_dict(root: ImportRoot) -> dict:
    return {"id": root.id, "path": root.path, "read_only": True}


def authorize(session: Session, project_id: str, requested: str, actor: str, correlation_id: str) -> ImportRoot:
    path = _folder(requested)
    existing = session.scalar(
        select(ImportRoot).where(ImportRoot.project_id == project_id, ImportRoot.path == str(path))
    )
    if existing is not None:
        return existing
    root = ImportRoot(project_id=project_id, path=str(path), created_by=actor)
    try:
        with session.begin_nested():
            session.add(root)
            session.flush()
    except IntegrityError:
        existing = session.scalar(
            select(ImportRoot).where(ImportRoot.project_id == project_id, ImportRoot.path == str(path))
        )
        if existing is None:
            raise
        return existing
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="import_root.authorize",
        object_type="import_root",
        object_id=root.id,
        detail={"path": str(path), "read_only": True},
        correlation_id=correlation_id,
    )
    return root


def effective_import_roots(session: Session, project_id: str, config: Settings) -> list[Path]:
    roots = list(config.import_root_paths)
    for root in list_roots(session, project_id):
        try:
            roots.append(_folder(root.path))
        except (ApiError, OSError):
            # A replaced/unmounted grant never becomes authority for its new target.
            continue
    return roots
