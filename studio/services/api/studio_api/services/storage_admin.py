"""Storage administration: roots, reservations, pins and retention."""

from __future__ import annotations

import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..audit import audit, emit
from ..db import ensure_utc
from ..errors import ApiError
from ..models import Pin, Resource, ResourceRevision, Run, StorageReservation, StorageRoot
from ..schemas import MAX_RESERVATION_BYTES
from ..settings import Settings
from ..storage import usage
from .paths import cache_root, managed_root, published_root, run_output_path


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def roots_payload(session: Session, project_id: str) -> list[dict]:
    rows = []
    for root in session.scalars(select(StorageRoot).order_by(StorageRoot.name)):
        info = usage(Path(root.path))
        reserved = session.scalar(
            select(func.coalesce(func.sum(StorageReservation.bytes), 0)).where(
                StorageReservation.project_id == project_id, StorageReservation.state == "HELD"
            )
        )
        rows.append(
            {
                "id": root.id,
                "name": root.name,
                "path": root.path,
                "kind": root.kind,
                "managed": root.managed,
                "read_only": root.read_only,
                "total_bytes": info["total_bytes"],
                "used_bytes": info["used_bytes"],
                "free_bytes": info["free_bytes"],
                "reserved_bytes": int(reserved or 0),
            }
        )
    return rows


def project_usage(session: Session, project_id: str) -> dict:
    runs = list(session.scalars(select(Run).where(Run.project_id == project_id)))
    published = published_root(project_id)
    published_bytes = (
        sum(path.stat().st_size for path in published.rglob("*") if path.is_file() and not path.is_symlink())
        if published.exists()
        else 0
    )
    reserved = session.scalar(
        select(func.coalesce(func.sum(StorageReservation.bytes), 0)).where(
            StorageReservation.project_id == project_id, StorageReservation.state == "HELD"
        )
    )
    pinned = session.scalar(select(func.count(Pin.id)).where(Pin.project_id == project_id))
    return {
        "run_count": len(runs),
        "workspace_bytes": sum(_tree_bytes(run_output_path(run.id)) for run in runs),
        "published_bytes": published_bytes,
        "reserved_bytes": int(reserved or 0),
        "pin_count": int(pinned or 0),
    }


def _tree_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    total = 0
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [name for name in dirnames if not (Path(directory) / name).is_symlink()]
        for name in filenames:
            path = Path(directory) / name
            if path.is_symlink():
                continue
            total += path.stat().st_size
    return total


def reserve(session: Session, *, project_id: str, actor: str, payload, correlation_id: str) -> StorageReservation:
    if payload.run_id:
        run = session.get(Run, payload.run_id)
        if run is None or run.project_id != project_id:
            raise ApiError(404, "RUN_NOT_FOUND", "run not found")
    if payload.bytes > MAX_RESERVATION_BYTES:
        raise ApiError(422, "RESERVATION_TOO_LARGE", f"a reservation may not exceed {MAX_RESERVATION_BYTES} bytes")
    record = StorageReservation(
        project_id=project_id,
        run_id=payload.run_id,
        bytes=payload.bytes,
        state="HELD",
        expires_at=_utcnow() + timedelta(seconds=payload.ttl_seconds),
    )
    session.add(record)
    session.flush()  # assign the id before the audit row references it
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="storage.reserve",
        object_type="reservation",
        object_id=record.id,
        detail={"bytes": payload.bytes},
        correlation_id=correlation_id,
    )
    return record


def release(
    session: Session, *, project_id: str, reservation_id: str, actor: str, correlation_id: str
) -> StorageReservation:
    record = session.get(StorageReservation, reservation_id)
    if record is None or record.project_id != project_id:
        raise ApiError(404, "RESERVATION_NOT_FOUND", "reservation not found")
    if record.state == "HELD":
        record.state = "RELEASED"
        record.released_at = _utcnow()
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="storage.release",
        object_type="reservation",
        object_id=record.id,
        correlation_id=correlation_id,
    )
    return record


def create_pin(session: Session, *, project_id: str, actor: str, payload, correlation_id: str) -> Pin:
    revision = session.get(ResourceRevision, payload.revision_id)
    if revision is None:
        raise ApiError(404, "REVISION_NOT_FOUND", "revision not found")
    resource = session.get(Resource, revision.resource_id)
    if resource is None or resource.project_id != project_id:
        raise ApiError(403, "FORBIDDEN", "revision is not part of this project")
    existing = session.scalar(select(Pin).where(Pin.revision_id == revision.id, Pin.project_id == project_id))
    if existing is not None:
        return existing
    pin = Pin(
        revision_id=revision.id,
        project_id=project_id,
        reason=payload.reason,
        created_by=actor,
    )
    session.add(pin)
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="pin.create",
        object_type="revision",
        object_id=revision.id,
        correlation_id=correlation_id,
    )
    session.flush()  # the response reads the generated id and created_at
    return pin


def delete_pin(session: Session, *, project_id: str, pin_id: str, actor: str, correlation_id: str) -> None:
    pin = session.get(Pin, pin_id)
    if pin is None or pin.project_id != project_id:
        raise ApiError(404, "PIN_NOT_FOUND", "pin not found")
    session.delete(pin)
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="pin.delete",
        object_type="revision",
        object_id=pin.revision_id,
        correlation_id=correlation_id,
    )


def _pinned_revisions(session: Session, project_id: str) -> set[str]:
    return set(session.scalars(select(Pin.revision_id).where(Pin.project_id == project_id)))


def _run_bundle_revisions(session: Session, run_id: str) -> set[str]:
    revisions = session.scalars(
        select(ResourceRevision)
        .join(Resource, Resource.id == ResourceRevision.resource_id)
        .where(Resource.kind == "run_bundle")
    )
    matched = set()
    for revision in revisions:
        if (revision.scientific_meta or {}).get("run_id") == run_id:
            matched.add(revision.id)
    return matched


def retention_preview(
    session: Session,
    *,
    project_id: str,
    grace_days: int,
    include_cache: bool = False,
    allow_global_cache: bool = False,
) -> dict:
    cutoff = _utcnow() - timedelta(days=grace_days)
    pinned = _pinned_revisions(session, project_id)
    candidates: list[dict] = []
    protected: list[dict] = []
    runs = list(session.scalars(select(Run).where(Run.project_id == project_id)))
    active = [
        run
        for run in runs
        if run.state in {"QUEUED", "DISPATCHED", "RUNNING", "STOP_REQUESTED", "RECONCILIATION_REQUIRED"}
    ]
    active_ids = {run.id for run in active}
    for run in runs:
        if run.id in active_ids:
            protected.append({"kind": "workspace", "run_id": run.id, "reason": "active run"})
            continue
        if run.updated_at and ensure_utc(run.updated_at) > cutoff:
            protected.append({"kind": "workspace", "run_id": run.id, "reason": "inside the retention grace window"})
            continue
        if _run_bundle_revisions(session, run.id) & pinned:
            protected.append({"kind": "workspace", "run_id": run.id, "reason": "a published revision is pinned"})
            continue
        size = _tree_bytes(run_output_path(run.id))
        if size == 0:
            continue
        candidates.append(
            {
                "kind": "workspace",
                "run_id": run.id,
                "path": str(run_output_path(run.id)),
                "bytes": size,
                "state": run.state,
                "reason": "terminal run past the grace window",
            }
        )
    if include_cache and allow_global_cache:
        cache = cache_root()
        cache_bytes = _tree_bytes(cache)
        if cache_bytes:
            candidates.append(
                {"kind": "cache", "path": str(cache), "bytes": cache_bytes, "reason": "rebuildable cache"}
            )
    return {
        "dry_run": True,
        "grace_days": grace_days,
        "candidates": candidates,
        "protected": protected,
        "candidate_bytes": sum(item["bytes"] for item in candidates),
        "active_runs": sorted(active_ids),
    }


def apply_retention(
    session: Session,
    *,
    project_id: str,
    actor: str,
    grace_days: int,
    include_cache: bool,
    correlation_id: str,
    allow_global_cache: bool = False,
) -> dict:
    if include_cache and not allow_global_cache:
        raise ApiError(403, "FORBIDDEN", "studio admin role required for global cache cleanup")
    preview = retention_preview(
        session,
        project_id=project_id,
        grace_days=grace_days,
        include_cache=include_cache,
        allow_global_cache=allow_global_cache,
    )
    removed = 0
    freed = 0
    workspaces = managed_root("workspaces").resolve()
    cache = cache_root().resolve()
    for candidate in preview["candidates"]:
        path = Path(candidate["path"]).resolve()
        in_workspaces = path.is_relative_to(workspaces)
        in_cache = allow_global_cache and path.is_relative_to(cache)
        if not in_workspaces and not in_cache:
            raise ApiError(409, "UNSAFE_RETENTION_PATH", "retention refused a path outside managed namespaces")
        if not path.exists():
            continue
        shutil.rmtree(path)
        removed += 1
        freed += candidate["bytes"]
        if candidate.get("run_id"):
            emit(
                session,
                project_id=project_id,
                run_id=candidate["run_id"],
                type="run.collected",
                payload={"bytes": candidate["bytes"]},
            )
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="retention.apply",
        object_type="project",
        object_id=project_id,
        detail={"removed": removed, "freed_bytes": freed, "grace_days": grace_days},
        correlation_id=correlation_id,
    )
    return {"dry_run": False, "removed": removed, "freed_bytes": freed, "preview": preview}


def storage_roots_seed(session: Session, config: Settings) -> None:
    mapping = {
        "managed-data": "managed",
        "workspaces": "workspace",
        "published": "published",
        "cache": "cache",
        "scratch": "scratch",
        "runtime-registry": "runtime",
    }
    for name, kind in mapping.items():
        path = config.data_root / name
        existing = session.scalar(select(StorageRoot).where(StorageRoot.name == name))
        if existing is None:
            session.add(
                StorageRoot(
                    name=name,
                    path=str(path),
                    kind=kind,
                    managed=True,
                    read_only=kind in {"managed-data", "published"},
                )
            )
        else:
            existing.path = str(path)
            existing.kind = kind
