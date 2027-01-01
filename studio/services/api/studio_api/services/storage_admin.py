"""Storage administration: roots, reservations, pins and retention."""

from __future__ import annotations

import os
import shutil
import stat
import threading
from collections import OrderedDict
from dataclasses import dataclass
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

_ACTIVE_RUN_STATES = frozenset({"QUEUED", "DISPATCHED", "RUNNING", "STOP_REQUESTED", "RECONCILIATION_REQUIRED"})
_TREE_BYTES_CACHE_MAX_ENTRIES = 512


@dataclass(frozen=True, slots=True)
class _TreeBytesEntry:
    total_bytes: int
    dir_stats: tuple[tuple[str, int, int, int], ...]
    tag: object = None


_TREE_BYTES_CACHE: OrderedDict[str, _TreeBytesEntry] = OrderedDict()
_TREE_BYTES_LOCK = threading.Lock()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _dir_stat(path: str, *, follow_root: bool) -> tuple[int, int, int] | None:
    try:
        st = os.stat(path) if follow_root else os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISDIR(st.st_mode):
        return None
    return (st.st_dev, st.st_ino, st.st_mtime_ns)


def _entry_is_valid(entry: _TreeBytesEntry, cache_tag: object) -> bool:
    if entry.tag != cache_tag:
        return False
    for index, (dir_path, dev, ino, mtime_ns) in enumerate(entry.dir_stats):
        if _dir_stat(dir_path, follow_root=(index == 0)) != (dev, ino, mtime_ns):
            return False
    return True


def invalidate_tree_bytes_cache(path: Path | None = None) -> None:
    """Evict cached directory byte totals globally or for a modified/removed path."""
    with _TREE_BYTES_LOCK:
        if path is None:
            _TREE_BYTES_CACHE.clear()
            return
        targets = {os.path.abspath(os.fspath(path)), os.path.realpath(os.fspath(path))}
        to_delete = [
            key
            for key in _TREE_BYTES_CACHE
            if any(
                key == target or key.startswith(target + os.sep) or target.startswith(key + os.sep)
                for target in targets
            )
        ]
        for key in to_delete:
            _TREE_BYTES_CACHE.pop(key, None)


def roots_payload(session: Session, project_id: str, *, include_paths: bool = False) -> list[dict]:
    rows = []
    for root in session.scalars(select(StorageRoot).order_by(StorageRoot.name)):
        info = usage(Path(root.path))
        reserved = session.scalar(
            select(func.coalesce(func.sum(StorageReservation.bytes), 0)).where(
                StorageReservation.project_id == project_id, StorageReservation.state == "HELD"
            )
        )
        row = {
            "id": root.id,
            "name": root.name,
            "kind": root.kind,
            "managed": root.managed,
            "read_only": root.read_only,
            "total_bytes": info["total_bytes"],
            "used_bytes": info["used_bytes"],
            "free_bytes": info["free_bytes"],
            "reserved_bytes": int(reserved or 0),
        }
        if include_paths:
            row["path"] = root.path
        rows.append(row)
    return rows


def project_usage(session: Session, project_id: str) -> dict:
    runs = list(session.scalars(select(Run).where(Run.project_id == project_id)))
    published = published_root(project_id)
    published_bytes = _tree_bytes(published)
    reserved = session.scalar(
        select(func.coalesce(func.sum(StorageReservation.bytes), 0)).where(
            StorageReservation.project_id == project_id, StorageReservation.state == "HELD"
        )
    )
    pinned = session.scalar(select(func.count(Pin.id)).where(Pin.project_id == project_id))
    workspace_bytes = sum(
        _tree_bytes(
            run_output_path(run.id),
            use_cache=run.state not in _ACTIVE_RUN_STATES,
            cache_tag=run.updated_at,
        )
        for run in runs
    )
    return {
        "run_count": len(runs),
        "workspace_bytes": workspace_bytes,
        "published_bytes": published_bytes,
        "reserved_bytes": int(reserved or 0),
        "pin_count": int(pinned or 0),
    }


def _tree_bytes(root: Path, *, use_cache: bool = True, cache_tag: object = None) -> int:
    key = os.path.abspath(os.fspath(root))
    if _dir_stat(key, follow_root=True) is None:
        with _TREE_BYTES_LOCK:
            _TREE_BYTES_CACHE.pop(key, None)
        return 0
    if use_cache:
        with _TREE_BYTES_LOCK:
            entry = _TREE_BYTES_CACHE.get(key)
        if entry is not None and _entry_is_valid(entry, cache_tag):
            with _TREE_BYTES_LOCK:
                if _TREE_BYTES_CACHE.get(key) is entry:
                    _TREE_BYTES_CACHE.move_to_end(key)
            return entry.total_bytes
    total = 0
    dir_stats: list[tuple[str, int, int, int]] = []
    for index, (directory, dirnames, filenames) in enumerate(os.walk(root, followlinks=False)):
        dstat = _dir_stat(directory, follow_root=(index == 0))
        if dstat is not None:
            dir_stats.append((directory, *dstat))
        dirnames[:] = [name for name in dirnames if not (Path(directory) / name).is_symlink()]
        for name in filenames:
            path = Path(directory) / name
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                continue
            total += st.st_size
    with _TREE_BYTES_LOCK:
        if use_cache and dir_stats:
            _TREE_BYTES_CACHE[key] = _TreeBytesEntry(
                total_bytes=total,
                dir_stats=tuple(dir_stats),
                tag=cache_tag,
            )
            _TREE_BYTES_CACHE.move_to_end(key)
            while len(_TREE_BYTES_CACHE) > _TREE_BYTES_CACHE_MAX_ENTRIES:
                _TREE_BYTES_CACHE.popitem(last=False)
        else:
            _TREE_BYTES_CACHE.pop(key, None)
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


def _pinned_run_ids(session: Session, project_id: str, pinned: set[str]) -> set[str]:
    if not pinned:
        return set()
    metas = session.scalars(
        select(ResourceRevision.scientific_meta)
        .join(Resource, Resource.id == ResourceRevision.resource_id)
        .where(
            Resource.project_id == project_id,
            Resource.kind == "run_bundle",
            ResourceRevision.id.in_(pinned),
        )
    )
    return {
        run_id
        for meta in metas
        if isinstance(meta, dict) and isinstance((run_id := meta.get("run_id")), str) and run_id
    }


def retention_preview(
    session: Session,
    *,
    project_id: str,
    grace_days: int,
    include_cache: bool = False,
    allow_global_cache: bool = False,
    include_paths: bool = False,
) -> dict:
    cutoff = _utcnow() - timedelta(days=grace_days)
    pinned = _pinned_revisions(session, project_id)
    pinned_runs = _pinned_run_ids(session, project_id, pinned)
    candidates: list[dict] = []
    protected: list[dict] = []
    runs = list(session.scalars(select(Run).where(Run.project_id == project_id)))
    active = [run for run in runs if run.state in _ACTIVE_RUN_STATES]
    active_ids = {run.id for run in active}
    for run in runs:
        if run.id in active_ids:
            protected.append({"kind": "workspace", "run_id": run.id, "reason": "active run"})
            continue
        if run.updated_at and ensure_utc(run.updated_at) > cutoff:
            protected.append({"kind": "workspace", "run_id": run.id, "reason": "inside the retention grace window"})
            continue
        if run.id in pinned_runs:
            protected.append({"kind": "workspace", "run_id": run.id, "reason": "a published revision is pinned"})
            continue
        size = _tree_bytes(run_output_path(run.id), cache_tag=run.updated_at)
        if size == 0:
            continue
        candidate = {
            "kind": "workspace",
            "run_id": run.id,
            "bytes": size,
            "state": run.state,
            "reason": "terminal run past the grace window",
        }
        if include_paths:
            candidate["path"] = str(run_output_path(run.id))
        candidates.append(candidate)
    if include_cache and allow_global_cache:
        cache = cache_root()
        cache_bytes = _tree_bytes(cache)
        if cache_bytes:
            candidate = {"kind": "cache", "bytes": cache_bytes, "reason": "rebuildable cache"}
            if include_paths:
                candidate["path"] = str(cache)
            candidates.append(candidate)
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
        include_paths=True,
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
            invalidate_tree_bytes_cache(path)
            continue
        shutil.rmtree(path)
        invalidate_tree_bytes_cache(path)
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
