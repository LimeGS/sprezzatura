"""Administration: runtimes, workers, model registry, archive and audit."""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session
from studio_contracts.backup import verify_backup
from studio_contracts.digests import file_sha256

from ..audit import audit
from ..errors import ApiError
from ..models import Archive, AuditEvent, ModelTool, RestoreJob, RuntimeProfile, Worker, uid
from ..settings import Settings
from ..storage import secure_join
from .paths import published_root


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def create_runtime_profile(session: Session, *, actor: str, payload, correlation_id: str) -> RuntimeProfile:
    existing = session.scalar(select(RuntimeProfile).where(RuntimeProfile.name == payload.name))
    if existing is not None:
        raise ApiError(409, "RUNTIME_EXISTS", "a runtime profile with this name exists")
    profile = RuntimeProfile(
        name=payload.name,
        kind=payload.kind,
        platform=payload.platform,
        python_executable=payload.python_executable,
        cli_executable=payload.cli_executable,
        cuda=payload.cuda,
        status="UNQUALIFIED",
        capabilities=payload.capabilities,
        created_by=actor,
    )
    session.add(profile)
    session.flush()  # assign the id before the audit row references it
    audit(
        session,
        project_id=None,
        actor=actor,
        action="runtime.create",
        object_type="runtime_profile",
        object_id=profile.id,
        detail={"kind": payload.kind, "cuda": payload.cuda},
        correlation_id=correlation_id,
    )
    return profile


def runtime_dict(profile: RuntimeProfile) -> dict:
    return {
        "id": profile.id,
        "name": profile.name,
        "kind": profile.kind,
        "platform": profile.platform,
        "python_executable": profile.python_executable,
        "cli_executable": profile.cli_executable,
        "cuda": profile.cuda,
        "status": profile.status,
        "capabilities": profile.capabilities,
        "created_at": profile.created_at.isoformat(),
    }


def worker_dict(worker: Worker) -> dict:
    return {
        "id": worker.id,
        "name": worker.name,
        "status": worker.status,
        "hostname": worker.hostname,
        "capabilities": worker.capabilities,
        "last_heartbeat": worker.last_heartbeat.isoformat() if worker.last_heartbeat else None,
        "started_at": worker.started_at.isoformat() if worker.started_at else None,
    }


def model_tool_dict(tool: ModelTool) -> dict:
    return {
        "id": tool.id,
        "name": tool.name,
        "kind": tool.kind,
        "version": tool.version,
        "sha256": tool.sha256,
        "path": tool.path,
        "trust": tool.trust,
        "status": tool.status,
        "capabilities": tool.capabilities,
        "created_at": tool.created_at.isoformat(),
    }


def create_model_tool(session: Session, *, actor: str, payload, correlation_id: str) -> ModelTool:
    existing = session.scalar(
        select(ModelTool).where(ModelTool.name == payload.name, ModelTool.version == payload.version)
    )
    if existing is not None:
        raise ApiError(409, "MODEL_TOOL_EXISTS", "this name/version is already registered")
    if payload.path:
        path = Path(payload.path).expanduser().resolve()
        if not path.exists():
            raise ApiError(422, "MODEL_TOOL_MISSING", "the registered path does not exist")
        if payload.sha256 and path.is_file() and file_sha256(path) != payload.sha256:
            raise ApiError(422, "MODEL_TOOL_HASH_MISMATCH", "registered hash differs from the file")
    tool = ModelTool(
        name=payload.name,
        kind=payload.kind,
        version=payload.version,
        sha256=payload.sha256,
        path=str(Path(payload.path).expanduser().resolve()) if payload.path else None,
        trust=payload.trust,
        status="AVAILABLE",
        capabilities=payload.capabilities,
    )
    session.add(tool)
    session.flush()  # assign the id before the audit row references it
    audit(
        session,
        project_id=None,
        actor=actor,
        action="model_tool.create",
        object_type="model_tool",
        object_id=tool.id,
        detail={"name": payload.name, "version": payload.version},
        correlation_id=correlation_id,
    )
    return tool


def audit_events(session: Session, *, project_id: str | None, after_id: int = 0, limit: int = 200) -> list[dict]:
    statement = select(AuditEvent).where(AuditEvent.id > after_id).order_by(AuditEvent.id).limit(min(limit, 500))
    if project_id is not None:
        statement = statement.where(AuditEvent.project_id == project_id)
    return [
        {
            "id": event.id,
            "project_id": event.project_id,
            "actor": event.actor,
            "action": event.action,
            "object_type": event.object_type,
            "object_id": event.object_id,
            "detail": event.detail,
            "correlation_id": event.correlation_id,
            "created_at": event.created_at.isoformat(),
        }
        for event in session.scalars(statement)
    ]


def _archive_path(project_id: str, raw: str) -> Path:
    root = published_root(project_id).absolute()
    path = Path(raw).expanduser().resolve()
    if root.resolve() != root or not path.is_relative_to(root) or not path.is_file() or path.stat().st_nlink != 1:
        raise ApiError(422, "ARCHIVE_PATH", "archive must be a private file in this project's published directory")
    return path


def create_archive(
    session: Session, *, project_id: str, actor: str, payload, config: Settings, correlation_id: str
) -> Archive:
    from ..storage import file_sha256 as payload_sha
    from .job_progress import begin, observe, report

    path = _archive_path(project_id, payload.path)
    identity = uid()
    with observe(project_id, "archives", identity, "Verifying archive"):
        begin("Verifying archive bytes", unit="bytes", total=path.stat().st_size)
        sha, size = payload_sha(path)
        report(size)
        if payload.sha256 and payload.sha256 != sha:
            raise ApiError(422, "ARCHIVE_HASH_MISMATCH", "declared archive hash differs")
    record = Archive(
        id=identity,
        project_id=project_id,
        path=str(path),
        sha256=sha,
        bytes=path.stat().st_size,
        created_by=actor,
    )
    session.add(record)
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="archive.create",
        object_type="archive",
        object_id=record.id,
        detail={"sha256": sha},
        correlation_id=correlation_id,
    )
    session.flush()  # the response reads created_at
    return record


def create_restore_job(
    session: Session, *, project_id: str, actor: str, archive: Archive, payload, correlation_id: str
) -> RestoreJob:
    job = RestoreJob(
        archive_id=archive.id,
        project_id=project_id,
        state="QUEUED",
        request={"target_root": payload.target_root},
        created_by=actor,
    )
    session.add(job)
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="restore.create",
        object_type="archive",
        object_id=archive.id,
        correlation_id=correlation_id,
    )
    session.flush()  # the response reads the generated id and created_at
    return job


def process_restore_job(session: Session, job: RestoreJob, config: Settings) -> None:
    from .job_progress import finish, observe

    with observe(job.project_id, "restores", job.id, "Validating archive"):
        try:
            _process_restore_job(session, job, config)
        except (ApiError, tarfile.TarError, OSError, EOFError, ValueError, KeyError, TypeError) as error:
            job.state = "FAILED"
            job.result = {"error": f"{type(error).__name__}: invalid or unreadable archive"}
            finish("failed")


def restore_target(job: RestoreJob) -> str:
    return f"scratch/restore/{job.id}"


def _process_restore_job(session: Session, job: RestoreJob, config: Settings) -> None:
    from .job_progress import begin, report

    archive = session.get(Archive, job.archive_id)
    if archive is None or archive.project_id != job.project_id:
        raise ValueError("missing project archive")
    source = _archive_path(job.project_id, archive.path)
    if (job.request or {}).get("target_root") not in (None, "scratch"):
        raise ValueError("unsupported restore destination")
    target = secure_join(config.data_root, restore_target(job))
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as stream, tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        if hashlib.file_digest(stream, "sha256").hexdigest() != archive.sha256:
            raise ValueError("archive digest changed")
        stream.seek(0)
        begin("Checking restored manifest", unit="members")
        manifest, size = verify_backup(stream, Path(temporary), max_bytes=config.max_import_bytes, progress=report)
        if target.exists():
            shutil.rmtree(target)
        Path(temporary).rename(target)
    job.state = "COMPLETED"
    job.result = {
        "files": len(manifest["files"]) + 2,
        "bytes": size,
        "target": str(target),
        "manifest_verified": True,
        "sample_restored": True,
    }


def restore_dict(job: RestoreJob) -> dict:
    from .job_progress import read_progress

    return {
        "id": job.id,
        "archive_id": job.archive_id,
        "target": restore_target(job),
        "project_id": job.project_id,
        "state": job.state,
        "progress": read_progress(job.project_id, "restores", job.id),
        "request": job.request,
        "result": job.result,
        "created_by": job.created_by,
        "created_at": job.created_at.isoformat(),
        "updated_at": job.updated_at.isoformat(),
    }
