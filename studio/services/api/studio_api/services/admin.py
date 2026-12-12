"""Administration: runtimes, workers, model registry, archive and audit."""

from __future__ import annotations

import json
import shutil
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session
from studio_contracts.digests import file_sha256

from ..audit import audit
from ..errors import ApiError
from ..models import Archive, AuditEvent, ModelTool, RestoreJob, RuntimeProfile, Worker, uid
from ..settings import Settings
from ..storage import secure_join
from .paths import managed_root, published_root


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
        status="AVAILABLE" if payload.kind == "cpu" else "UNQUALIFIED",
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


def create_archive(
    session: Session, *, project_id: str, actor: str, payload, config: Settings, correlation_id: str
) -> Archive:
    from ..storage import file_sha256 as payload_sha
    from .job_progress import begin, observe, report

    path = Path(payload.path).expanduser().resolve()
    allowed = [config.data_root.resolve(), published_root(project_id).resolve()]
    if not path.is_file() or not any(path.is_relative_to(root) for root in allowed):
        raise ApiError(422, "ARCHIVE_PATH", "archive must be a regular file inside a managed root")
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
        _process_restore_job(session, job, config)
        if job.state == "FAILED":
            finish("failed")


def _process_restore_job(session: Session, job: RestoreJob, config: Settings) -> None:
    from ..storage import file_sha256 as payload_sha
    from .job_progress import begin, report

    archive = session.get(Archive, job.archive_id)
    if archive is None:
        job.state = "FAILED"
        job.result = {"error": "archive row disappeared"}
        return
    source = Path(archive.path)
    if not source.is_file():
        job.state = "FAILED"
        job.result = {"error": "archive file is missing"}
        return
    if payload_sha(source)[0] != archive.sha256:
        job.state = "FAILED"
        job.result = {"error": "archive digest changed"}
        return
    target = managed_root("scratch") / "restore" / job.id
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(source, "r:*") as archive_file:
            members = archive_file.getmembers()
            if len(members) > 200_000:
                raise ApiError(413, "ARCHIVE_TOO_LARGE", "archive has too many members")
            begin("Extracting archive", unit="members", total=len(members))

            def measured_members():
                for index, member in enumerate(members):
                    yield member
                    report(index + 1)

            archive_file.extractall(target, members=measured_members(), filter="data")
        files = [path for path in target.rglob("*") if path.is_file()]
        manifest_path = target / "MANIFEST.json"
        manifest_ok = True
        begin("Checking restored manifest", unit="files")
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            entries = (manifest.get("files") or [])[:500]
            begin("Checking restored manifest", unit="files", total=len(entries))
            for index, entry in enumerate(entries):
                candidate = secure_join(target, entry["path"], must_exist=True)
                if entry.get("sha256") and payload_sha(candidate)[0] != entry["sha256"]:
                    manifest_ok = False
                    break
                report(index + 1)
        job.state = "COMPLETED" if manifest_ok else "FAILED"
        job.result = {
            "files": len(files),
            "bytes": sum(path.stat().st_size for path in files),
            "target": str(target),
            "manifest_verified": manifest_ok,
            "sample_restored": True,
        }
    except (tarfile.TarError, OSError) as error:
        job.state = "FAILED"
        job.result = {"error": f"{type(error).__name__}: {error}"}
    except ApiError as error:
        job.state = "FAILED"
        job.result = {"error": error.message}
    finally:
        session.flush()


def restore_dict(job: RestoreJob) -> dict:
    from .job_progress import read_progress

    return {
        "id": job.id,
        "archive_id": job.archive_id,
        "project_id": job.project_id,
        "state": job.state,
        "progress": read_progress(job.project_id, "restores", job.id),
        "request": job.request,
        "result": job.result,
        "created_by": job.created_by,
        "created_at": job.created_at.isoformat(),
        "updated_at": job.updated_at.isoformat(),
    }
