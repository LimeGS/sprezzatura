"""Background scheduler for imports, restores, reconciliation and retention."""

from __future__ import annotations

import logging
import shutil
import signal
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select
from studio_api.db import SessionLocal, ensure_utc, init_db, session_scope
from studio_api.errors import ApiError
from studio_api.models import ImportJob, Resource, RestoreJob, Run, StorageReservation, UploadSession, Worker
from studio_api.services import admin as admin_service
from studio_api.services import engine as native_engine
from studio_api.services import resources as resources_service
from studio_api.services import worker_service
from studio_api.services.storage_admin import storage_roots_seed
from studio_api.settings import Settings, settings
from studio_api.storage import secure_join

log = logging.getLogger("studio-scheduler")
ACTIVE = {"QUEUED", "DISPATCHED", "RUNNING", "STOP_REQUESTED", "RECONCILIATION_REQUIRED"}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def process_imports(config: Settings, limit: int = 4) -> int:
    if config.database_url.startswith("sqlite"):
        import fcntl

        # Serialize import workers without holding SQLite's global writer lock during hashing.
        with (config.data_root / ".imports.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 0
            return _process_imports(config, limit)
    return _process_imports(config, limit)


def _process_imports(config: Settings, limit: int) -> int:
    with session_scope() as session:
        ids = list(
            session.scalars(
                select(ImportJob.id)
                .where(ImportJob.state.in_(("QUEUED", "INSPECTING", "VALIDATING", "PREPARING", "PREPARATION_BLOCKED")))
                .order_by(ImportJob.updated_at)
                .limit(limit)
            )
        )
    processed = 0
    for job_id in ids:
        attempt = None
        try:
            with session_scope() as session:
                attempt = session
                from studio_api.services.runs import lock_storage_admission

                job = session.scalar(select(ImportJob).where(ImportJob.id == job_id).with_for_update())
                if job is None or job.state not in {
                    "QUEUED",
                    "INSPECTING",
                    "VALIDATING",
                    "PREPARING",
                    "PREPARATION_BLOCKED",
                }:
                    continue
                if job.source_kind != "register":
                    lock_storage_admission(session)
                if job.state not in {"QUEUED", "PREPARING", "PREPARATION_BLOCKED"}:
                    job.state = "QUEUED"
                resources_service.process_import_job(session, job, config, correlation_id=f"import-{job.id}")
                uploaded = None
                if job.source_kind == "upload" and job.state == "COMPLETED":
                    uploaded = Path(session.get(UploadSession, job.request["upload_id"]).partial_path)
            if uploaded is not None:
                try:
                    uploaded.unlink(missing_ok=True)
                except OSError:
                    log.exception("cannot remove committed upload for import %s", job_id)
            processed += 1
        except Exception as error:  # pragma: no cover - exercised through failure tests
            log.warning("import %s failed: %s", job_id, error)
            with session_scope() as session:
                job = session.get(ImportJob, job_id, with_for_update=True)
                directory = attempt.info.get("managed_import") if attempt else None
                if directory and session.get(Resource, directory.name) is None:
                    try:
                        shutil.rmtree(directory)
                    except OSError:
                        log.exception("cannot remove failed import %s", job_id)
                if job is not None and job.state not in {"COMPLETED"}:
                    if job.source_kind == "upload":
                        upload = session.get(UploadSession, job.request["upload_id"])
                        if upload and upload.project_id == job.project_id and upload.state == "IMPORTING":
                            upload.state = "COMPLETE"
                    job.state = "FAILED"
                    job.error = f"{type(error).__name__}: {error}"
    return processed


def process_restores(limit: int = 4) -> int:
    import fcntl

    # The scratch directory is shared by all schedulers, including SQLite deployments.
    with (settings().data_root / ".restores.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        return _process_restores(limit)


def _process_restores(limit: int) -> int:
    with session_scope() as session:
        ids = list(
            session.scalars(
                select(RestoreJob.id).where(RestoreJob.state == "QUEUED").order_by(RestoreJob.created_at).limit(limit)
            )
        )
    processed = 0
    for job_id in ids:
        try:
            with session_scope() as session:
                job = session.get(RestoreJob, job_id)
                if job is None or job.state != "QUEUED":
                    continue
                admin_service.process_restore_job(session, job, settings())
        except Exception as error:
            log.exception("restore %s failed", job_id)
            with session_scope() as session:
                job = session.get(RestoreJob, job_id)
                if job is not None and job.state == "QUEUED":
                    job.state = "FAILED"
                    job.result = {"error": f"{type(error).__name__}: archive restore failed"}
            # Only remove the rehearsal after a fresh transaction confirms failure.
            if job is not None and job.state == "FAILED":
                from studio_api.services.job_progress import finish, observe

                with observe(job.project_id, "restores", job_id, "Restore transaction failed"):
                    finish("failed")
                try:
                    shutil.rmtree(secure_join(settings().data_root, admin_service.restore_target(job)))
                except FileNotFoundError:
                    pass
                except (ApiError, OSError):
                    log.exception("cannot remove failed restore %s", job_id)
        processed += 1
    return processed


def reconcile(config: Settings) -> list[str]:
    with session_scope() as session:
        return worker_service.reconcile_stale(session, config)


def expire_reservations() -> int:
    now = _now()
    released = 0
    with session_scope() as session:
        from studio_api.services.runs import lock_storage_admission

        lock_storage_admission(session)
        rows = list(session.scalars(select(StorageReservation).where(StorageReservation.state == "HELD")))
        if not rows:
            return 0
        terminal = set(
            session.scalars(
                select(Run.id).where(
                    Run.id.in_(select(StorageReservation.run_id).where(StorageReservation.state == "HELD")),
                    Run.state.not_in(tuple(ACTIVE)),
                )
            )
        )
        for row in rows:
            if (row.expires_at and ensure_utc(row.expires_at) <= now) or (row.run_id and row.run_id in terminal):
                row.state = "RELEASED"
                row.released_at = now
                released += 1
    return released


def mark_workers_offline(config: Settings) -> int:
    cutoff = _now() - timedelta(seconds=max(config.run_stale_seconds * 2, 30))
    changed = 0
    with session_scope() as session:
        for worker in session.scalars(select(Worker).where(Worker.status == "ONLINE")):
            if worker.last_heartbeat is None or ensure_utc(worker.last_heartbeat) < cutoff:
                worker.status = "OFFLINE"
                changed += 1
    return changed


def tick(config: Settings | None = None) -> dict:
    config = config or settings()
    result = {
        "imports": process_imports(config),
        "restores": process_restores(),
        "reconciled": reconcile(config),
        "reservations_released": expire_reservations(),
        "workers_offline": mark_workers_offline(config),
    }
    if config.engine_sha256:
        with SessionLocal() as session:
            native_engine.reconcile(session)
    return result


def _stop(_signum, _frame):
    raise SystemExit(0)


def main() -> None:
    logging.basicConfig(level=settings().log_level)
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    config = settings()
    config.ensure_directories()
    init_db()
    with SessionLocal() as session:
        storage_roots_seed(session, config)
        session.commit()
    interval = float(__import__("os").environ.get("STUDIO_SCHEDULER_INTERVAL", "2.0"))
    log.info("scheduler started", extra={"interval": interval})
    while True:
        try:
            log.debug("tick %s", tick(config))
        except Exception:  # pragma: no cover - keep the scheduler alive
            log.exception("scheduler tick failed")
        time.sleep(interval)


def run() -> None:
    main()
