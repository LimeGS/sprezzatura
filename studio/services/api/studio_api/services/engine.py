"""Project authorization is enforced by the shared HTTP and MCP dependencies."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import uuid
from pathlib import Path

from sprezzatura.worker import Controls, QueueError, WorkerQueue, digest, encode, private, validate
from sqlalchemy import delete, select

from ..audit import audit
from ..errors import ApiError
from ..models import IdempotencyRecord, ResourceRevision, StorageReservation
from ..services import idempotency
from ..services.resources import resolve_revision_path
from ..settings import settings


def invalid(message: str):
    return ApiError(422, "ENGINE_INPUT", message)


def root_dir() -> Path:
    root = settings().data_root / "engine"
    if not settings().engine_sha256 or not root.exists():
        raise ApiError(503, "ENGINE_UNAVAILABLE", "Configure the native worker and its executable digest")
    return private(root.absolute())


def project_dir(project_id: str) -> Path:
    folder = root_dir() / digest(project_id.encode())
    folder.mkdir(mode=0o700, exist_ok=True)
    return private(folder)


def stage_inputs(session, project_id, work, bindings):
    from .runs import lock_storage_admission

    lock_storage_admission(session)
    held = sum(session.scalars(select(StorageReservation.bytes).where(StorageReservation.state == "HELD")))
    available = shutil.disk_usage(work).free - held
    inputs = []
    total = 0
    for name, revision_id in bindings.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,126}\.(npy|npz|bin|tif|tiff|obj|ply)", name):
            raise invalid("Bind a simple local data filename to each revision")
        path = resolve_revision_path(session, project_id, revision_id)
        revision = session.get(ResourceRevision, revision_id)
        total += revision.bytes
        if total > settings().max_import_bytes or path.is_symlink() or not path.is_file():
            raise invalid("Expected bounded regular files")
        if total > available:
            raise ApiError(409, "INSUFFICIENT_STORAGE", "Insufficient unreserved space for native inputs")
        inputs.append((name, path, revision))
    for name, path, revision in inputs:
        sha = hashlib.sha256()
        with path.open("rb") as source, (work / name).open("xb") as target:
            size = 0
            while block := source.read(1 << 20):
                size += len(block)
                if size > revision.bytes:
                    raise invalid("Revision size changed")
                sha.update(block)
                target.write(block)
            if size != revision.bytes or sha.hexdigest() != revision.content_sha256:
                raise invalid("Revision checksum changed")
            target.flush()
            os.fsync(target.fileno())


def begin_request(session, context, payload, key, run_id="start"):
    scope = f"engine:{context.project.id}:{run_id}"
    data = payload.model_dump()
    original = digest(encode(data))
    canonical = intent_digest(data)
    if key and original != canonical:
        previous = session.scalar(
            select(IdempotencyRecord).where(IdempotencyRecord.scope == scope, IdempotencyRecord.key == key)
        )
        if previous and previous.request_digest == original:
            previous.request_digest = canonical
    return idempotency.begin(session, scope, key, canonical)


def queue():
    return WorkerQueue(root_dir(), settings().engine_sha256, settings().engine_cuda_sha256)


OUTBOX = "native-publication-v1"


def intent_digest(intent):
    # PostgreSQL JSONB may reorder keys during a round trip.
    return digest(json.dumps(intent, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def reconcile(session, project_id=None, run_id=None):
    """Drain only committed publications. The SDK serializes concurrent drainers."""
    query = select(IdempotencyRecord).where(IdempotencyRecord.scope == OUTBOX)
    if project_id is not None:
        query = query.where(IdempotencyRecord.resource_id == project_id, IdempotencyRecord.key == run_id)
    for row in session.scalars(query).all():
        try:
            if not re.fullmatch("[0-9a-f]{32}", row.key) or intent_digest(row.response) != row.request_digest:
                raise ApiError(409, "ENGINE_CONFLICT", "Invalid pending run")
            queue().recover(project_dir(row.resource_id) / row.key, row.response)
        except (ApiError, QueueError, OSError, ValueError, KeyError, TypeError, AttributeError):
            if project_id is not None:
                raise ApiError(409, "ENGINE_CONFLICT", "Inspect interrupted publication") from None
            logging.getLogger("studio").error("Publication requires inspection: %s", row.id)
            continue
        session.execute(delete(IdempotencyRecord).where(IdempotencyRecord.id == row.id))
        session.commit()


def dispatch(session, context, folder, request_record, client, metadata, controls, action=None):
    pending = None

    def record(intent, response):
        nonlocal pending
        pending = IdempotencyRecord(
            scope=OUTBOX,
            key=folder.name,
            request_digest=intent_digest(intent),
            resource_type="engine_run",
            resource_id=context.project.id,
            response_code=202,
            response=intent,
        )
        session.add(pending)
        audit(
            session,
            project_id=context.project.id,
            actor=context.principal.subject,
            action="engine.submit",
            object_type="engine_run",
            object_id=folder.name,
            detail=intent["metadata"].copy(),
        )
        idempotency.store(
            session,
            request_record,
            response_code=202,
            response=response,
            resource_type="engine_run",
            resource_id=folder.name,
        )
        session.commit()

    try:
        response = client.submit(folder, metadata, controls, action=action, commit_intent=record)
    except Exception:
        if pending is not None:
            message = "Retry with the original idempotency key" if request_record else "Inspect run " + folder.name
            raise ApiError(503, "ENGINE_PUBLICATION", message)
        if action is None:
            shutil.rmtree(folder)
        raise
    session.execute(delete(IdempotencyRecord).where(IdempotencyRecord.id == pending.id))
    session.commit()
    return response


def start(payload, context, session, idempotency_key):
    controls = Controls(payload.iterations, payload.until)
    validate(payload.operation, payload.recipe, payload.source, controls)
    record = begin_request(session, context, payload, idempotency_key)
    if record and record.response:
        reconcile(session, context.project.id, record.resource_id)
        return record.response
    folder = project_dir(context.project.id) / uuid.uuid4().hex
    folder.mkdir(mode=0o700)
    work = folder / "work"
    work.mkdir(mode=0o700)
    try:
        stage_inputs(session, context.project.id, work, payload.inputs)
        client = queue()
        meta = client.prepare(folder, payload.operation, payload.recipe, payload.source, controls)
        meta["inputs"] = payload.inputs
    except Exception:
        shutil.rmtree(folder)
        raise
    return dispatch(session, context, folder, record, client, meta, controls)


def reopen(run_id, payload, context, session, idempotency_key):
    reconcile(session, context.project.id, run_id)
    record = begin_request(session, context, payload, idempotency_key, run_id)
    if record and record.response:
        # The first lookup can precede a concurrent producer's commit.
        reconcile(session, context.project.id, run_id)
        return record.response
    folder = project_dir(context.project.id) / run_id
    if not folder.exists():
        raise ApiError(404, "ENGINE_NOT_FOUND", "Unknown native run")
    with (private(folder) / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        client = queue()
        return dispatch(
            session,
            context,
            folder,
            record,
            client,
            client.status(folder),
            Controls(payload.iterations, payload.until, payload.chunk),
            action=payload.action,
        )
