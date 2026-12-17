"""Project authorization is enforced by the shared HTTP and MCP dependencies."""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import shutil
import uuid
from pathlib import Path

from sprezzatura.worker import Controls, WorkerQueue, digest, encode, private, validate

from ..audit import audit
from ..errors import ApiError
from ..models import ResourceRevision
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
    total = 0
    for name, revision_id in bindings.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,126}\.(npy|npz|bin|tif|tiff|obj|ply)", name):
            raise invalid("Bind a simple local data filename to each revision")
        path = resolve_revision_path(session, project_id, revision_id)
        revision = session.get(ResourceRevision, revision_id)
        total += revision.bytes
        if total > settings().max_import_bytes or path.is_symlink() or not path.is_file():
            raise invalid("Expected bounded regular files")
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
    return idempotency.begin(session, scope, key, digest(encode(payload.model_dump())))


def queue():
    return WorkerQueue(root_dir(), settings().engine_sha256, settings().engine_cuda_sha256)


def publication(session, context, folder, request_record):
    def record(metadata, response):
        audit(
            session,
            project_id=context.project.id,
            actor=context.principal.subject,
            action="engine.submit",
            object_type="engine_run",
            object_id=folder.name,
            detail=metadata.copy(),
        )
        idempotency.store(
            session,
            request_record,
            response_code=202,
            response=response,
            resource_type="engine_run",
            resource_id=folder.name,
        )
        session.flush()

    return record


def start(payload, context, session, idempotency_key):
    controls = Controls(payload.iterations, payload.until)
    validate(payload.operation, payload.recipe, payload.source, controls)
    record = begin_request(session, context, payload, idempotency_key)
    if record and record.response:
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
        return client.submit(folder, meta, controls, before_publish=publication(session, context, folder, record))
    except Exception:
        if not (folder / "current.json").exists():
            shutil.rmtree(folder)
        raise


def reopen(run_id, payload, context, session, idempotency_key):
    record = begin_request(session, context, payload, idempotency_key, run_id)
    if record and record.response:
        return record.response
    folder = project_dir(context.project.id) / run_id
    if not folder.exists():
        raise ApiError(404, "ENGINE_NOT_FOUND", "Unknown native run")
    with (private(folder) / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        client = queue()
        return client.submit(
            folder,
            client.status(folder),
            Controls(payload.iterations, payload.until, payload.chunk),
            action=payload.action,
            before_publish=publication(session, context, folder, record),
        )
