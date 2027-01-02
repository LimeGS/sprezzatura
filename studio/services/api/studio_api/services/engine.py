"""Project authorization is enforced by the shared HTTP and MCP dependencies."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import uuid
from contextlib import contextmanager
from pathlib import Path

from sprezzatura.worker import (
    Controls,
    QueueError,
    WorkerQueue,
    decode_json,
    digest,
    encode,
    private,
    project_inputs,
    sync_dir,
    validate,
    write,
)
from sqlalchemy import delete, select

from ..audit import audit
from ..errors import ApiError
from ..models import IdempotencyRecord, ResourceRevision
from ..services import idempotency
from ..services.resources import _tree_files, resolve_revision_path, revision_scope, tree_identity
from ..settings import settings
from ..storage import MAX_WALK_FILES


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


def existing_project_dir(project_id: str) -> Path | None:
    """Read-only lookup of a project's native engine directory without creating it."""
    root = settings().data_root / "engine"
    if not root.exists():
        return None
    folder = private(root.absolute()) / digest(project_id.encode())
    if not folder.is_dir():
        return None
    return private(folder)


@contextmanager
def _revision_file(path: Path, expected: int):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != expected:
            raise invalid("Expected a single-link file of the recorded size")
        yield source


def _stage_stream(source, destination: Path, expected_size: int, *, on_progress=None) -> str:
    sha = hashlib.sha256()
    with destination.open("xb") as target:
        size = 0
        while block := source.read(1 << 20):
            size += len(block)
            if size > expected_size:
                raise invalid("Input size changed")
            sha.update(block)
            target.write(block)
            if on_progress is not None:
                on_progress()
        if size != expected_size:
            raise invalid("Input size changed")
        target.flush()
        os.fsync(target.fileno())
    return sha.hexdigest()


def _stage_file(path: Path, destination: Path, expected: int, *, on_progress=None) -> str:
    with _revision_file(path, expected) as source:
        if on_progress is not None:
            return _stage_stream(source, destination, expected, on_progress=on_progress)
        return _stage_stream(source, destination, expected)


def _document_names(recipe):
    if not isinstance(recipe, dict):
        return
    fibres = recipe.get("fibres")
    for obj, fields in (
        (recipe, ("winding_manifest", "prediction_receipt")),
        (fibres, ("winding_manifest", "geometry")),
    ):
        if isinstance(obj, dict):
            for field in fields:
                value = obj.get(field)
                if isinstance(value, dict):
                    value = value.get("path")
                if isinstance(value, str):
                    yield value


def stage_inputs(session, project_id, work, bindings, rows_session=None, *, hold_reservation: bool = False):
    from .runs import (
        StorageLeaseRefresher,
        acquire_storage_reservation,
        cleanup_storage_reservation,
        release_storage_reservation,
    )

    block = os.statvfs(work).f_frsize

    def round_up(size: int) -> int:
        return ((size + block - 1) // block) * block

    inputs = []
    total = 0
    for name, revision_id in bindings.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,131}", name) or name.lower() in {
            "product",
            "recipe.json",
            "source.json",
            "product.events.jsonl",
            "stop",
        }:
            raise invalid("Bind a distinct local data name to each revision")
        prior = name == rows_session and re.fullmatch(r"wfrows:[0-9a-f]{32}", revision_id)
        engine_match = (
            None if prior else re.fullmatch(r"engine:([0-9a-f]{32})/([A-Za-z0-9][A-Za-z0-9_.~-]{0,255})", revision_id)
        )
        engine_ref = None
        if prior:
            parent = project_dir(project_id) / revision_id[7:]
            state = queue().status(parent)
            if state["operation"] != "wfrows" or state["status"] != "SUCCEEDED" or not state.get("session_sha256"):
                raise invalid("Expected a completed WFROWS session")
            path = parent / "work/product/data/session"
            if path.resolve() != path or not path.is_dir():
                raise invalid("Missing or linked WFROWS session")
            tree = True
            expected = state["session_sha256"]
            size = sum(n for _, _, n in _tree_files(path, max_bytes=settings().max_import_bytes))
        elif engine_match:
            parent_run_id, product_name = engine_match.groups()
            if ".." in product_name:
                raise invalid("Invalid native engine product name")
            parent = project_dir(project_id) / parent_run_id
            if not (parent / "current.json").is_file():
                raise ApiError(404, "ENGINE_NOT_FOUND", "Unknown native run")
            state = queue().status(parent)
            if state["status"] not in {"SUCCEEDED", "PAUSED"} or product_name not in (state.get("products") or {}):
                raise invalid("Expected a completed native engine product")
            stream, expected = queue().open_product(parent, product_name)
            try:
                size = os.fstat(stream.fileno()).st_size
            finally:
                stream.close()
            path = parent
            tree = False
            engine_ref = (parent, product_name)
        elif revision_id.startswith("engine:"):
            raise invalid("Invalid native engine product reference")
        else:
            path = resolve_revision_path(session, project_id, revision_id)
            revision = session.get(ResourceRevision, revision_id)
            tree = path.is_dir()
            if revision_scope(revision, path) != ("FULL_TREE_SHA256" if tree else "FULL_FILE_SHA256"):
                raise invalid("Revision type differs from the recorded file or directory")
            expected, size = revision.content_sha256, revision.bytes
        if not tree and (
            (engine_ref is None and not path.is_file())
            or not re.fullmatch(
                r".+\.(npy|npz|bin|tif|tiff|obj|ply|json|afv|sqlite|db|rows|wfrows|wfseed|safetensors|pt|pth|ckpt)",
                name,
            )
        ):
            raise invalid("Expected a supported local data file")
        total += size
        if total > settings().max_import_bytes or path.resolve() != path:
            raise invalid("Expected bounded local revisions without links")
        inputs.append((name, path, expected, size, tree, prior, engine_ref))

    # Pre-calculate expected file blocks, directory overhead, and tree member lists before locking.
    dir_entries: dict[Path, int] = {work: 0, work.parent: 0}
    reserved_bytes = 0

    def plan_entry(path: Path, size: int) -> None:
        nonlocal reserved_bytes
        parent = path.parent
        dir_entries[parent] = dir_entries.get(parent, 0) + 24 + len(os.fsencode(path.name))
        reserved_bytes += round_up(size)

    def plan_dir(path: Path) -> None:
        if path not in dir_entries:
            plan_entry(path, block)
            dir_entries[path] = 0

    remaining = MAX_WALK_FILES
    planned = []
    for name, path, expected, length, tree, prior, engine_ref in inputs:
        destination = work / name
        if tree:
            plan_dir(destination)
            members = []
            for member, relative, size in _tree_files(path, max_bytes=length):
                if len(members) >= remaining or member.resolve() != member:
                    raise invalid("Exceeded the native file limit or found an unsafe member")
                target = destination / relative
                parent = destination
                for part in target.relative_to(destination).parts[:-1]:
                    parent /= part
                    plan_dir(parent)
                plan_entry(target, size)
                members.append((member, relative, size))
            if not members or sum(size for _, _, size in members) != length:
                raise invalid("Expected a nonempty directory of the recorded size")
            remaining -= len(members)
            index_estimate = 2 + sum(len(relative.encode()) + 128 for _, relative, _ in members)
            plan_entry(work.parent / f"{name}.members.json", index_estimate)
            planned.append((name, path, expected, length, tree, prior, engine_ref, members))
        else:
            if not remaining:
                raise invalid("Exceeded the native file limit")
            remaining -= 1
            plan_entry(destination, length)
            planned.append((name, path, expected, length, tree, prior, engine_ref, None))

    for names_bytes in dir_entries.values():
        if names_bytes > 0:
            reserved_bytes += round_up(names_bytes)

    # Phase 1: Acquire short lock, verify space minus HELD reservations, insert leased reservation, commit.
    reservation = acquire_storage_reservation(
        session,
        project_id=project_id,
        bytes_required=max(reserved_bytes, total),
        path=work,
        error_message="Insufficient unreserved space for native inputs",
        disk_usage_fn=shutil.disk_usage,
    )
    reservation_id = reservation.id
    refresh = StorageLeaseRefresher(reservation_id)

    # Phase 2: Copy, hash, fsync, and sync directories completely unlocked.
    directories: list[Path] = [work, work.parent]
    seen_dirs = {work, work.parent}

    def make_directory(path: Path) -> None:
        path.mkdir(mode=0o700)
        if path not in seen_dirs:
            seen_dirs.add(path)
            directories.append(path)

    try:
        for name, path, expected, length, tree, prior, engine_ref, members in planned:
            destination = work / name
            if tree:
                make_directory(destination)
                entries = []
                for member, relative, size in members:
                    if member.resolve() != member:
                        raise invalid("Exceeded the native file limit or found an unsafe member")
                    target = destination / relative
                    parent = destination
                    for part in target.relative_to(destination).parts[:-1]:
                        parent /= part
                        if not parent.exists():
                            make_directory(parent)
                    sha = _stage_file(member, target, size, on_progress=refresh)
                    entries.append({"path": relative, "bytes": size, "sha256": sha})
                if not entries or sum(entry["bytes"] for entry in entries) != length:
                    raise invalid("Expected a nonempty directory of the recorded size")
                if prior:
                    # Match the native artifact_hash of the sealed session, including every generation.
                    hasher = hashlib.sha256(b"sprezzatura-directory-v1\n")
                    for entry in sorted(entries, key=lambda item: item["path"]):
                        hasher.update(encode(entry["path"]))
                        hasher.update(entry["sha256"].encode())
                    actual = hasher.hexdigest()
                else:
                    actual = tree_identity(entries)
                inventory = json.dumps(entries, separators=(",", ":")).encode()
                index = work.parent / f"{name}.members.json"
                write(index, inventory)
            elif engine_ref is not None:
                stream, stream_expected = queue().open_product(*engine_ref)
                try:
                    if stream_expected != expected:
                        raise invalid("Engine product checksum changed")
                    actual = _stage_stream(stream, destination, length, on_progress=refresh)
                finally:
                    stream.close()
            else:
                actual = _stage_file(path, destination, length, on_progress=refresh)
            if actual != expected:
                raise invalid("Revision checksum changed")
        for directory in reversed(directories):
            sync_dir(directory)
        if hold_reservation:
            return reservation_id
        # Phase 3 (direct callers): release staging reservation under short lock.
        release_storage_reservation(session, reservation_id, lock=True)
        session.commit()
        return None
    except BaseException:
        cleanup_storage_reservation(reservation_id)
        raise


def _document(session, project_id, doc):
    revision_id = doc.get("revision_id")
    if set(doc) != {"schema", "revision_id"} or not isinstance(revision_id, str) or not revision_id:
        raise invalid("Specify one project revision_id for the JSON document")
    path = resolve_revision_path(session, project_id, revision_id)
    revision = session.get(ResourceRevision, revision_id)
    if revision_scope(revision, path) != "FULL_FILE_SHA256" or path.resolve() != path or not path.is_file():
        raise invalid("Expected a verified JSON file revision")
    limit = min(1 << 20, settings().max_import_bytes)
    if revision.bytes > limit:
        raise ApiError(413, "RECEIPT_TOO_LARGE", "Native document exceeds the read budget")
    with _revision_file(path, revision.bytes) as stream:
        raw = stream.read(revision.bytes + 1)
    if len(raw) != revision.bytes or digest(raw) != revision.content_sha256:
        raise invalid("Revision checksum changed")
    try:
        value = decode_json(raw)
    except (ValueError, RecursionError) as error:
        raise invalid("Invalid or ambiguous UTF-8 JSON revision") from error
    if not isinstance(value, dict) or value.get("schema") == "sprezzatura-revision-v1":
        raise invalid("Expected one JSON document without a nested revision")
    return value, raw


def begin_request(session, context, payload, key, run_id="start"):
    scope = f"engine:{context.project.id}:{run_id}"
    # Charge only the submitted fields. Defaults still participate in idempotency.
    encode(payload.model_dump(exclude_unset=True))
    if not key:
        return None
    data = payload.model_dump()
    original = digest(json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode())
    canonical = intent_digest(data)
    if original != canonical:
        previous = session.scalar(
            select(IdempotencyRecord).where(IdempotencyRecord.scope == scope, IdempotencyRecord.key == key)
        )
        if previous and previous.request_digest == original:
            previous.request_digest = canonical
    return idempotency.begin(session, scope, key, canonical)


def queue():
    cfg = settings()
    return WorkerQueue(
        root_dir(),
        cfg.engine_sha256,
        cfg.engine_cuda_sha256,
        provider_sha256=cfg.engine_provider_sha256,
        inference_cuda=cfg.engine_inference_cuda,
        online_fetch=cfg.engine_online_fetch,
        surface_cuda_sha256=cfg.engine_surface_cuda_sha256,
        cudss_sha256=cfg.engine_cudss_sha256,
    )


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


def _cleanup_pending_idempotency(request_record: IdempotencyRecord | None) -> None:
    if request_record is None or request_record.response:
        return
    from ..db import session_scope

    with session_scope() as cleanup_session:
        row = cleanup_session.get(IdempotencyRecord, request_record.id)
        if row is not None and not row.response:
            cleanup_session.delete(row)


def dispatch(session, context, folder, request_record, client, metadata, controls, action=None, *, reservation_id=None):
    from .runs import cleanup_storage_reservation, release_storage_reservation

    pending = None

    def record(intent, response):
        nonlocal pending
        if reservation_id:
            release_storage_reservation(session, reservation_id, lock=True)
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
        session.rollback()
        if action is None:
            shutil.rmtree(folder, ignore_errors=True)
        cleanup_storage_reservation(reservation_id)
        if reservation_id is not None:
            _cleanup_pending_idempotency(request_record)
        raise
    session.execute(delete(IdempotencyRecord).where(IdempotencyRecord.id == pending.id))
    session.commit()
    return response


def start(payload, context, session, idempotency_key):
    from .runs import cleanup_storage_reservation

    record = begin_request(session, context, payload, idempotency_key)
    if record and record.response:
        reconcile(session, context.project.id, record.resource_id)
        return record.response
    revisions = {}
    recipe_bytes = None
    for key in ("recipe", "source"):
        doc = getattr(payload, key)
        if doc and doc.get("schema") == "sprezzatura-revision-v1":
            value, raw = _document(session, context.project.id, doc)
            payload = payload.model_copy(update={key: value})
            if key == "recipe" and payload.operation == "export-afv":
                recipe_bytes = raw
            revisions[key] = doc["revision_id"]
    controls = Controls(payload.iterations, payload.until, keep_sweeps=payload.keep_sweeps)
    cfg = settings()
    validate(
        payload.operation,
        payload.recipe,
        payload.source,
        controls,
        surface_cuda_sha256=cfg.engine_surface_cuda_sha256,
        cudss_sha256=cfg.engine_cudss_sha256,
    )
    names = project_inputs(payload.operation, payload.recipe)
    if names is None and not payload.inputs:
        raise invalid("Bind at least one project revision")
    if names is None:
        documents = {name for name in payload.inputs if name.lower().endswith(".json")}
        if documents.difference(_document_names(payload.recipe), _document_names(payload.source)):
            raise invalid("Bind only JSON documents named in the recipe or source")
    if names is not None and names != set(payload.inputs):
        raise invalid("Bind exactly the named input revisions")
    folder = project_dir(context.project.id) / uuid.uuid4().hex
    work = folder / "work"
    created = False
    reservation_id = None
    try:
        folder.mkdir(mode=0o700)
        created = True
        work.mkdir(mode=0o700)
        rows_session = payload.recipe.get("session") if payload.operation == "wfrows" else None
        reservation_id = stage_inputs(
            session, context.project.id, work, payload.inputs, rows_session, hold_reservation=True
        )
        client = queue()
        meta = client.prepare(
            folder, payload.operation, payload.recipe, payload.source, controls, recipe_bytes=recipe_bytes
        )
        meta["inputs"] = payload.inputs
        if revisions:
            meta["document_revisions"] = revisions
    except Exception as error:
        if created:
            shutil.rmtree(folder, ignore_errors=True)
        cleanup_storage_reservation(reservation_id)
        _cleanup_pending_idempotency(record)
        if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT):
            raise ApiError(409, "INSUFFICIENT_STORAGE", "Insufficient space for native inputs") from error
        raise
    return dispatch(session, context, folder, record, client, meta, controls, reservation_id=reservation_id)


def reopen(run_id, payload, context, session, idempotency_key):
    if payload.action == "stop":
        if not payload.expected_attempt_id or payload.model_fields_set - {"action", "expected_attempt_id"}:
            raise invalid("Stop requires only the current expected_attempt_id")
    elif payload.expected_attempt_id is not None:
        raise invalid("expected_attempt_id applies only to stop")
    folder = project_dir(context.project.id) / run_id
    if not folder.exists():
        raise ApiError(404, "ENGINE_NOT_FOUND", "Unknown native run")
    # Acquire the workspace before reserving a key: the lock holder needs the SQLite writer to finish publication.
    lock = os.open(private(folder) / "work", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reconcile(session, context.project.id, run_id)
        record = begin_request(session, context, payload, idempotency_key, run_id)
        if record and record.response:
            reconcile(session, context.project.id, run_id)
            return record.response
        client = queue()
        if payload.action == "stop":
            response = client.request_stop(folder, payload.expected_attempt_id)
            audit(
                session,
                project_id=context.project.id,
                actor=context.principal.subject,
                action="engine.stop",
                object_type="engine_run",
                object_id=run_id,
                detail={"attempt_id": payload.expected_attempt_id, "status": response["status"]},
            )
            idempotency.store(
                session, record, response_code=202, response=response, resource_type="engine_run", resource_id=run_id
            )
            return response
        return dispatch(
            session,
            context,
            folder,
            record,
            client,
            client.status(folder),
            Controls(payload.iterations, payload.until, payload.chunk, payload.keep_sweeps),
            action=payload.action,
        )
    finally:
        os.close(lock)
