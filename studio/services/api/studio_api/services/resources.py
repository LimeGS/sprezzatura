"""Resource imports, inspection, revisions, geometry and verification.

Metadata verification and payload verification are separate facts.  Every
location is stored as an absolute path inside a registered storage root; the
API never trusts a client-supplied path for an execution input.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import os
import shutil
import stat
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session
from studio_contracts.digests import digest, file_sha256

from ..audit import audit
from ..errors import ApiError
from ..models import (
    GeometryRevision,
    ImportJob,
    LineageEdge,
    Resource,
    ResourceLocation,
    ResourceRevision,
    StorageRoot,
    UploadSession,
    Verification,
    uid,
)
from ..settings import Settings, settings
from ..storage import (
    MAX_METADATA_READ,
    inspect_path,
    json_receipt,
    secure_import_path,
    secure_join,
    tree_bytes,
    validate_remote_url,
)
from ..storage import (
    file_sha256 as payload_sha,
)
from .paths import managed_data_root, upload_root

HASH_FULL_LIMIT = 512 << 20
MAX_BUNDLE_MEMBERS = 10_000
TERMINAL_IMPORT_STATES = frozenset({"COMPLETED", "FAILED"})
_UNSET = object()


def _utcnow() -> datetime:
    return datetime.now(UTC)


# ---------------------------------------------------------------- uploads


def begin_upload(session: Session, *, project_id: str, actor: str, payload) -> UploadSession:
    if payload.filename != Path(payload.filename).name or payload.filename.startswith("."):
        raise ApiError(422, "UNSAFE_FILENAME", "upload filename must be a plain file name", field_path="filename")
    upload = UploadSession(
        project_id=project_id,
        filename=payload.filename,
        expected_bytes=payload.expected_bytes,
        expected_sha256=payload.expected_sha256,
        offset=0,
        state="OPEN",
        partial_path="",
        created_by=actor,
    )
    session.add(upload)
    session.flush()
    target = upload_root(project_id) / f"{upload.id}.part"
    upload.partial_path = str(target.resolve())
    target.touch(exist_ok=False)
    return upload


def _lock_upload(session: Session, upload: UploadSession, stream) -> None:
    if session.get_bind().dialect.name == "sqlite":
        fcntl.flock(stream, fcntl.LOCK_EX)
    session.refresh(upload, with_for_update=True)
    if upload.state != "OPEN":
        raise ApiError(409, "UPLOAD_CLOSED", "upload is not open")


def append_upload(session: Session, upload: UploadSession, offset: int, data: bytes | bytearray) -> UploadSession:
    if upload.state != "OPEN":
        raise ApiError(409, "UPLOAD_CLOSED", "upload is not open")
    with Path(upload.partial_path).open("r+b") as stream:
        _lock_upload(session, upload, stream)
        return _append_locked(session, upload, offset, data, stream)


def _append_locked(session, upload, offset, data, stream):
    if offset != upload.offset:
        raise ApiError(
            409,
            "UPLOAD_OFFSET",
            "chunk offset does not match the durable offset",
            reason_details={"expected_offset": upload.offset},
        )
    if upload.offset + len(data) > upload.expected_bytes:
        raise ApiError(413, "UPLOAD_TOO_LARGE", "chunk exceeds the declared upload size")
    if stream.seek(0, os.SEEK_END) < offset:
        raise ApiError(409, "UPLOAD_INCOMPLETE", "committed upload bytes are missing")
    # A crash after fsync but before commit can leave an uncommitted tail.
    stream.seek(offset)
    stream.truncate()
    stream.write(data)
    stream.flush()
    os.fsync(stream.fileno())
    upload.offset += len(data)
    upload.updated_at = _utcnow()
    session.commit()
    return upload


def finish_upload(session: Session, upload: UploadSession) -> UploadSession:
    from .job_progress import observe

    with observe(upload.project_id, "uploads", upload.id, "Verifying uploaded payload"):
        if upload.state != "OPEN":
            raise ApiError(409, "UPLOAD_CLOSED", "upload is not open")
        with Path(upload.partial_path).open("rb") as stream:
            _lock_upload(session, upload, stream)
            return _finish_upload(session, upload)


def _finish_upload(session: Session, upload: UploadSession) -> UploadSession:
    path = Path(upload.partial_path)
    if upload.offset != upload.expected_bytes or path.stat().st_size != upload.expected_bytes:
        raise ApiError(
            409,
            "UPLOAD_INCOMPLETE",
            "uploaded bytes do not match the declared size",
            reason_details={"offset": upload.offset, "expected": upload.expected_bytes},
        )
    actual, _ = payload_sha(path)
    if upload.expected_sha256 and actual != upload.expected_sha256:
        raise ApiError(
            422, "UPLOAD_HASH_MISMATCH", "uploaded payload digest differs", reason_details={"actual": actual}
        )
    upload.expected_sha256 = actual
    upload.state = "COMPLETE"
    upload.updated_at = _utcnow()
    session.commit()
    return upload


def upload_dict(upload: UploadSession) -> dict:
    from .job_progress import read_progress

    return {
        "id": upload.id,
        "filename": upload.filename,
        "expected_bytes": upload.expected_bytes,
        "expected_sha256": upload.expected_sha256,
        "offset": upload.offset,
        "state": upload.state,
        "progress": read_progress(upload.project_id, "uploads", upload.id),
        "created_at": upload.created_at.isoformat(),
    }


# ---------------------------------------------------------------- job creation


def _check_import_policy(mode: str, source_url: str | None, confirmed: bool, config: Settings) -> None:
    if mode == "prepared_assets" and config.native_only:
        raise ApiError(422, "PREPARATION_UNAVAILABLE", "This import requires the historical preparation worker")
    if mode == "remote":
        if not source_url:
            raise ApiError(422, "SOURCE_REQUIRED", "remote requires source_url", field_path="source_url")
        if not config.allow_remote_imports:
            raise ApiError(403, "REMOTE_IMPORTS_DISABLED", "remote imports are disabled by policy")
        if confirmed is not True:
            raise ApiError(
                422,
                "METADATA_CONFIRMATION_REQUIRED",
                "Confirm that only remote metadata will be stored",
                field_path="acknowledge_metadata_only",
            )
        validate_remote_url(source_url, config.remote_allowlist)


def create_import_job(
    session: Session,
    *,
    project_id: str,
    actor: str,
    payload,
    config: Settings,
    correlation_id: str,
) -> ImportJob:
    mode = payload.mode
    source_path = payload.source_path
    source_url = payload.source_url
    _check_import_policy(mode, source_url, payload.acknowledge_metadata_only, config)
    if mode in {"register", "copy"}:
        if not source_path:
            raise ApiError(422, "SOURCE_REQUIRED", f"{mode} requires source_path", field_path="source_path")
        from .import_roots import effective_import_roots

        secure_import_path(effective_import_roots(session, project_id, config), source_path, must_exist=True)
    elif mode == "prepared_assets":
        from .prepared_assets import validate_request

        validate_request(payload.preparation_parameters, payload.preparation_inputs)
        for revision_id in payload.preparation_inputs.values():
            resolve_revision_path(session, project_id, revision_id)
    elif mode == "lasagna_stream":
        from .lasagna_stream import validate_url

        validate_url(source_url or "")
    elif mode == "upload":
        upload = session.get(UploadSession, payload.upload_id) if payload.upload_id else None
        if upload is None or upload.project_id != project_id:
            raise ApiError(404, "UPLOAD_NOT_FOUND", "upload session not found")
        claimed = session.execute(
            update(UploadSession)
            .where(UploadSession.id == upload.id, UploadSession.state == "COMPLETE")
            .values(state="IMPORTING")
        )
        if not claimed.rowcount:
            raise ApiError(409, "UPLOAD_INCOMPLETE", "upload has not completed")
    elif mode != "remote":
        raise ApiError(422, "INVALID_MODE", "unsupported import mode")

    job = ImportJob(
        project_id=project_id,
        state="QUEUED",
        source_kind=mode,
        source_path=source_url or source_path or "",
        request=payload.model_dump(),
        created_by=actor,
    )
    session.add(job)
    session.flush()
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="import.create",
        object_type="import",
        object_id=job.id,
        detail={"mode": mode},
        correlation_id=correlation_id,
    )
    return job


# ---------------------------------------------------------------- inspection


def _media_type(kind: str) -> str:
    return {
        "ct": "application/vnd.winding-field.ct+zarr",
        "field_array": "application/x-npy",
        "field_blocks_checkpoint": "application/x-npz",
        "fibres_afv": "application/vnd.winding-field.afv",
        "run_bundle": "application/vnd.winding-field.run-bundle",
        "tifxyz_tiff": "image/tiff",
        "mesh": "model/obj",
        "bundle_manifest": "application/vnd.winding-field.bundle-manifest+json",
        "receipt": "application/json",
    }.get(kind, "application/octet-stream")


def _detect_kind(inspection: dict, kind_hint: str | None, source: Path) -> str:
    base = inspection.get("kind")
    mapping = {
        "ct_zarr": "ct",
        "image_zarr": "image_volume",
        "npy": "field_array",
        "npz": "field_blocks_checkpoint",
        "sqlite": "fibres_afv" if source.suffix.lower() == ".afv" else "sqlite_ledger",
        "tiff": "tifxyz_tiff" if "tifxyz" in str(source).lower() else "image_tiff",
        "image": "render",
        "mesh_obj": "mesh",
        "run_bundle": "run_bundle",
        "directory": "directory_bundle",
        "json": "receipt",
        "file": "file",
    }
    kind = mapping.get(base or "", "unknown")
    if base == "json" and isinstance(inspection.get("payload"), dict):
        payload = inspection["payload"]
        if isinstance(payload.get("files"), list):
            kind = "bundle_manifest"
        elif "multiscales" in payload:
            kind = "zarr_descriptor"
        elif "source_identity" in payload or "filaments" in payload:
            kind = "afv_descriptor"
    return kind_hint or kind


def _geometry_from_inspection(kind: str, inspection: dict, sha: str) -> GeometryRevision | None:
    if kind in {"ct", "image_volume"}:
        shape = inspection.get("shape_zyx") or inspection.get("shape") or []
        spacing = inspection.get("spacing_zyx") or [1.0] * len(shape)
        origin = inspection.get("origin_zyx") or [0.0] * len(shape)
        if len(shape) != 3:
            return None
        return GeometryRevision(
            frame_id=digest({"kind": kind, "shape": shape, "spacing": spacing, "origin": origin}),
            shape_zyx=list(shape),
            origin_xyz_um=[float(v) for v in reversed(origin)],
            spacing_xyz_um=[float(v) for v in reversed(spacing)],
            ct_pyramid_level=0,
            roi_zyx_half_open=[0, int(shape[0]), 0, int(shape[1]), 0, int(shape[2])],
            dtype=inspection.get("dtype"),
            sentinel=inspection.get("fill_value"),
            masks={"fill_value": inspection.get("fill_value")},
            checks={
                "metadata_only": True,
                "identity_sha256": sha,
                "axis_order": "ZYX arrays / XYZ positions",
            },
        )
    if kind in {"field_array", "array"}:
        shape = exhaustive_shape(inspection)
        if len(shape) != 3:
            return None
        return GeometryRevision(
            frame_id=digest({"kind": kind, "shape": shape, "dtype": inspection.get("dtype")}),
            shape_zyx=list(shape),
            origin_xyz_um=[0.0, 0.0, 0.0],
            spacing_xyz_um=[1.0, 1.0, 1.0],
            roi_zyx_half_open=[0, int(shape[0]), 0, int(shape[1]), 0, int(shape[2])],
            field_roi_nodes_zyx_half_open=[0, int(shape[0]), 0, int(shape[1]), 0, int(shape[2])],
            dtype=inspection.get("dtype"),
            checks={
                "geometry_declared_by_sidecar": False,
                "notice": "spacing/origin unknown unless the producer descriptor supplies them",
            },
        )
    return None


def exhaustive_shape(inspection: dict) -> list:
    return [int(v) for v in (inspection.get("shape") or [])]


# ---------------------------------------------------------------- payloads


def _storage_root_for(session: Session, path: Path) -> StorageRoot | None:
    try:
        resolved = path.resolve()
    except OSError:
        return None
    best: StorageRoot | None = None
    for root in session.scalars(select(StorageRoot)):
        try:
            root_path = Path(root.path).resolve()
        except OSError:
            continue
        if resolved == root_path or resolved.is_relative_to(root_path):
            if best is None or len(str(root_path)) > len(str(best.path)):
                best = root
    return best


def _tree_files(root: Path, *, max_bytes: int):
    def unreadable(error):
        raise error

    total = 0
    count = 0
    for directory, dirnames, filenames in os.walk(root, followlinks=False, onerror=unreadable):
        if any((Path(directory) / name).is_symlink() for name in dirnames):
            raise ApiError(422, "SYMLINK_REJECTED", "symlinked bundle directories are not accepted")
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(directory) / name
            if path.is_symlink():
                raise ApiError(422, "SYMLINK_REJECTED", "symlinked bundle members are not accepted")
            if not path.is_file():
                raise ApiError(422, "UNSUPPORTED_PAYLOAD", "bundle members must be regular files")
            relative = path.relative_to(root).as_posix()
            size = path.stat().st_size
            total += size
            if total > max_bytes:
                raise ApiError(413, "PAYLOAD_TOO_LARGE", "bundle exceeds the import byte budget")
            count += 1
            if count > 200_000:
                raise ApiError(413, "TREE_TOO_LARGE", "bundle contains too many files")
            yield path, relative, size


def _tree_digest(root: Path, *, max_bytes: int) -> tuple[str, int, list[dict]]:
    from .job_progress import begin, report

    begin("Hashing source tree", unit="files")
    total = 0
    entries: list[dict] = []
    for path, relative, size in _tree_files(root, max_bytes=max_bytes):
        sha, _ = payload_sha(path, limit=max_bytes - total)
        entries.append({"path": relative, "sha256": sha, "bytes": size})
        total += size
        report(len(entries), verified_bytes=total)
    return tree_identity(entries), total, entries


def tree_identity(entries: list[dict]) -> str:
    """Hash members in the deterministic traversal order used at import."""
    hasher = hashlib.sha256()
    for entry in entries:
        hasher.update(entry["path"].encode())
        hasher.update(b"\0")
        hasher.update(entry["sha256"].encode())
        hasher.update(b"\n")
    return hasher.hexdigest()


def _sync_managed_parents(target: Path) -> None:
    # Persist the rename and newly created directories before consuming the upload.
    for directory in target.parents:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        if directory == settings().data_root:
            break


def _estimate_import_bytes(source: Path, dest_root: Path, *, max_bytes: int) -> int:
    block = os.statvfs(dest_root).f_frsize

    def round_up(size: int) -> int:
        return ((size + block - 1) // block) * block

    if source.is_file():
        size = source.stat().st_size
        if size > max_bytes:
            raise ApiError(413, "PAYLOAD_TOO_LARGE", "file exceeds the import budget")
        return round_up(size) + 2 * block

    dir_entries: dict[Path, int] = {Path("."): 0}
    reserved = 2 * block
    for _member, relative, size in _tree_files(source, max_bytes=max_bytes):
        rel_path = Path(relative)
        parent = rel_path.parent
        for ancestor in reversed(parent.parents):
            if ancestor not in dir_entries:
                dir_entries[ancestor] = 0
                reserved += block
        if parent not in dir_entries:
            dir_entries[parent] = 0
            reserved += block
        dir_entries[parent] = dir_entries.get(parent, 0) + 24 + len(os.fsencode(rel_path.name))
        reserved += round_up(size)
    for names_bytes in dir_entries.values():
        if names_bytes > 0:
            reserved += round_up(names_bytes)
    return reserved


def _copy_file_safe(source: Path, target: Path, *, max_bytes: int, on_progress=None) -> tuple[str, int, list[dict]]:
    from .job_progress import begin, report

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ApiError(409, "TARGET_EXISTS", "managed revision target already exists")
    fd, name = tempfile.mkstemp(prefix=f".{target.name}-", suffix=".part", dir=target.parent)
    os.close(fd)
    staged = Path(name)
    begin("Copying imported file", unit="bytes", total=source.stat().st_size)
    try:
        copied = 0
        with source.open("rb") as reader, staged.open("wb") as writer:
            while block := reader.read(1 << 20):
                if copied + len(block) > max_bytes:
                    raise ApiError(413, "PAYLOAD_TOO_LARGE", "file exceeds the import budget")
                writer.write(block)
                copied += len(block)
                report(copied)
                if on_progress is not None:
                    on_progress()
            writer.flush()
            os.fsync(writer.fileno())
        copied = staged.stat().st_size
        if copied > max_bytes:
            raise ApiError(413, "PAYLOAD_TOO_LARGE", "file exceeds the import budget")
        sha, _ = payload_sha(staged, limit=max_bytes)
        os.replace(staged, target)
        _sync_managed_parents(target)
        return sha, copied, [{"path": target.name, "sha256": sha, "bytes": copied}]
    finally:
        staged.unlink(missing_ok=True)


def _copy_tree_safe(source: Path, target: Path, *, max_bytes: int, on_progress=None) -> tuple[str, int, list[dict]]:
    from .job_progress import begin, report

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ApiError(409, "TARGET_EXISTS", "managed revision target already exists")
    staged = Path(tempfile.mkdtemp(prefix=".import-", dir=target.parent))
    try:
        total = tree_bytes(source, max_bytes)
        begin("Copying imported tree", unit="bytes", total=total)
        copied_bytes = 0
        for directory, dirnames, filenames in os.walk(source, followlinks=False):
            relative = Path(directory).relative_to(source)
            destination_dir = staged / relative
            destination_dir.mkdir(parents=True, exist_ok=True)
            for name in dirnames:
                if (Path(directory) / name).is_symlink():
                    raise ApiError(422, "SYMLINK_REJECTED", "symlinked directory rejected")
            for name in filenames:
                path = Path(directory) / name
                if path.is_symlink():
                    raise ApiError(422, "SYMLINK_REJECTED", "symlinked file rejected")
                destination = destination_dir / name
                with path.open("rb") as reader, destination.open("xb") as writer:
                    while block := reader.read(1 << 20):
                        if copied_bytes + len(block) > max_bytes:
                            raise ApiError(413, "PAYLOAD_TOO_LARGE", "bundle exceeds the import budget")
                        writer.write(block)
                        copied_bytes += len(block)
                        report(copied_bytes)
                        if on_progress is not None:
                            on_progress()
                shutil.copystat(path, destination, follow_symlinks=False)
        sha, copied, entries = _tree_digest(staged, max_bytes=max_bytes)
        if copied != total:
            raise ApiError(409, "COPY_CHANGED", "source tree changed during copy")
        os.replace(staged, target)
        return sha, copied, entries
    finally:
        if staged.exists():
            shutil.rmtree(staged, ignore_errors=True)


def _verify_bundle_manifest(manifest: Path, payload: dict, *, max_bytes: int) -> tuple[bool, list[dict]]:
    members = payload.get("files")
    if not isinstance(members, list) or len(members) > MAX_BUNDLE_MEMBERS:
        return False, [{"error": "invalid or oversized member list"}]
    base = manifest.parent
    results: list[dict] = []
    total = 0
    for member in members:
        if not isinstance(member, dict) or not isinstance(member.get("path"), str):
            return False, results + [{"error": "malformed member entry"}]
        relative = member["path"]
        try:
            path = (base / relative).resolve()
            if not path.is_relative_to(base.resolve()) or path.is_symlink() or not path.is_file():
                results.append({"path": relative, "status": "MISSING_OR_UNSAFE"})
                continue
            total += path.stat().st_size
            if total > max_bytes:
                return False, results + [{"error": "bundle exceeds byte budget"}]
            expected = member.get("sha256")
            actual = file_sha256(path)
            results.append(
                {
                    "path": relative,
                    "status": "OK" if not expected or expected == actual else "HASH_MISMATCH",
                    "sha256": actual,
                }
            )
        except OSError:
            results.append({"path": relative, "status": "UNREADABLE"})
    return all(item.get("status") == "OK" for item in results), results


# ---------------------------------------------------------------- processing


def _registered_dependencies(
    source: Path, inspection: dict, config: Settings, roots: list[Path] | None = None
) -> list[dict]:
    """Retain local Lasagna layout and identity without materializing its channels."""
    payload = inspection.get("payload") or {}
    if component_kind("receipt", inspection) != "lasagna":
        return []
    references = []
    for group in payload["groups"].values():
        reference = group.get("zarr") if isinstance(group, dict) else None
        if not isinstance(reference, str) or not reference or "://" in reference:
            raise ApiError(
                422,
                "SERVER_ASSET_LOCAL_REQUIRED",
                "server Lasagna groups must name local arrays; use URL streaming for remote channels",
            )
        references.append((reference, False))
        references.append((str(Path(reference).parent / ".zattrs"), True))
    if payload.get("provenance"):
        references.append((payload["provenance"], False))
    records = {}
    total = source.stat().st_size
    for reference, optional in references:
        if not isinstance(reference, str) or "://" in reference:
            raise ApiError(422, "SERVER_ASSET_LOCAL_REQUIRED", "server asset dependencies must be local paths")
        requested = str(source.parent / reference)
        _, path = secure_import_path(
            roots if roots is not None else config.import_root_paths, requested, must_exist=not optional
        )
        if requested in records:
            continue
        if path.is_dir():
            sha, size, _ = _tree_digest(path, max_bytes=config.max_import_bytes - total)
        elif path.is_file():
            sha, size = payload_sha(path, limit=config.max_import_bytes - total)
        elif path.exists():
            raise ApiError(422, "UNSUPPORTED_PAYLOAD", "dependencies must be regular files or directories")
        else:
            sha, size = None, 0
        records[requested] = {"path": str(path), "requested_path": requested, "sha256": sha, "bytes": size}
        total += size
    return list(records.values())


def process_import_job(session: Session, job: ImportJob, config: Settings, *, correlation_id: str) -> Resource:
    from .job_progress import observe

    with observe(job.project_id, "imports", job.id, "Inspecting imported data"):
        return _process_import_job(session, job, config, correlation_id=correlation_id)


def _process_managed_copy_import(
    session: Session,
    job: ImportJob,
    config: Settings,
    *,
    mode: str,
    source: Path,
    upload: UploadSession | None,
    correlation_id: str,
) -> Resource:
    from .runs import (
        StorageLeaseRefresher,
        acquire_storage_reservation,
        cleanup_storage_reservation,
        lock_storage_admission,
        release_storage_reservation,
    )

    upload_name = upload.filename if mode == "upload" and upload is not None else None
    upload_id = upload.id if upload is not None else None
    expected_upload_bytes = upload.expected_bytes if upload is not None else None
    expected_upload_sha = upload.expected_sha256 if upload is not None else None
    inspection = inspect_path(source, max_bytes=config.max_import_bytes, name=upload_name)
    resource_kind = _detect_kind(inspection, (job.request or {}).get("kind_hint"), source)
    managed_root = managed_data_root(job.project_id)
    reserved_bytes = _estimate_import_bytes(source, managed_root, max_bytes=config.max_import_bytes)

    # Phase 1: Reserve storage under short lock and commit to release the lock before copying.
    job.state = "VALIDATING" if inspection.get("kind") == "run_bundle" else "INSPECTING"
    job.updated_at = _utcnow()
    reservation = acquire_storage_reservation(
        session,
        project_id=job.project_id,
        bytes_required=reserved_bytes,
        path=managed_root,
        error_message="Insufficient unreserved space for import",
        disk_usage_fn=shutil.disk_usage,
    )
    reservation_id = reservation.id
    refresh = StorageLeaseRefresher(reservation_id)

    # Phase 2: Copy, hash, fsync, and verify outside any DB transaction or storage lock.
    resource_id = uid()
    directory: Path | None = None
    try:
        directory = managed_root / resource_id
        directory.mkdir()
        session.info["managed_import"] = directory
        base = directory / "r1"
        member_entries: list[dict] = []
        quarantined = False
        if source.is_file():
            target = base / (upload_name or source.name)
            sha, size, member_entries = _copy_file_safe(
                source, target, max_bytes=config.max_import_bytes, on_progress=refresh
            )
            scope = "FULL_FILE_SHA256"
            if mode == "upload" and (size != expected_upload_bytes or sha != expected_upload_sha):
                raise ApiError(422, "UPLOAD_HASH_MISMATCH", "completed upload changed before import")
        else:
            target = base
            sha, size, member_entries = _copy_tree_safe(
                source, target, max_bytes=config.max_import_bytes, on_progress=refresh
            )
            scope = "FULL_TREE_SHA256"
        location_path = str(target.resolve())
        if resource_kind == "bundle_manifest":
            ok, results = _verify_bundle_manifest(
                target if target.is_file() else target / source.name,
                inspection.get("payload") or {},
                max_bytes=config.max_import_bytes,
            )
            inspection["bundle_verification"] = {"ok": ok, "members": results}
            quarantined = not ok

        if resource_kind in {"unknown"}:
            status = "UNSUPPORTED"
        elif quarantined:
            status = "QUARANTINED"
        else:
            status = "AVAILABLE"

        # Phase 3: Finalize metadata and release staging reservation under short lock.
        lock_storage_admission(session)
        resource = Resource(
            id=resource_id,
            project_id=job.project_id,
            name=(job.request or {}).get("name") or source.name,
            kind=resource_kind,
            status=status,
            tags=list((job.request or {}).get("tags") or []),
            created_by=job.created_by,
        )
        session.add(resource)
        session.flush()
        if mode == "upload" and upload_id is not None:
            current_upload = session.get(UploadSession, upload_id)
            if current_upload is not None:
                current_upload.state = "CONSUMED"
        revision = _record_revision(
            session,
            resource,
            job,
            sha=sha,
            size=size,
            inspection=inspection,
            location_path=location_path,
            scheme="managed",
            is_managed=True,
            verification_scope=scope,
            members=member_entries,
        )
        _finish(session, job, resource, revision, correlation_id)
        release_storage_reservation(session, reservation_id)
        session.commit()
        return resource
    except BaseException as error:
        session.rollback()
        if directory is not None and directory.exists():
            shutil.rmtree(directory, ignore_errors=True)
        cleanup_storage_reservation(reservation_id)
        job.state = "FAILED"
        job.error = f"{type(error).__name__}: {error}"
        job.updated_at = _utcnow()
        if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT):
            raise ApiError(409, "INSUFFICIENT_STORAGE", "Insufficient space for import") from error
        raise


def _process_import_job(session: Session, job: ImportJob, config: Settings, *, correlation_id: str) -> Resource:
    _check_import_policy(job.source_kind, job.source_path, (job.request or {}).get("acknowledge_metadata_only"), config)
    if job.source_kind == "prepared_assets":
        from .prepared_assets import process

        return process(session, job, config, correlation_id=correlation_id)

    mode = job.source_kind
    source: Path | None = None
    upload: UploadSession | None = None
    if mode in {"register", "copy"}:
        from .import_roots import effective_import_roots

        _root, source = secure_import_path(
            effective_import_roots(session, job.project_id, config), job.source_path, must_exist=True
        )
    elif mode == "upload":
        upload_id = (job.request or {}).get("upload_id")
        upload = session.get(UploadSession, upload_id) if upload_id else None
        if upload is None or upload.project_id != job.project_id:
            raise ApiError(404, "UPLOAD_NOT_FOUND", "upload session disappeared")
        if upload.state not in {"IMPORTING", "COMPLETE"}:
            raise ApiError(409, "UPLOAD_CLOSED", "upload is unavailable")
        source = Path(upload.partial_path)
        if not source.is_file():
            raise ApiError(409, "UPLOAD_MISSING", "uploaded payload is missing")

    if mode in {"copy", "upload"}:
        assert source is not None
        return _process_managed_copy_import(
            session, job, config, mode=mode, source=source, upload=upload, correlation_id=correlation_id
        )

    job.state = "INSPECTING"
    job.updated_at = _utcnow()
    if job.source_kind != "register":
        session.flush()

    resource = Resource(
        id=uid(),
        project_id=job.project_id,
        name=(job.request or {}).get("name") or (source.name if source else "remote import"),
        kind="pending",
        status="INSPECTING",
        tags=list((job.request or {}).get("tags") or []),
        created_by=job.created_by,
    )
    session.add(resource)
    if mode == "lasagna_stream":
        directory = managed_data_root(resource.project_id) / resource.id
        directory.mkdir()
        session.info["managed_import"] = directory
    if mode != "register":
        session.flush()
    try:
        if mode == "lasagna_stream":
            from .lasagna_stream import materialize_stream

            base = managed_data_root(resource.project_id) / resource.id / "r1"
            _path, inspection = materialize_stream(session, resource.project_id, job.request, base)
            resource.kind = "receipt"
            resource.status = "AVAILABLE"
            sha, size, members = _tree_digest(base, max_bytes=MAX_METADATA_READ * 4)
            revision = _record_revision(
                session,
                resource,
                job,
                sha=sha,
                size=size,
                inspection=inspection,
                location_path=str(base),
                scheme="managed",
                is_managed=True,
                verification_scope="FULL_TREE_SHA256",
                members=members,
            )
            _finish(session, job, resource, revision, correlation_id)
            return resource
        if mode == "remote":
            resource.status = "REMOTE_UNVERIFIED"
            resource.kind = (job.request or {}).get("kind_hint") or "remote_reference"
            inspection = {"kind": "remote", "url": job.source_path}
            revision = _record_revision(
                session,
                resource,
                job,
                sha=digest({"remote": job.source_path}),
                size=0,
                inspection=inspection,
                location_path=job.source_path,
                scheme="remote",
                is_managed=False,
                verification_scope="REMOTE_UNVERIFIED",
                members=[],
            )
            _finish(session, job, resource, revision, correlation_id)
            return resource

        assert source is not None
        inspection = inspect_path(source, max_bytes=config.max_import_bytes, name=None)
        hint = (job.request or {}).get("kind_hint")
        detected = _detect_kind(inspection, None, source)
        array_hint = inspection.get("kind") == "npy" and hint in {"ct", "image_volume", "field_array"}
        if hint and hint != detected and not array_hint:
            raise ApiError(422, "IMPORT_KIND_MISMATCH", "selected kind does not match the inspected server asset")
        if any(
            (job.request or {}).get(key)
            for key in ("stream_ct_revision_id", "stream_scroll", "stream_scan", "confirm_ct_binding")
        ):
            from .lasagna_binding import materialize_local_binding

            base = managed_data_root(resource.project_id) / resource.id / "r1"
            inspection = materialize_local_binding(session, job.project_id, job.request, source, base, config)
            resource.kind = "receipt"
            resource.status = "AVAILABLE"
            sha, size, members = _tree_digest(base, max_bytes=MAX_METADATA_READ * 4)
            revision = _record_revision(
                session,
                resource,
                job,
                sha=sha,
                size=size,
                inspection=inspection,
                location_path=str(base),
                scheme="managed",
                is_managed=True,
                verification_scope="FULL_TREE_SHA256",
                members=members,
            )
            _finish(session, job, resource, revision, correlation_id)
            return resource
        inspection["registered_dependencies"] = _registered_dependencies(
            source, inspection, config, effective_import_roots(session, job.project_id, config)
        )
        resource.kind = _detect_kind(inspection, (job.request or {}).get("kind_hint"), source)
        if inspection.get("kind") == "run_bundle":
            job.state = "VALIDATING"

        member_entries: list[dict] = []
        quarantined = False
        resolved = source.resolve()
        if resolved.is_file():
            sha, size = payload_sha(resolved, limit=config.max_import_bytes)
            scope = "FULL_FILE_SHA256"
        else:
            sha, size, member_entries = _tree_digest(resolved, max_bytes=config.max_import_bytes)
            scope = "FULL_TREE_SHA256"
        location_path = str(resolved)
        is_managed = False
        scheme = "local"
        if resource.kind == "bundle_manifest":
            ok, results = _verify_bundle_manifest(
                resolved, inspection.get("payload") or {}, max_bytes=config.max_import_bytes
            )
            inspection["bundle_verification"] = {"ok": ok, "members": results}
            quarantined = not ok
        if resolved.is_dir() and (resolved / "RUN.json").is_file():
            hashed = {entry["path"]: entry["sha256"] for entry in member_entries}
            if "RUN.json" not in hashed:
                sha_file = file_sha256(resolved / "RUN.json")
                member_entries.append(
                    {"path": "RUN.json", "sha256": sha_file, "bytes": (resolved / "RUN.json").stat().st_size}
                )

        if resource.kind in {"unknown"}:
            resource.status = "UNSUPPORTED"
        elif quarantined:
            resource.status = "QUARANTINED"
        else:
            resource.status = "AVAILABLE"

        revision = _record_revision(
            session,
            resource,
            job,
            sha=sha,
            size=size,
            inspection=inspection,
            location_path=location_path,
            scheme=scheme,
            is_managed=is_managed,
            verification_scope=scope,
            members=member_entries,
        )
        _finish(session, job, resource, revision, correlation_id)
        return resource
    except BaseException as error:
        job.state = "FAILED"
        job.error = f"{type(error).__name__}: {error}"
        resource.status = "UNAVAILABLE"
        job.updated_at = _utcnow()
        raise


def _record_revision(
    session: Session,
    resource: Resource,
    job: ImportJob,
    *,
    sha: str,
    size: int,
    inspection: dict,
    location_path: str,
    scheme: str,
    is_managed: bool,
    verification_scope: str,
    members: list[dict],
) -> ResourceRevision:
    if job.source_kind == "register":
        from .runs import lock_storage_admission

        lock_storage_admission(session)
    revision = ResourceRevision(
        resource_id=resource.id,
        revision_no=1,
        content_sha256=sha,
        bytes=size,
        media_type=_media_type(resource.kind),
        schema=(inspection.get("payload") or {}).get("schema") if isinstance(inspection.get("payload"), dict) else None,
        scientific_meta={
            "inspection": inspection,
            "verification_scope": verification_scope,
            "resource_kind": resource.kind,
            "source_kind": job.source_kind,
            "metadata_verified": True,
            "payload_verified": verification_scope.startswith("FULL"),
        },
        raw_receipt=inspection.get("payload") if isinstance(inspection.get("payload"), dict) else None,
        created_by=job.created_by,
    )
    session.add(revision)
    session.flush()

    geometry = _geometry_from_inspection(resource.kind, inspection, sha)
    if geometry is not None:
        geometry.revision_id = revision.id
        session.add(geometry)

    location_path_resolved = location_path
    root = None if scheme == "remote" else _storage_root_for(session, Path(location_path))
    if scheme != "remote" and root is not None:
        location_path_resolved = str(Path(location_path).resolve())
    session.add(
        ResourceLocation(
            revision_id=revision.id,
            storage_root_id=root.id if root else None,
            scheme=scheme,
            path=location_path_resolved,
            size=size,
            verified_sha256=sha if verification_scope.startswith("FULL") else None,
            is_managed=is_managed,
            read_only=True,
        )
    )

    _ = members

    derived = (job.request or {}).get("derived_from_revision_id")
    if derived:
        session.add(
            LineageEdge(
                parent_revision_id=derived,
                child_revision_id=revision.id,
                relation="imported-derivative",
                detail={"job": job.id},
            )
        )
    return revision


def _finish(
    session: Session, job: ImportJob, resource: Resource, revision: ResourceRevision, correlation_id: str
) -> None:
    job.resource_id = resource.id
    job.state = "COMPLETED"
    job.error = None
    job.updated_at = _utcnow()
    audit(
        session,
        project_id=job.project_id,
        actor=job.created_by,
        action="import.complete",
        object_type="resource",
        object_id=resource.id,
        detail={"kind": resource.kind, "status": resource.status, "revision": revision.id},
        correlation_id=correlation_id,
    )


# ---------------------------------------------------------------- views


def component_kind(kind: str, inspection: dict) -> str:
    payload = inspection.get("payload") or {}
    if isinstance(payload, dict) and payload.get("version") == 2 and isinstance(payload.get("groups"), dict):
        if {"nx", "ny", "cos", "grad_mag"} <= payload["groups"].keys():
            return "lasagna"
    return {
        "ct": "ct",
        "image_volume": "ct",
        "fibres_afv": "fibres_afv",
        "afv_descriptor": "fibres_afv",
        "field_array": "field_array",
        "field_zarr": "field_array",
        "field_blocks_checkpoint": "field_array",
        "mesh": "mesh",
        "tifxyz_tiff": "tifxyz_tiff",
        "render": "render",
        "image_tiff": "render",
    }.get(kind, "other")


def resource_source(
    session: Session,
    resource: Resource,
    revision: ResourceRevision | None,
    *,
    include_paths: bool,
    locations=None,
    lasagna_source_path: str | None | object = _UNSET,
) -> dict:
    if revision is None:
        return {"kind": "unknown", "uri": None}
    inspection = (revision.scientific_meta or {}).get("inspection") or {}
    if locations is None:
        locations = list(
            session.scalars(
                select(ResourceLocation)
                .where(ResourceLocation.revision_id == revision.id)
                .order_by(ResourceLocation.id)
            )
        )
    streamed = inspection.get("streaming_lasagna") or inspection.get("streaming_field")
    uri = inspection.get("source_url") or inspection.get("url")
    remote = [item for item in locations if item.scheme in {"remote", "http", "https", "s3", "gs"}]
    local = [item for item in locations if item.scheme in {"local", "managed", "file", "workspace"}]
    if streamed or uri:
        kind = "remote"
    elif remote and local:
        kind = "mixed"
    else:
        kind = "remote" if remote else "local" if local else "unknown"
    if not include_paths:
        return {"kind": kind, "uri": None}
    if not uri and inspection.get("streaming_field") and local and local[0].is_managed:
        # Older streamed-field revisions keep the source URL only in their tiny, hash-bound descriptor.
        root = settings().data_root / "managed-data" / resource.project_id
        try:
            path = secure_join(root, str(Path(local[0].path).relative_to(root)), must_exist=True)
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("Not a descriptor file")
                raw = stream.read((1 << 20) + 1)
            if len(raw) <= 1 << 20 and hashlib.sha256(raw).hexdigest() == revision.content_sha256:
                import json

                source = json.loads(raw).get("source", {})
                uri = source.get("base_url") or source.get("url")
        except (ApiError, OSError, ValueError, AttributeError, TypeError):
            pass
    if not uri and not streamed:
        location = next(iter(remote or local), None)
        uri = location.path if location else None
        if inspection.get("local_lasagna_binding"):
            if lasagna_source_path is _UNSET:
                job = session.scalar(
                    select(ImportJob)
                    .where(
                        ImportJob.resource_id == resource.id,
                        ImportJob.source_kind == "register",
                        ImportJob.state == "COMPLETED",
                    )
                    .order_by(ImportJob.created_at.desc())
                )
                uri = job.source_path if job else uri
            elif lasagna_source_path is not None:
                uri = lasagna_source_path
    if uri and kind in {"remote", "mixed"}:
        uri = _sanitize_remote_url(uri)
    return {"kind": kind, "uri": uri}


def _sanitize_remote_url(uri: str | None) -> str | None:
    if not uri:
        return None
    try:
        parsed = urlsplit(uri)
        return (
            urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))
            if parsed.scheme in {"http", "https", "s3", "gs"} and parsed.hostname
            else None
        )
    except ValueError:
        return None


def resource_page(session: Session, rows: Sequence[Resource], *, include_paths: bool) -> list[dict]:
    if not rows:
        return []
    resource_ids = list(dict.fromkeys(row.id for row in rows))
    latest = (
        select(ResourceRevision.resource_id, func.max(ResourceRevision.revision_no).label("number"))
        .where(ResourceRevision.resource_id.in_(resource_ids))
        .group_by(ResourceRevision.resource_id)
        .subquery()
    )
    revisions = {
        item.resource_id: item
        for item in session.scalars(
            select(ResourceRevision).join(
                latest,
                (ResourceRevision.resource_id == latest.c.resource_id)
                & (ResourceRevision.revision_no == latest.c.number),
            )
        )
    }
    locations = {item.id: [] for item in revisions.values()}
    if locations:
        for location in session.scalars(
            select(ResourceLocation)
            .where(ResourceLocation.revision_id.in_(list(locations)))
            .order_by(ResourceLocation.id)
        ):
            locations[location.revision_id].append(location)
    lasagna_source_paths: dict[str, str] = {}
    if include_paths:
        lasagna_resource_ids = [
            resource_id
            for resource_id, rev in revisions.items()
            if ((rev.scientific_meta or {}).get("inspection") or {}).get("local_lasagna_binding")
        ]
        if lasagna_resource_ids:
            for resource_id, source_path in session.execute(
                select(ImportJob.resource_id, ImportJob.source_path)
                .where(
                    ImportJob.resource_id.in_(lasagna_resource_ids),
                    ImportJob.source_kind == "register",
                    ImportJob.state == "COMPLETED",
                )
                .order_by(ImportJob.resource_id, ImportJob.created_at.desc(), ImportJob.id.desc())
            ):
                if resource_id not in lasagna_source_paths:
                    lasagna_source_paths[resource_id] = source_path
    return [
        _resource_dict(
            session,
            row,
            revisions.get(row.id),
            include_paths,
            locations[revisions[row.id].id] if row.id in revisions else [],
            lasagna_source_path=lasagna_source_paths.get(row.id),
        )
        for row in rows
    ]


def resource_dict(session: Session, resource: Resource, *, include_paths: bool = False) -> dict:
    latest = session.scalar(
        select(ResourceRevision)
        .where(ResourceRevision.resource_id == resource.id)
        .order_by(ResourceRevision.revision_no.desc())
    )
    return _resource_dict(session, resource, latest, include_paths)


def _resource_dict(session, resource, latest, include_paths, locations=None, *, lasagna_source_path=_UNSET):
    return {
        "id": resource.id,
        "project_id": resource.project_id,
        "name": resource.name,
        "kind": resource.kind,
        "component_kind": component_kind(
            resource.kind, ((latest.scientific_meta or {}).get("inspection") or {}) if latest else {}
        ),
        "status": resource.status,
        "tags": resource.tags or [],
        "created_by": resource.created_by,
        "created_at": resource.created_at.isoformat(),
        "updated_at": resource.updated_at.isoformat(),
        "latest_revision_id": latest.id if latest else None,
        "latest_revision_no": latest.revision_no if latest else None,
        "verification_scope": (latest.scientific_meta or {}).get("verification_scope") if latest else None,
        "source": resource_source(
            session,
            resource,
            latest,
            include_paths=include_paths,
            locations=locations,
            lasagna_source_path=lasagna_source_path,
        ),
    }


def geometry_dict(geometry: GeometryRevision) -> dict:
    return {
        "frame_id": geometry.frame_id,
        "shape_zyx": geometry.shape_zyx,
        "origin_xyz_um": geometry.origin_xyz_um,
        "spacing_xyz_um": geometry.spacing_xyz_um,
        "ct_pyramid_level": geometry.ct_pyramid_level,
        "roi_zyx_half_open": geometry.roi_zyx_half_open,
        "field_roi_nodes_zyx_half_open": geometry.field_roi_nodes_zyx_half_open,
        "dtype": geometry.dtype,
        "sentinel": geometry.sentinel,
        "masks": geometry.masks,
        "support": geometry.support,
        "sheet_step": geometry.sheet_step,
        "raw_field_units": geometry.raw_field_units,
        "checks": geometry.checks,
    }


def revision_dict(session: Session, revision: ResourceRevision) -> dict:
    from .job_progress import read_progress

    resource = session.get(Resource, revision.resource_id)
    locations = list(session.scalars(select(ResourceLocation).where(ResourceLocation.revision_id == revision.id)))
    geometry = session.scalar(select(GeometryRevision).where(GeometryRevision.revision_id == revision.id))
    verifications = list(session.scalars(select(Verification).where(Verification.revision_id == revision.id)))
    return {
        "id": revision.id,
        "resource_id": revision.resource_id,
        "resource_name": resource.name if resource else None,
        "resource_kind": resource.kind if resource else None,
        "resource_status": resource.status if resource else None,
        "revision_no": revision.revision_no,
        "content_sha256": revision.content_sha256,
        "bytes": revision.bytes,
        "media_type": revision.media_type,
        "schema": revision.schema,
        "scientific_metadata": revision.scientific_meta,
        "raw_receipt_preserved": revision.raw_receipt is not None,
        "verification_progress": read_progress(resource.project_id, "verifications", revision.id) if resource else None,
        "created_by": revision.created_by,
        "created_at": revision.created_at.isoformat(),
        "geometry": geometry_dict(geometry) if geometry else None,
        "locations": [
            {
                "scheme": item.scheme,
                "path": item.path,
                "size": item.size,
                "is_managed": item.is_managed,
                "read_only": item.read_only,
                "verified_sha256": item.verified_sha256,
            }
            for item in locations
        ],
        "verifications": [
            {
                "id": item.id,
                "method": item.method,
                "status": item.status,
                "created_at": item.created_at.isoformat(),
            }
            for item in verifications
        ],
    }


def _import_job_dict(
    job: ImportJob,
    *,
    resource_payload: dict | None,
    progress: dict | None,
    include_paths: bool,
) -> dict:
    request = job.request or {}
    raw_url = request.get("source_url")
    if raw_url:
        source = _sanitize_remote_url(raw_url)
    elif (sanitized := _sanitize_remote_url(job.source_path)) is not None:
        source = sanitized
    else:
        source = (job.source_path or None) if include_paths else None
    return {
        "id": job.id,
        "project_id": job.project_id,
        "state": job.state,
        "source_kind": job.source_kind,
        "name": request.get("name"),
        "mode": job.source_kind,
        "source": source,
        "resource_id": job.resource_id,
        "producer_run_id": request.get("producer_run_id"),
        "progress": progress,
        "resource": resource_payload,
        "error": job.error,
        "created_by": job.created_by,
        "created_at": job.created_at.isoformat(),
        "updated_at": job.updated_at.isoformat(),
    }


def import_job_page(session: Session, jobs: Sequence[ImportJob], *, include_paths: bool = False) -> list[dict]:
    if not jobs:
        return []
    from .job_progress import read_progress

    resource_ids = list(dict.fromkeys(job.resource_id for job in jobs if job.resource_id))
    serialized_resources: dict[str, dict] = {}
    if resource_ids:
        resources = list(session.scalars(select(Resource).where(Resource.id.in_(resource_ids))))
        serialized_resources = {
            item["id"]: item for item in resource_page(session, resources, include_paths=include_paths)
        }
    return [
        _import_job_dict(
            job,
            resource_payload=serialized_resources.get(job.resource_id) if job.resource_id else None,
            progress=(
                None if job.state in TERMINAL_IMPORT_STATES else read_progress(job.project_id, "imports", job.id)
            ),
            include_paths=include_paths,
        )
        for job in jobs
    ]


def import_job_dict(session: Session, job: ImportJob, *, include_paths: bool = False) -> dict:
    from .job_progress import read_progress

    resource = session.get(Resource, job.resource_id) if job.resource_id else None
    return _import_job_dict(
        job,
        resource_payload=resource_dict(session, resource, include_paths=include_paths) if resource else None,
        progress=read_progress(job.project_id, "imports", job.id),
        include_paths=include_paths,
    )


# ---------------------------------------------------------------- resolution


def revision_scope(revision: ResourceRevision, path: Path | None) -> str | None:
    meta = revision.scientific_meta or {}
    scope = meta.get("verification_scope")
    # Older managed imports labelled files as trees. Their stored location includes the filename below r1.
    if (
        scope == "FULL_TREE_SHA256"
        and meta.get("source_kind") in {"upload", "copy"}
        and path is not None
        and path.parent.name == "r1"
        and path.parent.parent.name == revision.resource_id
    ):
        return "FULL_FILE_SHA256"
    return scope


def _check_registered_payload(
    revision: ResourceRevision, location: ResourceLocation, session: Session, project_id: str, *, rehash: bool
) -> None:
    from ..settings import settings

    config = settings()
    from .import_roots import effective_import_roots

    roots = effective_import_roots(session, project_id, config)
    if location.is_managed:
        roots.append(managed_data_root(project_id))
    scope = (revision.scientific_meta or {}).get("verification_scope")
    if scope not in {"FULL_FILE_SHA256", "FULL_TREE_SHA256"}:
        raise ApiError(409, "REGISTERED_PAYLOAD_UNVERIFIED", "registered source requires a fully verified reimport")
    inspection = (revision.scientific_meta or {}).get("inspection") or {}
    dependencies = inspection.get("registered_dependencies") or []
    if component_kind("receipt", inspection) == "lasagna" and (
        not dependencies or any("requested_path" not in record for record in dependencies)
    ):
        raise ApiError(409, "REGISTERED_PAYLOAD_UNVERIFIED", "Lasagna dependency identity requires a verified reimport")
    records = [{"path": location.path, "sha256": revision.content_sha256}, *dependencies]
    remaining = config.max_import_bytes
    for record in records:
        try:
            _, path = secure_import_path(roots, record.get("requested_path", record["path"]), must_exist=False)
            if str(path) != record["path"]:
                raise ApiError(
                    409, "REGISTERED_PAYLOAD_CHANGED", "registered dependency location changed; import a new revision"
                )
            if not path.exists() and record["sha256"] is None:
                continue
            if not path.exists():
                raise ApiError(409, "PAYLOAD_UNAVAILABLE", "registered payload or dependency is no longer present")
            if rehash and record is records[0] and path.is_dir() != (scope == "FULL_TREE_SHA256"):
                raise ApiError(409, "REGISTERED_PAYLOAD_CHANGED", "registered file or directory type changed")
            if path.is_file():
                if rehash:
                    actual, size = payload_sha(path, limit=remaining)
                else:
                    size = path.stat().st_size
            elif path.is_dir():
                if rehash:
                    actual, size, _ = _tree_digest(path, max_bytes=remaining)
                else:
                    size = sum(size for _, _, size in _tree_files(path, max_bytes=remaining))
            else:
                raise ApiError(409, "PAYLOAD_UNAVAILABLE", "registered payload is not a regular file or directory")
            remaining -= size
            if remaining < 0:
                raise ApiError(413, "PAYLOAD_TOO_LARGE", "registered payload exceeds the import byte budget")
            if rehash and actual != record["sha256"]:
                raise ApiError(409, "REGISTERED_PAYLOAD_CHANGED", "registered source changed; import a new revision")
        except OSError as error:
            raise ApiError(409, "PAYLOAD_UNAVAILABLE", "registered payload cannot be read") from error


def _linked_path(path: Path) -> bool:
    return any(part.is_symlink() for part in (*reversed(path.parents), path))


def resolve_revision_path(session: Session, project_id: str, revision_id: str) -> Path:
    revision = session.get(ResourceRevision, revision_id)
    if revision is None:
        raise ApiError(404, "REVISION_NOT_FOUND", "resource revision not found")
    resource = session.get(Resource, revision.resource_id)
    if resource is None or resource.project_id != project_id:
        raise ApiError(403, "FORBIDDEN", "revision is not part of this project")
    if resource.status != "AVAILABLE":
        raise ApiError(409, "RESOURCE_NOT_AVAILABLE", f"resource is {resource.status}")
    location = session.scalar(select(ResourceLocation).where(ResourceLocation.revision_id == revision.id))
    if location is None:
        raise ApiError(409, "LOCATION_MISSING", "revision has no resolvable location")
    if location.scheme == "remote":
        raise ApiError(
            409,
            "REMOTE_MATERIALIZATION_REQUIRED",
            "a remote reference must be mirrored locally before it can be an execution input",
        )
    path = Path(location.path)
    if location.is_managed and _linked_path(path):
        raise ApiError(422, "SYMLINK_REJECTED", "managed revisions cannot use symbolic links")
    if not path.exists():
        raise ApiError(409, "PAYLOAD_UNAVAILABLE", "payload location is no longer present")
    if ((revision.scientific_meta or {}).get("inspection") or {}).get("local_lasagna_binding"):
        _check_registered_payload(revision, location, session, project_id, rehash=False)
        path = secure_join(path, "bound.lasagna.json", must_exist=True)
    elif ((revision.scientific_meta or {}).get("inspection") or {}).get("streaming_lasagna"):
        for _ in _tree_files(path, max_bytes=MAX_METADATA_READ * 4):
            pass
        path = secure_join(path, "stream.lasagna.json", must_exist=True)
    elif not location.is_managed:
        _check_registered_payload(revision, location, session, project_id, rehash=False)
    inspection = (revision.scientific_meta or {}).get("inspection") or {}
    if component_kind("receipt", inspection) == "lasagna":
        # Descriptors select paths/URLs; compare their registered JSON without hashing channel bytes.
        if json_receipt(path)["payload"] != inspection.get("payload"):
            raise ApiError(
                409, "REGISTERED_METADATA_CHANGED", "Lasagna execution descriptor changed; import a new revision"
            )
    return path


def verify_revision(session: Session, revision: ResourceRevision, actor: str, correlation_id: str) -> Verification:
    from .job_progress import observe

    resource = session.get(Resource, revision.resource_id)
    with observe(resource.project_id, "verifications", revision.id, "Verifying resource payload"):
        return _verify_revision(session, revision, actor, correlation_id)


def _verify_revision(session: Session, revision: ResourceRevision, actor: str, correlation_id: str) -> Verification:
    location = session.scalar(select(ResourceLocation).where(ResourceLocation.revision_id == revision.id))
    scope = revision_scope(revision, Path(location.path) if location else None)
    status = "UNVERIFIED"
    raw: dict[str, Any] = {"scope": scope}
    if location and location.scheme == "remote":
        status = "REMOTE_UNVERIFIED"
    elif location:
        path = Path(location.path)
        if location.is_managed and _linked_path(path):
            status = "MISMATCH"
        elif not location.is_managed or ((revision.scientific_meta or {}).get("inspection") or {}).get(
            "local_lasagna_binding"
        ):
            try:
                resource = session.get(Resource, revision.resource_id)
                _check_registered_payload(revision, location, session, resource.project_id, rehash=True)
                status = "VERIFIED"
            except ApiError as error:
                status = (
                    "MISSING"
                    if error.code == "PAYLOAD_UNAVAILABLE"
                    else "METADATA_ONLY"
                    if error.code == "REGISTERED_PAYLOAD_UNVERIFIED"
                    else "MISMATCH"
                )
                raw["error"] = error.code
        elif not path.exists():
            status = "MISSING"
        elif scope in {"FULL_FILE_SHA256", "FULL_TREE_SHA256"} and path.is_dir() != (scope == "FULL_TREE_SHA256"):
            status = "MISMATCH"
        elif path.is_file() and path.stat().st_size <= HASH_FULL_LIMIT:
            sha, size = payload_sha(path)
            status = "VERIFIED" if sha == revision.content_sha256 else "MISMATCH"
            raw.update({"sha256": sha, "bytes": size})
        elif path.is_dir() and scope == "FULL_TREE_SHA256":
            sha, size, _ = _tree_digest(path, max_bytes=1 << 40)
            status = "VERIFIED" if sha == revision.content_sha256 else "MISMATCH"
            raw.update({"sha256": sha, "bytes": size})
        else:
            status = "METADATA_ONLY"
            raw["notice"] = "payload is too large; full snapshot verification requires an explicit archive"
    record = Verification(
        revision_id=revision.id,
        method="studio.reverify",
        status=status,
        receipt_sha256=digest(raw),
        raw=raw,
        created_by=actor,
    )
    session.add(record)
    session.flush()
    resource = session.get(Resource, revision.resource_id)
    audit(
        session,
        project_id=resource.project_id if resource else None,
        actor=actor,
        action="revision.verify",
        object_type="revision",
        object_id=revision.id,
        detail={"status": status},
        correlation_id=correlation_id,
    )
    return record


def lineage(session: Session, project_id: str, revision_id: str) -> dict:
    parents = list(session.scalars(select(LineageEdge).where(LineageEdge.child_revision_id == revision_id)))
    children = list(session.scalars(select(LineageEdge).where(LineageEdge.parent_revision_id == revision_id)))
    candidate_ids = {rid for edge in (*parents, *children) for rid in (edge.parent_revision_id, edge.child_revision_id)}
    allowed_project_revision: set[str] = set()
    if candidate_ids:
        allowed_project_revision = set(
            session.scalars(
                select(ResourceRevision.id)
                .join(Resource, Resource.id == ResourceRevision.resource_id)
                .where(
                    ResourceRevision.id.in_(candidate_ids),
                    Resource.project_id == project_id,
                )
            )
        )
    return {
        "revision_id": revision_id,
        "parents": [
            {"revision_id": edge.parent_revision_id, "relation": edge.relation, "detail": edge.detail}
            for edge in parents
            if edge.parent_revision_id in allowed_project_revision
        ],
        "children": [
            {"revision_id": edge.child_revision_id, "relation": edge.relation, "detail": edge.detail}
            for edge in children
            if edge.child_revision_id in allowed_project_revision
        ],
    }
