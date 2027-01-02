"""Project-owned catalog of existing mesh products and bounded display reads."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

from fastapi.responses import Response
from sprezzatura.worker import PRODUCTS, QueueError
from sqlalchemy import func, select

from ..errors import ApiError
from ..models import Attempt, AuditEvent, Run
from ..storage import ProductResponse, secure_join
from . import engine as engine_service
from . import science
from .paths import data_root, mesh_output_path

MODES = ("3d", "flat", "3d-ct", "flat-ct")
_UNSET = object()
_NATIVE_RUN_RE = re.compile(r"^[0-9a-f]{32}$")


@dataclass(frozen=True)
class NativeViewerRun:
    id: str
    project_id: str
    folder: Path
    state: dict
    created_at: datetime | None = None


def _native_committed_products(state: dict) -> dict[str, str]:
    status = state.get("status")
    if status not in {"SUCCEEDED", "PAUSED"} and "publication_attempt_id" not in state:
        return {}
    products = state.get("products")
    return products if isinstance(products, dict) else {}


def _native_obj_names(state: dict) -> list[str]:
    products = _native_committed_products(state)
    names = [name for name in products if name.endswith(".obj")]

    def rank(name: str) -> tuple[int, str]:
        if name == "uv.obj":
            return (0, name)
        if name == "mesh.obj":
            return (1, name)
        if name.endswith("~uv.obj"):
            return (2, name)
        if name.endswith("~mesh.obj"):
            return (3, name)
        return (4, name)

    return sorted(names, key=rank)


def _native_product_checksums(state: dict) -> dict[str, str]:
    return {
        PRODUCTS.get(name, name.replace("~", "/")): digest_hex
        for name, digest_hex in _native_committed_products(state).items()
    }


def _native_run_name(run_id: str, state: dict) -> str:
    products = _native_committed_products(state)
    operation = str(state.get("operation") or state.get("command") or "native")
    if operation == "run":
        if any(name == "uv.obj" or name.endswith("~uv.obj") for name in products):
            label = "flatten"
        elif any(name == "mesh.obj" or name.endswith("~mesh.obj") for name in products):
            label = "extract"
        else:
            label = operation
    else:
        label = operation
    return f"{label} · {run_id[:8]}"


def _format_viewer_run(run: Run | NativeViewerRun) -> dict:
    if isinstance(run, NativeViewerRun):
        return {
            "id": run.id,
            "project_id": run.project_id,
            "name": _native_run_name(run.id, run.state),
            "source": "native",
            "status": str(run.state.get("status") or "UNKNOWN"),
            "operation": str(run.state.get("operation") or ""),
            "command": str(run.state.get("command") or ""),
            "created_at": run.created_at.isoformat() if run.created_at else "",
        }
    return {
        "id": run.id,
        "project_id": run.project_id,
        "name": run.name,
        "source": "legacy",
        "status": run.state,
        "operation": run.operation_id,
        "command": run.operation_id,
        "created_at": run.created_at.isoformat() if run.created_at else "",
    }


def authorized_viewer_run(session, project_id: str, run_id: str) -> Run | NativeViewerRun:
    run = session.get(Run, run_id)
    if run is not None:
        if run.project_id != project_id:
            raise ApiError(404, "RUN_NOT_FOUND", "Run not found")
        return run
    if not _NATIVE_RUN_RE.fullmatch(run_id):
        raise ApiError(404, "RUN_NOT_FOUND", "Run not found")
    created_at = session.scalar(
        select(func.max(AuditEvent.created_at)).where(
            AuditEvent.project_id == project_id,
            AuditEvent.action == "engine.submit",
            AuditEvent.object_type == "engine_run",
            AuditEvent.object_id == run_id,
        )
    )
    if created_at is None:
        raise ApiError(404, "RUN_NOT_FOUND", "Run not found")
    project_folder = engine_service.existing_project_dir(project_id)
    if project_folder is None:
        raise ApiError(404, "RUN_NOT_FOUND", "Run not found")
    folder = project_folder / run_id
    if not (folder / "current.json").is_file():
        raise ApiError(404, "RUN_NOT_FOUND", "Run not found")
    try:
        state = engine_service.queue().status(folder)
    except QueueError as error:
        if error.code == "ENGINE_RECEIPT":
            raise ApiError(409, "MESH_DISPLAY_UNAVAILABLE", "Native engine receipt is invalid.") from error
        raise ApiError(404, "RUN_NOT_FOUND", "Run not found") from error
    return NativeViewerRun(id=run_id, project_id=project_id, folder=folder, state=state, created_at=created_at)


def get_viewer_run(session, project_id: str, run_id: str) -> dict:
    return _format_viewer_run(authorized_viewer_run(session, project_id, run_id))


def _sort_timestamp(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.min.replace(tzinfo=UTC)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def list_viewer_runs(session, project_id: str, limit: int, offset: int) -> tuple[list[dict], bool]:
    target = offset + limit + 1
    entries: list[tuple[datetime, str, dict]] = []
    legacy_runs = session.scalars(
        select(Run).where(Run.project_id == project_id).order_by(Run.created_at.desc(), Run.id.desc()).limit(target)
    ).all()
    for run in legacy_runs:
        item = _format_viewer_run(run)
        entries.append((_sort_timestamp(run.created_at), item["id"], item))

    native_has_more = False
    try:
        project_folder = engine_service.existing_project_dir(project_id)
    except (ApiError, QueueError, OSError):
        project_folder = None
    if project_folder is not None:
        try:
            client = engine_service.queue()
        except ApiError:
            client = None
        if client is not None:
            batch_size = max(target, 50)
            max_native_scan = max(target * 4, 200)
            native_entries: list[tuple[datetime, str, dict]] = []
            after_id: int | None = None
            scanned = 0
            while len(native_entries) < target and scanned < max_native_scan:
                latest_stmt = (
                    select(func.max(AuditEvent.id).label("latest_id"))
                    .where(
                        AuditEvent.project_id == project_id,
                        AuditEvent.action == "engine.submit",
                        AuditEvent.object_type == "engine_run",
                    )
                    .group_by(AuditEvent.object_id)
                )
                if after_id is not None:
                    latest_stmt = latest_stmt.having(func.max(AuditEvent.id) < after_id)
                latest = latest_stmt.subquery()
                page_stmt = (
                    select(AuditEvent.object_id, AuditEvent.id, AuditEvent.created_at)
                    .join(latest, AuditEvent.id == latest.c.latest_id)
                    .order_by(AuditEvent.id.desc())
                    .limit(batch_size + 1)
                )
                batch = session.execute(page_stmt).all()
                has_more_in_query = len(batch) > batch_size
                rows = batch[:batch_size]
                if not rows:
                    native_has_more = False
                    break
                stopped_mid_batch = False
                for run_id, event_id, created_at in rows:
                    if scanned >= max_native_scan:
                        native_has_more = True
                        stopped_mid_batch = True
                        break
                    after_id = event_id
                    if not _NATIVE_RUN_RE.fullmatch(run_id):
                        continue
                    folder = project_folder / run_id
                    if not (folder / "current.json").is_file():
                        continue
                    scanned += 1
                    try:
                        state = client.status(folder)
                    except (QueueError, ApiError, OSError):
                        continue
                    if not _native_obj_names(state):
                        continue
                    item = _format_viewer_run(
                        NativeViewerRun(
                            id=run_id, project_id=project_id, folder=folder, state=state, created_at=created_at
                        )
                    )
                    native_entries.append((_sort_timestamp(created_at), item["id"], item))
                    if len(native_entries) >= target:
                        stopped_mid_batch = True
                        break
                if stopped_mid_batch:
                    break
                if not has_more_in_query:
                    native_has_more = False
                    break
                if scanned >= max_native_scan:
                    native_has_more = True
                    break
            entries.extend(native_entries)

    entries.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    page = [entry[2] for entry in entries[offset : offset + limit]]
    return page, len(entries) > offset + limit or native_has_more


def _latest_attempt(session, run):
    return session.scalar(select(Attempt).where(Attempt.run_id == run.id).order_by(Attempt.attempt_no.desc()).limit(1))


def _uncommitted_ok(run, attempt) -> bool:
    return not (
        run.state in {"QUEUED", "DISPATCHED", "RUNNING", "STOP_REQUESTED", "RECONCILIATION_REQUIRED"}
        or not attempt
        or attempt.state != "EXITED"
    )


def output_root(session, run, *, attempt=_UNSET) -> Path:
    if attempt is _UNSET:
        attempt = _latest_attempt(session, run)
    chosen = ((attempt.compiled or {}).get("output_path") if attempt else None) or (run.frozen_request or {}).get(
        "output"
    )
    if not chosen:
        return mesh_output_path(run, read_only=True)
    workspace = data_root() / "workspaces" / run.id
    try:
        return secure_join(workspace, str(Path(chosen).relative_to(workspace)))
    except ValueError:
        raise ApiError(409, "MESH_OUTPUT_INVALID", "Mesh output is outside its assigned workspace.") from None


def _request_context(session, run) -> tuple[Path, bool]:
    attempt = _latest_attempt(session, run)
    return output_root(session, run, attempt=attempt), _uncommitted_ok(run, attempt)


ENCODED = 256 << 20


def _read(path: Path, *, limit: int = ENCODED) -> bytes:
    """Bounded, race-checked read of a committed original for download (no decoding)."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError("Display file exceeds its byte budget")
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
    if len(raw) > limit or signature(before) != signature(after) or signature(after) != signature(path.lstat()):
        raise ValueError("Display source changed")
    return raw


def signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def candidates(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    result = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        relative = Path(directory).relative_to(root)
        dirs[:] = [
            d
            for d in sorted(dirs)
            if not d.startswith(".")
            and not (Path(directory) / d).is_symlink()
            and len(relative.parts) < 4
            and (relative.parts or d in {"flat", "meshes", "surfaces", "original"})
        ]
        for name in sorted(files):
            path = Path(directory) / name
            if path.is_symlink():
                continue
            if name.endswith(".obj") and not (relative.parts[:1] == ("flat",) and name.endswith("-flat.obj")):
                result.append(path)
            elif name == "map.npz" and (path.parent / "LEVEL.json").is_file():
                result.append(path)
        if len(result) > 10_000:
            raise ApiError(413, "VIEWER_CATALOG_BUDGET", "Mesh catalog exceeds its bounded inventory")
    return sorted(result)


def _compute_binding(root: Path, files: list[Path | str]) -> tuple[str, list[Path]]:
    tracked: list[Path] = []
    signatures = []
    for item in files:
        safe = secure_join(root, str(Path(item).relative_to(root)))
        tracked.append(safe)
        if not safe.exists():
            signatures.append([str(safe.relative_to(root)), None])
            continue
        info = safe.stat()
        signatures.append([str(safe.relative_to(root)), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns])
    return hashlib.sha256(json.dumps(signatures).encode()).hexdigest(), tracked


def _assemble_model(
    root: Path,
    path: Path,
    relative: str,
    info: os.stat_result,
    found: dict,
    *,
    public_name: str | None = None,
    native_checksums: dict[str, str] | None = None,
    expected_sha256: str | None = None,
) -> dict:
    display_name = public_name or relative
    model = dict(
        id=hashlib.sha256(display_name.encode()).hexdigest()[:32],
        name=display_name,
        path=display_name,
        format=found["format"],
        bytes=info.st_size,
        modes={},
        _path=path,
        _root=root,
        _family=found["family"],
        _signature=signature(info),
    )
    if native_checksums is not None:
        model["_native_checksums"] = native_checksums
    if expected_sha256 is not None:
        model["_expected_sha256"] = expected_sha256
    if found.get("faces") is not None:
        model["faces"] = found["faces"]
    if found.get("notice"):
        model["notice"] = found["notice"]
    if found.get("texture"):
        model["texture"] = found["texture"]
    error, texture_error = found.get("error"), found.get("texture_error")
    flat, textured = found.get("flat") is True, found.get("textured") is True
    binding, tracked = _compute_binding(root, found["files"])
    model["_files"] = tracked
    model["binding"] = binding
    for mode in MODES:
        reason = error or (
            "Flattening unavailable"
            if "flat" in mode and not flat
            else texture_error or ("CT texture unavailable" if not textured else None)
            if "ct" in mode
            else None
        )
        model["modes"][mode] = dict(available=reason is None, reason=reason)
    return model


def _native_entries(
    run: NativeViewerRun, mesh: str | None = None
) -> tuple[Path, dict[str, str], list[tuple[Path, str, str]]]:
    root = run.folder / "work" / "product"
    checksums = _native_product_checksums(run.state)
    obj_names = _native_obj_names(run.state)
    canonical = mesh[:-9] + ".obj" if mesh and mesh.endswith("-flat.obj") else mesh
    result: list[tuple[Path, str, str]] = []
    for product_name in obj_names:
        rel_path = PRODUCTS.get(product_name, product_name.replace("~", "/"))
        if mesh and product_name not in {mesh, canonical} and rel_path not in {mesh, canonical}:
            continue
        try:
            safe_path = secure_join(root, rel_path, must_exist=True)
        except (OSError, ValueError, ApiError):
            continue
        result.append((safe_path, product_name, rel_path))
    return root, checksums, result


def describe(
    session,
    run,
    path: Path,
    *,
    root: Path | None = None,
    uncommitted_ok: bool | None = None,
    public_name: str | None = None,
    native_checksums: dict[str, str] | None = None,
) -> dict:
    if isinstance(run, NativeViewerRun):
        if root is None:
            root = run.folder / "work" / "product"
        if native_checksums is None:
            native_checksums = _native_product_checksums(run.state)
        uncommitted_ok = False
    elif root is None or uncommitted_ok is None:
        ctx_root, ctx_uncommitted = _request_context(session, run)
        if root is None:
            root = ctx_root
        if uncommitted_ok is None:
            uncommitted_ok = ctx_uncommitted
    relative = str(path.relative_to(root))
    path = secure_join(root, relative, must_exist=True)
    info = path.stat()
    # Publication records, archives and textures are read in the CLI image.
    call_args = {"root": str(root), "path": str(path), "uncommitted_ok": uncommitted_ok}
    if native_checksums is not None:
        call_args["native_checksums"] = native_checksums
    found = science.call("mesh.describe", **call_args)
    return _assemble_model(
        root,
        path,
        relative,
        info,
        found,
        public_name=public_name,
        native_checksums=native_checksums,
        expected_sha256=native_checksums.get(relative) if native_checksums is not None else None,
    )


def public(model: dict) -> dict:
    return {key: value for key, value in model.items() if not key.startswith("_")}


def list_models(session, run, limit: int, offset: int, mesh: str | None = None) -> tuple[list[dict], bool]:
    if isinstance(run, NativeViewerRun):
        root, checksums, native_items = _native_entries(run, mesh)
        entries: list[tuple[Path, str, str, os.stat_result]] = []
        for safe_path, product_name, rel_path in native_items[offset : offset + limit]:
            try:
                info = safe_path.stat()
            except OSError:
                continue
            entries.append((safe_path, product_name, rel_path, info))
        values = []
        if entries:
            try:
                described = science.call(
                    "mesh.describe_batch",
                    root=str(root),
                    paths=[str(safe_path) for safe_path, _, _, _ in entries],
                    uncommitted_ok=False,
                    native_checksums=checksums,
                )
            except (OSError, ValueError, ApiError):
                described = []
            for (safe_path, product_name, rel_path, info), found in zip(entries, described):
                if not isinstance(found, dict):
                    continue
                try:
                    values.append(
                        public(
                            _assemble_model(
                                root,
                                safe_path,
                                rel_path,
                                info,
                                found,
                                public_name=product_name,
                                native_checksums=checksums,
                                expected_sha256=checksums.get(rel_path),
                            )
                        )
                    )
                except (OSError, ValueError, ApiError):
                    continue
        return values, len(native_items) > offset + limit

    root, uncommitted_ok = _request_context(session, run)
    paths = candidates(root)
    if mesh:
        canonical = mesh[:-9] + ".obj" if mesh.endswith("-flat.obj") else mesh
        paths = [p for p in paths if str(p.relative_to(root)) in {mesh, canonical}]
    entries_legacy: list[tuple[Path, str, os.stat_result]] = []
    for path in paths[offset : offset + limit]:
        try:
            relative = str(path.relative_to(root))
            safe_path = secure_join(root, relative, must_exist=True)
            info = safe_path.stat()
        except (OSError, ValueError, ApiError):
            continue  # Unsafe filesystem entries never become selectable resources.
        entries_legacy.append((safe_path, relative, info))
    values = []
    if entries_legacy:
        try:
            described = science.call(
                "mesh.describe_batch",
                root=str(root),
                paths=[str(safe_path) for safe_path, _, _ in entries_legacy],
                uncommitted_ok=uncommitted_ok,
            )
        except (OSError, ValueError, ApiError):
            described = []
        for (safe_path, relative, info), found in zip(entries_legacy, described):
            if not isinstance(found, dict):
                continue
            try:
                values.append(public(_assemble_model(root, safe_path, relative, info, found)))
            except (OSError, ValueError, ApiError):
                continue  # Unsafe filesystem entries never become selectable resources.
    return values, len(paths) > offset + limit


def resolve_model(
    session,
    run,
    model_id: str,
    *,
    root: Path | None = None,
    uncommitted_ok: bool | None = None,
) -> dict:
    if isinstance(run, NativeViewerRun):
        native_root, checksums, native_items = _native_entries(run)
        for safe_path, product_name, _rel_path in native_items:
            if hashlib.sha256(product_name.encode()).hexdigest()[:32] == model_id:
                return describe(
                    session,
                    run,
                    safe_path,
                    root=native_root,
                    uncommitted_ok=False,
                    public_name=product_name,
                    native_checksums=checksums,
                )
        raise ApiError(404, "MESH_MODEL_NOT_FOUND", "Mesh model not found in this run")

    if root is None or uncommitted_ok is None:
        ctx_root, ctx_uncommitted = _request_context(session, run)
        if root is None:
            root = ctx_root
        if uncommitted_ok is None:
            uncommitted_ok = ctx_uncommitted
    for path in candidates(root):
        relative = str(path.relative_to(root))
        if hashlib.sha256(relative.encode()).hexdigest()[:32] == model_id:
            return describe(session, run, path, root=root, uncommitted_ok=uncommitted_ok)
    raise ApiError(404, "MESH_MODEL_NOT_FOUND", "Mesh model not found in this run")


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    if not if_none_match:
        return False
    for raw_tag in if_none_match.split(","):
        tag = raw_tag.strip()
        if tag == "*":
            return True
        if tag.startswith("W/"):
            tag = tag[2:].strip()
        if tag == etag:
            return True
    return False


def component(
    session,
    run,
    model_id: str,
    part: str,
    *,
    ranged: bool = False,
    if_none_match: str | None = None,
) -> Response:
    try:
        model = resolve_model(session, run, model_id)
        if part != "original" and not model["modes"]["3d"]["available"]:
            raise ValueError(model["modes"]["3d"]["reason"])
        if part == "texture" and not model["modes"]["3d-ct"]["available"]:
            raise ValueError(model["modes"]["3d-ct"]["reason"])
        etag = f'"{model["binding"]}-{part}"'
        headers = {
            "X-Studio-Mesh-Binding": model["binding"],
            "ETag": etag,
            "Accept-Ranges": "bytes",
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, no-cache",
        }
        if _etag_matches(if_none_match, etag):
            return Response(status_code=304, headers=headers)
        if part == "original":
            stream = os.fdopen(os.open(model["_path"], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb")
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or signature(info) != model["_signature"]:
                stream.close()
                raise ValueError("Original changed before download")
            headers["Content-Length"] = str(info.st_size)
            headers["Content-Disposition"] = "attachment; filename*=utf-8''" + quote(model["_path"].name)

            return ProductResponse(stream, media_type="application/octet-stream", headers=headers)
        if model["_family"] == "obj" and part == "geometry":
            raw = _read(model["_path"])
            if model.get("_expected_sha256") and hashlib.sha256(raw).hexdigest() != model["_expected_sha256"]:
                raise ValueError("Published display file checksum differs")
            media = "text/plain" if model["_path"].suffix == ".obj" else "application/octet-stream"
            headers["Content-Disposition"] = 'attachment; filename="mesh' + model["_path"].suffix + '"'
        else:
            dimensions = model.get("texture")
            render_args = {
                "root": str(model["_root"]),
                "path": str(model["_path"]),
                "family": model["_family"],
                "part": part,
                "texture_size": [dimensions["width"], dimensions["height"]] if dimensions else None,
            }
            if "_native_checksums" in model:
                render_args["native_checksums"] = model["_native_checksums"]
            raw, media = science.call_bytes("mesh.render", **render_args)
        current_binding, _ = _compute_binding(model["_root"], model["_files"])
        if current_binding != model["binding"]:
            raise ValueError("Display source changed while reading")
        if ranged:
            stream = tempfile.TemporaryFile()
            try:
                stream.write(raw)
                stream.seek(0)
                return ProductResponse(stream, media_type=media, headers=headers)
            except BaseException:
                stream.close()
                raise
        return Response(raw, media_type=media, headers=headers)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
        raise ApiError(409, "MESH_DISPLAY_UNAVAILABLE", str(error)[:250]) from error
