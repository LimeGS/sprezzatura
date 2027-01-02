"""Project-owned catalog of existing mesh products and bounded display reads."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path
from urllib.parse import quote

from fastapi.responses import Response
from sqlalchemy import select

from ..errors import ApiError
from ..models import Attempt
from ..storage import ProductResponse, secure_join
from . import science
from .paths import data_root, mesh_output_path

MODES = ("3d", "flat", "3d-ct", "flat-ct")
_UNSET = object()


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


def _assemble_model(root: Path, path: Path, relative: str, info: os.stat_result, found: dict) -> dict:
    model = dict(
        id=hashlib.sha256(relative.encode()).hexdigest()[:32],
        name=relative,
        path=relative,
        format=found["format"],
        bytes=info.st_size,
        modes={},
        _path=path,
        _root=root,
        _family=found["family"],
        _signature=signature(info),
    )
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


def describe(
    session,
    run,
    path: Path,
    *,
    root: Path | None = None,
    uncommitted_ok: bool | None = None,
) -> dict:
    if root is None or uncommitted_ok is None:
        ctx_root, ctx_uncommitted = _request_context(session, run)
        if root is None:
            root = ctx_root
        if uncommitted_ok is None:
            uncommitted_ok = ctx_uncommitted
    relative = str(path.relative_to(root))
    path = secure_join(root, relative, must_exist=True)
    info = path.stat()
    # Publication records, archives and textures are read in the CLI image.
    found = science.call("mesh.describe", root=str(root), path=str(path), uncommitted_ok=uncommitted_ok)
    return _assemble_model(root, path, relative, info, found)


def public(model: dict) -> dict:
    return {key: value for key, value in model.items() if not key.startswith("_")}


def list_models(session, run, limit: int, offset: int, mesh: str | None = None) -> tuple[list[dict], bool]:
    root, uncommitted_ok = _request_context(session, run)
    paths = candidates(root)
    if mesh:
        canonical = mesh[:-9] + ".obj" if mesh.endswith("-flat.obj") else mesh
        paths = [p for p in paths if str(p.relative_to(root)) in {mesh, canonical}]
    entries: list[tuple[Path, str, os.stat_result]] = []
    for path in paths[offset : offset + limit]:
        try:
            relative = str(path.relative_to(root))
            safe_path = secure_join(root, relative, must_exist=True)
            info = safe_path.stat()
        except (OSError, ValueError, ApiError):
            continue  # Unsafe filesystem entries never become selectable resources.
        entries.append((safe_path, relative, info))
    values = []
    if entries:
        try:
            described = science.call(
                "mesh.describe_batch",
                root=str(root),
                paths=[str(safe_path) for safe_path, _, _ in entries],
                uncommitted_ok=uncommitted_ok,
            )
        except (OSError, ValueError, ApiError):
            described = []
        for (safe_path, relative, info), found in zip(entries, described):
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
            media = "text/plain" if model["_path"].suffix == ".obj" else "application/octet-stream"
            headers["Content-Disposition"] = 'attachment; filename="mesh' + model["_path"].suffix + '"'
        else:
            dimensions = model.get("texture")
            raw, media = science.call_bytes(
                "mesh.render",
                root=str(model["_root"]),
                path=str(model["_path"]),
                family=model["_family"],
                part=part,
                texture_size=[dimensions["width"], dimensions["height"]] if dimensions else None,
            )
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
