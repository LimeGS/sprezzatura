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


def output_root(session, run) -> Path:
    attempt = session.scalar(
        select(Attempt).where(Attempt.run_id == run.id).order_by(Attempt.attempt_no.desc()).limit(1)
    )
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


def describe(session, run, path: Path) -> dict:
    root = output_root(session, run)
    relative = str(path.relative_to(root))
    path = secure_join(root, relative, must_exist=True)
    info = path.stat()
    model = dict(
        id=hashlib.sha256(relative.encode()).hexdigest()[:32],
        name=relative,
        path=relative,
        format="obj",
        bytes=info.st_size,
        modes={},
        _path=path,
        _family="obj",
        _signature=signature(info),
    )
    attempt = session.scalar(
        select(Attempt).where(Attempt.run_id == run.id).order_by(Attempt.attempt_no.desc()).limit(1)
    )
    uncommitted_ok = not (
        run.state in {"QUEUED", "DISPATCHED", "RUNNING", "STOP_REQUESTED", "RECONCILIATION_REQUIRED"}
        or not attempt
        or attempt.state != "EXITED"
    )
    # Publication records, archives and textures are read in the CLI image.
    found = science.call("mesh.describe", root=str(root), path=str(path), uncommitted_ok=uncommitted_ok)
    model.update(format=found["format"], _family=found["family"])
    if found.get("faces") is not None:
        model["faces"] = found["faces"]
    if found.get("notice"):
        model["notice"] = found["notice"]
    if found.get("texture"):
        model["texture"] = found["texture"]
    error, texture_error = found.get("error"), found.get("texture_error")
    flat, textured = found.get("flat") is True, found.get("textured") is True
    signatures = []
    for file in (Path(item) for item in found["files"]):
        safe = secure_join(root, str(file.relative_to(root)))
        if not safe.exists():
            signatures.append([str(safe.relative_to(root)), None])
            continue
        info = safe.stat()
        signatures.append([str(safe.relative_to(root)), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns])
    model["binding"] = hashlib.sha256(json.dumps(signatures).encode()).hexdigest()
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


def public(model: dict) -> dict:
    return {key: value for key, value in model.items() if not key.startswith("_")}


def list_models(session, run, limit: int, offset: int, mesh: str | None = None) -> tuple[list[dict], bool]:
    root = output_root(session, run)
    paths = candidates(root)
    if mesh:
        canonical = mesh[:-9] + ".obj" if mesh.endswith("-flat.obj") else mesh
        paths = [p for p in paths if str(p.relative_to(root)) in {mesh, canonical}]
    values = []
    for path in paths[offset : offset + limit]:
        try:
            values.append(public(describe(session, run, path)))
        except (OSError, ValueError, ApiError):
            continue  # Unsafe filesystem entries never become selectable resources.
    return values, len(paths) > offset + limit


def resolve_model(session, run, model_id: str) -> dict:
    root = output_root(session, run)
    for path in candidates(root):
        relative = str(path.relative_to(root))
        if hashlib.sha256(relative.encode()).hexdigest()[:32] == model_id:
            return describe(session, run, path)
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
                root=str(output_root(session, run)),
                path=str(model["_path"]),
                family=model["_family"],
                part=part,
                texture_size=[dimensions["width"], dimensions["height"]] if dimensions else None,
            )
        if resolve_model(session, run, model_id)["binding"] != model["binding"]:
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
