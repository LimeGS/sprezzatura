"""Path-safe storage primitives.

Every managed path passes through this module.  Import roots are read-only;
workspaces are the only writable run area.  Symlinks and path traversal are
rejected, and payload verification is explicitly separate from metadata
verification.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from fastapi.responses import FileResponse

from .errors import ApiError

MAX_WALK_FILES = 200_000
MAX_METADATA_READ = 8 << 20


class ProductResponse(FileResponse):
    """Keep the verified file open across range handling and disconnects."""

    def __init__(self, stream, **kwargs):
        self.stream = stream
        super().__init__(f"/dev/fd/{stream.fileno()}", stat_result=os.fstat(stream.fileno()), **kwargs)

    async def __call__(self, scope, receive, send):
        async def checked_send(message):
            if message.get("body"):
                current = os.fstat(self.stream.fileno())
                if (current.st_size, current.st_mtime_ns) != (self.stat_result.st_size, self.stat_result.st_mtime_ns):
                    raise ValueError("Original changed during download")
            await send(message)

        with self.stream:
            # The descriptor must stay open until the last byte has been sent.
            await super().__call__({**scope, "extensions": {}}, receive, checked_send)


def _reject_parts(relative: str) -> None:
    if "\x00" in relative:
        raise ApiError(422, "UNSAFE_PATH", "NUL byte in path")
    path = Path(relative)
    if path.is_absolute() or any(part == ".." for part in path.parts):
        raise ApiError(422, "UNSAFE_PATH", "path traversal is not allowed", field_path="path")


def secure_join(root: Path, relative: str, *, must_exist: bool = False) -> Path:
    _reject_parts(relative)
    root = root.expanduser().resolve()
    candidate = (root / relative).resolve()
    if candidate != root and not candidate.is_relative_to(root):
        raise ApiError(422, "UNSAFE_PATH", "path escapes the managed root", field_path="path")
    current = root
    for part in Path(relative).parts:
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if must_exist:
                raise ApiError(404, "NOT_FOUND", f"missing path: {relative}")
            break
        if stat.S_ISLNK(info.st_mode):
            raise ApiError(422, "SYMLINK_REJECTED", "symlinks are not allowed in managed paths", field_path="path")
    if must_exist and not candidate.exists():
        raise ApiError(404, "NOT_FOUND", f"missing path: {relative}")
    return candidate


def secure_import_path(roots: Iterable[Path], requested: str, *, must_exist: bool = True) -> tuple[Path, Path]:
    # Absolute paths are legitimate imports; the resolved root check is the boundary.
    if "\x00" in requested:
        raise ApiError(422, "UNSAFE_PATH", "NUL byte in path")
    target = Path(requested).expanduser()
    for root in roots:
        root = root.resolve()
        lexical = target if target.is_absolute() else root / target
        candidate = lexical.resolve() if target.is_absolute() else (root / requested).resolve()
        if candidate == root or candidate.is_relative_to(root):
            if not lexical.is_relative_to(root):
                raise ApiError(403, "IMPORT_PATH_ALIAS", "use the canonical path inside an authorized import root")
            if must_exist and not candidate.exists():
                raise ApiError(404, "IMPORT_NOT_FOUND", "import path does not exist")
            if candidate.exists():
                _reject_symlinks(lexical, root)
            return root, candidate
    raise ApiError(403, "IMPORT_OUTSIDE_ROOTS", "path is outside every authorized import root")


def _reject_symlinks(path: Path, root: Path) -> None:
    current = root
    relative = path.relative_to(root)
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ApiError(422, "SYMLINK_REJECTED", "symlinks are not accepted in imports")
    if path.is_file() and path.stat().st_nlink > 1:
        raise ApiError(422, "HARDLINK_REJECTED", "hard-linked import payloads are not accepted")


def file_sha256(path: Path, *, chunk: int = 1 << 20, limit: int | None = None) -> tuple[str, int]:
    from .services.job_progress import hashing, report

    hasher = hashlib.sha256()
    size = 0
    with hashing(path, path.stat().st_size), path.open("rb") as stream:
        while True:
            block = stream.read(chunk)
            if not block:
                break
            if limit is not None and size + len(block) > limit:
                raise ApiError(413, "PAYLOAD_TOO_LARGE", "payload exceeds the configured limit")
            hasher.update(block)
            size += len(block)
            report(size)
    return hasher.hexdigest(), size


def zarr_metadata(root: Path) -> dict | None:
    """OME/Zarr geometry (spacing, origin, levels), interpreted in the CLI image."""
    from .services import science

    return science.call("geometry.zarr_inventory", root=str(root))


def npy_header(path: Path) -> dict:
    with path.open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ApiError(422, "UNSUPPORTED_NPY", f"unsupported NPY version {version}")
    if dtype.hasobject:
        raise ApiError(422, "PICKLE_REJECTED", "object arrays are not accepted")
    return {"kind": "npy", "shape": list(shape), "dtype": dtype.str, "fortran": fortran}


def npz_manifest(path: Path) -> dict:
    import zipfile

    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        if len(infos) > 4096:
            raise ApiError(422, "ARCHIVE_TOO_LARGE", "NPZ contains too many members")
        total = sum(info.file_size for info in infos)
        if total > 8 << 30:
            raise ApiError(413, "ARCHIVE_TOO_LARGE", "NPZ uncompressed size exceeds the limit")
        for info in infos:
            if info.filename.startswith("/") or ".." in Path(info.filename).parts:
                raise ApiError(422, "UNSAFE_ARCHIVE", "NPZ member path is unsafe")
        return {
            "kind": "npz",
            "members": [{"name": item.filename, "bytes": item.file_size} for item in infos],
            "uncompressed_bytes": total,
        }


def sqlite_manifest(path: Path) -> dict:
    import sqlite3

    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    try:
        connection = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as error:
        raise ApiError(422, "INVALID_SQLITE", f"cannot open read-only ledger: {error}") from error
    try:
        tables = [
            row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        ]
        counts = {}
        for table in tables[:64]:
            if not table.replace("_", "").isalnum():
                continue
            counts[table] = connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        return {"kind": "sqlite", "tables": tables, "row_counts": counts}
    finally:
        connection.close()


def json_receipt(path: Path, limit: int = MAX_METADATA_READ) -> dict:
    if path.stat().st_size > limit:
        raise ApiError(413, "RECEIPT_TOO_LARGE", "JSON receipt exceeds the read budget")
    try:
        payload = json.loads(path.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ApiError(422, "INVALID_JSON", f"invalid JSON: {error}") from error
    return {"kind": "json", "payload": payload, "raw": payload}


def image_metadata(path: Path) -> dict:
    from PIL import Image

    with Image.open(path) as image:
        return {"kind": "image", "format": image.format, "width": image.width, "height": image.height}


def obj_metadata(path: Path) -> dict:
    vertices = faces = 0
    with path.open("r", errors="strict") as stream:
        for index, line in enumerate(stream):
            if index > 2_000_000:
                raise ApiError(413, "MESH_TOO_LARGE", "OBJ exceeds the metadata scan limit")
            if line.startswith("v "):
                vertices += 1
            elif line.startswith("f "):
                faces += 1
    return {"kind": "mesh_obj", "vertices": vertices, "faces": faces}


def inspect_path(path: Path, *, max_bytes: int, name: str | None = None) -> dict:
    """Metadata-only inspection; payload hashes are a separate decision."""

    info = path.stat()
    suffix = Path(name or path.name).suffix.lower()
    if path.is_dir():
        zarr = zarr_metadata(path)
        if zarr:
            return {**zarr, "bytes": tree_bytes(path, max_bytes)}
        manifest = secure_join(path, "RUN.json")
        if manifest.is_file():
            return {**json_receipt(manifest, max_bytes), "kind": "run_bundle", "bytes": tree_bytes(path, max_bytes)}
        return {"kind": "directory", "bytes": tree_bytes(path, max_bytes)}
    if path.is_file():
        if suffix == ".npy":
            return {**npy_header(path), "bytes": info.st_size}
        if suffix == ".npz":
            return {**npz_manifest(path), "bytes": info.st_size}
        if suffix in {".afv", ".sqlite", ".db"}:
            return {**sqlite_manifest(path), "bytes": info.st_size}
        if suffix == ".json":
            return {**json_receipt(path, max_bytes), "bytes": info.st_size}
        if suffix in {".tif", ".tiff"}:
            import tifffile

            with tifffile.TiffFile(path) as tiff:
                series = tiff.series[0] if tiff.series else None
                return {
                    "kind": "tiff",
                    "shape": list(series.shape) if series is not None else None,
                    "dtype": str(series.dtype) if series is not None else None,
                    "pages": len(tiff.pages),
                    "bytes": info.st_size,
                }
        if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
            return {**image_metadata(path), "bytes": info.st_size}
        if suffix == ".obj":
            return {**obj_metadata(path), "bytes": info.st_size}
        return {"kind": "file", "media_type": mimetypes.guess_type(path.name)[0], "bytes": info.st_size}
    return {"kind": "unknown"}


def tree_bytes(root: Path, max_bytes: int) -> int:
    total = 0
    files = 0
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [name for name in dirnames if not (Path(directory) / name).is_symlink()]
        for name in filenames:
            path = Path(directory) / name
            if path.is_symlink():
                continue
            total += path.stat().st_size
            files += 1
            if files > MAX_WALK_FILES:
                raise ApiError(413, "TREE_TOO_LARGE", "directory contains too many files")
            if total > max_bytes:
                raise ApiError(413, "PAYLOAD_TOO_LARGE", "directory exceeds the import byte budget")
    return total


def free_bytes(path: Path) -> int:
    import shutil

    return shutil.disk_usage(path).free


def usage(root: Path) -> dict:
    total = used = free = 0
    if root.exists():
        values = os.statvfs(root)
        total = values.f_blocks * values.f_frsize
        free = values.f_bavail * values.f_frsize
        used = total - values.f_bfree * values.f_frsize
    return {"path": str(root), "total_bytes": total, "used_bytes": used, "free_bytes": free}


@dataclass
class RetentionCandidate:
    path: Path
    bytes: int
    mtime: float
    reason: str


def validate_remote_url(url: str, allowlist: list[str]) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"https", "s3", "http"}:
        raise ApiError(422, "UNSUPPORTED_SCHEME", "remote imports support https, s3 or http")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ApiError(422, "INVALID_URL", "remote URL has no host")
    if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0", "metadata.google.internal", "169.254.169.254"}:
        raise ApiError(403, "SSRF_BLOCKED", "loopback and metadata hosts are not accepted")
    if parsed.scheme == "http" and host not in allowlist:
        raise ApiError(403, "INSECURE_REMOTE", "plain HTTP requires an explicit host allowlist entry")
    if host not in allowlist and not _public_host(host):
        raise ApiError(403, "SSRF_BLOCKED", "private network hosts require an explicit admin allowlist")
    return url


def _public_host(host: str) -> bool:
    import ipaddress
    import socket

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        address = info[4][0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            return False
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    return True
