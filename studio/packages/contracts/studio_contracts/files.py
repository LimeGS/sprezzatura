"""Shared path-safety and bounded metadata readers for Studio services."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import numpy as np

MAX_METADATA_READ = 8 << 20


class FileSafetyError(Exception):
    """Structured path-safety or metadata-read refusal."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status: int = 422,
        field_path: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.field_path = field_path


def _reject_parts(relative: str) -> None:
    if "\x00" in relative:
        raise FileSafetyError("UNSAFE_PATH", "NUL byte in path")
    path = Path(relative)
    if path.is_absolute() or any(part == ".." for part in path.parts):
        raise FileSafetyError("UNSAFE_PATH", "path traversal is not allowed", field_path="path")


def secure_join(root: Path | str, relative: str, *, must_exist: bool = False) -> Path:
    _reject_parts(relative)
    root = Path(root).expanduser().resolve()
    candidate = (root / relative).resolve()
    if candidate != root and not candidate.is_relative_to(root):
        raise FileSafetyError("UNSAFE_PATH", "path escapes the managed root", field_path="path")
    current = root
    for part in Path(relative).parts:
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if must_exist:
                raise FileSafetyError("NOT_FOUND", f"missing path: {relative}", status=404)
            break
        if stat.S_ISLNK(info.st_mode):
            raise FileSafetyError("SYMLINK_REJECTED", "symlinks are not allowed in managed paths", field_path="path")
    if must_exist and not candidate.exists():
        raise FileSafetyError("NOT_FOUND", f"missing path: {relative}", status=404)
    return candidate


def json_receipt(path: Path, limit: int = MAX_METADATA_READ) -> dict:
    if path.stat().st_size > limit:
        raise FileSafetyError("RECEIPT_TOO_LARGE", "JSON receipt exceeds the read budget", status=413)
    try:
        payload = json.loads(path.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FileSafetyError("INVALID_JSON", f"invalid JSON: {error}") from error
    return {"kind": "json", "payload": payload, "raw": payload}


def npy_header(path: Path | str) -> dict:
    with Path(path).open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise FileSafetyError("UNSUPPORTED_NPY", f"unsupported NPY version {version}")
    if dtype.hasobject:
        raise FileSafetyError("PICKLE_REJECTED", "object arrays are not accepted")
    return {"kind": "npy", "shape": list(shape), "dtype": dtype.str, "fortran": fortran}
