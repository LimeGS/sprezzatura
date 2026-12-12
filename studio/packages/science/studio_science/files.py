"""Bounded, symlink-safe file reads used by the science functions."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import numpy as np

from .errors import ScienceError

MAX_METADATA_READ = 8 << 20


def _reject_parts(relative: str) -> None:
    if "\x00" in relative:
        raise ScienceError("UNSAFE_PATH", "NUL byte in path")
    path = Path(relative)
    if path.is_absolute() or any(part == ".." for part in path.parts):
        raise ScienceError("UNSAFE_PATH", "path traversal is not allowed")


def secure_join(root: Path, relative: str, *, must_exist: bool = False) -> Path:
    _reject_parts(relative)
    root = Path(root).expanduser().resolve()
    candidate = (root / relative).resolve()
    if candidate != root and not candidate.is_relative_to(root):
        raise ScienceError("UNSAFE_PATH", "path escapes the managed root")
    current = root
    for part in Path(relative).parts:
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if must_exist:
                raise ScienceError("NOT_FOUND", f"missing path: {relative}", status=404)
            break
        if stat.S_ISLNK(info.st_mode):
            raise ScienceError("SYMLINK_REJECTED", "symlinks are not allowed in managed paths")
    if must_exist and not candidate.exists():
        raise ScienceError("NOT_FOUND", f"missing path: {relative}", status=404)
    return candidate


def json_receipt(path: Path, limit: int = MAX_METADATA_READ) -> dict:
    if path.stat().st_size > limit:
        raise ScienceError("RECEIPT_TOO_LARGE", "JSON receipt exceeds the read budget", status=413)
    try:
        payload = json.loads(path.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ScienceError("INVALID_JSON", f"invalid JSON: {error}") from error
    return {"kind": "json", "payload": payload, "raw": payload}


def npy_header(path: Path) -> dict:
    with Path(path).open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ScienceError("UNSUPPORTED_NPY", f"unsupported NPY version {version}")
    if dtype.hasobject:
        raise ScienceError("PICKLE_REJECTED", "object arrays are not accepted")
    return {"kind": "npy", "shape": list(shape), "dtype": dtype.str, "fortran": fortran}
