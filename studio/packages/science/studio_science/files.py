"""Bounded, symlink-safe file reads used by the science functions."""

from __future__ import annotations

from pathlib import Path

from studio_contracts import files as _contract_files
from studio_contracts.files import MAX_METADATA_READ, FileSafetyError

from .errors import ScienceError


def _reject_parts(relative: str) -> None:
    try:
        _contract_files._reject_parts(relative)
    except FileSafetyError as err:
        raise ScienceError(err.code, err.message, status=err.status) from err


def secure_join(root: Path, relative: str, *, must_exist: bool = False) -> Path:
    try:
        return _contract_files.secure_join(root, relative, must_exist=must_exist)
    except FileSafetyError as err:
        raise ScienceError(err.code, err.message, status=err.status) from err


def json_receipt(path: Path, limit: int = MAX_METADATA_READ) -> dict:
    try:
        return _contract_files.json_receipt(path, limit=limit)
    except FileSafetyError as err:
        raise ScienceError(err.code, err.message, status=err.status) from err


def npy_header(path: Path) -> dict:
    try:
        return _contract_files.npy_header(path)
    except FileSafetyError as err:
        raise ScienceError(err.code, err.message, status=err.status) from err
