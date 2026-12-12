"""Read the frozen CLI contract without importing the numerical package."""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Lock

_REPO_ROOT = Path(__file__).resolve().parents[3]


def contract_path() -> Path:
    return Path(os.environ.get("STUDIO_CONTRACT_PATH", _REPO_ROOT / "cli-contract.snapshot.json"))


class _Contract:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data = json.loads(path.read_text())
        self.operations = {operation["operation_id"]: operation for operation in self.data["operations"]}

    @property
    def digest(self) -> str:
        return self.data["contract_digest"]

    def operation(self, operation_id: str) -> dict:
        try:
            return self.operations[operation_id]
        except KeyError as error:
            raise KeyError(f"unknown frozen operation: {operation_id}") from error


_lock = Lock()
_cache: _Contract | None = None
_cache_mtime: float | None = None


def load_contract() -> _Contract:
    global _cache, _cache_mtime
    path = contract_path()
    with _lock:
        mtime = path.stat().st_mtime if path.exists() else None
        if _cache is None or _cache_mtime != mtime or _cache.path != path:
            if not path.exists():
                raise FileNotFoundError(f"missing frozen CLI contract: {path}; run make freeze-contract")
            _cache = _Contract(path)
            _cache_mtime = mtime
        return _cache


def operations() -> dict[str, dict]:
    return dict(load_contract().operations)


def contract_version() -> str:
    return load_contract().digest
