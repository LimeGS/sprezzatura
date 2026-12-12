"""Read the frozen CLI contract without importing the numerical package."""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Lock

_REPO_ROOT = Path(__file__).resolve().parents[3]


def contract_path() -> Path:
    return Path(os.environ.get("STUDIO_CONTRACT_PATH", _REPO_ROOT / "deploy/candidate/cli-contract.snapshot.json"))


class _Contract:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data = json.loads(path.read_text())
        from .freeze import SCHEMA, contract_digest, normalized_contract

        if self.data.get("schema") != SCHEMA:
            raise ValueError("unexpected CLI contract schema")

        self.operations = {operation["operation_id"]: operation for operation in self.data["operations"]}
        if len(self.operations) != len(self.data["operations"]):
            raise ValueError("duplicate operation in CLI contract")
        if self.digest != contract_digest(normalized_contract(self.data["operations"], self.data["capture"])):
            raise ValueError("CLI contract digest mismatch")
        identity = self.data.get("runtime_identity")
        if identity is not None:
            lock = json.loads((path.parent / "runtime.lock.json").read_bytes())
            if (
                identity != lock
                or identity["contract_digest"] != self.digest
                or identity["cli"]["version"] != self.data["capture"]["cli_module_version"]
                or identity.get("variant") != "cuda"
                or identity["image_id"] != self.data["capture"]["image"]
                or identity["image"] != self.data["cli"]["image"]
            ):
                raise ValueError("inconsistent Studio runtime lock")
        elif path.parent.name == "candidate" or os.environ.get("STUDIO_ENV") == "production":
            raise ValueError("the candidate runtime lock is required")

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
_cache_mtime: tuple[int, int] | None = None


def load_contract() -> _Contract:
    global _cache, _cache_mtime
    path = contract_path()
    with _lock:
        lock_path = path.parent / "runtime.lock.json"
        mtime = (
            path.stat().st_mtime_ns if path.exists() else 0,
            lock_path.stat().st_mtime_ns if lock_path.exists() else 0,
        )
        if _cache is None or _cache_mtime != mtime or _cache.path != path:
            if not path.exists():
                raise FileNotFoundError(f"missing frozen CLI contract: {path}; run make freeze-contract")
            current = _Contract(path)
            if (
                _cache is not None
                and _cache.path == path
                and current.data.get("runtime_identity") != _cache.data.get("runtime_identity")
            ):
                raise ValueError("runtime identity changed on disk. Restart Studio with the new lock")
            _cache = current
            _cache_mtime = mtime
        return _cache


def operations() -> dict[str, dict]:
    return dict(load_contract().operations)


def contract_version() -> str:
    return load_contract().digest
