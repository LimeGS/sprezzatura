"""Canonical hashing helpers shared by API, workers and tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_sha256(path: Path, *, limit: int | None = None) -> str:
    hasher = hashlib.sha256()
    remaining = limit
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            if remaining is not None:
                if remaining <= 0:
                    break
                block = block[:remaining]
                remaining -= len(block)
            hasher.update(block)
            if remaining == 0:
                break
    return hasher.hexdigest()


def stable_namespace(*parts: str) -> str:
    return digest(list(parts))
