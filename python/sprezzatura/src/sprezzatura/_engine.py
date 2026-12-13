"""Host engine bindings shared by CPU and CUDA scientific sessions."""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from threading import Lock

from . import EngineError, _sha


def _path(configured: str) -> Path:
    # Resolve the configured link on each admission. Only real paths are cached.
    path = Path(configured).resolve(strict=True)
    if not path.is_file():
        raise EngineError("WF_SOLVER_LIBRARY must name a regular file")
    return path


def _stamp(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@cache
def _identity(path: Path) -> tuple[tuple[int, ...], str]:
    return _stamp(path), _sha(path)


@cache
def _load(path: Path) -> ct.CDLL:
    return ct.CDLL(str(path))


# The loader and worker pools are process-wide. Every open writer must
# keep the same code mapped until its last asynchronous flush completes.
_lock = Lock()
_active: dict[str, int] = {}


@contextmanager
def session(digest: str) -> Iterator[None]:
    with _lock:
        if _active and digest not in _active:
            raise EngineError("cannot mix host engines in the same process")
        _active[digest] = _active.get(digest, 0) + 1
    try:
        library()
        yield
    finally:
        with _lock:
            _active[digest] -= 1
            if not _active[digest]:
                del _active[digest]


def _host(load: bool) -> tuple[ct.CDLL | None, str]:
    configured = os.environ.get("WF_SOLVER_LIBRARY")
    if not configured:
        raise EngineError("set WF_SOLVER_LIBRARY to the matching host engine")
    try:
        path = _path(os.path.abspath(configured))
        stamp, digest = _identity(path)
        with _lock:
            if _active and digest not in _active:
                raise EngineError("WF_SOLVER_LIBRARY changed during a native session")
        lib = _load(path) if load else None
        if _stamp(path) != stamp:
            raise EngineError("WF_SOLVER_LIBRARY changed, restart the process")
        return lib, digest
    except OSError as exc:
        raise EngineError(f"cannot open WF_SOLVER_LIBRARY={configured}") from exc


def library() -> ct.CDLL:
    """Return the host library. No CUDA context is created by this call."""
    lib, _ = _host(True)
    assert lib is not None
    return lib


def identity(*, probe: bool) -> dict[str, str]:
    """Bind the host arithmetic and every sweep adapter to the checkpoint."""
    lib, digest = _host(probe)
    if lib is not None:
        try:
            version = lib.wf_engine_abi_v1
            version.argtypes = []
            version.restype = ct.c_uint32
            if version() != 1:
                raise EngineError("incompatible native engine ABI")
        except AttributeError as exc:
            raise EngineError("host library lacks native block engine v1") from exc
    adapters = hashlib.sha256()
    directory = Path(__file__).parent
    for name in (
        "_engine",
        "_native",
        "blocks",
        "checkpoint",
        "coarse",
        "energy",
        "exact",
        "global_residual",
        "plan",
        "restrict",
    ):
        adapters.update(name.encode("ascii") + b"\0")
        adapters.update(bytes.fromhex(_sha(directory / f"{name}.py")))
    return {
        "engine": "native-blocks-v1",
        "engine_sha256": digest,
        "bindings_sha256": adapters.hexdigest(),
    }
