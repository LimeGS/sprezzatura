"""Out-of-transaction progress for long import/restore/verification operations."""

import json
import os
import tempfile
import time
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace

from ..errors import ApiError
from ..settings import settings
from ..storage import secure_join

_active = ContextVar("job_progress", default=None)


def _path(project, kind, identity):
    return secure_join(settings().data_root, f"job-progress/{project}/{kind}/{identity}.json")


def _write(p, force=False):
    now = time.time()
    if not force and now - p["written"] < 2:
        return
    value = p["value"]
    path = p["path"]
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Optional telemetry cannot make import/verification fail.
        fd, name = tempfile.mkstemp(prefix=".progress-", dir=path.parent)
        temporary = path.parent / name
        with os.fdopen(fd, "w") as stream:
            stream.write(json.dumps(value, allow_nan=False))
        os.replace(temporary, path)
        p["written"] = now
        p["writes"] += 1
    except (OSError, ValueError):
        pass
    finally:
        if temporary:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def begin(label, *, unit=None, total=None):
    if (p := _active.get()) is None:
        return
    now = time.time()
    p["value"].update(
        phase=label,
        unit=unit,
        total=total,
        completed=0,
        phase_started_at=now,
        activity_at=now,
        advanced_at=None,
        rate_per_second=None,
        eta_seconds=None,
    )
    _write(p, True)


def report(done=None, **counters):
    if (p := _active.get()) is None:
        return
    value = p["value"]
    now = time.time()
    value["activity_at"] = now
    if done is not None:
        if done > value["completed"]:
            value["advanced_at"] = now
        value["completed"] = done
        elapsed = now - value["phase_started_at"]
        if elapsed >= 5 and done > 0:
            value["rate_per_second"] = done / elapsed
            if value["total"] is not None:
                value["eta_seconds"] = max(0, value["total"] - done) / value["rate_per_second"]
    value["counters"].update(counters)
    _write(p)


def finish(status):
    if (p := _active.get()) is not None:
        p["value"].update(status=status, activity_at=time.time())
        _write(p, True)


@contextmanager
def observe(project, kind, identity, label):
    value = dict(
        schema="runtime-progress-v1",
        attempt_id=f"{kind}:{identity}",
        pid=os.getpid(),
        stage=kind,
        status="running",
        counters={},
    )
    try:
        path = _path(project, kind, identity)
    except (ApiError, OSError, RuntimeError):
        yield
        return
    p = dict(path=path, value=value, written=0, writes=0)
    token = _active.set(p)
    begin(label)
    try:
        yield
    except BaseException:
        value.update(status="failed", activity_at=time.time())
        _write(p, True)
        raise
    else:
        if value["status"] == "running":
            finish("exited")
    finally:
        _active.reset(token)


@contextmanager
def hashing(path, total):
    p = _active.get()
    if p is None:
        yield
        return
    previous = dict(p["value"])
    now = time.time()
    writes = p["writes"]
    p["value"].update(
        phase="Hashing " + path.name,
        unit="bytes",
        total=total,
        completed=0,
        phase_started_at=now,
        activity_at=now,
        advanced_at=None,
        rate_per_second=None,
        eta_seconds=None,
    )
    _write(p)
    try:
        yield
    finally:
        p["value"].clear()
        p["value"].update(previous)
        p["value"]["activity_at"] = time.time()
        if p["writes"] != writes:
            _write(p, True)


def read_progress(project, kind, identity):
    from .monitoring import Metadata
    from .runtime_progress import parse

    try:
        path = _path(project, kind, identity)
    except (ApiError, OSError, RuntimeError):
        return None
    return parse(
        Metadata(path.parent).read(path.name),
        SimpleNamespace(id=f"{kind}:{identity}", process_identity={}),
        time.time(),
    )
