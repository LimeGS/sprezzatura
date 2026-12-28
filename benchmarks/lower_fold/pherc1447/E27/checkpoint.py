"""Recover a private scratch run. Never write to source or historical directories."""

import fcntl
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from local27 import BASE, digest, read, require, save


def fingerprint(path: Path):
    if path.is_file():
        return {path.name: digest(path)}
    return {
        str(f.relative_to(path)): digest(f)
        for f in sorted(path.rglob("*"))
        if f.is_file()
    }


def signature(paths):
    return [digest(Path(f)) for f in paths]


def checkpoint_path(path):
    return path.parent / ".verified" / (path.name + ".json")


def publish(path, recipe):
    sums = fingerprint(path)
    require(bool(sums), "empty output")
    record = checkpoint_path(path)
    record.parent.mkdir(exist_ok=True)
    save(record, {"recipe": recipe, "files": sums})


def valid(path, recipe):
    record = checkpoint_path(path)
    if not (path.exists() and record.is_file()):
        return False
    try:
        item = read(record)
        return (
            item.get("recipe") == recipe
            and bool(item.get("files"))
            and fingerprint(path) == item["files"]
        )
    except (AttributeError, ValueError, OSError):
        return False


@contextmanager
def lease(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    guard = path.parent / ".locks"
    guard.mkdir(exist_ok=True)
    with (guard / path.name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def atomic_task(path: Path, recipe: list[str], compute: Callable[[], None]):
    require(
        not (BASE / "MANIFEST.sha256").exists(),
        "Archived experiment. Use a new private directory.",
    )
    with lease(path):
        if valid(path, recipe):
            return False
        stash = path.parent / ".interrupted" / uuid.uuid4().hex
        for i, entry in enumerate([path, checkpoint_path(path)]):
            if entry.exists():
                stash.mkdir(parents=True, exist_ok=True)
                entry.rename(stash / (str(i) + "-" + entry.name))
        compute()
        publish(path, recipe)
        return True


def code(*names):
    return [BASE / name for name in ("local27.py", "checkpoint.py", *names)]
