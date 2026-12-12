"""A durable, single-consumer journal for ordered native Schwarz sweeps."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import EngineError, SchwarzSnapshot, Session, SweepCommitted, SweepResult


@contextmanager
def _lock(path: Path, mode: int) -> Iterator[int]:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise EngineError("another sweep consumer or writer is active") from exc
        yield fd
    finally:
        os.close(fd)


@dataclass(frozen=True)
class _State:
    budget: int
    cursor: int = -1
    generation: str | None = None
    stop: bool = False
    pending: bool = True


class _Journal:
    """A pending entry authorizes exactly one new generation, including zero."""

    def __init__(self, db: sqlite3.Connection, binding: dict, budget: int, new: bool):
        self.db = db
        identity = json.dumps(binding, sort_keys=True)
        self.head = hashlib.sha256(identity.encode()).digest()
        db.execute("PRAGMA synchronous=FULL")
        if new:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE binding (identity TEXT)")
            db.execute("INSERT INTO binding VALUES (?)", (identity,))
            db.execute(
                "CREATE TABLE history (id INTEGER PRIMARY KEY AUTOINCREMENT, state TEXT, digest BLOB)"
            )
            self.append("begin", _State(budget))
            return
        if db.execute("SELECT identity FROM binding").fetchall() != [(identity,)]:
            raise EngineError("sweep policy identity mismatch")
        count = 0
        for index, raw, digest in db.execute(
            "SELECT id, state, digest FROM history ORDER BY id"
        ):
            if not isinstance(raw, str):
                raise EngineError("invalid sweep state")
            count += 1
            self.head = hashlib.sha256(self.head + raw.encode()).digest()
            if index != count or digest != self.head:
                raise EngineError("sweep journal or policy identity mismatch")
            last = raw
        if (
            not count
            or (count,)
            != db.execute(
                "SELECT seq FROM sqlite_sequence WHERE name='history'"
            ).fetchone()
        ):
            raise EngineError("incomplete sweep journal")
        self.state = _State(**json.loads(last)["state"])
        if budget < self.state.budget:
            raise ValueError("cannot reduce a committed budget")

    def append(self, operation: str, state: _State) -> None:
        raw = json.dumps(
            {"operation": operation, "state": asdict(state)}, sort_keys=True
        )
        self.head = hashlib.sha256(self.head + raw.encode()).digest()
        with self.db:
            self.db.execute(
                "INSERT INTO history(state,digest) VALUES (?,?)", (raw, self.head)
            )
        self.state = state


def _boolean(value: bool) -> bool:
    if type(value) is not bool:
        raise TypeError("sweep callbacks must return bool")
    return value


@contextmanager
def _open(session: Session, budget: int, policy: str) -> Iterator[_Journal]:
    folder, work = session._journal, session._workspace
    binding = {
        "version": 1,
        "plan": asdict(session.plan),
        "policy": policy,
        "binary": session.binary_sha256,
    }
    creating = not folder.exists()
    if creating:
        if work.exists():
            raise EngineError(
                "cannot adopt an existing workspace without its sweep journal"
            )
        try:
            folder.mkdir(mode=0o700)
        except FileExistsError as exc:
            raise EngineError("sweep journal already exists") from exc
        parent = os.open(folder.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    path = folder / "history.sqlite"
    with _lock(folder, fcntl.LOCK_EX) as fd:
        marker = folder / "managed"
        if creating:
            with marker.open("xb") as stream:
                stream.write(b"WF-SWEEPS-1\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.fsync(fd)
        elif (
            marker.is_symlink()
            or not marker.is_file()
            or marker.stat().st_size != 12
            or marker.read_bytes() != b"WF-SWEEPS-1\n"
        ):
            raise EngineError("refusing foreign sweep journal directory")
        if (
            path.is_symlink()
            or (creating and work.exists())
            or (not creating and not path.is_file())
        ):
            raise EngineError("missing or invalid sweep journal")
        try:
            with closing(sqlite3.connect(path, timeout=0)) as db:
                journal = _Journal(db, binding, budget, creating)
                os.fsync(fd)
                yield journal
        except sqlite3.Error as exc:
            raise EngineError("unreadable sweep journal") from exc


def run(
    session: Session,
    budget: int,
    policy: str,
    decide: Callable[[SweepCommitted], bool],
    cancelled: Callable[[], bool] | None,
) -> SweepResult:
    work = session._workspace
    with _open(session, budget, policy) as journal:
        state = journal.state
        if not work.exists():
            if state.cursor != -1:
                raise EngineError("missing managed workspace")
            session._execute("solve", "0")
        while True:
            # Native snapshot takes another shared lock. Exclude a native
            # writer until the decision and the next intent are durable.
            with _lock(work, fcntl.LOCK_SH):
                snap = session.snapshot()
                if not isinstance(snap, SchwarzSnapshot):
                    raise EngineError("expected a Schwarz publication")
                state = journal.state
                if state.pending and snap.iterations == state.cursor + 1:
                    stop = _boolean(decide(SweepCommitted(snap, policy)))
                    state = _State(
                        state.budget,
                        snap.iterations,
                        snap.generation_sha256,
                        stop,
                        False,
                    )
                    journal.append("decision", state)
                elif (snap.iterations, snap.generation_sha256) != (
                    state.cursor,
                    state.generation,
                ):
                    raise EngineError(
                        "committed generation disagrees with sweep journal"
                    )
                if snap.converged:
                    return SweepResult(snap, "converged")
                if state.stop:
                    return SweepResult(snap, "policy_stop")
                if state.budget < budget:
                    state = replace(state, budget=budget)
                    journal.append("extend", state)
                if snap.iterations == budget:
                    return SweepResult(snap, "budget")
                if cancelled is not None and _boolean(cancelled()):
                    return SweepResult(snap, "cancelled")
                if not state.pending:
                    journal.append("advance", replace(state, pending=True))
            target = snap.iterations + 1
            result = session._execute("resume-to", str(target))
            if result.iterations != target:
                raise EngineError("native sweep failed to advance")
