"""A durable, single-consumer journal for ordered native Schwarz sweeps."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import tempfile
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from copy import copy
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import EngineError, SchwarzSnapshot, Session, SweepCommitted, SweepResult


@contextmanager
def _lock(path: Path, mode: int) -> Iterator[int]:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        # A caller can start with closed standard streams. Keep inherited
        # locks out of the slots subprocess replaces for captured output.
        if fd < 3:
            original = fd
            fd = fcntl.fcntl(original, fcntl.F_DUPFD_CLOEXEC, 3)
            os.close(original)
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


def _publish(source: Path, target: Path, *, workspace: Path | None = None) -> None:
    # Serialize only the namespace change, never a solve or a callback. Neither
    # empty foreign directories nor dangling symlinks are ours to replace.
    with _lock(target.parent, fcntl.LOCK_EX) as parent:
        if os.path.lexists(target):
            raise EngineError("sweep publication target already exists")
        # A plain solve can win while the private seed is being computed.
        # Never claim its sibling namespace or leave a journal blocking resume.
        if workspace is not None and os.path.lexists(workspace):
            raise EngineError(
                "cannot adopt an existing workspace without its sweep journal"
            )
        os.rename(source, target)
        os.fsync(parent)
        origin = os.open(source.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(origin)
        finally:
            os.close(origin)


def _bootstrap(session: Session, binding: dict, budget: int) -> None:
    folder = session._journal
    if os.path.lexists(session._workspace):
        raise EngineError(
            "cannot adopt an existing workspace without its sweep journal"
        )
    # A killed interpreter or an orphaned native child can leave only a private
    # staging tree until the DB, marker and generation zero are all durable.
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".sweep-init-") as temp:
        stage = Path(temp) / "journal"
        stage.mkdir(mode=0o700)
        with (stage / "managed").open("xb") as stream:
            stream.write(b"WF-SWEEPS-2\n")
            stream.flush()
            os.fsync(stream.fileno())
        with closing(sqlite3.connect(stage / "history.sqlite", timeout=0)) as db:
            _Journal(db, binding, budget, True)
        seed = copy(session)
        seed._workspace = stage / "initial"
        Session._execute(seed, "solve", "0")
        with _lock(stage, fcntl.LOCK_EX) as fd:
            os.fsync(fd)
            _publish(stage, folder, workspace=session._workspace)


@contextmanager
def _open(session: Session, budget: int, policy: str) -> Iterator[tuple[_Journal, int]]:
    folder, work = session._journal, session._workspace
    binding = {
        "version": 2,
        "plan": asdict(session.plan),
        "policy": policy,
        "binary": session.binary_sha256,
    }
    path = folder / "history.sqlite"
    try:
        if not os.path.lexists(folder):
            _bootstrap(session, binding, budget)
        with _lock(folder, fcntl.LOCK_EX) as fd:
            marker = folder / "managed"
            if (
                marker.is_symlink()
                or not marker.is_file()
                or marker.stat().st_size != 12
                or (tag := marker.read_bytes())
                not in (b"WF-SWEEPS-1\n", b"WF-SWEEPS-2\n")
            ):
                raise EngineError("refusing foreign sweep journal directory")
            if tag == b"WF-SWEEPS-1\n":
                binding["version"] = 1
            if path.is_symlink() or not path.is_file():
                raise EngineError("missing or invalid sweep journal")
            with closing(
                sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=0)
            ) as db:
                journal = _Journal(db, binding, budget, False)
                initial = folder / "initial"
                if binding["version"] == 2 and os.path.lexists(initial):
                    if (
                        journal.state.cursor != -1
                        or initial.is_symlink()
                        or not initial.is_dir()
                    ):
                        raise EngineError("unexpected staged generation")
                    _publish(initial, work)
                elif not work.exists():
                    if binding["version"] != 1 or journal.state.cursor != -1:
                        raise EngineError("missing managed workspace")
                    session._execute("solve", "0", pass_fds=(fd,))
                os.fsync(fd)
                yield journal, fd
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
    with _open(session, budget, policy) as (journal, journal_fd):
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
                    # A previous consumer may have died after recording an
                    # advance but before publishing. The writer lock has
                    # drained and the snapshot still matches the last decision.
                    # Revoke that intent before acknowledging the pause.
                    if state.pending:
                        journal.append("cancel", replace(state, pending=False))
                    return SweepResult(snap, "cancelled")
                if not state.pending:
                    journal.append("advance", replace(state, pending=True))
            target = snap.iterations + 1
            # If Python dies before the child acquires the workspace lock,
            # keep a second consumer from reconciling an in-flight write.
            result = session._execute("resume-to", str(target), pass_fds=(journal_fd,))
            if result.iterations != target:
                raise EngineError("native sweep failed to advance")
