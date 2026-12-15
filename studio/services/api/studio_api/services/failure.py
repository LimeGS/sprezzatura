"""Explain why an attempt failed, from the run's own records.

The native command writes ``<output>.events.jsonl`` with the complete error
message and its class. Older commands and the imported CLI only leave stderr.
Both sources are read with a size bound and never change anything.
"""

from __future__ import annotations

import json
import signal
from pathlib import Path

_TAIL_BYTES = 1 << 20
_STDERR_BYTES = 4096
_STDERR_LINES = 20


def _tail(path: Path, limit: int) -> bytes:
    with path.open("rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        handle.seek(max(size - limit, 0))
        return handle.read()


def _from_events(log: Path) -> dict | None:
    try:
        if log.is_symlink() or not log.is_file():
            return None
        lines = _tail(log, _TAIL_BYTES).decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    latest: dict | None = None
    attempt = -1
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue  # A cut line, see docs/native-events.md.
        if not isinstance(record, dict) or not isinstance(record.get("attempt"), int):
            continue
        if record["attempt"] > attempt:
            attempt, latest = record["attempt"], {}
        if record["attempt"] != attempt or latest is None:
            continue
        event = record.get("event")
        if event == "error" and "message" not in latest:
            latest["message"] = str(record.get("message", ""))[:4096]
            if isinstance(record.get("class"), str):
                latest["class"] = record["class"]
        elif event == "crash":
            latest["signal"] = record.get("signal")
    if not latest:
        return None
    if "message" not in latest and isinstance(latest.get("signal"), int):
        latest["message"] = f"crashed with signal {_signal_name(latest['signal'])}"
    return {**latest, "source": "events"} if "message" in latest else None


def _from_stderr(path: Path) -> dict | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        text = _tail(path, _STDERR_BYTES).decode("utf-8", "replace")
    except OSError:
        return None
    lines = [line for line in text.splitlines() if line.strip()][-_STDERR_LINES:]
    return {"message": "\n".join(lines), "source": "stderr"} if lines else None


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return str(number)


def _from_exit(exit_code: int | None) -> dict | None:
    if exit_code is None:
        return None
    number = -exit_code if exit_code < 0 else exit_code - 128 if exit_code > 128 else 0
    if not number:
        return None
    message = f"terminated by {_signal_name(number)}"
    if number == signal.SIGKILL:
        message += " (a forced stop, or the kernel out-of-memory killer)"
    return {"message": message, "class": "resource" if number == signal.SIGKILL else "failure", "source": "exit"}


def diagnose_failure(output: Path | None, stderr: str | None, exit_code: int | None) -> dict | None:
    """Return {message, class?, source} for a failed attempt, or None."""
    found = None
    if output is not None:
        found = _from_events(Path(f"{output}.events.jsonl"))
    if found is None and stderr:
        found = _from_stderr(Path(stderr))
    signalled = _from_exit(exit_code)
    if found is None:
        return signalled
    if signalled and found.get("source") != "events":
        found = {**found, "signal": signalled["message"]}
    if exit_code is not None:
        found["exit_code"] = exit_code
    return found
