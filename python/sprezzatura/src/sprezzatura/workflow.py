"""Run native catalogue commands in process through libsprezzatura.

Set SPREZZATURA_LIBRARY to the matching shared library.
Use the executable for the mcp stdio server.
The typed wrappers in :mod:`sprezzatura.commands` accept keyword arguments.
For example, ``keep_sweeps=2`` becomes ``--keep-sweeps 2`` and ``once=True`` becomes ``--once``.

The adapter saves a mapping in a content-addressed JSON file in ``config_dir``.
The default is the current directory. Relative inputs resolve from that directory.
The configuration reader determines which keys it accepts.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

from . import EngineError
from ._native import number

__all__ = [
    "Result",
    "WorkflowError",
    "cancel",
    "catalogue",
    "classify_predicates",
    "identity",
    "library_path",
    "run",
    "run_words",
]

_FLAGS = frozenset(
    {
        "audit",
        "delete-raw-npz",
        "heartbeats",
        "json",
        "keep",
        "no-sheet-lock",
        "once",
        "online",
        "resume",
        "sheet-lock",
        "spill-rows",
        "spiral",
        "stitch",
        "no-write-npy",
        "pixel-lock",
        "turn-metric-strict",
    }
)
_INVALID, _BUSY, _NO_MEMORY = -1, -2, -3


class WorkflowError(EngineError):
    """A command failed (exit code 1). ``result`` holds the full outcome."""

    def __init__(self, result: Result) -> None:
        super().__init__(result.error or f"command failed with exit code {result.code}")
        self.result = result


@dataclass(frozen=True)
class Result:
    """Outcome of one command, as the executable reports it."""

    code: int
    """Exit code: 0 success, 1 failure, 2 unconverged wfrows verification,
    3 paused, 4 field outside tolerance, 5 warning, 6 failed or lost run,
    128 + signal after cancel()."""
    output: str
    """Text the command printed, usually one JSON object."""
    error: str | None
    """``"<class> error: <text>"`` after a failure."""

    @property
    def ok(self) -> bool:
        return self.code == 0

    @property
    def data(self) -> Any:
        """The printed JSON object, or None when the command printed none."""
        text = self.output.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # monitor follows with one text line per snapshot.
            return None


def library_path() -> Path:
    """Resolve SPREZZATURA_LIBRARY to a regular file."""
    configured = os.environ.get("SPREZZATURA_LIBRARY")
    if not configured:
        raise EngineError("set SPREZZATURA_LIBRARY to the matching libsprezzatura")
    path = Path(configured).resolve(strict=True)
    if not path.is_file():
        raise EngineError("SPREZZATURA_LIBRARY must name a regular file")
    return path


@cache
def _load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    try:
        lib.sz_abi_version_v1.restype = ct.c_uint32
        if lib.sz_abi_version_v1() != 1:
            raise EngineError("incompatible libsprezzatura ABI")
        lib.sz_catalogue_v1.restype = ct.c_char_p
        lib.sz_identity_v1.argtypes = [ct.c_char_p]
        lib.sz_run_v1.argtypes = [
            ct.POINTER(ct.c_char_p),
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(ct.c_void_p),
        ]
        lib.sz_run_v1.restype = ct.c_int
        lib.sz_free_v1.argtypes = [ct.c_void_p]
        lib.sz_free_v1.restype = None
        lib.sz_cancel_v1.argtypes = []
        lib.sz_cancel_v1.restype = None
    except AttributeError as exc:
        raise EngineError("SPREZZATURA_LIBRARY is not libsprezzatura v1") from exc
    return lib


def _library() -> ct.CDLL:
    return _load(library_path())


def classify_predicates(
    mode: Literal["coverage", "orientation", "contact"], rows: Sequence[float]
) -> list[int]:
    """Filter a flat FP64 batch with 24 columns. Preserve unresolved rows as -1."""
    modes = ("coverage", "orientation", "contact")
    count, remainder = divmod(len(rows), 24)
    if mode not in modes or remainder or not 1 <= count <= 65536:
        raise ValueError("Expected a predicate mode and 1..65536 rows of 24 doubles")
    values = (ct.c_double * (24 * count))(*(number(x) for x in rows))
    codes = (ct.c_int8 * count)()
    classify = _library().sz_classify_predicates_v1
    classify.argtypes = [
        ct.c_int,
        ct.c_size_t,
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_int8),
    ]
    classify.restype = ct.c_int
    status = classify(modes.index(mode), count, values, codes)
    if status:
        raise EngineError(f"Native predicate filter failed with status {status}")
    return list(codes)


def catalogue() -> dict[str, Any]:
    """The library's catalogue of commands, options and configuration guides."""
    return json.loads(_library().sz_catalogue_v1().decode())


def identity() -> str:
    """SHA-256 of the loaded library; receipts of in-process runs record it."""
    digest = ct.create_string_buffer(65)
    if _library().sz_identity_v1(digest):
        raise EngineError("cannot hash libsprezzatura")
    return digest.value.decode()


def cancel() -> None:
    """Ask the active command to stop at its next checkpoint."""
    _library().sz_cancel_v1()


def run_words(words: list[str], *, check: bool = True) -> Result:
    """Run the command words exactly as on the command line.

    The call runs in a helper thread: Ctrl-C (KeyboardInterrupt) asks the
    command to pause at its next checkpoint and waits for it. With check,
    exit code 1 raises WorkflowError.
    """
    lib = _library()
    encoded = [w.encode() for w in words]
    if any(b"\0" in w for w in encoded):
        raise ValueError("command words cannot contain NUL")
    args = (ct.c_char_p * max(len(encoded), 1))(*encoded)
    out, err = ct.c_void_p(), ct.c_void_p()
    status: list[int] = []
    failures: list[Exception] = []
    launch = threading.Lock()
    started = False
    done = threading.Event()

    def call() -> None:
        # Do not start native work until Thread.start() has returned.
        # An interrupted launch must leave no orphaned solve.
        with launch:
            if not started:
                return
        try:
            status.append(
                lib.sz_run_v1(args, len(encoded), ct.byref(out), ct.byref(err))
            )
        except (
            ct.ArgumentError,
            OSError,
            ValueError,
            TypeError,
            OverflowError,
            MemoryError,
        ) as exc:
            failures.append(exc)
        finally:
            done.set()

    worker = threading.Thread(target=call, name="sprezzatura-run", daemon=True)
    # On CPython 3.12 an interrupted join() can report a live thread as
    # stopped. Only the worker knows when the ABI has released both slots.
    while True:
        try:
            if not started:
                with launch:
                    worker.start()
                    started = True
            if done.wait(0.1):
                break
        except KeyboardInterrupt:
            if not started:
                raise
            lib.sz_cancel_v1()
    try:
        if failures:
            raise failures[0]
        if not status:
            raise EngineError("native worker exited without a status")
        output = ct.string_at(out.value).decode() if out.value else ""
        error = ct.string_at(err.value).decode() if err.value else None
    finally:
        lib.sz_free_v1(out)
        lib.sz_free_v1(err)
    code = status[0]
    if code == _BUSY:
        raise EngineError(error or "another command is running in this process")
    if code in (_INVALID, _NO_MEMORY):
        raise EngineError(error or f"libsprezzatura call failed ({code})")
    result = Result(code, output, error)
    if check and code == 1:
        raise WorkflowError(result)
    return result


def _config_file(
    config: Mapping[str, Any], command: str, directory: str | os.PathLike[str] | None
) -> str:
    text = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    folder = Path.cwd() if directory is None else Path(directory)
    # Sweep receipts bind the canonical path as well as the recipe bytes.
    # Auditing must never recreate a missing original configuration.
    audit = command == "scroll verify"
    owner = "scroll-solve" if audit else command.replace(" ", "-")
    path = folder / f"sprezzatura-{owner}-{digest}.json"
    if not path.exists():
        if audit:
            raise EngineError(f"missing original sweep recipe: {path}")
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(text + "\n")
        os.replace(temporary, path)
    elif path.read_text().strip() != text:
        raise EngineError(f"{path} exists with different content")
    return str(path)


def _value(value: Any) -> str:
    if isinstance(value, bool):
        raise TypeError("only flag options take booleans")
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, (list, tuple)):
        return ",".join(_value(v) for v in value)
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _wfrows(action: str, *args: Any, check: bool, **options: Any) -> Result:
    words = ["wfrows"]
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if key in ("spill_rows", "amg", "events"):
            if type(value) is not bool:
                raise TypeError(f"{key} requires a boolean")
            if value:
                words.append(flag)
        elif value is not None:
            if type(value) is not int:
                raise TypeError(f"{key} requires an integer")
            words.extend((flag, str(value)))
    if action in ("solve", "resume", "resume-to") and type(args[-1]) is not int:
        raise TypeError("The WFROWS budget requires an integer")
    words.append(action)
    words.extend(str(v) if type(v) is int else os.fspath(v) for v in args)
    return run_words(words, check=check)


def run(
    command: str | list[str],
    /,
    *,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
    **options: Any,
) -> Result:
    """Run a command, for example ``run("scroll solve", config=..., output=..., sweeps=10)``.

    Options are keyword arguments; None leaves an option out. A list value
    is joined with commas (``device=["cuda:0", "cuda:1"]``).
    """
    words = command.split() if isinstance(command, str) else list(command)
    if not words:
        raise ValueError("missing command")
    label = " ".join(words)
    for key, value in options.items():
        if value is None:
            continue
        name = key.replace("_", "-")
        if name in _FLAGS:
            if value is not True and value is not False:
                raise TypeError(f"{key} is a flag and takes True or False")
            if value:
                words.append(f"--{name}")
            continue
        if name == "config" and isinstance(value, Mapping):
            value = _config_file(value, label, config_dir)
        if (
            label == "remote call"
            and name == "arguments"
            and isinstance(value, Mapping)
        ):
            value = json.dumps(dict(value), allow_nan=False, separators=(",", ":"))
        words += [f"--{name}", _value(value)]
    return run_words(words, check=check)
