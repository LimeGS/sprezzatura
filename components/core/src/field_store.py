"""Single-writer, recoverable ZYX fields with bounded NPZ reader retention.

Chunks ordinarily encode float32 deltas about a float64 offset. Prescribed
values can require an unshifted float64 chunk. Other stored values are quantized,
not a convergence certificate or a lossless float64 export. Missing chunks are
numerical zero with no observations; an explicit boolean mask survives even a
zero-valued commit. Progress is caller-owned JSON (including cumulative sweep
statistics), published atomically with the owned core.

The directory and its immutable generations must remain exclusively owned by
this store, including while cached. Restore checks every referenced payload;
uncached reads hash and decode the same bytes. Cache budgets bound retained
arrays plus an overhead charge, not returned arrays or whole-process memory.
Reader batches contain at most ``workers`` chunks; defaults retain nothing and
use one reader. Filesystem durability requires local POSIX flock/rename/fsync
semantics. After a publication or storage-admission error, close and reopen.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import itertools
import json
import math
import os
import re
import shutil
import stat
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from threading import Lock, RLock
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np
from numpy.typing import ArrayLike, NDArray

_Key = tuple[int, int, int]
_Chunk = tuple[NDArray[np.float32] | NDArray[np.float64], float, NDArray[np.uint8]]


@dataclass(frozen=True)
class NodeReadPlan:
    """Immutable chunk-local gather geometry, with no field values or generations.

    Created by ``BlockStore.prepare_nodes``; reusable with the same grid/chunk
    geometry. ``nbytes`` conservatively includes array owners and metadata.
    """

    shape: _Key
    chunk: int
    result_shape: tuple[int, ...]
    keys: tuple[_Key, ...]
    starts: NDArray[np.int64]
    order: NDArray[np.int64]
    local: NDArray[np.int64]

    @property
    def nbytes(self) -> int:
        return self.starts.nbytes + self.order.nbytes + self.local.nbytes + 1024 + 256 * len(self.keys)


class StorageBudgetError(RuntimeError):
    """Terminal storage admission failure; close the store before retrying."""


def _integer(value: Any, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError("expected an integer within bounds")
    return int(value)


def _triple(value: Sequence[int], minimum: int = 0) -> _Key:
    try:
        parts = tuple(value)
    except TypeError as error:
        raise ValueError("expected three integer ZYX coordinates") from error
    if len(parts) != 3:
        raise ValueError("expected three integer ZYX coordinates")
    return _integer(parts[0], minimum), _integer(parts[1], minimum), _integer(parts[2], minimum)


def _finite_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite JSON number")
    return number


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


def _json_load(raw: bytes) -> Any:
    return json.loads(raw, object_pairs_hook=_unique_object, parse_float=_finite_float, parse_constant=_finite_float)


def _json_bytes(value: Any) -> bytes:
    try:
        raw = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        _json_load(raw)
        return raw
    except (TypeError, OverflowError) as error:
        raise ValueError("expected finite JSON data") from error


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_file(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def atomic_json(path: str | os.PathLike[str], value: Any) -> None:
    """Publish finite JSON via a unique same-directory temporary and two fsyncs.

    The parent must exist and the target cannot be a symlink. An exception after
    replace may mean publication happened: callers must stop and inspect/reopen.
    Failed temporaries are left for inspection, never silently pruned.
    """
    _atomic_json_bytes(Path(path), _json_bytes(value))


def _atomic_json_bytes(path: Path, raw: bytes) -> None:
    """Publish bytes already serialized and validated by ``_json_bytes``."""
    if path.is_symlink():
        raise ValueError("JSON target cannot be a symlink")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.pending")
    _write_file(temporary, raw)
    os.replace(temporary, path)
    _sync_directory(path.parent)


def _read_file(path: Path, expected_bytes: int | None = None) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError("checkpoint member must be a regular file")
        if expected_bytes is not None and metadata.st_size != expected_bytes:
            raise ValueError("checkpoint chunk size differs")
        raw = stream.read() if expected_bytes is None else stream.read(expected_bytes + 1)
    if expected_bytes is not None and len(raw) != expected_bytes:
        raise ValueError("checkpoint chunk size changed")
    return raw


def _array(raw: bytes, shapes: tuple[tuple[int, ...], ...], dtype: Any) -> NDArray[Any]:
    stream = io.BytesIO(raw)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, actual_dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, actual_dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError("unsupported checkpoint NPY version")
    allowed = dtype if isinstance(dtype, tuple) else (dtype,)
    if shape not in shapes or actual_dtype not in tuple(np.dtype(t) for t in allowed):
        raise ValueError("checkpoint array shape/dtype differs")
    data = stream.read()
    if len(data) != math.prod(shape) * actual_dtype.itemsize:
        raise ValueError("checkpoint array byte count differs")
    return np.frombuffer(data, dtype=actual_dtype).reshape(shape, order="F" if fortran else "C")


def _archive(raw: bytes, shape: _Key) -> _Chunk:
    count = math.prod(shape)
    specifications = {
        "delta.npy": ((shape,), (np.float32, np.float64), count * 8),
        "offset.npy": (((),), np.float64, 8),
        "observed.npy": (((0,), ((count + 7) // 8,)), np.uint8, (count + 7) // 8),
    }
    arrays = {}
    try:
        with ZipFile(io.BytesIO(raw)) as archive:
            members = archive.infolist()
            if len(members) != 3 or {member.filename for member in members} != set(specifications):
                raise ValueError("checkpoint NPZ members differ")
            for member in members:
                shapes, dtype, size = specifications[member.filename]
                if member.file_size > size + 10016 or member.flag_bits & 1:
                    raise ValueError("oversized or encrypted checkpoint member")
                arrays[member.filename] = _array(archive.read(member), shapes, dtype)
    except (BadZipFile, EOFError, OSError, RuntimeError) as error:
        raise ValueError("invalid checkpoint NPZ") from error
    return arrays["delta.npy"], float(arrays["offset.npy"]), arrays["observed.npy"]


def _decode(raw: bytes, shape: _Key) -> _Chunk:
    delta, offset, observed = _archive(raw, shape)
    count = math.prod(shape)
    if delta.dtype == np.float64 and offset != 0:
        raise ValueError("lossless checkpoint values require a zero offset")
    with np.errstate(over="ignore", invalid="ignore"):
        finite = np.isfinite(delta.astype(np.float64) + offset).all()
    if not finite or not math.isfinite(offset):
        raise ValueError("nonfinite decoded checkpoint")
    if observed.size and count % 8 and int(observed[-1]) & ((1 << (8 - count % 8)) - 1):
        raise ValueError("nonzero observation padding bits")
    return delta, offset, observed


@dataclass(frozen=True)
class CheckpointSnapshot:
    """Detached bytes of one published generation. Payload lifetimes require the writer lease."""

    raw: bytes

    @property
    def checkpoint_sha256(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()

    @property
    def manifest(self) -> dict[str, Any]:
        value = _json_load(self.raw)
        if not isinstance(value, dict):
            raise ValueError("malformed checkpoint manifest")
        return value


def checkpoint_snapshot(root: str | os.PathLike[str]) -> CheckpointSnapshot:
    """Read a single metadata generation without opening a second writer."""
    return CheckpointSnapshot(_read_file(Path(root) / "CHECKPOINT.json"))


def _digest(value: Any) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _budget(manifest: dict[str, Any], initial: int) -> int:
    budget = initial
    history = manifest.get("sweep_extensions", [])
    if (
        type(initial) is not int
        or initial < 1
        or not isinstance(history, list)
        or not isinstance(manifest.get("identity"), dict)
    ):
        raise ValueError("invalid field sweep history")
    for entry in history:
        if (
            not isinstance(entry, dict)
            or type(entry.get("from")) is not int
            or entry["from"] != budget
            or type(entry.get("to")) is not int
            or entry["to"] <= budget
        ):
            raise ValueError("invalid field sweep history")
        for key in (
            "previous_checkpoint_sha256",
            "identity_sha256",
            "progress_sha256",
            "chunks_sha256",
        ):
            if not isinstance(entry.get(key), str) or not re.fullmatch("[0-9a-f]{64}", entry[key]):
                raise ValueError("invalid field sweep audit digest")
        if entry["identity_sha256"] != _digest(dict(manifest["identity"], sweeps=budget)):
            raise ValueError("field problem changed across sweep extension")
        budget = entry["to"]
    if type(manifest["identity"].get("sweeps")) is not int or manifest["identity"]["sweeps"] != budget:
        raise ValueError("field sweep budget differs from extension history")
    return budget


def effective_budget(root: str | os.PathLike[str], initial: int) -> int:
    """Check the complete extension chain against the original sweep count."""
    try:
        snapshot = checkpoint_snapshot(root)
    except FileNotFoundError:
        if type(initial) is not int or initial < 1:
            raise ValueError("invalid field sweep history")
        return initial
    return _budget(snapshot.manifest, initial)


def _native_engine(identity: dict[str, Any]) -> str:
    """Check the entire recorded implementation without probing CUDA."""
    from block_solver import native_solver_identity

    expected = identity.get("native_solver")
    if identity.get("kernel") != "native" or not isinstance(expected, dict):
        raise ValueError("incomplete native checkpoint identity")
    # A CPU coordinator may have CUDA local workers. The recorded local
    # implementation determines which backend library must still be present.
    device = "cuda" if expected.get("kernel") == "native-cuda-v1" else "cpu"
    actual = native_solver_identity(device, probe=False)
    if expected != actual or "engine_sha256" not in actual:
        raise ValueError("native checkpoint identity differs from the installed implementation")
    return actual["engine_sha256"]


class BlockStore:
    """Lifetime writer lease over ``root/CHECKPOINT.json`` and immutable chunks.

    ``key`` is a three-integer chunk index; read boxes are nonempty half-open
    integer ZYX bounds. ``nodes`` preserves arbitrary integer-array shape/order
    and duplicates. ``observed=None`` means unsupported, not observed zero.

    ``max_bytes`` includes existing files (also orphans), old generations, new
    payloads and replacement manifests at publication peak. ``reserve_bytes``
    protects free filesystem bytes at admission; it cannot reserve disk against
    unrelated writers. Both are logical byte budgets, not filesystem block usage.
    ``stored_bytes`` in a commit receipt counts only manifest-referenced payloads.
    ``manifest`` returns a detached snapshot; no caller may mutate store files.

    ``write_back=True`` keeps commits in memory: reads see them at once, and
    ``flush`` publishes every pending chunk with the latest progress as one
    checkpoint (in the background with ``wait=False``). The on-disk checkpoint is
    always a state some sequence of commits reached, never a mix. ``close`` and
    ``save_progress`` flush and wait. Pending chunks are never evicted, so the
    caller sizes memory for them; ``prepare`` observers need ``write_back=False``.

    An ordinary store can inspect native scientific checkpoints without the
    SDK. Use ``NativeBlockStore`` for writes, including initialization and budget
    extensions, with the same implementation that created the checkpoint.
    """

    _native = False

    def __init__(
        self,
        root: str | os.PathLike[str],
        shape: Sequence[int],
        chunk: int,
        identity: Any,
        resume: bool = False,
        *,
        cache_bytes: int = 0,
        workers: int = 1,
        max_bytes: int | None = None,
        reserve_bytes: int = 0,
        write_back: bool = False,
    ) -> None:
        self.root = Path(root)
        self.shape = _triple(shape, 1)
        self.chunk = _integer(chunk, 1)
        if max(math.prod(self.shape), self.chunk) > np.iinfo(np.intp).max:
            raise ValueError("grid exceeds integer indexing capacity")
        self.max_cache_bytes = _integer(cache_bytes)
        self.workers = _integer(workers, 1)
        self.max_bytes = None if max_bytes is None else _integer(max_bytes)
        self.reserve_bytes = _integer(reserve_bytes)
        identity = _json_load(_json_bytes(identity))
        if not isinstance(write_back, bool):
            raise ValueError("write_back must be boolean")
        self.write_back = write_back
        self._dirty: dict[str, tuple[_Chunk | None, float]] = {}
        self._pending_progress: dict[str, Any] | None = None
        self._flush_lock = Lock()
        self._flusher: ThreadPoolExecutor | None = None
        self._flush_future: Future[None] | None = None
        self.flush_stats: dict[str, Any] = dict(flushes=0, chunks=0, bytes=0, seconds=0.0, last_s=None, running=False)
        if not isinstance(resume, bool) or self.root.is_symlink():
            raise ValueError("invalid resume flag or symlink store root")
        self.stats = dict(hits=0, loads=0, zeros=0, evictions=0, peak_cache_bytes=0)
        self._cache: OrderedDict[str, _Chunk] = OrderedDict()
        self._cache_nbytes = 0
        self._operation, self._cache_lock = RLock(), Lock()
        self._pool: ThreadPoolExecutor | None = None
        self._lease: int | None = None
        self._closed = self._poisoned = False
        scientific = isinstance(identity, dict) and identity.get("schema") == "winding-block-solve-v1"
        pinned = scientific and (identity.get("kernel") == "native" or "native_solver" in identity)
        self._read_only = pinned and not self._native
        if self._read_only and not resume:
            raise ValueError("native checkpoint creation requires NativeBlockStore")
        self._writer: Any = None
        try:
            if self._native:
                from sprezzatura.checkpoint import Writer

                digest = _native_engine(identity) if scientific else None
                self._writer = Writer(self.root, resume, StorageBudgetError, digest)
            else:
                self._open_lease(resume)
            if resume:
                self._manifest = self._snapshot().manifest
                self._validate_manifest(identity)
                self._stored_bytes = sum(v["bytes"] for v in self._manifest["chunks"].values())
                for label, record in self._manifest["chunks"].items():
                    key = self._label_key(label)
                    self._decode_payload(record, key)
            else:
                self._manifest = dict(
                    identity=identity,
                    shape=list(self.shape),
                    chunk=self.chunk,
                    chunks={},
                    progress={},
                    initialization="numerical zero, not an observed value",
                )
                self._publish(self._manifest)
        except BaseException:
            self.close(flush=False)
            raise

    def _open_lease(self, resume: bool) -> None:
        if not resume:
            try:
                self.root.mkdir(exist_ok=False)
            except FileExistsError:
                # The owned supervisor creates only its lease before the first worker.
                if not self.root.is_dir() or {p.name for p in self.root.iterdir()} != {".supervisor.lock"}:
                    raise
                marker = (self.root / ".supervisor.lock").lstat()
                if not stat.S_ISREG(marker.st_mode) or marker.st_size:
                    raise
            _sync_directory(self.root.parent.resolve())
        metadata = self.root.lstat()
        if not stat.S_ISDIR(metadata.st_mode):
            raise ValueError("store root must be a directory")
        self._root_identity = (metadata.st_dev, metadata.st_ino)
        self._lease = os.open(self.root / ".writer.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        if not stat.S_ISREG(os.fstat(self._lease).st_mode):
            raise ValueError("writer lease must be a regular file")
        try:
            fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("field store already has a writer") from error

    @property
    def manifest(self) -> dict[str, Any]:
        with self._operation:
            return deepcopy(self._manifest)

    @property
    def stored_bytes(self) -> int:
        """Bytes referenced by the most recently published checkpoint."""
        with self._operation:
            return self._stored_bytes

    @property
    def cache_nbytes(self) -> int:
        return self._cache_nbytes

    def _ensure_open(self) -> None:
        if self._closed or self._poisoned:
            raise RuntimeError("field store is closed or failed; close and resume from disk")
        if self._writer is not None:
            try:
                self._writer.check()
            except (OSError, RuntimeError):
                self._poisoned = True
                raise
            return
        root = self.root.lstat()
        lease = (self.root / ".writer.lock").lstat()
        assert self._lease is not None
        owned = os.fstat(self._lease)
        if (root.st_dev, root.st_ino) != self._root_identity or (lease.st_dev, lease.st_ino) != (
            owned.st_dev,
            owned.st_ino,
        ):
            self._poisoned = True
            raise RuntimeError("field store ownership changed")

    def _require_writer(self) -> None:
        if self._read_only:
            raise RuntimeError("native checkpoint is read-only in BlockStore; use NativeBlockStore")

    def _snapshot(self) -> CheckpointSnapshot:
        if self._writer is not None:
            return CheckpointSnapshot(self._writer.read("CHECKPOINT.json"))
        return checkpoint_snapshot(self.root)

    def snapshot(self) -> CheckpointSnapshot:
        """Read the last durable manifest, joining an in-flight flush without writing dirty chunks."""
        with self._flush_lock:
            if self._flush_future is not None:
                self._flush_future.result()
            with self._operation:
                self._ensure_open()
                snapshot = self._snapshot()
                if _json_bytes(snapshot.manifest) != _json_bytes(self._manifest):
                    raise ValueError("checkpoint changed during writer lease")
                return snapshot

    def verify(self) -> CheckpointSnapshot:
        """Verify stored hashes and decode every referenced chunk, bypassing the reader cache.

        This checks the durable payloads and codec. Numerical residuals are a separate solver pass.
        """
        snapshot = self.snapshot()
        with self._operation:
            self._ensure_open()
            manifest = snapshot.manifest
            if _json_bytes(manifest) != _json_bytes(self._manifest):
                raise ValueError("checkpoint changed during verification")
            for label, record in manifest["chunks"].items():
                self._decode_payload(record, self._label_key(label))
        return snapshot

    def extend_budget(
        self,
        target: int,
        initial: int,
        *,
        protected_paths: Iterable[str | os.PathLike[str]] = (),
    ) -> int:
        """Raise a fully exhausted absolute sweep limit under the exclusive lease.

        The caller holds the outer run lock and supplies the paths of derived products.
        Use a write-through store opened on the validated scientific problem.
        Repeating an already committed target is a no-op.
        """
        self._require_writer()
        if type(target) is not int or target < 1:
            raise ValueError("positive field sweep target required")
        if self.write_back:
            raise ValueError("budget extension requires a write-through store")
        with self._operation:
            self._ensure_open()
            snapshot = self._snapshot()
            old = snapshot.manifest
            if _json_bytes(old) != _json_bytes(self._manifest):
                raise ValueError("checkpoint changed during sweep extension")
            if self._writer is not None and old["identity"].get("schema") == "winding-block-solve-v1":
                _native_engine(old["identity"])
            budget = _budget(old, initial)
            if target < budget:
                raise ValueError("field sweep target cannot decrease")
            if target == budget:
                return budget
            for candidate in protected_paths:
                try:
                    Path(candidate).lstat()
                except FileNotFoundError:
                    continue
                raise ValueError("cannot extend a published field")
            count = math.prod((n - 1) // self.chunk + 1 for n in self.shape)
            progress = old["progress"]
            completed = progress.get("completed_sweeps")
            if (
                old["identity"].get("schema") != "winding-block-solve-v1"
                or old["identity"].get("order_scope") == "partial"
                or len(old["chunks"]) != count
                or _integer(progress.get("sweep"), 1) != budget
                or _integer(progress.get("next_block")) != count
                or not isinstance(completed, list)
                or len(completed) != budget
                or any(
                    not isinstance(row, dict)
                    or _integer(row.get("sweep"), 1) != i
                    or _integer(row.get("cores"), 1) != count
                    for i, row in enumerate(completed, 1)
                )
            ):
                raise ValueError("field extension requires a complete exhausted sweep boundary")
            proposed = deepcopy(old)
            proposed["identity"]["sweeps"] = target
            proposed.setdefault("sweep_extensions", []).append(
                dict(
                    **{"from": budget, "to": target},
                    previous_checkpoint_sha256=snapshot.checkpoint_sha256,
                    identity_sha256=_digest(old["identity"]),
                    progress_sha256=_digest(progress),
                    chunks_sha256=_digest(old["chunks"]),
                )
            )
            self._publish(proposed)
            return target

    def _key(self, key: Sequence[int]) -> _Key:
        key = _triple(key)
        if any(k * self.chunk >= n for k, n in zip(key, self.shape)):
            raise ValueError("chunk key outside field")
        return key

    def _label_key(self, label: str) -> _Key:
        if (
            not isinstance(label, str)
            or re.fullmatch(r"(?:0|[1-9][0-9]*)-(?:0|[1-9][0-9]*)-(?:0|[1-9][0-9]*)", label) is None
        ):
            raise ValueError("invalid checkpoint chunk label")
        return self._key(tuple(int(v) for v in label.split("-")))

    def _shape(self, key: _Key) -> _Key:
        z, y, x = (min(self.chunk, n - k * self.chunk) for k, n in zip(key, self.shape))
        return z, y, x

    def _validate_manifest(self, identity: Any) -> None:
        manifest = self._manifest
        required = {"identity", "shape", "chunk", "chunks", "progress"}
        if not isinstance(manifest, dict) or not required <= manifest.keys():
            raise ValueError("malformed checkpoint manifest")
        if (
            _triple(manifest["shape"], 1) != self.shape
            or _integer(manifest["chunk"], 1) != self.chunk
            or _json_bytes(manifest["identity"]) != _json_bytes(identity)
        ):
            raise ValueError("checkpoint identity/shape/chunk differs")
        if not isinstance(manifest["chunks"], dict) or not isinstance(manifest["progress"], dict):
            raise ValueError("malformed checkpoint chunks/progress")
        for label, record in manifest["chunks"].items():
            key = self._label_key(label)
            if not isinstance(record, dict) or not {"path", "sha256", "bytes", "quantization_max"} <= record.keys():
                raise ValueError("malformed checkpoint chunk record")
            if (
                not isinstance(record["path"], str)
                or re.fullmatch(re.escape(label) + r"\.g[0-9a-f]+\.npz", record["path"]) is None
            ):
                raise ValueError("invalid checkpoint generation path")
            if not isinstance(record["sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None:
                raise ValueError("invalid checkpoint digest")
            if _integer(record["bytes"], 1) > math.prod(self._shape(key)) * 9 + 65536:
                raise ValueError("oversized checkpoint payload")
            error = record["quantization_max"]
            if type(error) not in (float, int) or not math.isfinite(error) or error < 0:
                raise ValueError("invalid checkpoint quantization error")

    def _decode_payload(self, record: dict[str, Any], key: _Key) -> _Chunk:
        raw = self._payload(record)
        shape = self._shape(key)
        if self._writer is not None:
            return self._writer.validate(_archive(raw, shape))
        return _decode(raw, shape)

    def _payload(self, record: dict[str, Any]) -> bytes:
        if self._writer is not None:
            return self._writer.read(record["path"], record["sha256"], record["bytes"])
        raw = _read_file(self.root / record["path"], record["bytes"])
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError("checkpoint chunk hash differs")
        return raw

    @staticmethod
    def _charge(value: _Chunk) -> int:
        return value[0].nbytes + value[2].nbytes + 512

    def _load(self, key: _Key) -> _Chunk | None:
        label = "-".join(map(str, key))
        with self._cache_lock:
            if label in self._dirty:
                self.stats["hits"] += 1
                return self._dirty[label][0]
        record = self._manifest["chunks"].get(label)
        with self._cache_lock:
            if record is None:
                self.stats["zeros"] += 1
                return None
            name = record["path"]
            if name in self._cache:
                self._cache.move_to_end(name)
                self.stats["hits"] += 1
                return self._cache[name]
        value = self._decode_payload(record, key)
        with self._cache_lock:
            self.stats["loads"] += 1
        self._retain(name, value)
        return value

    def _retain(self, name: str, value: _Chunk) -> None:
        charge = self._charge(value)
        with self._cache_lock:
            if name in self._cache:
                return
            if charge <= self.max_cache_bytes:
                while self._cache_nbytes + charge > self.max_cache_bytes:
                    _, retired = self._cache.popitem(last=False)
                    self._cache_nbytes -= self._charge(retired)
                    self.stats["evictions"] += 1
                self._cache[name] = value
                self._cache_nbytes += charge
                self.stats["peak_cache_bytes"] = max(self.stats["peak_cache_bytes"], self._cache_nbytes)

    def _chunks(self, keys: Iterable[_Key]) -> Iterator[tuple[_Key, _Chunk | None]]:
        if self.workers == 1:
            for key in keys:
                yield key, self._load(key)
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="field-read")
        iterator = iter(keys)
        while batch := list(itertools.islice(iterator, self.workers)):
            futures = [self._pool.submit(self._load, key) for key in batch]
            try:
                values = [future.result() for future in futures]
            finally:
                # An integrity failure must also drain the other readers before publication.
                wait(futures)
            yield from zip(batch, values)

    def _read(self, lo: Sequence[int], hi: Sequence[int], observed: bool) -> NDArray[Any]:
        with self._operation:
            self._ensure_open()
            low, high = np.array(_triple(lo)), np.array(_triple(hi))
            if (high > self.shape).any() or (high <= low).any():
                raise ValueError("field read outside grid")
            result = np.zeros(tuple(high - low), dtype=bool if observed else np.float64)
            keys = (
                (z, y, x)
                for z, y, x in itertools.product(
                    *(range(int(a), int(b) + 1) for a, b in zip(low // self.chunk, (high - 1) // self.chunk))
                )
            )
            for key, value in self._chunks(keys):
                if value is None:
                    continue
                if self._writer is not None:
                    self._writer.box(value, tuple(k * self.chunk for k in key), low, result, observed)
                    continue
                origin = np.asarray(key) * self.chunk
                a, b = np.maximum(low, origin), np.minimum(high, origin + np.asarray(self._shape(key)))
                destination = tuple(slice(int(x), int(y)) for x, y in zip(a - low, b - low))
                source = tuple(slice(int(x), int(y)) for x, y in zip(a - origin, b - origin))
                delta, offset, mask = value
                if observed:
                    if mask.size:
                        result[destination] = np.unpackbits(mask, count=delta.size).reshape(delta.shape)[source]
                else:
                    result[destination] = delta[source]
                    result[destination] += offset
            return result

    def read(self, lo: Sequence[int], hi: Sequence[int]) -> NDArray[np.float64]:
        """Read a nonempty half-open integer ZYX box as a new float64 array."""
        return self._read(lo, hi, False)

    def read_observed(self, lo: Sequence[int], hi: Sequence[int]) -> NDArray[np.bool_]:
        """Read explicit observation support, including supported numerical zeros."""
        return self._read(lo, hi, True)

    def nodes(self, flat: ArrayLike) -> NDArray[np.float64]:
        """Read flat ZYX integer indices, preserving duplicates and input shape."""
        return self.read_nodes_plan(self.prepare_nodes(flat))

    def prepare_nodes(self, flat: ArrayLike) -> NodeReadPlan:
        """Validate and snapshot node geometry once; the caller owns plan memory."""
        with self._operation:
            self._ensure_open()
            if not isinstance(flat, np.ndarray):
                for index in np.asarray(flat, dtype=object).flat:
                    _integer(index)
            indices = np.asarray(flat)
            if indices.size == 0 and not isinstance(flat, np.ndarray):
                indices = indices.astype(np.int64)
            if indices.dtype.kind not in "iu" or (indices < 0).any() or (indices >= math.prod(self.shape)).any():
                raise ValueError("node indices must be integers inside field")
            if self._writer is not None:
                from sprezzatura.restrict import prepare_nodes

                return prepare_nodes(self.shape, self.chunk, indices)
            coords = np.array(np.unravel_index(indices.astype(np.intp).ravel(), self.shape)).T
            grid_shape = tuple((n + self.chunk - 1) // self.chunk for n in self.shape)
            labels = np.ravel_multi_index(tuple((coords // self.chunk).T), grid_shape)
            order = np.argsort(labels, kind="stable")
            starts = np.r_[0, np.flatnonzero(np.diff(labels[order])) + 1, len(order)]
            if not indices.size:
                starts = np.array([0], np.int64)
            keys = tuple(_triple(np.unravel_index(labels[order[a]], grid_shape)) for a in starts[:-1])
            local = np.empty(len(order), np.int64)
            for key, a, b in zip(keys, starts[:-1], starts[1:]):
                local[a:b] = np.ravel_multi_index(tuple((coords[order[a:b]] % self.chunk).T), self._shape(key))
            arrays = tuple(np.frombuffer(a.astype(np.int64).tobytes(), dtype=np.int64) for a in (starts, order, local))
            return NodeReadPlan(self.shape, self.chunk, indices.shape, keys, *arrays)

    def read_nodes_plan(self, plan: NodeReadPlan) -> NDArray[np.float64]:
        """Gather current generations using a plan returned by ``prepare_nodes``."""
        with self._operation:
            self._ensure_open()
            if not isinstance(plan, NodeReadPlan) or plan.shape != self.shape or plan.chunk != self.chunk:
                raise ValueError("node plan geometry differs")
            result = np.zeros(plan.result_shape, np.float64)
            for a, b, (_, value) in zip(plan.starts[:-1], plan.starts[1:], self._chunks(plan.keys)):
                if value is not None:
                    if self._writer is not None:
                        self._writer.gather(value, plan.local[a:b], plan.order[a:b], result)
                        continue
                    delta, offset, _ = value
                    result.ravel()[plan.order[a:b]] = delta.flat[plan.local[a:b]].astype(np.float64) + offset
            return result

    def _admit(self, additional: int) -> None:
        if self._writer is not None:
            self._writer.admit(additional, self.max_bytes, self.reserve_bytes)
            return
        used = 0
        if self.max_bytes is not None:
            for directory, subdirs, files in os.walk(self.root):
                names = files + [name for name in subdirs if (Path(directory) / name).is_symlink()]
                used += sum((Path(directory) / name).lstat().st_size for name in names)
        if (self.max_bytes is not None and used + additional > self.max_bytes) or shutil.disk_usage(
            self.root
        ).free < additional + self.reserve_bytes:
            self._poisoned = True
            raise StorageBudgetError("field checkpoint exceeds storage cap or free-space reserve")

    @staticmethod
    def _progress(progress: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(progress, dict):
            raise ValueError("checkpoint progress must be a JSON object")
        return _json_load(_json_bytes(progress))

    def _publish(
        self,
        manifest: dict[str, Any],
        payload: tuple[str, bytes] | None = None,
        prepare: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any] | None:
        self._require_writer()
        manifest_bytes = _json_bytes(manifest)
        diagnostics: dict[str, Any] | None = None
        try:
            self._admit(len(manifest_bytes) + (len(payload[1]) if payload else 0))
            if prepare is not None:
                previous = self._snapshot().raw
                diagnostics = dict(checkpoint_sha256=None, prepare_error=None)
                try:
                    descriptor = dict(
                        checkpoint_path=str((self.root / "CHECKPOINT.json").resolve()),
                        previous_checkpoint_sha256=hashlib.sha256(previous).hexdigest(),
                        checkpoint_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                        manifest=deepcopy(manifest),
                        scientific_bytes=len(manifest_bytes) + (len(payload[1]) if payload else 0),
                        reserve_bytes=self.reserve_bytes,
                    )
                    diagnostics["checkpoint_sha256"] = descriptor["checkpoint_sha256"]
                    prepare(descriptor)
                except Exception as error:
                    # This observer cannot read/write science; failure never poisons the store.
                    diagnostics["prepare_error"] = f"{type(error).__name__}: {error}"
            if self._writer is not None:
                self._writer.publish(manifest_bytes, payload)
            else:
                if payload is not None:
                    name, raw = payload
                    destination = self.root / name
                    if destination.exists() or destination.is_symlink():
                        raise FileExistsError("immutable checkpoint generation already exists")
                    temporary = self.root / (name + ".pending")
                    _write_file(temporary, raw)
                    os.replace(temporary, destination)
                    _sync_directory(self.root)
                _atomic_json_bytes(self.root / "CHECKPOINT.json", manifest_bytes)
        except BaseException:
            self._poisoned = True
            with self._cache_lock:
                self._cache.clear()
                self._cache_nbytes = 0
            raise
        self._manifest = manifest
        self._stored_bytes = sum(v["bytes"] for v in manifest["chunks"].values())
        return diagnostics

    def commit(
        self,
        key: Sequence[int],
        values: ArrayLike,
        progress: dict[str, Any],
        observed: ArrayLike | None = None,
        *,
        prepare: Callable[[dict[str, Any]], None] | None = None,
        exact_mask: ArrayLike | None = None,
    ) -> dict[str, Any]:
        """Durably replace one entire owned core and progress in one transaction.

        The receipt's ``quantization_max`` is the maximum absolute decoded-core
        error, not a stored/global residual or a decoded fixed-value guarantee.
        Entries selected by a matching boolean ``exact_mask`` decode exactly. The
        codec tries centered float32 followed by float32 relative to an anchor,
        then uses unshifted float64 when the required values still differ.
        """
        self._require_writer()
        if self.write_back and prepare is not None:
            raise ValueError("prepare observers need write_back=False")
        with self._operation:
            self._ensure_open()
            self._raise_flush_error()
            key = self._key(key)
            shape = self._shape(key)
            array = np.asarray(values)
            if array.dtype.kind not in "iuf" or array.shape != shape:
                raise ValueError("invalid owned core shape or real dtype")
            exact = None if exact_mask is None else np.asarray(exact_mask)
            if exact is not None and (exact.shape != shape or exact.dtype != np.bool_):
                raise ValueError("exact_mask must be a matching boolean array")
            if exact is not None and (
                isinstance(values, (list, tuple)) or array.dtype.kind in "iu" or array.dtype.itemsize > 8
            ):
                from field_accuracy import declared_float64

                # Check the caller's original scalar values, before dtype promotion:
                # integer 2**53+1 must never acquire a lossless binary64 receipt.
                original = np.asarray(values, dtype=object) if isinstance(values, (list, tuple)) else array
                declared_float64(original[exact], "exact_mask values")
            array = np.array(array, dtype=np.float64, copy=True)
            if not np.isfinite(array).all():
                raise ValueError("nonfinite owned core values")
            mask: NDArray[np.uint8] = np.empty(0, np.uint8)
            if observed is not None:
                support = np.asarray(observed)
                if support.shape != shape or support.dtype != np.bool_:
                    raise ValueError("observed must be a matching boolean array")
                mask = self._writer.pack(support) if self._writer is not None else np.packbits(support)
            if self.write_back:
                return self._commit_pending("-".join(map(str, key)), array, mask, observed is not None, progress, exact)
            next_manifest = deepcopy(self._manifest)
            next_manifest["progress"] = self._progress(progress)
            label = "-".join(map(str, key))
            old = next_manifest["chunks"].pop(label, None)
            payload = None
            decoded = None
            error = 0.0
            if array.any() or observed is not None:
                delta, offset, error = self._encode_chunk(array, exact)
                stream = io.BytesIO()
                np.savez(stream, delta=delta, offset=offset, observed=mask)
                raw = stream.getvalue()
                decoded = (
                    self._writer.validate(_archive(raw, shape)) if self._writer is not None else _decode(raw, shape)
                )
                name = f"{label}.g{uuid.uuid4().hex}.npz"
                next_manifest["chunks"][label] = dict(
                    path=name, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), quantization_max=error
                )
                payload = name, raw
            if old is not None:
                try:
                    self._payload(old)
                except BaseException:
                    self._poisoned = True
                    with self._cache_lock:
                        self._cache.clear()
                        self._cache_nbytes = 0
                    raise
            diagnostics = (
                self._publish(next_manifest, payload)
                if prepare is None
                else self._publish(next_manifest, payload, prepare=prepare)
            )
            if old is not None:
                with self._cache_lock:
                    retired = self._cache.pop(old["path"], None)
                    if retired is not None:
                        self._cache_nbytes -= self._charge(retired)
                try:
                    if self._writer is not None:
                        self._writer.retire(old["path"], old["sha256"], old["bytes"])
                    else:
                        self._payload(old)
                        (self.root / old["path"]).unlink()
                        _sync_directory(self.root)
                except BaseException:
                    self._poisoned = True
                    raise
            if payload is not None and decoded is not None:
                self._retain(payload[0], decoded)
            # shortcut: interrupted/unreferenced generations require verified manual cleanup.
            result = dict(quantization_max=error, stored_bytes=self.stored_bytes)
            if diagnostics is not None:
                result.update(diagnostics)
            return result

    def _encode_chunk(
        self, array: NDArray[np.float64], exact: NDArray[np.bool_] | None
    ) -> tuple[NDArray[np.float32] | NDArray[np.float64], float, float]:
        if self._writer is not None:
            return self._writer.encode(array, exact)
        return self._encode(array, exact)

    @staticmethod
    def preview_core(values, exact_mask=None):
        """Decode the same deterministic delta and offset as a commit of these inputs."""
        array = np.array(values, dtype=np.float64, copy=True)
        if not np.isfinite(array).all():
            raise ValueError("nonfinite owned core values")
        delta, offset, _ = BlockStore._encode(array, exact_mask)
        return delta.astype(np.float64) + offset

    @staticmethod
    def _encode(array, exact):
        required = array[exact] if exact is not None else np.empty(0, np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            mean = np.float64(array.mean())
            offsets = [mean]
            if required.size:
                # An anchor plus a float32 step toward the mean keeps the deltas as small as the
                # mean's do, so precision is not lost when the mean itself cannot restore the anchor.
                anchor = required[0]
                offsets.append(anchor + np.float64(np.float32(mean - anchor)))
                offsets.append(anchor)
            for offset in offsets:
                delta = (array - offset).astype(np.float32)
                restored = delta.astype(np.float64) + offset
                error = float(np.max(np.abs(restored - array)))
                if math.isfinite(error) and (not required.size or np.array_equal(restored[exact], required)):
                    return delta, float(offset), error
        if required.size:
            # Input was copied and checked finite before encoding. The existing
            # three-member delta+offset layout also admits unshifted binary64.
            return array, 0.0, 0.0
        raise ValueError("nonfinite checkpoint encoding/decoding")

    def _commit_pending(
        self,
        label: str,
        array: NDArray[np.float64],
        mask: NDArray[np.uint8],
        observed: bool,
        progress: dict[str, Any],
        exact: NDArray[np.bool_] | None,
    ) -> dict[str, Any]:
        """Write-back commit: the decoded chunk a flush will publish, held in memory."""
        progress = self._progress(progress)
        value: _Chunk | None = None
        error = 0.0
        if array.any() or observed:
            delta, offset, error = self._encode_chunk(array, exact)
            delta.setflags(write=False)
            mask.setflags(write=False)
            value = (delta, offset, mask)
        with self._cache_lock:
            self._dirty.pop(label, None)  # Keep commit order: flushes write the oldest first.
            self._dirty[label] = (value, error)
        self._pending_progress = progress
        return dict(quantization_max=error, stored_bytes=self.stored_bytes)

    @property
    def pending_chunks(self) -> int:
        """Committed chunks a flush has not published yet (write-back only)."""
        return len(self._dirty)

    def _raise_flush_error(self) -> None:
        future = self._flush_future
        if future is not None and future.done():
            self._flush_future = None
            future.result()

    def flush(self, wait: bool = True) -> None:
        """Publish pending write-back commits and progress as one checkpoint.

        With ``wait=False`` the files are written by a background thread; the
        next flush, ``save_progress`` or ``close`` waits for it and raises its error.
        A no-op without write-back.
        """
        if not self.write_back:
            return
        with self._flush_lock:
            previous, self._flush_future = self._flush_future, None
            if previous is not None:
                previous.result()
            with self._operation:
                self._ensure_open()
                if not self._dirty and self._pending_progress is None:
                    return
                with self._cache_lock:
                    snapshot = list(self._dirty.items())
                progress = self._manifest["progress"] if self._pending_progress is None else self._pending_progress
                self._pending_progress = None
                base = deepcopy(self._manifest)
                self.flush_stats["running"] = True
            if wait:
                self._write_back(snapshot, progress, base)
                return
            if self._flusher is None:
                self._flusher = ThreadPoolExecutor(max_workers=1, thread_name_prefix="field-flush")
            self._flush_future = self._flusher.submit(self._write_back, snapshot, progress, base)

    def _write_back(
        self,
        snapshot: list[tuple[str, tuple[_Chunk | None, float]]],
        progress: dict[str, Any],
        manifest: dict[str, Any],
    ) -> None:
        started = time.perf_counter()
        self._require_writer()
        written: list[tuple[str, _Chunk, str]] = []
        retired: list[dict[str, Any]] = []
        total = 0
        try:
            manifest["progress"] = progress
            upper = sum(v[0].nbytes + v[2].nbytes + 4096 for _, (v, _) in snapshot if v is not None)
            self._admit(upper + len(_json_bytes(manifest)) + 512 * len(snapshot))
            for label, (value, error) in snapshot:
                old = manifest["chunks"].pop(label, None)
                if old is not None:
                    retired.append(old)
                if value is None:
                    continue
                delta, offset, mask = value
                stream = io.BytesIO()
                np.savez(stream, delta=delta, offset=np.float64(offset), observed=mask)
                raw = stream.getvalue()
                name = f"{label}.g{uuid.uuid4().hex}.npz"
                if self._writer is not None:
                    self._writer.write(name, raw)
                else:
                    temporary = self.root / (name + ".pending")
                    _write_file(temporary, raw)
                    os.replace(temporary, self.root / name)
                manifest["chunks"][label] = dict(
                    path=name, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), quantization_max=error
                )
                written.append((label, value, name))
                total += len(raw)
            if self._writer is not None:
                self._writer.publish(_json_bytes(manifest), None)
            else:
                _sync_directory(self.root)
                _atomic_json_bytes(self.root / "CHECKPOINT.json", _json_bytes(manifest))
            with self._operation:
                self._manifest = manifest
                self._stored_bytes = sum(v["bytes"] for v in manifest["chunks"].values())
                with self._cache_lock:
                    for label, entry in snapshot:
                        if label in self._dirty and self._dirty[label] is entry:
                            del self._dirty[label]
                for _, value, name in written:
                    self._retain(name, value)
            referenced = {v["path"] for v in manifest["chunks"].values()}
            for old in retired:
                if old["path"] not in referenced:
                    if self._writer is not None:
                        self._writer.retire(old["path"], old["sha256"], old["bytes"])
                    else:
                        (self.root / old["path"]).unlink(missing_ok=True)
            if retired and self._writer is None:
                _sync_directory(self.root)
        except BaseException:
            self._poisoned = True
            raise
        finally:
            seconds = time.perf_counter() - started
            self.flush_stats.update(
                flushes=self.flush_stats["flushes"] + 1,
                chunks=self.flush_stats["chunks"] + len(written),
                bytes=self.flush_stats["bytes"] + total,
                seconds=self.flush_stats["seconds"] + seconds,
                last_s=seconds,
                running=False,
            )

    def save_progress(self, progress: dict[str, Any]) -> None:
        """Replace all progress atomically; preserve cumulative sweep statistics."""
        self._require_writer()
        if self.write_back:
            with self._operation:
                self._ensure_open()
                self._pending_progress = self._progress(progress)
            self.flush(wait=True)
            return
        with self._operation:
            self._ensure_open()
            manifest = deepcopy(self._manifest)
            manifest["progress"] = self._progress(progress)
            self._publish(manifest)

    def close(self, flush: bool = True) -> None:
        """Flush write-back commits, drain readers, drop retention, release the lease; idempotent.

        ``flush=False`` (used while an exception propagates) still waits for a running
        background flush but publishes nothing new and ignores its error.
        """
        if self.write_back and not self._closed:
            try:
                if flush and not self._poisoned:
                    self.flush(wait=True)
                elif self._flush_future is not None:
                    wait([self._flush_future])
            finally:
                if self._flusher is not None:
                    self._flusher.shutdown(wait=True)
                    self._flusher = None
        with self._operation:
            try:
                if self._pool is not None:
                    self._pool.shutdown(wait=True)
                    self._pool = None
            finally:
                with self._cache_lock:
                    self._cache.clear()
                    self._cache_nbytes = 0
                if self._writer is not None:
                    self._dirty.clear()
                    self._pending_progress = None
                    self._writer.close()
                if self._lease is not None:
                    os.close(self._lease)
                    self._lease = None
                self._closed = True

    def __enter__(self) -> BlockStore:
        self._ensure_open()
        return self

    def __exit__(self, kind: object, *exc: object) -> None:
        if kind is None:
            self.close()
            return
        try:
            self.close()
        except Exception:
            # Keep the original error; a failed final flush leaves the previous checkpoint.
            self.close(flush=False)


class NativeBlockStore(BlockStore):
    """Keep the v1 JSON and NPZ schema with a native writer and numerical codec.

    The SDK is required only for the native solver. Standalone consumers can
    still open a stopped native checkpoint through the original BlockStore.
    """

    _native = True

    def __exit__(self, kind: object, *exc: object) -> None:
        # A failed solve may have committed only a prefix of a frozen colour
        # batch. Drain the previous flush but never publish that prefix.
        if kind is not None:
            self.close(flush=False)
            return
        try:
            self.close()
        except BaseException:
            self.close(flush=False)
            raise

    def _failure_snapshot(self) -> CheckpointSnapshot | None:
        """Abort an incomplete batch and inspect its last committed cursor.

        A prior sweep may already be publishing on a worker. Join that
        transaction without starting another one. Even if the store has
        failed, the C++ lease and generation checks must still succeed.
        """
        with self._flush_lock:
            if self._flush_future is not None:
                wait([self._flush_future])
            with self._operation:
                if self._closed:
                    return None
                self._poisoned = True
                with self._cache_lock:
                    self._dirty.clear()
                    self._pending_progress = None
                try:
                    return self._snapshot()
                except (OSError, RuntimeError, ValueError):
                    # Never attribute attempted progress to an unverified generation.
                    return None

    def _preview_core(
        self, values: NDArray[np.float64], exact_mask: NDArray[np.bool_] | None = None
    ) -> NDArray[np.float64]:
        return self._writer.preview(values, exact_mask)

    def _atomic_bytes(self, name: str, raw: bytes) -> None:
        if name != "STATUS.json":
            self._admit(len(raw))
        self._writer.write(name, raw)

    def _verified_file(self, name: str, digest: str) -> bytes:
        return self._writer.read(name, digest)

    def _save_correction(self, correction: NDArray[np.float64]) -> Path:
        stream = io.BytesIO()
        np.save(stream, correction, allow_pickle=False)
        data = stream.getvalue()
        self._admit(len(data))
        return self.root / self._writer.correction(data)


# Supported cross-package names retain the original callable identities.
json_bytes = _json_bytes
json_load = _json_load
read_file = _read_file
decode_chunk = _decode
decode_array = _array
validate_triple = _triple
validate_integer = _integer
