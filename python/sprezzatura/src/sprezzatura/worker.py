"""Private local queue client for the isolated C++ workflow worker (v1)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import sys
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal, get_args

from ._queue_catalogue import CATALOGUE_SHA256, ROUTES, Operation


class QueueError(Exception):
    """Stable diagnostic code for a refused request or unverifiable result."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def invalid(message: str) -> QueueError:
    return QueueError("ENGINE_INPUT", message)


def capabilities() -> list[dict]:
    """Return only workflows admitted by the private queue contract."""
    return [
        {
            "invocation": name,
            "summary": ROUTES[name]["summary"],
            "budget": budget(name),
            "stages": "until" in ROUTES[name]["options"],
            "verify": "verify" in ROUTES[name],
        }
        for name in get_args(Operation)
    ]


def budget(op: str) -> str | None:
    return next(
        (key for key in ("iterations", "sweeps") if key in ROUTES[op]["options"]), None
    )


@dataclass(frozen=True)
class Controls:
    iterations: int | None = None
    until: str | None = None
    chunk: int | None = None

    def arguments(self, op: str) -> list[str]:
        args = []
        if op not in ROUTES:
            raise invalid("Unknown queue operation")
        if self.until is not None:
            if "until" not in ROUTES[op]["options"] or self.until not in (
                "prepare",
                "field",
                "mesh",
                "flatten",
                "render",
            ):
                raise invalid("A stage requires a workflow")
            args.extend(["--until", self.until])
        if self.iterations is not None:
            flag = budget(op)
            if (
                not flag
                or type(self.iterations) is not int
                or not 0 <= self.iterations <= 1_000_000
            ):
                raise invalid("Invalid iteration budget for this operation")
            args.extend(["--" + flag, str(self.iterations)])
        if self.chunk is not None:
            if (
                not op.endswith("verify")
                or type(self.chunk) is not int
                or not 1 <= self.chunk <= 65536
            ):
                raise invalid("A chunk requires verification")
            args.extend(["--chunk", str(self.chunk)])
        return args


def validate(
    operation: Operation, recipe: dict, source: dict | None, controls: Controls
) -> bool:
    """Check the submission envelope and return whether a CUDA pin is required."""
    if operation not in get_args(Operation):
        raise invalid("Unknown start operation")
    controls.arguments(operation)
    if (operation == "scroll run") != (source is not None):
        raise invalid("Supply a source recipe only for scroll run")
    if source is not None and recipe.get("source") != "source.json":
        raise invalid("The volume source must be source.json")
    solver = recipe.get("solver")
    cuda = isinstance(solver, dict) and solver.get("device", "cpu") != "cpu"
    if cuda and (
        operation != "run"
        or solver.get("device") != "cuda:0"
        or solver.get("mode") != "resident"
        or solver.get("method", "pcg") != "pcg"
        or solver.get("dtype", "float64") != "float64"
        or solver.get("preconditioner", "jacobi") != "jacobi"
    ):
        raise invalid("CUDA requires run with resident FP64 Jacobi PCG on cuda:0")
    return cuda


PRODUCTS = {
    "mesh.obj": "mesh/data/mesh.obj",
    "field.npy": "field/data/field.npy",
    "observed.npy": "prepare/data/observed.npy",
    "uv.obj": "flatten/data/uv.obj",
    "xyz.npy": "flatten/data/xyz.npy",
    "mask.npy": "flatten/data/mask.npy",
    "normals.npy": "flatten/data/normals.npy",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _record(raw: bytes) -> dict:
    """Reject ambiguous or non-finite data before interpreting a receipt."""

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON member")
        return result

    def finite(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number")
        return value

    record = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=unique,
        parse_float=finite,
        parse_constant=finite,
    )
    if not isinstance(record, dict):
        raise TypeError("expected a JSON object")
    return record


def encode(value) -> bytes:
    try:
        data = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    except (RecursionError, ValueError) as exc:
        raise invalid("Invalid native JSON") from exc
    if len(data) > 1 << 20:
        raise invalid("Native JSON exceeds 1 MiB")
    return data


def private(path: Path) -> Path:
    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise QueueError("ENGINE_ROOT", "Expected an owned private queue directory")
    return path


def sync_dir(folder: Path):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path: Path, data: bytes):
    stream = path.open("xb")
    try:
        with stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _publish(source: Path, target: Path) -> None:
    """Publish one single-link file with the same exclusion as the consumer."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(source), os.fsencode(target)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rc = libc.renameat2(-100, src, -100, dst, 1)  # AT_FDCWD, RENAME_NOREPLACE
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rc = libc.renamex_np(src, dst, 4)  # RENAME_EXCL
    else:
        raise QueueError("ENGINE_ROOT", "Exclusive rename unavailable")
    if rc:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), target)


def read_bytes(path: Path) -> bytes:
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise QueueError("ENGINE_RECEIPT", "Expected a private regular file")
    with path.open("rb") as stream:
        data = stream.read((16 << 20) + 1)
    if len(data) > 16 << 20:
        raise QueueError("ENGINE_RECEIPT", "Receipt too large")
    return data


_verified_products: deque[tuple] = deque(maxlen=128)


def _identity(stream: BinaryIO) -> tuple:
    info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class WorkerQueue:
    """A server-owned queue. Run directories live under the private root."""

    root: Path
    binary_sha256: str
    cuda_sha256: str | None = None

    def __post_init__(self):
        private(self.root)
        if self.root.resolve() != self.root or not re.fullmatch(
            "[0-9a-f]{64}", self.binary_sha256
        ):
            raise QueueError("ENGINE_ROOT", "Invalid queue root or engine identity")

    def check_runtime(self) -> None:
        """Compare the last consumer identity with the pinned executable and SDK."""
        try:
            queue = private(self.root / "pending")
            identity = _record(read_bytes(queue / "runtime.json"))
            if identity == {
                "schema": "sprezzatura-queue-runtime-v1",
                "binary_sha256": self.binary_sha256,
                "catalogue_sha256": CATALOGUE_SHA256,
            }:
                return
        except (OSError, ValueError, TypeError, RecursionError, QueueError):
            pass
        raise QueueError(
            "ENGINE_INCOMPATIBLE", "Missing or incompatible worker identity"
        )

    def _check(self, folder: Path) -> None:
        if (
            folder.resolve() != folder
            or not folder.is_relative_to(self.root)
            or folder == self.root
        ):
            raise QueueError("ENGINE_ROOT", "Expected a private run directory")
        private(folder)

    def prepare(
        self,
        folder: Path,
        operation: Operation,
        recipe: dict,
        source: dict | None,
        controls: Controls,
    ) -> dict:
        self._check(folder)
        work = private(folder / "work")
        cuda = validate(operation, recipe, source, controls)
        if cuda and not self.cuda_sha256:
            raise invalid("This queue has no authorized CUDA field plugin")
        data = encode(recipe)
        meta = {"operation": operation, "config_sha256": digest(data)}
        write(work / "recipe.json", data)
        if cuda:
            meta["cuda_sha256"] = self.cuda_sha256
        if source is not None:
            data = encode(source)
            write(work / "source.json", data)
            meta["source_sha256"] = digest(data)
        sync_dir(work)
        sync_dir(folder)
        sync_dir(folder.parent)
        return meta

    def submit(
        self,
        folder: Path,
        metadata: dict,
        controls: Controls = Controls(),
        *,
        action: Literal["resume", "verify"] | None = None,
        before_publish=None,
        commit_intent=None,
    ) -> dict:
        import fcntl

        self._check(folder)
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if action is None:
                if os.path.lexists(folder / "current.json"):
                    raise QueueError("ENGINE_BUSY", "Run already submitted")
            elif metadata != self._read_status(folder):
                raise QueueError("ENGINE_BUSY", "Run changed before submission")
            return self._submit(
                folder, metadata.copy(), controls, action, before_publish, commit_intent
            )
        finally:
            os.close(fd)

    def recover(self, folder: Path, intent: dict) -> None:
        """Finish a trusted committed intent. Never reconstruct a consumed assignment."""
        import fcntl

        self._check(folder)
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self._deliver(folder, intent)
        finally:
            os.close(fd)

    def _deliver(self, folder, intent):
        meta = intent["metadata"]
        attempt = meta["attempt_id"]
        conflict = QueueError("ENGINE_CONFLICT", "Inspect interrupted publication")
        if not re.fullmatch("[0-9a-f]{32}", attempt) or intent["workspace"] != str(
            folder.relative_to(self.root)
        ):
            raise conflict
        queue = private(self.root / "pending")
        inbox = private(queue / "inbox")
        staged = inbox / ("." + attempt)
        current = folder / "current.json"
        prior = read_bytes(current) if os.path.lexists(current) else None
        same = prior is not None and _record(prior) == meta
        if not os.path.lexists(staged):
            if not same:
                raise conflict
            for visible in (
                inbox / (attempt + ".json"),
                queue / "claimed" / (attempt + ".json"),
                queue / "rejected" / attempt / "entry",
            ):
                if not os.path.lexists(visible):
                    continue
                try:
                    raw = read_bytes(visible)
                except (FileNotFoundError, QueueError):
                    if os.path.lexists(visible):
                        raise
                    continue
                if digest(raw) != meta["assignment_sha256"]:
                    raise conflict
                sync_dir(visible.parent)
                sync_dir(inbox)
                return
            raise conflict
        if (
            not same
            and (digest(prior) if prior is not None else None) != intent["previous"]
        ):
            raise conflict
        self.check_runtime()
        raw = read_bytes(staged)
        if (
            digest(raw) != meta["assignment_sha256"]
            or meta["binary_sha256"] != self.binary_sha256
            or ("cuda_sha256" in meta and meta["cuda_sha256"] != self.cuda_sha256)
            or _record(raw)["workspace"]
            != str((folder / "work").relative_to(self.root))
            or any(
                os.path.lexists(queue / name / leaf)
                for name, leaf in (
                    ("claimed", attempt + ".json"),
                    ("results", attempt),
                    ("events", attempt),
                    ("rejected", attempt),
                    ("inbox", attempt + ".json"),
                )
            )
        ):
            raise conflict
        if not same:
            record = folder / ("." + uuid.uuid4().hex)
            write(record, encode(meta))
            os.replace(record, current)
        sync_dir(folder)
        _publish(staged, inbox / (attempt + ".json"))
        sync_dir(inbox)

    def _submit(
        self, folder, metadata, controls, action, before_publish, commit_intent
    ) -> dict:
        original = metadata["operation"]
        if original not in get_args(Operation):
            raise invalid("Unknown operation")
        manifest = None
        op = original
        if action is not None:
            if action not in ("verify", "resume") or action not in ROUTES[original]:
                raise invalid("Unsupported continuation")
            if (
                "manifest_sha256" not in metadata
                or self.binary_sha256 != metadata["binary_sha256"]
            ):
                raise QueueError(
                    "ENGINE_BUSY", "A valid completion from this engine is required"
                )
            if original == "scroll solve" and controls.chunk is not None:
                raise invalid("A sweep audit uses its saved chunk size")
            op = ROUTES[original][action]
            manifest = metadata["manifest_sha256"]
            metadata = {
                k: v
                for k, v in metadata.items()
                if k
                not in ("run_id", "result", "status", "products", "manifest_sha256")
            }
        self.check_runtime()
        root = self.root
        queue = private(root / "pending")
        inbox = private(queue / "inbox")
        work = folder / "work"
        attempt = uuid.uuid4().hex
        argv = [
            "sprezzatura",
            *op.split(),
            "--output",
            "product",
            *controls.arguments(op),
        ]
        assignment = {
            "schema": "sprezzatura-attempt-v1",
            "attempt_id": attempt,
            "workspace": str(work.relative_to(root)),
            "workspace_only": True,
            "output_path": "product",
            "binary_sha256": self.binary_sha256,
            "argv": argv,
        }
        if "cuda_sha256" in metadata:
            if metadata["cuda_sha256"] != self.cuda_sha256:
                raise QueueError(
                    "ENGINE_CHANGED", "The original CUDA plugin is required"
                )
            assignment["cuda_sha256"] = metadata["cuda_sha256"]
        if op.startswith("prepared "):
            argv.extend(["--engine", "native"])
        if op == metadata["operation"] or (
            op == "scroll verify" and metadata["operation"] == "scroll solve"
        ):
            argv.extend(["--config", "recipe.json"])
            assignment["config_sha256"] = metadata["config_sha256"]
            if op == "scroll run":
                assignment["source_sha256"] = metadata["source_sha256"]
        if manifest:
            assignment["manifest_sha256"] = manifest
        raw = encode(assignment)
        metadata.update(
            attempt_id=attempt,
            command=op,
            binary_sha256=self.binary_sha256,
            assignment_sha256=digest(raw),
            argv_sha256=digest("\0".join(argv).encode()),
        )
        response = {"run_id": folder.name, "attempt_id": attempt, "status": "QUEUED"}
        tmp = inbox / ("." + attempt)
        record = folder / ("." + attempt)
        current = folder / "current.json"
        previous = read_bytes(current) if action else None
        final = inbox / (attempt + ".json")
        if commit_intent is not None:
            if before_publish is not None:
                raise invalid("Choose one publication callback")
            intent = {
                "metadata": metadata,
                "workspace": str(folder.relative_to(root)),
                "previous": digest(previous) if previous is not None else None,
            }
            # A lost COMMIT acknowledgement is ambiguous. Leave the hidden file
            # for recovery; only an independent database read permits delivery.
            write(tmp, raw)
            try:
                sync_dir(inbox)
                sync_dir(folder.parent)
                sync_dir(root)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
            commit_intent(intent, response.copy())
            self._deliver(folder, intent)
            return response
        write(tmp, raw)
        try:
            if before_publish:
                before_publish(metadata.copy(), response.copy())
            write(record, encode(metadata))
            os.replace(record, current)
            try:
                sync_dir(folder)
                _publish(tmp, final)
            except Exception:
                if previous is None:
                    current.unlink()
                else:
                    write(record, previous)
                    os.replace(record, current)
                sync_dir(folder)
                raise
        except FileExistsError as exc:
            raise QueueError("ENGINE_CONFLICT", "Attempt already published") from exc
        finally:
            tmp.unlink(missing_ok=True)
        sync_dir(inbox)
        return response

    def status(self, folder: Path) -> dict[str, Any]:
        import fcntl

        if not folder.exists():
            raise QueueError("ENGINE_NOT_FOUND", "Unknown native run")
        self._check(folder)
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            return self._read_status(folder)
        finally:
            os.close(fd)

    def _read_status(self, folder: Path) -> dict[str, Any]:
        try:
            return self._status(folder)
        except (
            OSError,
            ValueError,
            KeyError,
            AttributeError,
            TypeError,
            RecursionError,
        ) as exc:
            raise QueueError("ENGINE_RECEIPT", "Unreadable native receipt") from exc

    def _status(self, folder: Path) -> dict[str, Any]:
        if not folder.exists() or not (private(folder) / "current.json").is_file():
            raise QueueError("ENGINE_NOT_FOUND", "Unknown native run")
        self._check(folder)
        meta = _record(read_bytes(folder / "current.json"))
        attempt = meta["attempt_id"]
        if not re.fullmatch("[0-9a-f]{32}", attempt):
            raise ValueError("attempt")
        queue = self.root / "pending"
        results = queue / "results" / attempt
        response = {"run_id": folder.name, **meta}
        if not results.exists():
            # Inspect the source before the destinations of the worker's
            # atomic moves. The run lock excludes an active publisher.
            queued = (queue / "inbox" / (attempt + ".json")).exists()
            rejection = queue / "rejected" / attempt / "event.json"
            if rejection.exists():
                event = _record(read_bytes(rejection))
                if (
                    event.get("status") != "REJECTED"
                    or event.get("schema") != "sprezzatura-queue-event-v1"
                    or type(event.get("exit_code")) is not int
                    or event["exit_code"] != 6
                    or not isinstance(event.get("error"), str)
                    or event.get("entry") != attempt + ".json"
                ):
                    raise QueueError("ENGINE_RECEIPT", "Invalid queue rejection")
                return {**response, "status": "REJECTED"}
            if (queue / "claimed" / (attempt + ".json")).exists():
                return {**response, "status": "RUNNING"}
            if queued:
                return {**response, "status": "QUEUED"}
            return {**response, "status": "RECONCILIATION_REQUIRED"}
        event = _record(read_bytes(results / "event.json"))
        raw = read_bytes(results / "result.json")
        mismatch = QueueError(
            "ENGINE_RECEIPT", "Native receipt failed integrity checks"
        )
        if event.get("schema") != "sprezzatura-queue-event-v1" or digest(
            raw
        ) != event.get("result_sha256"):
            raise mismatch
        result = _record(raw)
        for record in (event, result):
            if (
                record.get("attempt_id") != attempt
                or record.get("assignment_sha256") != meta["assignment_sha256"]
            ):
                raise mismatch
        status = event["status"]
        if type(event.get("exit_code")) is not int:
            raise mismatch
        if status in ("FAILED", "RECONCILIATION_REQUIRED"):
            if (
                result.get("status") != status
                or result.get("schema") != "sprezzatura-queue-event-v1"
                or not isinstance(result.get("error"), str)
                or event["exit_code"] != (1 if status == "FAILED" else 5)
            ):
                raise mismatch
            return {**response, "status": status}
        identity = result.get("process_identity", {})
        if (
            result.get("schema") != "sprezzatura-completion-v1"
            or identity.get("binary_sha256") != meta["binary_sha256"]
            or result.get("cuda_sha256") != meta.get("cuda_sha256")
            or identity.get("argv_sha256") != meta["argv_sha256"]
            or type(result.get("exit_code")) is not int
            or result.get("exit_code") != event.get("exit_code")
            or {0: "SUCCEEDED", 3: "PAUSED", 4: "AUDIT_FAILED"}.get(event["exit_code"])
            != status
            or not re.fullmatch("[0-9a-f]{64}", result.get("manifest_sha256", ""))
        ):
            raise mismatch
        products = result.get("products", {})
        if not isinstance(products, dict) or any(
            path not in PRODUCTS.values()
            or not isinstance(value, str)
            or not re.fullmatch("[0-9a-f]{64}", value)
            for path, value in products.items()
        ):
            raise mismatch
        return {
            **response,
            "status": status,
            "manifest_sha256": result["manifest_sha256"],
            "result": result["result"],
            "products": {Path(path).name: value for path, value in products.items()},
        }

    def product(self, folder: Path, name: str) -> tuple[Path, str]:
        stream, expected = self.open_product(folder, name)
        with stream:
            return Path(stream.name), expected

    def open_product(self, folder: Path, name: str) -> tuple[BinaryIO, str]:
        state = self.status(folder)
        if (
            state["status"] != "SUCCEEDED"
            or name not in PRODUCTS
            or name not in state.get("products", {})
        ):
            raise QueueError("ENGINE_PRODUCT_UNKNOWN", "Unknown product")
        path = folder / "work" / "product" / PRODUCTS[name]
        expected = state["products"][name]
        mismatch = QueueError(
            "ENGINE_PRODUCT", "Product no longer matches the worker receipt"
        )
        if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
            raise mismatch
        stream = path.open("rb")
        try:
            key = (expected, _identity(stream))
            if key not in tuple(_verified_products):
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest() != expected
                    or _identity(stream) != key[1]
                ):
                    raise mismatch
                stream.seek(0)
                _verified_products.append(key)
            return stream, expected
        except BaseException:
            stream.close()
            raise
