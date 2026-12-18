"""Recover archived v1 bytes. Legacy solver-state conversion is unsupported."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
from contextlib import ExitStack, closing, contextmanager
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from . import EngineError, _number, _unique
from .prepared import _array_header, _sync

_SCHEMA = "sprezzatura-block-migration-v1"


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def _save(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _paths(source, destination):
    source, destination = Path(source), Path(destination)
    if source.is_symlink() or not source.is_dir():
        raise ValueError("expected a local checkpoint directory")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    source = source.resolve(strict=True)
    destination = destination.resolve()
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("source and destination must be disjoint")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return source, destination


@contextmanager
def _lease(root):
    """Use only pre-existing locks. Do not open a writer on a historical run."""
    import fcntl

    with ExitStack() as stack:
        leases = {}
        supervisor = root / ".supervisor.lock"
        for path in (supervisor, root / ".writer.lock"):
            if path == supervisor and not os.path.lexists(path):
                continue
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            stack.callback(os.close, fd)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("invalid checkpoint lock")
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("checkpoint is in use") from exc
            leases[path] = fd

        def check():
            if any(
                not os.path.samestat(path.lstat(), os.fstat(fd))
                for path, fd in leases.items()
            ) or (supervisor not in leases and os.path.lexists(supervisor)):
                raise ValueError("checkpoint lock changed")

        check()
        yield check


def _geometry(manifest, run):
    identity = manifest["identity"]
    source = identity["source_identity"]
    geometry = {
        **source["grid"],
        **{key: source[key] for key in ("frame", "voxel_um", "sheet_step")},
    }
    if (
        identity["schema"] != "winding-block-solve-v1"
        or manifest["shape"] != geometry["shape_zyx"]
        or identity["shape"] != manifest["shape"]
        or identity["chunk"] != manifest["chunk"]
        or not isinstance(geometry["frame"], str)
        or not geometry["frame"]
    ):
        raise ValueError("inconsistent checkpoint geometry")
    for key in ("origin_xyz", "spacing_xyz", "voxel_um", "sheet_step"):
        values = geometry[key] if key.endswith("_xyz") else [geometry[key]]
        if len(values) != (3 if key.endswith("_xyz") else 1) or any(
            type(x) not in (int, float)
            or not math.isfinite(x)
            or (key != "origin_xyz" and x <= 0)
            for x in values
        ):
            raise ValueError("invalid checkpoint calibration")

    def check(record):
        for key, value in record.items():
            name = "shape_zyx" if key == "shape" else key
            if name in geometry and value != geometry[name]:
                raise ValueError("conflicting checkpoint geometry")
            if key in ("identity", "grid", "geometry", "source_identity"):
                check(value)

    check(manifest)
    check(run)


def _read(path, size=None):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("checkpoint member must be a regular file")
        if size is None:
            return stream.read()
        if info.st_size != size or len(raw := stream.read(size + 1)) != size:
            raise ValueError("checkpoint chunk size differs")
        return raw


def _record(raw):
    def finite(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("nonfinite checkpoint number")
        return value

    result = json.loads(
        raw, object_pairs_hook=_unique, parse_float=finite, parse_constant=finite
    )
    if not isinstance(result, dict) or not result:
        raise ValueError("expected checkpoint object")
    return result


def _canonical(value):
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def _validate_chunk(writer, raw, shape):
    import numpy as np

    count = math.prod(shape)
    mask = (count + 7) // 8
    specs = {
        "delta.npy": ((shape,), (np.float32, np.float64), count * 8),
        "offset.npy": (((),), (np.float64,), 8),
        "observed.npy": (((0,), (mask,)), (np.uint8,), mask),
    }
    arrays = {}
    try:
        with ZipFile(BytesIO(raw)) as archive:
            if len(archive.infolist()) != 3 or set(archive.namelist()) != specs.keys():
                raise ValueError("checkpoint NPZ members differ")
            for info in archive.infolist():
                shapes, types, limit = specs[info.filename]
                if info.file_size > limit + 10016 or info.flag_bits & 1:
                    raise ValueError("oversized or encrypted checkpoint member")
                with archive.open(info) as stream:
                    dims, fortran, dtype = _array_header(
                        stream, info.file_size, "checkpoint"
                    )
                    if dims not in shapes or dtype not in types:
                        raise ValueError("checkpoint array shape/dtype differs")
                    arrays[info.filename] = np.frombuffer(stream.read(), dtype).reshape(
                        dims, order="F" if fortran else "C"
                    )
    except (BadZipFile, EOFError, OSError, RuntimeError) as exc:
        raise ValueError("invalid checkpoint NPZ") from exc
    writer.validate(
        (arrays["delta.npy"], float(arrays["offset.npy"]), arrays["observed.npy"])
    )


def _check_order(manifest, grid, order):
    import numpy as np

    from .plan import Plan
    from .restrict import _integers

    identity = manifest["identity"]
    partial = identity.get("order_scope") == "partial"
    total = math.prod(grid)
    # Bound both the native visit table and the Nx3 traversal before allocating.
    if total > 1 << 20:
        raise ValueError("checkpoint inventory exceeds traversal limit")
    if order is None:
        if partial:
            raise ValueError("partial checkpoint inventory requires the original order")
        keys = np.indices(grid, dtype=np.int64).reshape(3, -1).T.copy()
        if _hash(keys.astype("<i8", copy=False)) != identity["order_sha256"]:
            keys = keys[::-1].copy()
    else:
        with Path(order).open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            shape, fortran, dtype = _array_header(stream, size, "order")
            if (
                len(shape) != 2
                or shape[1] != 3
                or shape[0] > total
                or dtype.kind not in "iu"
            ):
                raise ValueError("invalid checkpoint order")
            keys = _integers(
                np.fromfile(stream, dtype, math.prod(shape)).reshape(
                    shape, order="F" if fortran else "C"
                )
            )
    if _hash(keys.astype("<i8", copy=False)) != identity["order_sha256"]:
        raise ValueError("checkpoint inventory requires the original order")
    plan = Plan(
        keys,
        tuple(manifest["shape"]),
        manifest["chunk"],
        identity["halo"],
        partial,
        identity.get("colours", 0),
    )
    progress = manifest["progress"]
    plan.validate_cursor(identity["sweeps"], progress["sweep"], progress["next_block"])
    count = progress["next_block"] if progress["sweep"] == 1 else len(keys)
    if any(
        f"{z}-{y}-{x}" not in manifest["chunks"] for z, y, x in plan.ordered[:count]
    ):
        raise ValueError("checkpoint inventory differs from visit order")
    return len(keys)


def _check_inventory(manifest, order):
    progress = manifest["progress"]
    identity = manifest["identity"]
    # Standalone BlockStore snapshots can omit unobserved zero chunks.
    # The block solver commits an observation mask for every visited block.
    if not (
        {"next_block", "completed_sweeps"} & progress.keys()
        or "order_sha256" in identity
    ):
        return
    grid = tuple((n - 1) // manifest["chunk"] + 1 for n in manifest["shape"])
    total = math.prod(grid)
    sweep = progress.get("sweep", 1)
    cursor = progress.get("next_block", 0)
    history = progress.get("completed_sweeps", [])
    if not isinstance(history, list) or any(
        not isinstance(item, dict)
        or type(item.get("sweep")) is not int
        or type(item.get("cores")) is not int
        for item in history
    ):
        raise ValueError("invalid checkpoint sweep history")
    if (
        order is not None
        or identity.get("order_scope") == "partial"
        or (sweep == 1 and cursor and cursor != total)
    ):
        total = _check_order(manifest, grid, order)
    if (
        total < 1
        or type(sweep) is not int
        or sweep < 1
        or type(cursor) is not int
        or not 0 <= cursor <= total
        or len(history) != sweep - int(cursor < total)
        or any(
            item["cores"] != total or item["sweep"] != i
            for i, item in enumerate(history, 1)
        )
        or len(manifest["chunks"]) != (cursor if sweep == 1 else total)
    ):
        raise ValueError("inconsistent checkpoint inventory")


def _copy_coarse(root, dest, progress):
    files = {}
    if "coarse_operator" in progress:
        files["COARSE_OPERATOR.npz"] = progress["coarse_operator"]["sha256"]
    if "coarse" in progress:
        state = progress["coarse"]
        digest = state["correction_sha256"]
        name = state.get("correction_file", "COARSE_CORRECTION.npy")
        if not files or (
            "correction_file" in state and name != f"COARSE_CORRECTION.{digest}.npy"
        ):
            raise ValueError("invalid coarse correction generation")
        files[name] = digest
    for name, digest in files.items():
        if not _sha(digest):
            raise ValueError("invalid coarse digest")
        fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as src, (dest / name).open("x+b") as dst:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("invalid coarse file")
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
            dst.seek(0)
            if hashlib.file_digest(dst, "sha256").hexdigest() != digest:
                raise ValueError("coarse digest differs")


def _copy_generation(root, dest, snapshot, run, order):
    """Lease only the private copy for native readback and codec validation."""
    from .checkpoint import Writer

    manifest = _record(snapshot)
    record = _record(run)
    if _canonical(record["identity"]) != _canonical(
        manifest["identity"]["source_identity"]
    ):
        raise ValueError("run identity differs")
    _geometry(manifest, record)
    shape, chunk = manifest["shape"], manifest["chunk"]
    if (
        len(shape) != 3
        or any(type(x) is not int or x < 1 for x in (*shape, chunk))
        or max(math.prod(shape), chunk) > sys.maxsize
        or not isinstance(manifest["progress"], dict)
        or not isinstance(manifest["chunks"], dict)
    ):
        raise ValueError("malformed checkpoint manifest")

    _check_inventory(manifest, order)
    dest.mkdir(mode=0o700)
    _copy_coarse(root, dest, manifest["progress"])
    _save(dest / "RUN.json", run)
    _save(dest / "CHECKPOINT.json", snapshot)
    with closing(Writer(dest, True, RuntimeError)) as copied:
        for label, entry in manifest["chunks"].items():
            name = entry["path"]
            if not re.fullmatch(
                r"(?:0|[1-9][0-9]*)(?:-(?:0|[1-9][0-9]*)){2}", label
            ) or not re.fullmatch(re.escape(label) + r"\.g[0-9a-f]+\.npz", name):
                raise ValueError("invalid generation path")
            dims = tuple(
                min(chunk, n - int(k) * chunk)
                for k, n in zip(label.split("-"), shape, strict=True)
            )
            size, error = entry["bytes"], entry["quantization_max"]
            if (
                min(dims) < 1
                or type(size) is not int
                or not 1 <= size <= 9 * math.prod(dims) + 65536
                or not _number(error)
                or error < 0
                or not _sha(entry["sha256"])
            ):
                raise ValueError("invalid checkpoint chunk record")
            raw = _read(root / name, size)
            if _hash(raw) != entry["sha256"]:
                raise ValueError("source chunk digest differs")
            _save(dest / name, raw)
            del raw
            _validate_chunk(copied, copied.read(name, entry["sha256"], size), dims)
        if (
            copied.read("CHECKPOINT.json") != snapshot
            or _read(dest / "RUN.json") != run
        ):
            raise ValueError("copied generation metadata differs")
    if _read(root / "CHECKPOINT.json") != snapshot or _read(root / "RUN.json") != run:
        raise ValueError("source generation changed")
    _sync(dest)


def migrate(
    recipe: str | Path,
    source: str | Path,
    destination: str | Path,
    *,
    target: str = "blocks",
    checkpoint_sha256: str | None = None,
    executable: str | Path = "sprezzatura-native",
    block_size: int | None = None,
    workers: int = 1,
    coarse_factor: int | None = None,
    spill_rows: bool = False,
) -> dict:
    """Refuse legacy warm starts before opening a writer or creating a destination."""
    raise EngineError(
        "Unsupported winding-block-solve-v1 conversion: the source observation "
        "operator and sweep residual cannot be independently reconstructed from "
        "CHECKPOINT.json. Preserve the original run; no native session was created."
    )


def archive(
    source: str | Path,
    destination: str | Path,
    *,
    checkpoint_sha256: str,
    run_sha256: str,
    order: str | Path | None = None,
) -> dict:
    """Preserve one stopped generation without claiming a native warm start."""
    from .sweeps import _publish

    if not _sha(checkpoint_sha256) or not _sha(run_sha256):
        raise ValueError("expected independent checkpoint and run digests")
    root, target = _paths(source, destination)
    with _lease(root) as locked:
        snapshot = _read(root / "CHECKPOINT.json")
        run = _read(root / "RUN.json")
        if _hash(snapshot) != checkpoint_sha256 or _hash(run) != run_sha256:
            raise ValueError("archive digest differs")
        report = {
            "schema": _SCHEMA,
            "mode": "archive-only",
            "source": {
                "checkpoint_sha256": checkpoint_sha256,
                "run_sha256": run_sha256,
            },
        }
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".archive-") as tmp:
            stage = Path(tmp) / "archive"
            stage.mkdir(mode=0o700)
            try:
                _copy_generation(root, stage / "rollback", snapshot, run, order)
            except (TypeError, KeyError, AttributeError, OverflowError) as exc:
                raise ValueError("malformed archive metadata") from exc
            _save(stage / "MIGRATION.json", _canonical(report))
            _sync(stage)
            locked()
            _publish(stage, target)
    return report


def rollback(
    migration: str | Path,
    destination: str | Path,
    *,
    checkpoint_sha256: str,
    run_sha256: str | None = None,
    trust_legacy_report: bool = False,
    order: str | Path | None = None,
) -> dict:
    """Restore the pinned legacy generation to a fresh directory, never in place."""
    if trust_legacy_report is True:
        if run_sha256 is not None:
            raise ValueError("legacy trust conflicts with an independent run digest")
    elif not _sha(run_sha256):
        raise ValueError("an independent run digest is required")
    from .sweeps import _publish

    root, destination = _paths(migration, destination)
    report = _record(_read(root / "MIGRATION.json"))
    backup = root / "rollback"
    if backup.is_symlink() or not backup.is_dir():
        raise ValueError("expected a private rollback directory")
    with (
        _lease(backup) as locked,
        tempfile.TemporaryDirectory(dir=destination.parent, prefix=".rollback-") as tmp,
    ):
        snapshot = _read(backup / "CHECKPOINT.json")
        run = _read(backup / "RUN.json")
        try:
            if (
                report["schema"] != _SCHEMA
                or _hash(snapshot) != checkpoint_sha256
                or report["source"]["checkpoint_sha256"] != checkpoint_sha256
                or report["source"]["run_sha256"] != _hash(run)
                or (run_sha256 is not None and run_sha256 != _hash(run))
                or (
                    "mode" in report
                    and (report["mode"] != "archive-only" or trust_legacy_report)
                )
            ):
                raise ValueError("rollback digest or run identity differs")
            stage = Path(tmp) / "run"
            _copy_generation(backup, stage, snapshot, run, order)
        except (TypeError, KeyError, AttributeError, OverflowError) as exc:
            raise ValueError("malformed rollback metadata") from exc
        locked()
        _publish(stage, destination)
    return {"checkpoint_sha256": checkpoint_sha256, "run_sha256": _hash(run)}
