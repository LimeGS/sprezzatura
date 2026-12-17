"""Recover archived v1 bytes. Legacy solver-state conversion is unsupported."""

from __future__ import annotations

import hashlib
import math
import os
import re
import stat
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

from . import EngineError
from .prepared import _sync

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


def _copy_generation(root, dest, snapshot, run):
    """Verify each digest and decode the staged generation through the Core codec."""
    import field_store as store

    dest.mkdir(mode=0o700)
    manifest = snapshot.manifest
    _geometry(manifest, store.json_load(run))
    for label, entry in manifest["chunks"].items():
        name = entry["path"]
        if not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", label) or not re.fullmatch(
            re.escape(label) + r"\.g[0-9a-f]+\.npz", name
        ):
            raise ValueError("invalid generation path")
        raw = store.read_file(root / name, entry["bytes"])
        if _hash(raw) != entry["sha256"]:
            raise ValueError("source chunk digest differs")
        _save(dest / name, raw)
    _save(dest / "RUN.json", run)
    _save(dest / "CHECKPOINT.json", snapshot.raw)
    _save(dest / ".writer.lock", b"")
    with store.BlockStore(
        dest, manifest["shape"], manifest["chunk"], manifest["identity"], resume=True
    ) as copied:
        if copied.verify() != snapshot or store.read_file(dest / "RUN.json") != run:
            raise ValueError("copied generation metadata differs")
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
) -> dict:
    """Preserve one stopped generation without claiming a native warm start."""
    from .sweeps import _publish

    try:
        import field_store as store
    except ImportError as exc:
        raise EngineError(
            "archive requires the matching Core field_store codec"
        ) from exc
    if not _sha(checkpoint_sha256) or not _sha(run_sha256):
        raise ValueError("expected independent checkpoint and run digests")
    root, target = _paths(source, destination)
    with _lease(root) as locked:
        snapshot = store.checkpoint_snapshot(root)
        run = store.read_file(root / "RUN.json")
        if snapshot.checkpoint_sha256 != checkpoint_sha256 or _hash(run) != run_sha256:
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
                if store.json_bytes(
                    store.json_load(run)["identity"]
                ) != store.json_bytes(snapshot.manifest["identity"]["source_identity"]):
                    raise ValueError("archive run identity differs")
                _copy_generation(root, stage / "rollback", snapshot, run)
            except (TypeError, KeyError, AttributeError, OverflowError) as exc:
                raise ValueError("malformed archive metadata") from exc
            _save(stage / "MIGRATION.json", store.json_bytes(report))
            _sync(stage)
            if (
                store.checkpoint_snapshot(root) != snapshot
                or store.read_file(root / "RUN.json") != run
            ):
                raise ValueError("source generation changed")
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
) -> dict:
    """Restore the pinned legacy generation to a fresh directory, never in place."""
    if trust_legacy_report is True:
        if run_sha256 is not None:
            raise ValueError("legacy trust conflicts with an independent run digest")
    elif not _sha(run_sha256):
        raise ValueError("an independent run digest is required")
    try:
        import field_store as store
    except ImportError as exc:
        raise EngineError(
            "rollback requires the matching Core field_store codec"
        ) from exc
    from .sweeps import _publish

    root, destination = _paths(migration, destination)
    report = store.json_load(store.read_file(root / "MIGRATION.json"))
    backup = root / "rollback"
    if backup.is_symlink() or not backup.is_dir():
        raise ValueError("expected a private rollback directory")
    with (
        _lease(backup) as locked,
        tempfile.TemporaryDirectory(dir=destination.parent, prefix=".rollback-") as tmp,
    ):
        snapshot = store.checkpoint_snapshot(backup)
        run = store.read_file(backup / "RUN.json")
        try:
            if (
                report["schema"] != _SCHEMA
                or snapshot.checkpoint_sha256 != checkpoint_sha256
                or report["source"]["checkpoint_sha256"] != checkpoint_sha256
                or report["source"]["run_sha256"] != _hash(run)
                or (run_sha256 is not None and run_sha256 != _hash(run))
                or (
                    "mode" in report
                    and (report["mode"] != "archive-only" or trust_legacy_report)
                )
                or store.json_bytes(store.json_load(run)["identity"])
                != store.json_bytes(snapshot.manifest["identity"]["source_identity"])
            ):
                raise ValueError("rollback digest or run identity differs")
            stage = Path(tmp) / "run"
            _copy_generation(backup, stage, snapshot, run)
        except (TypeError, KeyError, AttributeError, OverflowError) as exc:
            raise ValueError("malformed rollback metadata") from exc
        locked()
        _publish(stage, destination)
    return {"checkpoint_sha256": checkpoint_sha256, "run_sha256": _hash(run)}
