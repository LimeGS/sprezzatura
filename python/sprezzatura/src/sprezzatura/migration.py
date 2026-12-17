"""Explicit, reversible warm starts from a stopped prepared scientific run.

This is an interchange boundary, never a relaxation of normal resume checks.
The caller must supply trusted local code and a recipe. An external checkpoint
digest can pin the historical manifest even if the source tree is untrusted.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import stat
import tempfile
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path

from . import EngineError
from .prepared import _confirm_inputs, _digest, _HistoricalPreparedRun, _storage, _sync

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


def _open_field(root, manifest, sha):
    from winding_field.surface_sources import FieldSource

    identity = manifest["identity"]["source_identity"]
    geometry = {
        **identity["grid"],
        **{k: identity[k] for k in ("frame", "voxel_um", "sheet_step")},
    }
    return FieldSource(
        {
            "kind": "chunks",
            "path": str(root / "CHECKPOINT.json"),
            "sha256": sha,
            "support_policy": "observed",
        },
        geometry,
    )


def _copy_generation(root, dest, snapshot, run):
    """Copy the published generation, never debris, links or pending writes."""
    import field_store as store

    dest.mkdir(mode=0o700)
    manifest = snapshot.manifest
    with _open_field(root, manifest, snapshot.checkpoint_sha256) as source:
        # FieldSource checks every basename, key, size and embedded geometry
        # before we use any part of a payload record as a path.
        for entry in manifest["chunks"].values():
            name = entry["path"]
            raw = store.read_file(root / name, entry["bytes"])
            if _hash(raw) != entry["sha256"]:
                raise ValueError("source chunk digest differs")
            _save(dest / name, raw)
        source.validate()
    _save(dest / "RUN.json", run)
    _save(dest / "CHECKPOINT.json", snapshot.raw)
    _save(dest / ".writer.lock", b"")
    _sync(dest)
    if (
        store.checkpoint_snapshot(dest) != snapshot
        or store.read_file(dest / "RUN.json") != run
    ):
        raise ValueError("copied generation metadata differs")
    with _open_field(dest, manifest, snapshot.checkpoint_sha256) as copied:
        copied.validate(hashes=True)


def _validate_identity(root, manifest, run, options, metadata):
    import field_store as store
    import numpy as np

    identity = manifest["identity"]
    historical = identity["source_identity"]
    if store.json_bytes(run["identity"]) != store.json_bytes(historical) or any(
        store.json_bytes(run[k]) != store.json_bytes(metadata[k])
        for k in (
            "schema",
            "config_sha256",
            "frame",
            "voxel_um",
            "grid",
            "sheet_step",
            "calibration",
        )
    ):
        raise ValueError("saved run differs from checkpoint or recipe")
    libraries, versions = historical["library_sha256"], historical["numeric_versions"]
    if (
        not isinstance(libraries, dict)
        or not {"block_solver.py", "field_workflow.py", "field_store.py"}
        <= libraries.keys()
        or not all(_sha(value) for value in libraries.values())
        or not isinstance(versions, dict)
        or not {"numpy", "scipy", "torch"} <= versions.keys()
        or not all(isinstance(v, str) and v for v in versions.values())
    ):
        raise ValueError("invalid historical implementation identity")
    # Only implementation provenance may legitimately differ. Retain the
    # historical copy verbatim in rollback and bind its SHA to the new run.
    expected = dict(
        metadata["identity"], library_sha256=libraries, numeric_versions=versions
    )
    if store.json_bytes(historical) != store.json_bytes(expected):
        raise ValueError("historical scientific problem differs from recipe")
    shape, chunk = options["shape"], options["chunk"]
    rows, order = options["constraints"], options["order"]
    if options["fixed"] is not None:
        boundary = "caller-fixed"
    elif rows is not None and rows.constant_gauge(np.dtype(options["dtype"])):
        boundary = "natural-constraint-offset"
    else:
        boundary = "natural-zero-gauge"
    budget = store.effective_budget(root, options["sweeps"])
    wanted = {
        "schema": "winding-block-solve-v1",
        "source_identity": historical,
        "shape": list(shape),
        "chunk": chunk,
        "origin_xyz": list(map(float, options["origin_xyz"])),
        "spacing_xyz": list(map(float, options["spacing_xyz"])),
        "order_sha256": _hash(order.astype("<i8").tobytes()),
        "constraints": rows.digest if rows is not None else None,
        "boundary": boundary,
        "halo": options["halo"],
        "sweeps": budget,
        "rtol": float(options["rtol"]),
        "maxiter": options["maxiter"],
        "dtype": options["dtype"],
        "device": "cpu",
    }
    for name in ("kernel", "preconditioner"):
        if name in options:
            wanted[name] = options[name]
    if options.get("kernel") == "native":
        native = identity["native_solver"]
        if (
            not isinstance(native, dict)
            or native.get("kernel") != "native-cpu-v1"
            or native.get("backend") != "native"
            or native.get("library_sha256") != native.get("engine_sha256")
            or not _sha(native.get("engine_sha256"))
            or any(not _sha(v) for k, v in native.items() if k.endswith("_sha256"))
        ):
            raise ValueError("invalid native solver provenance")
        wanted["native_solver"] = native
    for key in ("checkpoint_codec_revision", "exterior_constraints_revision"):
        if key in identity:
            if type(identity[key]) is not int or identity[key] not in (1, 2):
                raise ValueError("unknown scientific checkpoint revision")
            wanted[key] = identity[key]
    if (
        store.json_bytes(identity) != store.json_bytes(wanted)
        or store.json_bytes(manifest["shape"]) != store.json_bytes(list(shape))
        or type(manifest["chunk"]) is not int
        or manifest["chunk"] != chunk
    ):
        raise ValueError("checkpoint operator or domain differs from recipe")
    progress = manifest["progress"]
    sweep, cursor = progress["sweep"], progress["next_block"]
    completed = progress["completed_sweeps"]
    count = math.prod((n + chunk - 1) // chunk for n in shape)
    if (
        type(sweep) is not int
        or not 1 <= sweep <= budget
        or type(cursor) is not int
        or cursor != count
        or len(order) != count
        or len(manifest["chunks"]) != count
        or not isinstance(completed, list)
        or len(completed) != sweep
        or "coarse" in progress
        or "coarse_operator" in progress
    ):
        raise ValueError("migration requires a complete full-domain sweep")
    for i, item in enumerate(completed, 1):
        if (
            type(item["sweep"]) is not int
            or item["sweep"] != i
            or type(item["cores"]) is not int
            or item["cores"] != count
            or type(item["max_core_update"]) not in (int, float)
            or not math.isfinite(item["max_core_update"])
            or item["max_core_update"] < 0
        ):
            raise ValueError("invalid historical sweep statistics")


def _cores(options):
    import numpy as np

    for key in options["order"]:
        low = key * options["chunk"]
        high = np.minimum(low + options["chunk"], options["shape"])
        yield key, low, high, tuple(slice(a, b) for a, b in zip(low, high, strict=True))


def _decode(source, manifest, options, values):
    """Match the complete old input receipts and mask before importing values."""
    import numpy as np
    from winding_field.global_residual import verify

    shape, halo = options["shape"], options["halo"]
    loader, fixed, rows = (
        options["load_observations"],
        options["fixed"],
        options["constraints"],
    )
    receipts = {}
    for _, low, high, region in _cores(options):
        lo = np.maximum(low - halo, 0)
        hi = np.minimum(high + halo, shape)
        _, _, mask, sources = loader(lo, hi)
        receipts.update(sources)
        if fixed is not None:
            label = "fixed:" + ",".join(map(str, (*lo, *hi)))
            receipts[label] = _hash(
                np.ascontiguousarray(fixed(lo, hi), dtype=np.float64)
            )
        field, stored = source.read(low, high)
        owned = tuple(slice(a, b) for a, b in zip(low - lo, high - lo, strict=True))
        if not np.array_equal(mask[owned], stored) or not np.isfinite(field).all():
            raise ValueError("legacy field or observation support differs")
        values[region] = field
    if receipts != manifest["progress"]["source_receipts"]:
        raise ValueError("legacy input receipts differ")

    def read(lo, hi):
        return values[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))]

    if manifest["identity"]["boundary"] == "natural-constraint-offset":

        def fixed(lo, hi):
            return np.full(np.subtract(hi, lo), np.nan)

    check = verify(
        shape,
        options["chunk"],
        options["spacing_xyz"],
        read,
        loader,
        fixed=fixed,
        constraints=rows.restrict if rows is not None else None,
        rtol=options["rtol"],
    )
    if check["fixed_max_error"] != 0 or any(
        not math.isfinite(check[key]) for key in ("residual_l2", "rhs_l2")
    ):
        raise ValueError("legacy anchors or residual are invalid")
    return check


def _native_blocks(recipe, root, destination, values, manifest):
    import field_store as store
    import numpy as np
    from winding_field.field_workflow import (
        load_run_config,
        prepare_run,
        run_field,
        verify_field,
    )

    config = load_run_config(recipe)
    options, metadata, _ = prepare_run(config)
    # Let the actual coordinator construct its identity and a valid initial
    # cursor. A stopped run has no RUN.json until its first block admission.
    result = run_field(recipe, root, stop=lambda: True)
    initial = store.checkpoint_snapshot(root).manifest
    progress = initial["progress"]
    if (
        result["status"] != "CHECKPOINTED_STOP"
        or initial["chunks"]
        or progress["next_block"] != 0
        or progress["completed_sweeps"]
        or initial["identity"]["kernel"] != "native"
        or initial["identity"]["source_identity"] != metadata["identity"]
        or initial["identity"]["boundary"] != manifest["identity"]["boundary"]
    ):
        raise ValueError("unexpected native initialization or gauge")
    metadata["config_path"] = str(destination / recipe.name)
    store.atomic_json(root / "RUN.json", metadata)
    progress.update(
        source_receipts=manifest["progress"]["source_receipts"],
        exact_anchors_on_committed_chunks=True,
        decoded_fixed_value_error_max=0.0,
    )
    with store.NativeBlockStore(
        root,
        options["shape"],
        options["chunk"],
        initial["identity"],
        resume=True,
        max_bytes=options["max_bytes"],
        reserve_bytes=options["reserve_bytes"],
    ) as writer:
        for key, lo, hi, region in _cores(options):
            mask = options["load_observations"](lo, hi)[2]
            writer.commit(
                key, values[region], progress, mask, exact_mask=np.ones_like(mask)
            )
        writer.verify()
        for _, lo, hi, region in _cores(options):
            if not np.array_equal(
                writer.read(lo, hi), values[region]
            ) or not np.array_equal(
                writer.read_observed(lo, hi), options["load_observations"](lo, hi)[2]
            ):
                raise ValueError("native field or mask differs after decoding")
    # Exercise normal resume admission without starting a sweep.
    if (
        run_field(recipe, root, resume=True, stop=lambda: True)["status"]
        != "CHECKPOINTED_STOP"
    ):
        raise ValueError("migrated checkpoint failed native restart")
    status = store.json_load(store.read_file(root / "STATUS.json"))
    status["checkpoint"] = str(destination / root.name / "CHECKPOINT.json")
    store.atomic_json(root / "STATUS.json", status)
    check = verify_field(config, root)
    return {
        "run_sha256": _digest(root / "RUN.json"),
        "checkpoint_sha256": check["checkpoint_sha256"],
        "native_solver": initial["identity"]["native_solver"],
        "sweeps_completed": 0,
        "sweeps_budget": options["sweeps"],
        "verification": check,
    }


def _native_prepared(recipe, root, values, controls):
    problem = root.parent / "problem.rows"
    runner = _HistoricalPreparedRun(recipe, root, **controls)
    report = runner._execute("build", 0, initial=values, problem_path=problem)
    replay = runner.execute("verify")
    if replay != report:
        raise EngineError("seeded generation changed during verification")
    # Converged publications carry paths inside our temporary transaction.
    # Normal verify reconstructs the public paths after the atomic rename.
    report.pop("field", None)
    report["problem_file_sha256"] = _digest(problem)
    return report


def _compare(before, after):
    if (
        any(
            before[k] != after[k]
            for k in ("free_nodes", "observed_nodes", "total_nodes")
        )
        or after["fixed_max_error"] != 0
        or not all(
            math.isclose(before[k], after[k], rel_tol=1e-10, abs_tol=1e-12)
            for k in ("residual_l2", "rhs_l2")
        )
    ):
        raise ValueError("independent verification differs after migration")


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
    """Copy a complete CPU sweep to a new native run with a fresh solver cursor.

    The original run and its external inputs remain untouched. Use the returned
    source.checkpoint_sha256 to pin rollback even after advancing either run.
    """
    try:
        import field_store as store
        import numpy as np
        from winding_field.field_workflow import load_run_config, prepare_run
    except ImportError as exc:
        raise EngineError(
            "install the matching scientific core and CLI distributions"
        ) from exc
    from .sweeps import _publish

    if target not in ("blocks", "prepared"):
        raise ValueError("migration target must be blocks or prepared")
    if target == "blocks" and (
        block_size is not None
        or workers != 1
        or coarse_factor is not None
        or spill_rows
        or str(executable) != "sprezzatura-native"
    ):
        raise ValueError("standalone controls require --target prepared")
    source, destination = _paths(source, destination)
    config = load_run_config(recipe)
    if (
        config["solver"]["device"] != "cpu"
        or config["solver"].get("kernel", "eager") not in ("eager", "fused", "native")
        or config["execution"].get("field_advice")
    ):
        raise ValueError("migration requires a prepared CPU run without field advice")
    options, metadata, code = prepare_run(config)
    code[__file__] = _digest(__file__)
    _confirm_inputs(recipe, config)
    with (
        _lease(source) as locked,
        tempfile.TemporaryDirectory(
            dir=destination.parent, prefix=".migration-"
        ) as tmp,
    ):
        stage = Path(tmp) / "run"
        stage.mkdir(mode=0o700)
        snapshot = store.checkpoint_snapshot(source)
        if (
            checkpoint_sha256 is not None
            and snapshot.checkpoint_sha256 != checkpoint_sha256
        ):
            raise ValueError("source checkpoint differs from supplied digest")
        manifest = snapshot.manifest
        original = store.read_file(source / "RUN.json")
        try:
            _validate_identity(
                source, manifest, store.json_load(original), options, metadata
            )
        except (TypeError, KeyError, AttributeError, OverflowError) as exc:
            raise ValueError("malformed scientific checkpoint") from exc
        provenance = {
            "checkpoint_sha256": snapshot.checkpoint_sha256,
            "run_sha256": _hash(original),
            "config_sha256": config["config_sha256"],
        }
        # Keep historical bytes in their own independent rollback generation.
        _copy_generation(source, stage / "rollback", snapshot, original)
        values = _storage(math.prod(options["shape"]), np.float64, True).reshape(
            options["shape"]
        )
        with _open_field(source, manifest, snapshot.checkpoint_sha256) as old:
            before = _decode(old, manifest, options, values)
            new = deepcopy(config)
            for name in ("config_path", "config_sha256", "request_sources"):
                new.pop(name, None)
            new["source_identity"] = {
                "prior": config.get("source_identity", {}),
                "warm_start": provenance,
            }
            new_recipe = stage / "recipe.json"
            if target == "blocks":
                new["solver"]["kernel"] = "native"
            else:
                new["solver"].pop("kernel", None)
            store.atomic_json(new_recipe, new)
            if target == "blocks":
                result = _native_blocks(
                    new_recipe, stage / "field", destination, values, manifest
                )
            else:
                result = _native_prepared(
                    new_recipe,
                    stage / "field",
                    values,
                    {
                        "executable": executable,
                        "block_size": block_size,
                        "workers": workers,
                        "coarse_factor": coarse_factor,
                        "spill_rows": spill_rows,
                    },
                )
            _compare(before, result["verification"])
            report = {
                "schema": _SCHEMA,
                "target": target,
                "migration_sha256": code[__file__],
                "source": dict(
                    **provenance,
                    sweeps_completed=manifest["progress"]["sweep"],
                    sweeps_budget=manifest["identity"]["sweeps"],
                    verification=before,
                ),
                "destination": dict(result, config_sha256=_digest(new_recipe)),
            }
            store.atomic_json(stage / "MIGRATION.json", report)
            _sync(stage)
            old.validate(hashes=True)
            if store.read_file(source / "RUN.json") != original or any(
                _digest(path) != sha for path, sha in code.items()
            ):
                raise ValueError("run or implementation changed during migration")
            _confirm_inputs(recipe, config)
            if (
                "order" in config
                and _digest(config["order"]["path"]) != config["order"]["sha256"]
            ):
                raise ValueError("source order changed during migration")
            locked()
            _publish(stage, destination)
            return report


def rollback(
    migration: str | Path,
    destination: str | Path,
    *,
    checkpoint_sha256: str,
) -> dict:
    """Restore the pinned legacy generation to a fresh directory, never in place."""
    try:
        import field_store as store
    except ImportError as exc:
        raise EngineError(
            "install the matching scientific core and CLI distributions"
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
