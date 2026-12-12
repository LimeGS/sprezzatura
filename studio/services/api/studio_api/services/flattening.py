"""Studio-owned flattening configuration and the mesh follow-up export run."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from sqlalchemy import select

from ..errors import ApiError
from ..models import Run

PITCH_UM = 19.2
MEMORY_GIB = 6.0
PROCESS_TREE_GIB = 22.0
DISK_RESERVE_GIB = 8.0


def config(metadata, *, app_run: str | None = None):
    """The flattening matrix every mesh of this publication shares."""
    frame = metadata.get("frame")
    origin = metadata.get("origin_xyz")
    voxel = metadata.get("voxel_um")
    if (
        not isinstance(frame, str)
        or not frame.strip()
        or not isinstance(origin, list)
        or len(origin) != 3
        or any(type(value) not in (int, float) for value in origin)
        or type(voxel) not in (int, float)
        or not voxel > 0
    ):
        raise ApiError(
            422, "MESH_GEOMETRY_REQUIRED", "Flattening needs the mesh publication frame, origin and voxel units."
        )
    return {
        "output_frame": {"id": frame, "origin_xyz_um": origin, "voxel_um": voxel},
        "pitch_um": PITCH_UM,
        "memory_gib": MEMORY_GIB,
        "process_tree_gib": PROCESS_TREE_GIB,
        "disk_reserve_gib": DISK_RESERVE_GIB,
        **({"app_run": app_run} if app_run else {}),
    }


def publish(config_value, root: Path) -> Path:
    """Content-addressed, server-owned matrix artifact; no user file."""
    raw = json.dumps(config_value, sort_keys=True, allow_nan=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    directory = root / "flattening-configs"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{digest}.json"
    if target.exists():
        return target
    fd, name = tempfile.mkstemp(prefix=f".{digest}-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, target)
    finally:
        Path(name).unlink(missing_ok=True)
    return target


def ct_source(session, run):
    """The original CT volume already frozen by the field run this mesh came from."""
    source_id = ((run.request or {}).get("parameters") or {}).get("source_id")
    if not isinstance(source_id, str) or not source_id.startswith("run:"):
        return None
    field = session.get(Run, source_id.split(":", 1)[1])
    if field is None or field.project_id != run.project_id:
        return None
    parameters = (field.request or {}).get("parameters") or {}
    source = parameters.get("source")
    if not isinstance(source, str) or not source.startswith(("https://", "http://")):
        return None
    voxel = parameters.get("voxel_um")
    return source, voxel if type(voxel) in (int, float) and voxel > 0 else None


# native = the CLI's default sheet route (each level through scroll render-ct); slim and
# lscm select the experimental solver × scope matrix lane.
FLATTEN_OPTIONS = {"solver": {"native", "slim", "lscm"}, "scope": {"sheet", "patches"}}
NATIVE_RECIPE = "export.sheets.native"


def options(values) -> dict:
    """Validated flattener settings shared by the follow-up and the standalone flattener."""
    if not isinstance(values, dict) or set(values) - {"solver", "scope"}:
        raise ApiError(422, "FLATTEN_OPTIONS_INVALID", "Flattening settings are invalid.")
    solver, scope = values.get("solver", "native"), values.get("scope", "sheet")
    if (
        solver not in FLATTEN_OPTIONS["solver"]
        or scope not in FLATTEN_OPTIONS["scope"]
        or solver == "native"
        and scope != "sheet"
    ):
        raise ApiError(422, "FLATTEN_OPTIONS_INVALID", "Flattening settings are invalid.")
    return {"solver": solver, "scope": scope}


def launch(session, run, root: Path, chosen, *, actor, settings, correlation_id):
    """Create the export run that flattens the published meshes under ``root``."""
    from .mesh_extraction import metadata

    try:
        receipt, _ = metadata(root / "MESH.json")
    except (OSError, ValueError):
        receipt = {}
    if receipt.get("status") != "MESH_READY":
        raise ApiError(409, "MESH_NOT_READY", "Flattening requires a published mesh receipt.")
    source, ct_voxel = ct_source(session, run) or (None, None)
    if source is None:
        raise ApiError(409, "FLATTEN_CT_UNAVAILABLE", "Flattening requires the original CT volume of the field run.")
    from .capabilities import flatboi_app_run

    app_run = flatboi_app_run() if chosen["solver"] in {"native", "slim"} else None
    if chosen["solver"] in {"native", "slim"} and not app_run:
        raise ApiError(
            409, "FLATTEN_RUNTIME_UNAVAILABLE", "SLIM flattening needs the pinned Flatboi runtime in the CLI image."
        )
    from ..schemas import RunCreate
    from .runs import create_run

    name = f"{run.name} · flatten"[:200]
    common = {
        "source": source,
        **({"voxel_um": ct_voxel} if ct_voxel is not None else {}),
        "mesh_bundle": str(root),
    }
    if chosen["solver"] == "native":
        # The CLI default: no matrix config; TIFXYZ in the CT voxel frame, pitch = mesh spacing.
        matrix = None
        payload = RunCreate(name=name, recipe_id=NATIVE_RECIPE, parameters=common)
    else:
        matrix = publish(config(receipt.get("metadata") or {}, app_run=app_run), settings.data_root)
        payload = RunCreate(
            name=name,
            # One matrix recipe; the chosen solver/scope parameters override its defaults.
            recipe_id="export.sheets.slim.sheet",
            parameters={
                **common,
                "flattening_config": str(matrix),
                "flattening_solver": chosen["solver"],
                "scope": chosen["scope"],
            },
        )
    created, _plan = create_run(
        session, project_id=run.project_id, actor=actor, payload=payload, config=settings, correlation_id=correlation_id
    )
    return created, matrix


def flatten_mesh_run(session, project_id, run_id, values, *, actor, settings, correlation_id):
    """Standalone flattener: flatten the meshes of a finished extraction run."""
    from ..models import Attempt
    from .paths import mesh_output_path

    chosen = options(values)
    run = session.get(Run, run_id)
    if run is None or run.project_id != project_id:
        raise ApiError(404, "RUN_NOT_FOUND", "run not found")
    if run.operation_id != "wf.prepared_mesh":
        raise ApiError(409, "FLATTEN_SOURCE_INVALID", "Only mesh extraction runs can be flattened.")
    if run.state not in {"COMPLETED", "PARTIAL"}:
        raise ApiError(409, "MESH_NOT_READY", "Flattening requires a finished mesh extraction.")
    attempt = session.scalars(
        select(Attempt).where(Attempt.run_id == run.id).order_by(Attempt.attempt_no.desc()).limit(1)
    ).first()
    root = mesh_output_path(run, ((attempt.compiled or {}) if attempt else {}).get("output_path"))
    created, _matrix = launch(session, run, root, chosen, actor=actor, settings=settings, correlation_id=correlation_id)
    return created


def schedule(session, run, attempt, *, settings, correlation_id):
    """Create the configured export run once the mesh publication is ready."""
    followups = ((run.request or {}).get("parameters") or {}).get("followups") or {}
    if followups.get("flatten") is not True:
        return None
    record = {"status": "failed", "reason": "Flattening follow-up was not started."}
    attempt.supervisor = {**(attempt.supervisor or {}), "followups": record}
    try:
        from .paths import mesh_output_path

        root = mesh_output_path(run, (attempt.compiled or {}).get("output_path"))
        chosen = options({key: followups[key] for key in ("solver", "scope") if key in followups})
        created, matrix = launch(
            session, run, root, chosen, actor=run.created_by, settings=settings, correlation_id=correlation_id
        )
        record = {"status": "created", "run_id": created.id, "config": None if matrix is None else str(matrix)}
    except ApiError as error:
        record = {"status": "failed", "reason": error.message}
    except (OSError, ValueError, KeyError, TypeError) as error:
        record = {"status": "failed", "reason": str(error)[:300]}
    attempt.supervisor = {**(attempt.supervisor or {}), "followups": record}
    return record.get("run_id")
