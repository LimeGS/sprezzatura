"""Import-time prepared pairs execute on the regular worker, never in the API process."""

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from ..errors import ApiError
from ..models import Resource, Run
from ..schemas import RunCreate
from .paths import managed_data_root

RECIPE = "ct.run.afv-lasagna.qual-v2.native"
ACTIVE = {"QUEUED", "DISPATCHED", "RUNNING", "STOP_REQUESTED", "RECONCILIATION_REQUIRED"}
PARAMETERS = {
    "scroll",
    "scan",
    "level",
    "voxel_um",
    "roi",
    "field_spacing_um",
    "field_chunk",
    "chunk",
    "device",
    "threads",
    "cache_gib",
    "reserve_gib",
    "bounded_gib",
    "ct_mode",
}


def storage_bytes(parameters):
    total = 0
    for name, default, minimum in (("bounded_gib", 12, 1 / 64), ("cache_gib", 2, 0), ("reserve_gib", 1, 0)):
        value = parameters.get(name, default)
        if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= (1 << 30):
            raise ApiError(
                422, "INVALID_STORAGE_BUDGET", f"{name} must be a finite number >= {minimum}", field_path=name
            )
        total += int(value * (1 << 30))
    return total


def expand_request(session, project_id, parameters, inputs):
    from ..models import ResourceRevision
    from .plans import resolve_reuse_source
    from .resources import resolve_revision_path

    revision_id = parameters.get("prepared_asset_revision_id")
    if not revision_id:
        return parameters, inputs
    if inputs or parameters.get("reuse_run_id"):
        raise ApiError(422, "PREPARED_INPUT_CONFLICT", "Prepared assets already bind their source revisions")
    path = resolve_revision_path(session, project_id, revision_id)
    revision = session.get(ResourceRevision, revision_id)
    if (
        (revision.scientific_meta or {}).get("resource_kind") != "prepared_asset"
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 1 << 20
    ):
        raise ApiError(422, "PREPARED_ASSET_REQUIRED", "Select a completed prepared asset revision")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != revision.content_sha256:
        raise ApiError(409, "PREPARED_ASSET_CHANGED", "Prepared asset descriptor changed")
    saved = json.loads(raw)
    producer = saved["producer"]
    if resolve_reuse_source(session, project_id, producer["run_id"]) != producer:
        raise ApiError(409, "PREPARED_ASSET_CHANGED", "Prepared asset producer changed")
    overrides = {k: v for k, v in parameters.items() if k != "prepared_asset_revision_id"}
    permitted = {"maxiter", "sweeps", "rtol", "nonconvergence_policy", "fibre_weight", "until"}
    if any(k not in permitted and saved["parameters"].get(k) != v for k, v in overrides.items()):
        raise ApiError(
            422, "PREPARED_GEOMETRY_MISMATCH", "ROI, spacing and preparation settings are bound at asset import"
        )
    if overrides.get("until", "field") != "field":
        raise ApiError(422, "PREPARED_GOAL_UNSUPPORTED", "Prepared imported assets currently support field calculation")
    return {
        **saved["parameters"],
        **overrides,
        "until": "field",
        "stride": 1,
        "bounded_preparation": True,
        "reuse_run_id": producer["run_id"],
    }, saved["input_revisions"]


def validate_request(parameters, inputs):
    storage_bytes(parameters)
    if not {"fibres", "lasagna_input"} <= inputs.keys() or inputs.keys() - {"source", "fibres", "lasagna_input"}:
        raise ApiError(422, "PREPARATION_INPUTS_REQUIRED", "Select the AFV and Lasagna revisions to prepare")
    if parameters.keys() - PARAMETERS:
        raise ApiError(
            422, "INVALID_PREPARATION_PARAMETERS", "Import accepts preparation settings, not field solver settings"
        )
    if not parameters.get("field_spacing_um") or not parameters.get("roi"):
        raise ApiError(422, "PREPARATION_GEOMETRY_REQUIRED", "Prepared assets require explicit ROI and field spacing")


def validate_inventory(output):
    try:
        seal = json.loads((output / "PREPARED_ASSET.json").read_bytes())
        files = seal["files"]
        required = {
            "PREPARED.json",
            "FIBRES.json",
            "source.sqlite",
            "products.sqlite",
            "coarse/COARSE.json",
            "fibres/fibres.sqlite",
        }
        if seal.get("schema") != "winding-prepared-asset-v1" or not required <= files.keys():
            raise ValueError("incomplete seal")
        for name, expected in files.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("unsafe path")
            path = output / relative
            if any(parent.is_symlink() for parent in (path, *path.parents)) or not path.is_file():
                raise ValueError("unsafe file")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("changed file")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ApiError(409, "PREPARATION_INCOMPLETE", "Prepared asset inventory is incomplete or changed") from error


def process(session, job, config, *, correlation_id):
    from .plans import resolve_reuse_source
    from .resources import _finish, _record_revision
    from .runs import create_run

    if job.state == "COMPLETED":
        return session.get(Resource, job.resource_id)
    job.updated_at = datetime.now(timezone.utc)
    request = job.request
    if not request.get("producer_run_id"):
        parameters = request.get("preparation_parameters", {})
        inputs = request.get("preparation_inputs", {})
        validate_request(parameters, inputs)
        parameters = {**parameters, "bounded_preparation": True, "until": "fibres", "stride": 1}
        run, _ = create_run(
            session,
            project_id=job.project_id,
            actor=job.created_by,
            config=config,
            correlation_id=correlation_id,
            payload=RunCreate(
                name=f"Prepare assets · {job.id[:8]}", recipe_id=RECIPE, parameters=parameters, input_revisions=inputs
            ),
        )
        job.request = {**request, "producer_run_id": run.id}
        job.state = "PREPARING"
        session.flush()
        return None
    run = session.get(Run, request["producer_run_id"])
    if run is None or run.project_id != job.project_id:
        raise ApiError(409, "PREPARATION_RUN_MISSING", "Asset preparation run is unavailable")
    if run.state in ACTIVE:
        job.state = "PREPARING"
        job.error = None
        return None
    if run.state not in {"PAUSED", "COMPLETED"}:
        job.state = "PREPARATION_BLOCKED"
        job.error = "Preparation stopped before completion. Open the preparation run to inspect logs and resume."
        return None
    try:
        donor = resolve_reuse_source(session, job.project_id, run.id)
    except ApiError:
        if run.state != "PAUSED":
            raise
        job.state = "PREPARATION_BLOCKED"
        job.error = (
            "Preparation is paused without a complete seal. Open the preparation run to inspect logs and resume."
        )
        return None
    saved = json.loads((Path(donor["output"]) / "RUN.json").read_bytes())
    if not saved.get("prepared_asset_sha256"):
        raise ApiError(409, "PREPARATION_INCOMPLETE", "Prepared asset seal is missing; no asset was published")
    validate_inventory(Path(donor["output"]))
    resource = Resource(
        project_id=job.project_id,
        name=request["name"],
        kind="prepared_asset",
        status="AVAILABLE",
        tags=request.get("tags", []),
        created_by=job.created_by,
    )
    session.add(resource)
    session.flush()
    base = managed_data_root(job.project_id) / resource.id / "r1"
    base.mkdir(parents=True)
    descriptor = {
        "schema": "studio-prepared-asset-v1",
        "producer": donor,
        "prepared_asset_sha256": saved["prepared_asset_sha256"],
        "parameters": request["preparation_parameters"],
        "input_revisions": request["preparation_inputs"],
    }
    raw = json.dumps(descriptor, sort_keys=True).encode()
    path = base / "prepared-asset.json"
    path.write_bytes(raw)
    revision = _record_revision(
        session,
        resource,
        job,
        sha=hashlib.sha256(raw).hexdigest(),
        size=len(raw),
        inspection={"kind": "prepared_asset", "prepared_asset": descriptor},
        location_path=str(path),
        scheme="managed",
        is_managed=True,
        verification_scope="FULL_FILE_SHA256",
        members=[],
    )
    _finish(session, job, resource, revision, correlation_id)
    return resource
