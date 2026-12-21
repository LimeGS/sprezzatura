"""Project-scoped, immutable inputs for mesh-only runs."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import stat
from pathlib import Path

from sqlalchemy import func, select, update
from studio_contracts.digests import digest

from ..errors import ApiError
from ..models import Attempt, Resource, ResourceLocation, ResourceRevision, Run
from ..settings import settings
from ..storage import secure_join
from . import science
from .resources import resolve_revision_path

RECIPE = "prepared.field.mesh"
KINDS = {"field_array": "npy", "field_blocks_checkpoint": "chunks", "field_zarr": "zarr"}
ACTIVE = {"QUEUED", "DISPATCHED", "RUNNING", "STOP_REQUESTED", "RECONCILIATION_REQUIRED"}


def metadata(path, *, limit=1 << 20):
    """One bounded file snapshot; never follow a symlink or read payload arrays."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError("not bounded metadata")
        raw = stream.read(limit + 1)
    value = json.loads(raw)
    if len(raw) > limit or not isinstance(value, dict):
        raise ValueError("invalid metadata")
    return value, hashlib.sha256(raw).hexdigest()


def check_writer(path):
    lock = path.parent / ".writer.lock"
    try:
        fd = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return
    with os.fdopen(fd, "rb") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ApiError(409, "MESH_SOURCE_ACTIVE", "Checkpoint has an active writer.") from None


def geometry(value, shape):
    if not isinstance(value, dict):
        raise ApiError(422, "MESH_GEOMETRY_REQUIRED", "Explicit field geometry is required.")
    if (
        not isinstance(value.get("frame"), str)
        or not value["frame"].strip()
        or len(value["frame"]) > 300
        or value.get("shape_zyx") != shape
        or not isinstance(shape, list)
        or len(shape) != 3
        or any(type(n) is not int or n < 2 or n > 2**31 for n in shape)
    ):
        raise ApiError(422, "MESH_GEOMETRY_INVALID", "Field frame or ZYX shape is invalid.")

    def finite(n):
        return type(n) in (float, int) and math.isfinite(n) and abs(n) <= 1e30

    for key in ("origin_xyz", "spacing_xyz"):
        vector = value.get(key)
        if (
            not isinstance(vector, list)
            or len(vector) != 3
            or not all(finite(n) for n in vector)
            or key == "spacing_xyz"
            and min(vector) <= 0
        ):
            raise ApiError(422, "MESH_GEOMETRY_INVALID", "Require finite origin and positive XYZ spacing.")
    for key in ("voxel_um", "sheet_step"):
        if not finite(value.get(key)) or value[key] <= 0:
            raise ApiError(422, "MESH_GEOMETRY_INVALID", "Require positive voxel units and sheet step.")
    return {k: value[k] for k in ("frame", "voxel_um", "origin_xyz", "spacing_xyz", "shape_zyx", "sheet_step")}


def resolve_source(session, project_id, source_id, *, lock=False):
    if not isinstance(source_id, str) or ":" not in source_id:
        raise ApiError(422, "MESH_SOURCE_REQUIRED", "Select an existing field.")
    kind, identifier = source_id.split(":", 1)
    result = dict(id=source_id, available=True, reason=None, diagnostic=True, geometry=None, shape_zyx=None)
    try:
        if kind == "asset":
            revision = session.get(ResourceRevision, identifier)
            resource = session.get(Resource, revision.resource_id) if revision else None
            if resource is None or resource.project_id != project_id:
                raise ApiError(404, "MESH_SOURCE_NOT_FOUND", "Field source not found.")
            if resource.kind not in KINDS:
                raise ApiError(422, "MESH_SOURCE_UNSUPPORTED", "Unsupported field format.")
            path = resolve_revision_path(session, project_id, identifier)
            inspection = (revision.scientific_meta or {}).get("inspection") or {}
            info = path.stat()
            result.update(
                name=resource.name,
                kind=KINDS[resource.kind],
                binding=dict(
                    revision_id=identifier,
                    sha256=revision.content_sha256,
                    stat=[info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns],
                ),
            )
            if result["kind"] == "zarr":
                descriptor, sha = metadata(path)
                if sha != revision.content_sha256:
                    raise ApiError(409, "MESH_SOURCE_CHANGED", "Stream descriptor changed.")
                result.update(
                    geometry=descriptor["geometry"],
                    shape_zyx=descriptor["geometry"]["shape_zyx"],
                    field=dict(kind="zarr", path=str(path), sha256=sha),
                )
            elif result["kind"] == "npy":
                result.update(
                    shape_zyx=inspection.get("shape") or inspection.get("shape_zyx"),
                    # A bare .npy carries no geometry: use the import's, else the one declared once
                    # for this revision (declare_geometry), so nobody types it twice.
                    geometry=inspection.get("geometry") or (revision.scientific_meta or {}).get("declared_geometry"),
                    field=dict(kind="npy", path=str(path), sha256=revision.content_sha256),
                )
                sidecar = path.with_name(path.name + ".json")
                if sidecar.exists():
                    declared, sidecar_sha = metadata(sidecar)
                    if declared.get("field_sha256") != revision.content_sha256:
                        raise ApiError(
                            409, "MESH_GEOMETRY_UNBOUND", "Field sidecar is not bound to the selected field bytes."
                        )
                    result["geometry"] = {
                        key: declared.get(key)
                        for key in ("frame", "voxel_um", "origin_xyz", "spacing_xyz", "shape_zyx")
                    }
                    result["geometry"]["sheet_step"] = declared.get("sheet_step", declared.get("step"))
                    result["binding"]["sidecar_sha256"] = sidecar_sha
            else:
                if path.is_dir():
                    path = secure_join(path, "CHECKPOINT.json", must_exist=True)
                check_writer(path)
                checkpoint, sha = metadata(path)
                result.update(
                    shape_zyx=checkpoint["shape"],
                    geometry=_checkpoint_geometry(checkpoint),
                    field=dict(kind="chunks", path=str(path), sha256=sha, support_policy="stored"),
                )
                result["binding"]["checkpoint_sha256"] = sha
        elif kind == "run":
            query = select(Run).where(Run.id == identifier).execution_options(populate_existing=True)
            run = session.scalar(query.with_for_update() if lock else query)
            if run is None or run.project_id != project_id:
                raise ApiError(404, "MESH_SOURCE_NOT_FOUND", "Field source not found.")
            result.update(name=run.name, kind="chunks")
            attempt = session.scalar(
                select(Attempt).where(Attempt.run_id == run.id).order_by(Attempt.attempt_no.desc()).limit(1)
            )
            if run.state in ACTIVE or not attempt or attempt.state != "EXITED":
                raise ApiError(409, "MESH_SOURCE_ACTIVE", "Source must have an exited attempt and no active writer.")
            if run.operation_id != "wf.run":
                raise ApiError(422, "MESH_SOURCE_UNSUPPORTED", "This run is not a field workflow.")
            workspace = secure_join(settings().data_root, "workspaces/" + run.id, must_exist=True)
            output = Path((attempt.compiled or {})["output_path"])
            output = secure_join(workspace, str(output.relative_to(workspace)), must_exist=True)
            path = secure_join(output, "field/CHECKPOINT.json", must_exist=True)
            check_writer(path)
            checkpoint, sha = metadata(path)
            result.update(
                shape_zyx=checkpoint["shape"],
                geometry=_checkpoint_geometry(checkpoint),
                field=dict(kind="chunks", path=str(path), sha256=sha, support_policy="stored"),
                binding=dict(run_id=run.id, attempt_id=attempt.id, revision=run.revision, checkpoint_sha256=sha),
            )
        else:
            raise ApiError(422, "MESH_SOURCE_UNSUPPORTED", "Unsupported source selection.")
        if result["geometry"] is not None:
            result["geometry"] = geometry(result["geometry"], result["shape_zyx"])
        return result
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ApiError(409, "MESH_SOURCE_UNAVAILABLE", "Field metadata is missing, changed or incompatible.") from error


def _checkpoint_geometry(checkpoint):
    identity = checkpoint.get("identity") or {}
    if not isinstance(identity, dict):
        raise ValueError("incompatible checkpoint identity")
    source_identity = identity.get("source_identity") or {}
    if not isinstance(source_identity, dict):
        raise ValueError("incompatible source identity")
    nested = identity.get("geometry") or source_identity.get("geometry")
    if isinstance(nested, dict):
        return {**nested, "shape_zyx": checkpoint["shape"]}
    # Producer geometry is authoritative; absent keys are never fabricated.
    return {
        **{key: identity.get(key) for key in ("frame", "voxel_um", "origin_xyz", "spacing_xyz", "sheet_step")},
        "shape_zyx": checkpoint["shape"],
    }


def public_source(value):
    return {
        k: value.get(k) for k in ("id", "name", "kind", "available", "reason", "diagnostic", "geometry", "shape_zyx")
    }


RANGE_NODES = 1 << 28


def field_range(session, project_id, source_id):
    """Bounded read-only min/max of stored phi, so the UI can propose W levels."""
    source = resolve_source(session, project_id, source_id)
    kind = source["field"]["kind"]
    if kind not in {"npy", "chunks"}:
        return {"available": False, "reason": "Field range is unavailable for streamed sources; enter raw phi levels."}
    shape = source.get("shape_zyx") or []
    if len(shape) != 3 or math.prod(shape) > RANGE_NODES:
        return {"available": False, "reason": "Field is too large to scan for a range proposal."}
    try:
        lo, hi = science.call("field.range", kind=kind, path=str(source["field"]["path"]))
    except (OSError, ValueError, KeyError, TypeError):
        return {"available": False, "reason": "Field range could not be read from this source."}
    if lo is None or hi is None:
        return {"available": False, "reason": "Field has no finite phi values."}
    return {"available": True, "phi_min": lo, "phi_max": hi, "shape_zyx": shape}


def sources(session, project_id, limit, offset):
    """Page catalog identities, then workflow runs; no filesystem discovery."""
    assets = (
        select(ResourceRevision.id, Resource.id.label("resource_id"))
        .join(Resource, Resource.id == ResourceRevision.resource_id)
        .where(
            Resource.project_id == project_id,
            Resource.kind.in_(KINDS),
            ResourceRevision.revision_no
            == select(func.max(ResourceRevision.revision_no))
            .where(ResourceRevision.resource_id == Resource.id)
            .correlate(Resource)
            .scalar_subquery(),
        )
    )
    count = session.scalar(select(func.count()).select_from(assets.subquery()))
    ids = []
    if offset < count:
        ids += [
            ("asset:" + row.id, session.get(Resource, row.resource_id))
            for row in session.execute(assets.order_by(ResourceRevision.id).offset(offset).limit(limit + 1))
        ]
    if len(ids) <= limit:
        runs = session.scalars(
            select(Run)
            .where(Run.project_id == project_id, Run.operation_id == "wf.run")
            .order_by(Run.id)
            .offset(max(0, offset - count))
            .limit(limit + 1 - len(ids))
        )
        ids += [("run:" + run.id, run) for run in runs]
    more = len(ids) > limit
    values = []
    for identifier, record in ids[:limit]:
        try:
            values.append(public_source(resolve_source(session, project_id, identifier)))
        except ApiError as error:
            values.append(
                dict(
                    id=identifier,
                    name=record.name,
                    kind=KINDS.get(getattr(record, "kind", ""), "chunks"),
                    available=False,
                    reason=error.message,
                    diagnostic=True,
                    geometry=None,
                    shape_zyx=None,
                )
            )
    return values, more


def prepare(session, project_id, parameters):
    if set(parameters) - {
        "source_id",
        "levels",
        "geometry",
        "support_policy",
        "execution",
        "diagnostic_ack",
        "followups",
    }:
        raise ApiError(422, "MESH_PARAMETERS_INVALID", "Unsupported mesh parameter.")
    followups = parameters.get("followups")
    if followups is not None and (
        not isinstance(followups, dict)
        or set(followups) - {"flatten", "tifxyz", "solver", "scope"}
        or type(followups.get("flatten")) is not bool
        or type(followups.get("tifxyz", False)) is not bool
        or followups.get("tifxyz") is True
        and followups.get("flatten") is not True
        or followups.get("solver", "native") not in {"native", "slim", "lscm"}
        or followups.get("scope", "sheet") not in {"sheet", "patches"}
    ):
        raise ApiError(422, "MESH_FOLLOWUPS_INVALID", "Flattening follow-up settings are invalid.")
    if followups and followups.get("flatten"):
        from .capabilities import flattening_runtime_issue

        solver = followups.get("solver", "native")
        if issue := flattening_runtime_issue(
            "wf.export_sheets", {} if solver == "native" else {"flattening_solver": solver}
        ):
            raise ApiError(422, issue.code, issue.message)
    source = resolve_source(session, project_id, parameters.get("source_id"), lock=True)
    if source["diagnostic"] and parameters.get("diagnostic_ack") is not True:
        raise ApiError(
            422, "MESH_DIAGNOSTIC_ACK_REQUIRED", "Acknowledge that this is diagnostic geometry, not a qualified field."
        )
    levels = parameters.get("levels")
    if (
        not isinstance(levels, list)
        or not 0 < len(levels) <= 4096
        or any(type(n) not in (float, int) or not math.isfinite(n) or abs(n) > 1e30 for n in levels)
        or len(set(levels)) != len(levels)
    ):
        raise ApiError(422, "MESH_LEVELS_INVALID", "Enter 1–4096 distinct finite raw field levels.")
    chosen = geometry(parameters.get("geometry") or source["geometry"], source["shape_zyx"])
    if source["geometry"] and chosen != source["geometry"]:
        raise ApiError(422, "MESH_GEOMETRY_MISMATCH", "Do not override known producer geometry.")
    policy = parameters.get("support_policy", "stored")
    if policy not in {"stored", "observed"} or source["kind"] != "chunks" and policy != "stored":
        raise ApiError(
            422, "MESH_SUPPORT_INVALID", "Observed-only support requires an actual checkpoint observation mask."
        )
    if not isinstance(parameters.get("execution", {}), dict):
        raise ApiError(422, "MESH_BUDGET_INVALID", "Extraction settings must be an object.")
    execution = {
        "tile": 128,
        "level_batch": 4,
        "cache_bytes": 0,
        "mesh_bytes": 512 << 20,
        "reserve_bytes": 0,
        **(parameters.get("execution") or {}),
    }
    maximum = {
        "tile": 256,
        "level_batch": 4096,
        "cache_bytes": 2 << 30,
        "mesh_bytes": 8 << 30,
        "reserve_bytes": 1 << 40,
    }
    if set(execution) - set(maximum) or any(
        type(v) is not int or v < (0 if k in {"cache_bytes", "reserve_bytes"} else 1) or v > maximum[k]
        for k, v in execution.items()
    ):
        raise ApiError(422, "MESH_BUDGET_INVALID", "Invalid bounded extraction settings.")
    field = dict(source["field"])
    if field["kind"] == "chunks":
        field["support_policy"] = policy
    return source, dict(schema="winding-surfaces-v1", field=field, geometry=chosen, levels=levels, execution=execution)


def check_frozen(session, project_id, source):
    fresh = resolve_source(session, project_id, source["id"], lock=True)
    if (
        fresh["binding"] != source["binding"]
        or fresh["field"] != source["field"]
        or fresh["geometry"] != source["geometry"]
    ):
        raise ApiError(409, "MESH_SOURCE_CHANGED", "Source changed after preflight; validate a new plan.")


def observe_mesh(observation, output, exit_code):
    """Only an exited successful mesh publication is a completed extraction."""
    try:
        status = metadata(output / "STATUS.json", limit=64 << 20)[0].get("status")
    except (ValueError, OSError):
        status = None
    complete = (
        exit_code == 0
        and status == "MESH_READY"
        and any(item.kind == "mesh_receipt" and item.verified for item in observation.publications)
    )
    observation.execution_state = (
        "COMPLETE" if complete else ("STOPPED" if exit_code == 0 and status == "CHECKPOINTED_STOP" else "FAILED")
    )
    observation.publication_state = "PUBLISHED" if complete else "NONE"
    observation.requested_goal = "mesh"
    return observation


def publish_mesh_assets(session, run) -> int:
    """Register each extracted level mesh as a reusable Asset, without reading payloads."""
    from .paths import mesh_output_path

    attempt = session.scalar(
        select(Attempt).where(Attempt.run_id == run.id).order_by(Attempt.attempt_no.desc()).limit(1)
    )
    if attempt is None:
        return 0
    root = mesh_output_path(run, (attempt.compiled or {}).get("output_path"))
    try:
        receipt, _ = metadata(root / "MESH.json")
    except (OSError, ValueError):
        return 0
    if receipt.get("status") != "MESH_READY":
        return 0
    created = 0
    for record in receipt.get("levels") or []:
        if not isinstance(record, dict) or type(record.get("id")) is not int:
            continue
        path = root / f"level-{record['id']:04d}.obj"
        try:
            info = path.lstat()
        except OSError:
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        name = f"{run.name} · {path.name}"
        known = session.scalar(select(Resource.id).where(Resource.project_id == run.project_id, Resource.name == name))
        if known:
            continue
        resource = Resource(
            project_id=run.project_id,
            name=name,
            kind="mesh",
            status="AVAILABLE",
            tags=["run-output", "mesh"],
            created_by=run.created_by,
        )
        session.add(resource)
        session.flush()
        revision = ResourceRevision(
            resource_id=resource.id,
            revision_no=1,
            content_sha256=digest({"workspace": str(path), "size": info.st_size, "mtime_ns": info.st_mtime_ns}),
            bytes=info.st_size,
            media_type="model/obj",
            schema="winding-mesh-v1",
            scientific_meta={
                "resource_kind": "mesh",
                "run_id": run.id,
                "level": record.get("level"),
                "faces": record.get("faces"),
                "vertices": record.get("vertices"),
                "area_world2": record.get("area_world2"),
                "geometry": receipt.get("metadata"),
                "verification_scope": "WORKSPACE_OUTPUT_UNVERIFIED",
                "payload_verified": False,
            },
            created_by=run.created_by,
        )
        session.add(revision)
        session.flush()
        session.add(
            ResourceLocation(
                revision_id=revision.id,
                scheme="workspace",
                path=str(path),
                size=info.st_size,
                is_managed=True,
                read_only=True,
            )
        )
        session.flush()
        created += 1
    return created


def backfill(session, project_id=None) -> int:
    """Publish meshes from mesh extractions completed before assets were recorded."""
    statement = select(Run).where(Run.operation_id == "wf.prepared_mesh", Run.state.in_({"COMPLETED", "PARTIAL"}))
    if project_id:
        statement = statement.where(Run.project_id == project_id)
    return sum(publish_mesh_assets(session, run) for run in session.scalars(statement))


if __name__ == "__main__":  # deployment backfill: python -m studio_api.services.mesh_extraction
    from studio_api.db import session_scope

    with session_scope() as session:
        print(json.dumps({"published": backfill(session)}))


def register_stream(session, project_id, actor, url, name):
    try:
        descriptor = science.call("stream.inspect", url=url)
    except (ValueError, OSError) as error:
        raise ApiError(422, "MESH_STREAM_INVALID", str(error)[:300]) from error
    resource = Resource(
        project_id=project_id, name=name or "Streamed field", kind="field_zarr", status="AVAILABLE", created_by=actor
    )
    session.add(resource)
    session.flush()
    from .paths import managed_data_root

    directory = secure_join(managed_data_root(project_id), resource.id)
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "stream.json"
    raw = json.dumps(descriptor, sort_keys=True, allow_nan=False).encode()
    if len(raw) > 1 << 20:
        raise ApiError(413, "MESH_STREAM_TOO_LARGE", "Stream metadata exceeds the descriptor budget.")
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    sha = hashlib.sha256(raw).hexdigest()
    revision = ResourceRevision(
        resource_id=resource.id,
        revision_no=1,
        content_sha256=sha,
        bytes=len(raw),
        scientific_meta={
            "resource_kind": "field_zarr",
            "verification_scope": "FULL_FILE_SHA256",
            "inspection": {
                "kind": "field_zarr",
                "geometry": descriptor["geometry"],
                "streaming_field": True,
                "source_url": descriptor["source"]["base_url"],
            },
        },
        created_by=actor,
    )
    session.add(revision)
    session.flush()
    session.add(
        ResourceLocation(
            revision_id=revision.id, path=str(path), size=len(raw), is_managed=True, read_only=True, verified_sha256=sha
        )
    )
    session.flush()
    return public_source(resolve_source(session, project_id, "asset:" + revision.id))


def declare_geometry(session, project_id, actor, source_id, value):
    """Store the geometry of a bare .npy field asset once, so the Mesh extractor prefills it.

    Only for asset fields that declare none (no import geometry, no bound sidecar). Producer
    geometry (runs, checkpoints, streams, sidecars) is authoritative and never overridden.
    """
    from ..audit import audit

    source = resolve_source(session, project_id, source_id, lock=True)
    if not source_id.startswith("asset:") or source["kind"] != "npy":
        raise ApiError(422, "MESH_GEOMETRY_NOT_DECLARABLE", "Only .npy field assets take a declared geometry.")
    if not isinstance(value, dict):
        raise ApiError(422, "MESH_GEOMETRY_REQUIRED", "Explicit field geometry is required.")
    extra = value.keys() - {"frame", "voxel_um", "origin_xyz", "spacing_xyz", "shape_zyx", "sheet_step"}
    if extra:
        key = min(extra)
        raise ApiError(422, "MESH_GEOMETRY_INVALID", f"Unknown geometry key: {key}", field_path=f"geometry.{key}")
    shape = value.get("shape_zyx", source["shape_zyx"])
    if shape != source["shape_zyx"] or not isinstance(shape, list) or any(type(n) is not int for n in shape):
        raise ApiError(422, "MESH_GEOMETRY_INVALID", "shape_zyx must match the field.", field_path="geometry.shape_zyx")
    chosen = geometry({**value, "shape_zyx": shape}, source["shape_zyx"])
    if source["geometry"] is not None:
        if source["geometry"] == chosen:
            return public_source(source)
        raise ApiError(409, "MESH_GEOMETRY_KNOWN", "This field already has its geometry.")
    revision = session.get(ResourceRevision, source_id.split(":", 1)[1], populate_existing=True, with_for_update=True)
    meta = dict(revision.scientific_meta or {})
    # SQLite ignores FOR UPDATE. Compare the observed metadata in the write itself.
    if (
        meta.get("declared_geometry") is not None
        or not session.execute(
            update(ResourceRevision)
            .where(ResourceRevision.id == revision.id, ResourceRevision.scientific_meta == meta)
            .values(scientific_meta={**meta, "declared_geometry": chosen, "declared_geometry_by": actor})
            .execution_options(synchronize_session=False)
        ).rowcount
    ):
        session.refresh(revision)
        current = resolve_source(session, project_id, source_id)
        if current["geometry"] == chosen:
            return public_source(current)
        raise ApiError(409, "MESH_GEOMETRY_KNOWN", "Field metadata changed during declaration.")
    session.refresh(revision)
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="field.geometry.declare",
        object_type="revision",
        object_id=revision.id,
        detail={"geometry": chosen},
    )
    session.flush()
    return public_source(resolve_source(session, project_id, source_id))


def compile_mesh(compiled, frozen):
    # Logical CLI argv: the worker runs it in the pinned image, never on this host.
    compiled.argv = [
        "python",
        "-m",
        "winding_field",
        "prepared",
        "mesh",
        "--config",
        frozen["config"],
        "--output",
        compiled.output_path,
    ]
    if frozen.get("resume"):
        compiled.argv.append("--resume")
    compiled.notes.append("Mesh-only CLI extraction via python -m winding_field prepared mesh")
    return compiled
