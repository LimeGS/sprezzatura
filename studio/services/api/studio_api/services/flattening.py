"""Native C++ sprezzatura mesh flattening submission (no winding-field Python CLI)."""

from __future__ import annotations

import math
import re

from sprezzatura.worker import QueueError
from sqlalchemy import select

from ..errors import ApiError
from ..models import AuditEvent, Resource, ResourceRevision
from ..settings import settings
from . import engine as engine_service
from .resources import resolve_revision_path, revision_scope

PITCH_UM = 19.2
FLATTEN_MODES = ("cuda-slim", "fibre-slim", "slim", "lscm")


def choose_obj_product(products: dict[str, str] | None, requested: str | None = None) -> str:
    """Pick an .obj product deterministically from a completed native engine run."""
    available = {name for name in (products or {}) if name.endswith(".obj")}
    if requested is not None:
        if requested not in available:
            raise ApiError(404, "MESH_NOT_READY", f"OBJ product not found on run: {requested}")
        return requested
    if not available:
        raise ApiError(409, "MESH_NOT_READY", "Selected engine run has no .obj mesh product.")

    def rank(name: str) -> tuple[int, str]:
        if name == "mesh.obj":
            return (0, name)
        if name == "data~mesh.obj":
            return (1, name)
        if name.endswith("~mesh.obj"):
            return (2, name)
        return (3, name)

    return min(available, key=rank)


def _ct_grid(session, project_id: str, revision_id: str) -> dict:
    path = resolve_revision_path(session, project_id, revision_id)
    revision = session.get(ResourceRevision, revision_id)
    resource = session.get(Resource, revision.resource_id) if revision else None
    if resource is None or resource.project_id != project_id:
        raise ApiError(404, "RESOURCE_NOT_FOUND", "CT revision not found.")
    if resource.kind != "ct" or revision_scope(revision, path) != "FULL_FILE_SHA256" or not path.is_file():
        raise ApiError(422, "FLATTEN_OPTIONS_INVALID", "ct_revision_id must reference a verified single-file CT asset.")
    meta = revision.scientific_meta or {}
    inspection = meta.get("inspection") or {}
    shape = inspection.get("shape") or inspection.get("shape_zyx")
    geom = inspection.get("geometry") or meta.get("declared_geometry") or {}
    origin = geom.get("origin_xyz")
    spacing = geom.get("spacing_xyz")
    if not isinstance(shape, list) or len(shape) != 3 or any(type(v) is not int or v < 2 for v in shape):
        raise ApiError(422, "MESH_GEOMETRY_REQUIRED", "CT revision is missing valid 3D ZYX shape metadata.")
    if (
        not isinstance(spacing, list)
        or len(spacing) != 3
        or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in spacing)
    ):
        raise ApiError(422, "MESH_GEOMETRY_REQUIRED", "CT revision is missing valid positive XYZ spacing metadata.")
    if (
        not isinstance(origin, list)
        or len(origin) != 3
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in origin)
    ):
        raise ApiError(422, "MESH_GEOMETRY_REQUIRED", "CT revision is missing valid finite XYZ origin metadata.")
    return {"shape_zyx": shape, "origin_xyz": origin, "spacing_xyz": spacing}


def flatten_mesh_native(session, context, payload, *, idempotency_key: str | None = None) -> dict:
    """Queue a native C++ sprezzatura mesh-flattening job from an engine run or mesh asset."""
    from ..routers.engine import StartEngine

    run_id = payload.run_id
    mesh_revision_id = payload.mesh_revision_id
    if bool(run_id) == bool(mesh_revision_id):
        raise ApiError(
            422,
            "FLATTEN_SOURCE_INVALID",
            "Supply exactly one of run_id (native C++ engine run) or mesh_revision_id (registered .obj asset).",
        )
    if payload.flattening not in FLATTEN_MODES:
        raise ApiError(422, "FLATTEN_OPTIONS_INVALID", f"Unsupported flattening mode: {payload.flattening}")
    if not math.isfinite(payload.pitch_um) or payload.pitch_um <= 0:
        raise ApiError(422, "FLATTEN_OPTIONS_INVALID", "pitch_um must be a positive finite number.")
    frame = (payload.frame or "native/mesh").strip()
    if not frame:
        raise ApiError(422, "FLATTEN_OPTIONS_INVALID", "frame must not be blank.")
    if payload.offsets_um is not None:
        if not payload.offsets_um or len(payload.offsets_um) > 1024:
            raise ApiError(422, "FLATTEN_OPTIONS_INVALID", "offsets_um must contain 1 to 1024 finite values.")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in payload.offsets_um):
            raise ApiError(422, "FLATTEN_OPTIONS_INVALID", "offsets_um values must be finite numbers.")
        if not payload.ct_revision_id:
            raise ApiError(422, "FLATTEN_OPTIONS_INVALID", "offsets_um requires ct_revision_id.")

    inputs: dict[str, str] = {}
    if run_id is not None:
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise ApiError(422, "FLATTEN_SOURCE_INVALID", "run_id must be a 32-character native engine run ID.")
        owned = session.scalar(
            select(AuditEvent.object_id).where(
                AuditEvent.project_id == context.project.id,
                AuditEvent.action == "engine.submit",
                AuditEvent.object_type == "engine_run",
                AuditEvent.object_id == run_id,
            )
        )
        folder = engine_service.project_dir(context.project.id) / run_id
        if owned is None or not (folder / "current.json").is_file():
            raise ApiError(404, "ENGINE_NOT_FOUND", "Unknown native engine run.")
        try:
            state = engine_service.queue().status(folder)
        except QueueError as error:
            raise ApiError(409, "MESH_NOT_READY", str(error)) from error
        if state.get("status") not in {"SUCCEEDED", "PAUSED"}:
            raise ApiError(409, "MESH_NOT_READY", "Flattening requires a succeeded or paused native engine run.")
        product = choose_obj_product(state.get("products"), payload.product)
        inputs["mesh.obj"] = f"engine:{run_id}/{product}"
    else:
        if payload.product is not None:
            raise ApiError(422, "FLATTEN_SOURCE_INVALID", "product applies only when run_id is set.")
        mesh_path = resolve_revision_path(session, context.project.id, mesh_revision_id)
        mesh_rev = session.get(ResourceRevision, mesh_revision_id)
        mesh_res = session.get(Resource, mesh_rev.resource_id) if mesh_rev else None
        if (
            mesh_res is None
            or mesh_res.project_id != context.project.id
            or mesh_res.kind != "mesh"
            or revision_scope(mesh_rev, mesh_path) != "FULL_FILE_SHA256"
            or not mesh_path.is_file()
        ):
            raise ApiError(
                422, "FLATTEN_SOURCE_INVALID", "mesh_revision_id must reference a verified single-file mesh asset."
            )
        inputs["mesh.obj"] = mesh_revision_id

    surface: dict[str, object] = {
        "flattening": payload.flattening,
        "pitch_um": float(payload.pitch_um),
    }
    cfg = settings()
    if payload.flattening == "cuda-slim":
        if cfg.engine_cudss_sha256:
            surface["cudss"] = cfg.engine_cudss_sha256
        elif cfg.engine_surface_cuda_sha256:
            surface["surface_cuda"] = cfg.engine_surface_cuda_sha256
        else:
            raise ApiError(
                409,
                "FLATTEN_RUNTIME_UNAVAILABLE",
                "CUDA SLIM is not authorized on this C++ worker (configure cudss or surface_cuda).",
            )
    elif payload.flattening == "fibre-slim" and cfg.engine_surface_cuda_sha256:
        surface["surface_cuda"] = cfg.engine_surface_cuda_sha256

    grid = {"shape_zyx": [2, 2, 2], "origin_xyz": [0.0, 0.0, 0.0], "spacing_xyz": [1.0, 1.0, 1.0]}
    recipe: dict[str, object] = {
        "schema": "sprezzatura-native-v1",
        "frame": frame,
        "calibration": "mesh-flatten",
        "sheet_step": 1.0,
        "grid": grid,
        "mesh": "mesh.obj",
        "surface": surface,
    }
    if payload.ct_revision_id:
        inputs["ct.npy"] = payload.ct_revision_id
        recipe["ct"] = "ct.npy"
        recipe["grid"] = _ct_grid(session, context.project.id, payload.ct_revision_id)
        surface["offsets_um"] = [float(v) for v in (payload.offsets_um or [0.0])]

    start_payload = StartEngine(operation="run", recipe=recipe, inputs=inputs)
    return engine_service.start(start_payload, context, session, idempotency_key)
