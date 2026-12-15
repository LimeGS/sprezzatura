"""Durable, server-side execution planning.

A plan freezes the recipe, contract digest, resolved input revisions, effective
defaults, compiled argv (with a server-owned output placeholder) and the
preflight result.  Clients never submit filesystem paths that reach argv.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session
from studio_adapters.base import Capabilities, Issue
from studio_adapters.recipes import Recipe, get_recipe, recipe_payload, resolve_recipe_parameters, validate_recipe
from studio_adapters.registry import get_adapter
from studio_adapters.stages import FILE_OUTPUT_OPERATIONS
from studio_contracts.digests import digest

from ..audit import audit
from ..db import ensure_utc
from ..errors import ApiError
from ..models import Attempt, Plan, RecipeRevision, ResourceRevision, Run
from ..settings import Settings, settings
from ..storage import secure_join
from . import capabilities as capabilities_service
from .capabilities import build_capabilities
from .coverage import contains_roi, input_coverage
from .paths import run_output_path, workspace_root
from .resources import resolve_revision_path

OUTPUT_PLACEHOLDER = "$OUTPUT"
CONFIG_PLACEHOLDER = "$RUN_CONFIG"
THEN_FLATTEN_PLACEHOLDER = "$OUTPUT-flatten"
# A file-output producer (prepared ranges) writes one file inside its output directory.
OUTPUT_FILE_PREFIX = OUTPUT_PLACEHOLDER + "/"
FIELD_SURFACES_RECIPE = "prepared.field.surfaces"
OUTPUT_PARAMETERS = {"output"}
OUTPUT_POSITIONALS = {"output"}
PNG_SIDE_EXTENSIONS = {".png"}
REUSE_PATH_PARAMETERS = {"reuse_from", "reuse_from_sha256"}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def resolve_reuse_source(session: Session, project_id: str, run_id: str) -> dict:
    """Pin bounded metadata only; scientific product admission belongs to the CLI."""
    if not isinstance(run_id, str) or not run_id:
        raise ApiError(422, "REUSE_SOURCE_INVALID", "reuse_run_id must be a run ID")
    run = session.scalar(
        select(Run).where(Run.id == run_id).with_for_update().execution_options(populate_existing=True)
    )
    if run is None or run.project_id != project_id:
        raise ApiError(404, "RUN_NOT_FOUND", "reuse source run not found")
    attempt = session.scalar(
        select(Attempt).where(Attempt.run_id == run.id).order_by(Attempt.attempt_no.desc()).limit(1)
    )
    if (
        run.operation_id != "wf.run"
        or run.state not in {"COMPLETED", "FAILED", "PARTIAL", "BLOCKED", "STOPPED", "PAUSED"}
        or attempt is None
        or attempt.state != "EXITED"
    ):
        raise ApiError(409, "REUSE_SOURCE_UNAVAILABLE", "reuse requires an exited workflow attempt")
    try:
        workspace = secure_join(settings().data_root, f"workspaces/{run.id}", must_exist=True)
        output = Path(attempt.compiled["output_path"])
        output = secure_join(workspace, str(output.relative_to(workspace)), must_exist=True)
        path = secure_join(output, "RUN.json", must_exist=True)
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 1 << 20:
                raise ValueError("not bounded regular metadata")
            raw = stream.read((1 << 20) + 1)
        if len(raw) > 1 << 20:
            raise ValueError("metadata too large")
        saved = json.loads(raw)
        config = saved["config"]
        if (
            saved.get("schema") != "winding-field-run-v1"
            or saved.get("status") not in {"FAILED", "PAUSED", "COMPLETE", "PARTIAL", "BLOCKED"}
            or not saved.get("implementation_sha256")
            or saved.get("reuse")
            or not config.get("fibres")
            or not config.get("lasagna_input")
        ):
            raise ValueError("unsupported donor")
        if config.get("bounded_preparation"):
            seal = output / "PREPARED_ASSET.json"
            if (
                seal.is_symlink()
                or not seal.is_file()
                or seal.stat().st_size > 8 << 20
                or hashlib.sha256(seal.read_bytes()).hexdigest() != saved.get("prepared_asset_sha256")
            ):
                raise ValueError("prepared asset seal missing or changed")
        for stage, receipt in (("prepare", "PREPARED.json"), ("fibres", "FIBRES.json")):
            record = saved["stages"][stage]
            if (
                record.get("mode") == "reused"
                or record.get("receipt") != receipt
                or not re.fullmatch("[0-9a-f]{64}", record.get("sha256", ""))
            ):
                raise ValueError("incomplete donor")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ApiError):
        raise ApiError(409, "REUSE_SOURCE_UNAVAILABLE", "reuse source metadata is incomplete or unsafe") from None
    return {
        "run_id": run.id,
        "revision": run.revision,
        "attempt_id": attempt.id,
        "output": str(output),
        "run_sha256": hashlib.sha256(raw).hexdigest(),
    }


def resolve_inputs(session: Session, project_id: str, input_revisions: dict[str, str]) -> dict[str, dict]:
    from .stages import is_run_reference, resolve_run_reference

    resolved: dict[str, dict] = {}
    for parameter, revision_id in (input_revisions or {}).items():
        if not isinstance(parameter, str) or not isinstance(revision_id, str):
            raise ApiError(422, "INVALID_INPUT_MAP", "input revisions must map parameter names to revision ids")
        if is_run_reference(revision_id):
            reference = resolve_run_reference(session, project_id, revision_id)
            resolved[parameter] = {
                "revision_id": revision_id,
                "path": reference["path"],
                "kind": "run_output",
                "bytes": 0,
                "streaming_lasagna": False,
                "run_reference": reference,
            }
            continue
        path = resolve_revision_path(session, project_id, revision_id)
        revision = session.get(ResourceRevision, revision_id)
        if revision is None:
            raise ApiError(404, "REVISION_NOT_FOUND", "resource revision not found")
        resolved[parameter] = {
            "revision_id": revision_id,
            "path": str(path),
            "kind": (revision.scientific_meta or {}).get("resource_kind") if revision else None,
            "bytes": revision.bytes if revision else 0,
            "streaming_lasagna": bool(
                ((revision.scientific_meta or {}).get("inspection") or {}).get("streaming_lasagna")
            ),
        }
    return resolved


def automatic_reuse_source(session: Session, project_id: str, merged: dict, inputs: dict) -> dict | None:
    # Exact preparation settings are conservative; solver-only settings may change.
    variable = {"output", "until", "field_chunk", "sweeps", "maxiter", "rtol", "fibre_weight", "nonconvergence_policy"}
    expected = {k: v for k, v in merged.items() if k not in variable}
    # shortcut: search the latest 100 terminal runs; add indexed cache lookup if older hits become necessary.
    candidates = session.scalars(
        select(Run)
        .where(
            Run.project_id == project_id,
            Run.operation_id == "wf.run",
            Run.state.in_(["COMPLETED", "FAILED", "PARTIAL", "BLOCKED", "STOPPED", "PAUSED"]),
        )
        .order_by(Run.created_at.desc())
        .limit(100)
    )
    for run in candidates:
        if (run.request or {}).get("input_revisions") != inputs:
            continue
        saved = {k: v for k, v in (run.frozen_request or {}).items() if k not in variable}
        if saved != expected:
            continue
        try:
            return resolve_reuse_source(session, project_id, run.id)
        except ApiError:
            continue
    return None


def _input_metadata(session: Session, project_id: str, input_revisions: dict[str, str]) -> dict:
    meta: dict[str, Any] = {}
    for parameter, revision_id in (input_revisions or {}).items():
        revision = session.get(ResourceRevision, revision_id)
        if revision is None:
            continue
        geometry = (revision.scientific_meta or {}).get("inspection") or {}
        shape = (geometry.get("shape_zyx") or geometry.get("shape")) if isinstance(geometry, dict) else None
        meta[parameter] = {
            "kind": (revision.scientific_meta or {}).get("resource_kind"),
            "dtype": (geometry.get("dtype") if isinstance(geometry, dict) else None),
            "spacing_xyz_um": (
                geometry.get("spacing_zyx")[::-1]
                if isinstance(geometry, dict) and geometry.get("spacing_zyx")
                else None
            ),
            "shape_zyx": shape,
            "sha256": revision.content_sha256,
            "verification_scope": (revision.scientific_meta or {}).get("verification_scope"),
        }
        if parameter == "source":
            meta["ct"] = meta[parameter]
    return meta


def prepared_field_config(merged: dict, resolved: dict, metadata: dict) -> dict:
    field = metadata["field"]
    return {
        "schema": "winding-surfaces-v1",
        "field": {
            "kind": "npy",
            "path": resolved["field"]["path"],
            "sha256": field["sha256"],
        },
        "geometry": {
            "frame": "imported-field",
            "voxel_um": 1.0,
            "origin_xyz": [float(value) for value in merged["origin_xyz"]],
            "spacing_xyz": [float(value) for value in merged["spacing_xyz"]],
            "shape_zyx": [int(value) for value in field["shape_zyx"]],
            "sheet_step": 1.0,
            "calibration": "Imported NPY field; origin and spacing supplied at run setup.",
        },
        "levels": [float(value) for value in merged["levels"]],
    }


def write_prepared_config(plan: Plan, run: Run) -> Path:
    prepared = (plan.payload or {}).get("prepared_config")
    if not isinstance(prepared, dict):
        raise ApiError(409, "PREPARED_CONFIG_MISSING", "the plan has no field configuration")
    path = workspace_root(run.id) / "surface-run.json"
    path.write_text(json.dumps(prepared, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return path


def apply_then_flatten(merged: dict, parameters: dict, operation_id: str) -> None:
    """``prepared mesh --then-flatten DIR``: the client asks with ``then_flatten: true``.

    Studio assigns DIR next to the run output (the CLI refuses it inside the mesh
    output); ``--flatten-cli-config`` comes only from an uploaded resource
    (``input_revisions``), never from a client path.
    """
    if "flatten_cli_config" in parameters:
        raise ApiError(
            422,
            "SERVER_OWNED_PATH",
            "flatten_cli_config must reference an uploaded resource revision (input_revisions)",
            field_path="flatten_cli_config",
            operation_id=operation_id,
        )
    chain = parameters.get("then_flatten")
    if chain is not None and type(chain) is not bool:
        raise ApiError(
            422,
            "INVALID_PARAMETER",
            "then_flatten is true or false; Studio assigns the flattening directory",
            field_path="then_flatten",
            operation_id=operation_id,
        )
    if chain:
        if operation_id != "wf.prepared_mesh" or merged.get("parallel_levels"):
            raise ApiError(
                422,
                "THEN_FLATTEN_UNSUPPORTED",
                "then_flatten requires the mesh action without parallel_levels",
                field_path="then_flatten",
                operation_id=operation_id,
            )
        merged["then_flatten"] = THEN_FLATTEN_PLACEHOLDER
    else:
        merged.pop("then_flatten", None)
        if merged.get("flatten_cli_config"):
            raise ApiError(
                422,
                "THEN_FLATTEN_REQUIRED",
                "flatten_cli_config requires then_flatten",
                field_path="flatten_cli_config",
                operation_id=operation_id,
            )


def then_flatten_path(output: str | Path) -> str:
    """The chained export-sheets output: a sibling of the run's CLI output, in its workspace."""
    return f"{output}-flatten"


def _module_parameters(operation: str, parameters: dict, revisions: dict) -> dict | None:
    """Keep module paths in project revisions and select tools from the pinned image's PATH."""
    if operation == "wf.patch_continue":
        inputs = {"source_export", "mesh_bundle", "config"}
        if parameters.keys() - {"source_identity_sha256"}:
            raise ApiError(422, "SERVER_OWNED_PATH", "Select project revisions for patch continuation inputs.")
        if revisions.keys() != inputs:
            raise ApiError(422, "INPUT_REQUIRED", "Select source_export, mesh_bundle and config revisions only.")
        identity = parameters.get("source_identity_sha256")
        if not isinstance(identity, str) or not re.fullmatch("[0-9a-f]{64}", identity):
            raise ApiError(422, "INVALID_DIGEST", "Provide the lowercase SHA-256 of the original export identity.")
        return {"source_identity_sha256": identity}
    if operation == "wf.tifxyz_build":
        if parameters.keys() - {"backend"} or revisions:
            raise ApiError(422, "PARAMETER_NOT_ALLOWED", "Only the backend is selectable for the image build tools.")
        # Absolute compiler paths would be treated as host input mounts by the worker.
        if parameters.get("backend") == "cuda":
            return {"backend": "cuda", "compiler": "nvcc", "host_compiler": "g++"}
        return {**parameters, "compiler": "c++"}
    return None


def verify_module_bindings(operation: str, request: dict, resolved: dict, frozen: dict, output: str) -> None:
    """Recheck saved plans and queued jobs created before module admission was enforced."""
    expected = _module_parameters(operation, request.get("parameters") or {}, request.get("input_revisions") or {})
    if expected is None:
        return
    expected.update({name: item["path"] for name, item in resolved.items()})
    expected["output"] = output
    if frozen != expected:
        raise ApiError(409, "MODULE_BINDING_CHANGED", "The image tools or project input paths changed. Revalidate.")


def build_plan(
    session: Session,
    *,
    project_id: str,
    actor: str,
    recipe_id: str,
    parameters: dict,
    input_revisions: dict[str, str],
    config: Settings,
    correlation_id: str,
) -> Plan:
    recipe = get_recipe(recipe_id)
    adapter = get_adapter(recipe.operation_id)
    from .stages import (
        FORBIDDEN_PARAMETERS,
        OPERATION_FORBIDDEN_PARAMETERS,
        RUN_REFERENCES,
        check_reference_allowed,
        is_run_reference,
        resolve_run_reference,
    )

    module_parameters = _module_parameters(recipe.operation_id, parameters, input_revisions)
    blocked = FORBIDDEN_PARAMETERS | OPERATION_FORBIDDEN_PARAMETERS.get(recipe.operation_id, set())
    from studio_adapters.stages import SPIRAL_OPERATIONS

    protected = {"winding_tiles", "winding_model_path", "support_mask", "correction"}
    if recipe.operation_id in SPIRAL_OPERATIONS or recipe.operation_id == "wf.scroll_plan":
        protected.update(name for name, spec in adapter.contract["parameters"].items() if spec["value_kind"] == "path")
    if protected & set(parameters or {}):
        raise ApiError(
            422,
            "SERVER_OWNED_PATH",
            "Select an input revision or a completed producer instead of a file path.",
            field_path="parameters",
        )
    if forbidden := sorted(blocked & (set(parameters or {}) | set(input_revisions or {}))):
        raise ApiError(
            422,
            "PARAMETER_NOT_ALLOWED",
            f"{forbidden} cannot be set through Studio",
            field_path="parameters",
            operation_id=recipe.operation_id,
        )
    for name, value in (input_revisions or {}).items():
        if is_run_reference(value):
            check_reference_allowed(recipe.operation_id, name)
            resolve_run_reference(session, project_id, value, RUN_REFERENCES[recipe.operation_id][name])
    if any(name in RUN_REFERENCES.get(recipe.operation_id, {}) for name in parameters or {}):
        raise ApiError(422, "SERVER_OWNED_PATH", "select the producing run instead of a path", field_path="parameters")
    if any(name in parameters for name in OUTPUT_PARAMETERS | {"run", "field_run"} | REUSE_PATH_PARAMETERS) or any(
        name in input_revisions for name in REUSE_PATH_PARAMETERS | OUTPUT_PARAMETERS | {"reuse_run_id"}
    ):
        raise ApiError(
            422,
            "SERVER_OWNED_PATH",
            "workspace/output paths are assigned by Studio, not by the client",
            field_path="parameters",
        )
    from .prepared_assets import expand_request

    effective_parameters, effective_inputs = expand_request(session, project_id, parameters, input_revisions)
    merged: dict[str, Any] = {key: value for key, value in recipe.defaults.items() if value != "$required"}
    merged.update({key: value for key, value in (effective_parameters or {}).items() if value is not None})
    if module_parameters is not None:
        merged = module_parameters
    reuse_id = merged.pop("reuse_run_id", None)
    reuse = None
    if reuse_id is not None:
        if recipe.operation_id != "wf.run":
            raise ApiError(422, "REUSE_UNSUPPORTED", "stage reuse requires wf.run")
        reuse = resolve_reuse_source(session, project_id, reuse_id)
        merged.update(reuse_from=reuse["output"], reuse_from_sha256=reuse["run_sha256"])

    resolved = resolve_inputs(session, project_id, effective_inputs)
    mesh_source = mesh_config = None
    if recipe.id == "prepared.field.mesh":
        from .mesh_extraction import prepare

        if effective_inputs:
            raise ApiError(422, "MESH_SOURCE_REQUIRED", "Select a single field source, not arbitrary input paths.")
        mesh_source, mesh_config = prepare(session, project_id, effective_parameters)
        merged = {"config": CONFIG_PLACEHOLDER, "output": OUTPUT_PLACEHOLDER}
    if merged.get("engine") == "native" and recipe.operation_id.startswith("wf.prepared_"):
        from studio_adapters.native import bind_config

        if recipe.id != "prepared.build.npy" or "config" in merged:
            raise ApiError(
                422, "NATIVE_RECIPE", "Use the prepared NPY build with registered resources. Resume the original job."
            )
        try:
            mesh_config = bind_config(resolved)
        except (KeyError, OSError, ValueError, TypeError) as error:
            raise ApiError(422, "NATIVE_INPUT", f"Invalid prepared inputs: {error}") from error
        merged["config"] = CONFIG_PLACEHOLDER
    else:
        for parameter, item in resolved.items():
            merged[parameter] = item["path"]
    from studio_adapters.stages import FIELD_REFERENCES

    for name in sorted(FIELD_REFERENCES.get(recipe.operation_id, set())):
        item = resolved.get(name)
        if not item or "run_reference" not in item or (Path(item["path"]) / "FIELD.json").is_file():
            continue
        # The CLI reads the field run's FIELD.json receipt; a run stopped before its field has none.
        raise ApiError(
            422,
            "FIELD_PRIOR_INCOMPLETE" if name == "field_prior" else "FIELD_RUN_INCOMPLETE",
            f"{name} must be a run whose field stage completed (no FIELD.json in its output)",
            field_path=name,
            operation_id=recipe.operation_id,
        )
    if "then_flatten" in adapter.contract["parameters"]:
        apply_then_flatten(merged, effective_parameters or {}, recipe.operation_id)
    if reuse and (not merged.get("fibres") or not merged.get("lasagna_input")):
        raise ApiError(422, "REUSE_UNSUPPORTED", "reuse requires imported Lasagna and AFV stages")
    direct_pair = recipe.operation_id == "wf.run" and merged.get("fibres") and merged.get("lasagna_input") and not reuse
    if direct_pair:
        merged.update(bounded_preparation=True, stride=1)

    contract = adapter.contract
    required_paths = [
        name
        for name, spec in contract["parameters"].items()
        if spec.get("required") and spec.get("value_kind") == "path"
    ]
    for name in required_paths:
        if name in merged:
            continue
        if name in OUTPUT_PARAMETERS:
            merged[name] = OUTPUT_PLACEHOLDER
        else:
            raise ApiError(
                422,
                "INPUT_REQUIRED",
                f"{name} must reference an uploaded or registered resource revision",
                field_path=name,
                operation_id=recipe.operation_id,
            )
    for name, producers in RUN_REFERENCES.get(recipe.operation_id, {}).items():
        if contract["parameters"].get(name, {}).get("required") and name not in merged:
            raise ApiError(
                422,
                "INPUT_REQUIRED",
                f"{name} must reference a completed {' or '.join(producers)} run (run:<id>)",
                field_path=name,
                operation_id=recipe.operation_id,
            )
    if "output" in contract["parameters"]:
        merged.setdefault("output", OUTPUT_PLACEHOLDER)
        if name := FILE_OUTPUT_OPERATIONS.get(recipe.operation_id):
            merged["output"] = OUTPUT_FILE_PREFIX + name

    capabilities: Capabilities = build_capabilities(session)
    merged = resolve_recipe_parameters(recipe, merged, capabilities)
    input_metadata = _input_metadata(session, project_id, effective_inputs)
    preflight = validate_recipe(recipe, merged, capabilities, input_metadata)
    if direct_pair and (
        type(merged.get("field_spacing_um")) not in (int, float)
        or not math.isfinite(merged["field_spacing_um"])
        or merged["field_spacing_um"] <= 0
    ):
        preflight.errors.append(
            Issue(
                "FIELD_SPACING_REQUIRED",
                "Choose a positive field spacing in micrometres; AFV + Lasagna preparation runs automatically",
                "field_spacing_um",
            )
        )
    if preflight.ok and (issue := capabilities_service.run_runtime_issue(recipe.operation_id, merged, capabilities)):
        preflight.errors.append(issue)
    if any(item.get("streaming_lasagna") for item in resolved.values()):
        if not capabilities_service.vc_reader_ready(capabilities.python_executable):
            preflight.errors.append(
                Issue(
                    "VC_READER_REQUIRED",
                    "Streaming Lasagna requires a usable native vc_reader in the CLI runtime; install the pinned CLI ct extra.",
                    "lasagna_input",
                )
            )
        budget = merged.get("cache_gib", 2.0)
        if type(budget) not in (int, float) or not math.isfinite(budget) or budget < 0.25:
            preflight.errors.append(
                Issue(
                    "STREAM_CACHE_TOO_SMALL",
                    "vc_reader streaming requires at least 0.25 GiB cache; default is 2 GiB.",
                    "cache_gib",
                )
            )
        merged["cache"] = str(config.data_root / "cache" / "lasagna-stream")
        preflight.runtime_requirements = {**preflight.runtime_requirements, "stream_transport": "vc_reader.DiskCache"}
    coverage = None
    if recipe.operation_id == "wf.run" and any(merged.get(key) for key in ("lasagna_input", "fibres")):
        coverage = input_coverage(session, project_id, merged, effective_inputs)
        for issue in coverage["errors"]:
            preflight.errors.append(Issue(**issue))
        if coverage["status"] == "known":
            roi = merged.get("roi") or [n for size in coverage["shape_zyx"] for n in (0, size)]
            if not contains_roi(coverage["regions"], roi):
                preflight.errors.append(
                    Issue(
                        "ROI_OUTSIDE_COVERAGE",
                        "ROI must stay inside the shared custom-input coverage; select a covered region.",
                        "roi",
                    )
                )
            if "source" not in resolved:
                merged["source"] = coverage["ct_source"]
    if preflight.ok and direct_pair and merged.get("until") != "fibres":
        reuse = automatic_reuse_source(session, project_id, merged, effective_inputs)
        if reuse:
            merged.update(reuse_from=reuse["output"], reuse_from_sha256=reuse["run_sha256"])
    if recipe.id == FIELD_SURFACES_RECIPE and any(merged.get(key) is not None for key in ("roi", "roi_lo", "roi_hi")):
        preflight.errors.append(
            Issue(
                "FIELD_ROI_UNSUPPORTED",
                "Existing-field extraction uses the entire array; CT ROI cropping is not supported.",
                "roi",
            )
        )
    prepared_config = mesh_config
    if preflight.ok and recipe.id == FIELD_SURFACES_RECIPE and "field" in resolved:
        prepared_config = prepared_field_config(merged, resolved, input_metadata)
        merged["config"] = CONFIG_PLACEHOLDER
        # The frozen config carries the field and its levels; CLI 1.6+ also accepts them
        # as flags, so drop them from argv to keep one source of truth.
        for key in ("field", "levels", "origin_xyz", "spacing_xyz"):
            merged.pop(key, None)
    payload = {
        "recipe_id": recipe.id,
        "operation_id": recipe.operation_id,
        "parameters": parameters or {},
        "merged_parameters": merged,
        "input_revisions": dict(input_revisions or {}),
        "resolved_inputs": resolved,
        "contract_digest": adapter.contract and _contract_digest(adapter),
        "runtime_identity": get_adapter_identity(),
        "preflight": {
            "ok": preflight.ok,
            "errors": [issue.as_dict() for issue in preflight.errors],
            "warnings": [issue.as_dict() for issue in preflight.warnings],
            "runtime_requirements": preflight.runtime_requirements,
        },
        "workspace_policy": adapter.workspace_policy,
        "recipe": recipe_payload(recipe),
    }
    if prepared_config is not None:
        payload["prepared_config"] = prepared_config
    if mesh_source is not None:
        payload["mesh_source"] = mesh_source
    if reuse is not None:
        payload["reuse_source"] = reuse
    if coverage is not None:
        payload["coverage"] = coverage
    preflight_ok = preflight.ok
    if preflight_ok:
        try:
            compiled = adapter.compile(merged, "plan-preview")
            payload["preview"] = compiled.to_dict()
            payload["preview"]["argv"] = [
                str(run_output_path("<run-id>"))
                if item == OUTPUT_PLACEHOLDER
                else then_flatten_path(run_output_path("<run-id>"))
                if item == THEN_FLATTEN_PLACEHOLDER
                else str(run_output_path("<run-id>") / item[len(OUTPUT_FILE_PREFIX) :])
                if item.startswith(OUTPUT_FILE_PREFIX)
                else "<run-workspace>/surface-run.json"
                if item == CONFIG_PLACEHOLDER
                else item
                for item in compiled.argv
            ]
        except (ValueError, KeyError) as error:
            preflight_ok = False
            payload["preflight"]["errors"].append(
                {"code": "COMPILE_FAILED", "message": str(error), "field_path": None, "reason_details": {}}
            )
            payload["preflight"]["ok"] = False
            payload["preview"] = None
    else:
        payload["preview"] = None

    bounded_storage = None
    if recipe.operation_id == "wf.run" and merged.get("bounded_preparation"):
        from .prepared_assets import storage_bytes

        bounded_storage = storage_bytes(merged)
    reserve_gib = merged.get("reserve_gib")
    payload["reservation_estimate_bytes"] = int(float(reserve_gib) * (1 << 30)) if reserve_gib else None
    if recipe.operation_id == "wf.run" and merged.get("bounded_preparation"):
        import shutil

        from ..models import StorageReservation

        required = bounded_storage
        held = sum(session.scalars(select(StorageReservation.bytes).where(StorageReservation.state == "HELD")))
        free = shutil.disk_usage(config.data_root).free
        payload["reservation_estimate_bytes"] = required
        payload["storage"] = {
            "path": str(config.data_root),
            "free_bytes": free,
            "reserved_bytes": held,
            "required_bytes": required,
            "basis": "bounded products cap + cache cap + free-space reserve",
        }
        if required > max(0, free - held):
            preflight_ok = False
            payload["preflight"]["ok"] = False
            payload["preflight"]["errors"].append(
                {
                    "code": "INSUFFICIENT_STORAGE",
                    "message": "Bounded products, cache and reserve exceed available unreserved disk space",
                    "field_path": None,
                    "reason_details": payload["storage"],
                }
            )

    revision = _recipe_revision(session, project_id, recipe, merged, actor)
    plan = Plan(
        project_id=project_id,
        recipe_revision_id=revision.id,
        request_digest=request_digest(recipe.id, parameters, input_revisions),
        payload=payload,
        state="READY" if preflight_ok else "INVALID",
        expires_at=_utcnow() + timedelta(seconds=config.plan_ttl_seconds),
        created_by=actor,
    )
    session.add(plan)
    session.flush()
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="plan.create",
        object_type="plan",
        object_id=plan.id,
        detail={"recipe": recipe.id, "preflight_ok": preflight_ok},
        correlation_id=correlation_id,
    )
    return plan


def get_adapter_identity():
    from studio_contracts.snapshot import load_contract

    return load_contract().data.get("runtime_identity")


def _contract_digest(adapter) -> str:
    from studio_contracts.snapshot import load_contract

    return load_contract().digest


def request_digest(recipe_id: str, parameters: dict, input_revisions: dict) -> str:
    return digest({"recipe_id": recipe_id, "parameters": parameters or {}, "inputs": input_revisions or {}})


def _recipe_revision(session: Session, project_id: str, recipe: Recipe, merged: dict, actor: str) -> RecipeRevision:
    revision_digest = digest({"recipe": recipe.id, "parameters": merged})
    existing = session.scalar(
        select(RecipeRevision).where(
            RecipeRevision.project_id == project_id,
            RecipeRevision.recipe_id == recipe.id,
            RecipeRevision.digest == revision_digest,
        )
    )
    if existing is not None:
        return existing
    latest = session.scalar(
        select(RecipeRevision)
        .where(RecipeRevision.project_id == project_id, RecipeRevision.recipe_id == recipe.id)
        .order_by(RecipeRevision.revision.desc())
    )
    record = RecipeRevision(
        project_id=project_id,
        recipe_id=recipe.id,
        revision=(latest.revision + 1) if latest else 1,
        operation_id=recipe.operation_id,
        parameters=merged,
        digest=revision_digest,
        runtime_requirements=recipe.runtime_requirements,
        created_by=actor,
    )
    session.add(record)
    session.flush()
    return record


def plan_dict(session: Session, plan: Plan) -> dict:
    revision = session.get(RecipeRevision, plan.recipe_revision_id)
    payload = plan.payload or {}
    return {
        "id": plan.id,
        "project_id": plan.project_id,
        "state": plan.state,
        "recipe_id": payload.get("recipe_id"),
        "operation_id": payload.get("operation_id"),
        "recipe_revision_id": plan.recipe_revision_id,
        "recipe_revision": revision.revision if revision else None,
        "request_digest": plan.request_digest,
        "contract_digest": payload.get("contract_digest"),
        "input_revisions": payload.get("input_revisions"),
        "resolved_inputs": {
            name: {"revision_id": item["revision_id"], "kind": item.get("kind")}
            for name, item in (payload.get("resolved_inputs") or {}).items()
        },
        "preflight": payload.get("preflight"),
        "workspace_policy": payload.get("workspace_policy"),
        "preview": payload.get("preview"),
        "reservation_estimate_bytes": payload.get("reservation_estimate_bytes"),
        "expires_at": plan.expires_at.isoformat(),
        "created_by": plan.created_by,
        "created_at": plan.created_at.isoformat(),
    }


def require_ready_plan(session: Session, project_id: str, plan_id: str) -> Plan:
    plan = session.get(Plan, plan_id)
    if plan is None or plan.project_id != project_id:
        raise ApiError(404, "PLAN_NOT_FOUND", "plan not found")
    if plan.state != "READY":
        raise ApiError(
            409,
            "PLAN_NOT_READY",
            "the plan has blocking preflight errors",
            reason_details={"preflight": (plan.payload or {}).get("preflight")},
        )
    if ensure_utc(plan.expires_at) <= _utcnow():
        plan.state = "EXPIRED"
        raise ApiError(409, "PLAN_EXPIRED", "the plan expired; revalidate before starting a run")
    payload = plan.payload or {}
    from studio_contracts.snapshot import contract_version

    if (
        payload.get("contract_digest") != contract_version()
        or payload.get("runtime_identity") != get_adapter_identity()
    ):
        raise ApiError(409, "PLAN_CONTRACT_CHANGED", "The CLI contract changed. Submit a new plan.")
    from .prepared_assets import expand_request

    _, effective_inputs = expand_request(
        session, project_id, payload.get("parameters") or {}, payload.get("input_revisions") or {}
    )
    resolved = resolve_inputs(session, project_id, effective_inputs)
    if source := payload.get("mesh_source"):
        from .mesh_extraction import check_frozen

        check_frozen(session, project_id, source)
    merged = payload.get("merged_parameters") or {}
    verify_module_bindings(payload["operation_id"], payload, resolved, merged, OUTPUT_PLACEHOLDER)
    if issue := capabilities_service.run_runtime_issue(
        payload.get("operation_id"), merged, build_capabilities(session)
    ):
        raise ApiError(
            409,
            "PLAN_RUNTIME_CHANGED",
            "The required runtime is no longer ready; preflight again.",
            reason_details={"errors": [issue.as_dict()]},
        )
    if payload.get("operation_id") == "wf.run" and any(merged.get(key) for key in ("lasagna_input", "fibres")):
        coverage = input_coverage(session, project_id, merged, effective_inputs)
        roi = merged.get("roi") or [n for size in coverage.get("shape_zyx", []) for n in (0, size)]
        if coverage["status"] != "known" or not contains_roi(coverage["regions"], roi):
            raise ApiError(
                409, "PLAN_COVERAGE_CHANGED", "The plan no longer has verified input coverage; preflight again."
            )
    return plan


def frozen_request_for_run(plan: Plan, run: Run) -> dict:
    merged = dict((plan.payload or {}).get("merged_parameters") or {})
    output = str(run_output_path(run.id))
    config_path: Path | None = None
    for name, value in list(merged.items()):
        if value == OUTPUT_PLACEHOLDER:
            merged[name] = output
        elif value == THEN_FLATTEN_PLACEHOLDER:
            merged[name] = then_flatten_path(output)
        elif isinstance(value, str) and value.startswith(OUTPUT_FILE_PREFIX):
            merged[name] = str(Path(output) / value[len(OUTPUT_FILE_PREFIX) :])
        elif value == CONFIG_PLACEHOLDER:
            if config_path is None:
                config_path = write_prepared_config(plan, run)
            merged[name] = str(config_path)
    merged.pop("plan_id", None)
    if reuse := (plan.payload or {}).get("reuse_source"):
        merged["__reuse_source"] = reuse
    if source := (plan.payload or {}).get("mesh_source"):
        merged["__mesh_source"] = source
    if identity := (plan.payload or {}).get("runtime_identity"):
        merged["__runtime_identity"] = identity
    return merged
