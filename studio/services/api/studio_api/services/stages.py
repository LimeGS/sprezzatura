"""CLI commands that act on an existing run, and runs used as inputs of other runs.

Two shapes cover every frozen operation that has no stand-alone recipe:

* **Stage actions** run a CLI command on the run's own output directory as a new
  attempt of that run (the same route ``resume`` takes), e.g. ``wf mesh RUN`` or
  ``wf scroll tiles PLAN``.  Nothing is written outside the run's workspace.
* **Run references** let a recipe read the output of an earlier, terminal run of
  the same project (``input_revisions = {"plan": "run:<id>"}``).  The path is
  resolved server-side, so clients still never submit paths that reach argv.
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session
from studio_adapters.registry import get_adapter
from studio_adapters.stages import (
    FORBIDDEN_PARAMETERS,
    OPERATION_FORBIDDEN_PARAMETERS,
    RUN_REFERENCES,
    STAGE_OPERATIONS,
)

from ..errors import ApiError
from ..models import Attempt, Run
from ..settings import settings
from ..storage import secure_join

STAGE_HOST_STATES = {"COMPLETED", "PARTIAL", "FAILED", "BLOCKED", "STOPPED", "PAUSED"}
REFERENCE_STATES = {"COMPLETED", "PARTIAL"}

__all__ = ["FORBIDDEN_PARAMETERS", "OPERATION_FORBIDDEN_PARAMETERS", "RUN_REFERENCES", "STAGE_OPERATIONS"]

# Server-owned in a stage: Studio supplies the run directory; caches stay managed.
STAGE_SERVER_OWNED = {"run", "plan", "output", "cache", "local", *FORBIDDEN_PARAMETERS}

RUN_REFERENCE_PREFIX = "run:"


def stage_operations(operation_id: str) -> list[str]:
    return sorted(STAGE_OPERATIONS.get(operation_id, {}))


def stage_parameter_names(operation_id: str) -> list[str]:
    if operation_id == "wf.scroll_surface":
        # The plan, GPU assignment, internal shard, cache and executable are all server-owned.
        return []
    parameters = get_adapter(operation_id).contract["parameters"]
    # The positional that receives the host run's output is never client-supplied.
    positional = {stages[operation_id] for stages in STAGE_OPERATIONS.values() if operation_id in stages}
    return sorted(
        name
        for name, spec in parameters.items()
        if name not in STAGE_SERVER_OWNED | positional and spec.get("value_kind") != "path"
    )


def stage_parameter_schemas(host_operation_id: str) -> dict[str, dict]:
    """Per stage command, the JSON schema of every flag a client may set (UI form, API, MCP)."""
    from studio_adapters.base import _json_schema

    schemas: dict[str, dict] = {}
    for operation_id in stage_operations(host_operation_id):
        parameters = get_adapter(operation_id).contract["parameters"]
        schemas[operation_id] = {name: _json_schema(parameters[name]) for name in stage_parameter_names(operation_id)}
    return schemas


def stage_request(run: Run, payload: dict, output: Path) -> dict:
    """Validate a stage action payload and return the frozen stage record."""
    if not isinstance(payload, dict):
        raise ApiError(422, "INVALID_STAGE", "stage payload must be an object")
    stages = STAGE_OPERATIONS.get(run.operation_id, {})
    operation_id = payload.get("operation_id")
    if operation_id not in stages:
        raise ApiError(
            422,
            "STAGE_UNSUPPORTED",
            f"{run.operation_id} runs accept stages {sorted(stages)}",
            field_path="payload.operation_id",
            operation_id=run.operation_id,
        )
    parameters = payload.get("parameters") or {}
    if not isinstance(parameters, dict):
        raise ApiError(422, "INVALID_STAGE", "stage parameters must be an object", field_path="payload.parameters")
    allowed = set(stage_parameter_names(operation_id))
    if unknown := sorted(set(parameters) - allowed):
        raise ApiError(
            422,
            "STAGE_PARAMETER_NOT_ALLOWED",
            f"{operation_id} stage accepts {sorted(allowed)}; not {unknown}",
            field_path="payload.parameters",
            operation_id=operation_id,
        )
    from studio_adapters.generic import validate_parameters

    adapter = get_adapter(operation_id)
    request = {**{k: v for k, v in parameters.items() if v is not None}, stages[operation_id]: str(output)}
    checked = validate_parameters(adapter, request)
    if not checked.ok:
        raise ApiError(
            422,
            "INVALID_STAGE",
            "; ".join(issue.message for issue in checked.errors),
            operation_id=operation_id,
        )
    return {"operation_id": operation_id, "parameters": request}


def is_run_reference(value: object) -> bool:
    return isinstance(value, str) and value.startswith(RUN_REFERENCE_PREFIX)


def check_reference_allowed(operation_id: str, parameter: str) -> None:
    if parameter not in RUN_REFERENCES.get(operation_id, {}):
        raise ApiError(
            422,
            "RUN_REFERENCE_UNSUPPORTED",
            f"{parameter} of {operation_id} cannot read another run's output",
            field_path=parameter,
            operation_id=operation_id,
        )


def resolve_run_reference(
    session: Session, project_id: str, value: str, producers: tuple[str, ...] | None = None
) -> dict:
    """``run:<id>[/relative]`` -> that run's verified output path."""
    body = value[len(RUN_REFERENCE_PREFIX) :]
    run_id, _, relative = body.partition("/")
    run = session.get(Run, run_id) if run_id else None
    if run is None or run.project_id != project_id:
        raise ApiError(404, "RUN_NOT_FOUND", "referenced run not found")
    if producers is not None and run.operation_id not in producers:
        raise ApiError(
            422,
            "RUN_REFERENCE_KIND",
            f"expected a run of {list(producers)}, got {run.operation_id}",
            reason_details={"run_id": run.id, "operation_id": run.operation_id},
        )
    attempt = session.scalar(
        select(Attempt).where(Attempt.run_id == run.id).order_by(Attempt.attempt_no.desc()).limit(1)
    )
    if run.state not in REFERENCE_STATES or attempt is None or attempt.state != "EXITED":
        raise ApiError(409, "RUN_REFERENCE_UNAVAILABLE", "the referenced run must have completed")
    try:
        workspace = secure_join(settings().data_root, f"workspaces/{run.id}", must_exist=True)
        output = Path((attempt.compiled or {}).get("output_path") or workspace / "cli-output")
        output = secure_join(workspace, str(output.relative_to(workspace)), must_exist=True)
        from studio_adapters.stages import FILE_OUTPUT_OPERATIONS

        if not relative and run.operation_id in FILE_OUTPUT_OPERATIONS:
            relative = FILE_OUTPUT_OPERATIONS[run.operation_id]
        target = secure_join(output, relative, must_exist=True) if relative else output
    except (OSError, ValueError, ApiError):
        raise ApiError(409, "RUN_REFERENCE_UNAVAILABLE", "the referenced run output is missing or unsafe") from None
    # A subpath may name one regular file (a manifest such as counted.lasagna.json).
    if target.is_symlink() or not (target.is_dir() or (relative and target.is_file())):
        raise ApiError(409, "RUN_REFERENCE_UNAVAILABLE", "the referenced run output is not a directory or file")
    if run.operation_id == "wf.scroll_render_ct" and not relative:
        # `scroll site` reads a directory of render outputs; one run is one level.
        target = output.parent
    return {"run_id": run.id, "revision": run.revision, "attempt_id": attempt.id, "path": str(target)}


def reference_consumers(session: Session, run: Run) -> list[str]:
    """Queued or active runs that read this run's output through a run reference."""
    from .runs import ACTIVE_RUN_STATES

    prefix = RUN_REFERENCE_PREFIX + run.id
    consumers = session.scalars(
        select(Run).where(
            Run.project_id == run.project_id,
            Run.state.in_(ACTIVE_RUN_STATES | {"QUEUED", "RECONCILIATION_REQUIRED"}),
        )
    )
    found = []
    for consumer in consumers:
        inputs = (consumer.request or {}).get("input_revisions") or {}
        if any(isinstance(v, str) and (v == prefix or v.startswith(prefix + "/")) for v in inputs.values()):
            found.append(consumer.id)
    return found
