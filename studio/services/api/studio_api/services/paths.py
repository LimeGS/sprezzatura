"""Stable managed namespaces and workspace layout."""

from __future__ import annotations

import re
from pathlib import Path

from studio_adapters.module_receipts import MODULE_OPERATIONS

from ..settings import settings


def data_root() -> Path:
    return settings().data_root


def managed_root(name: str) -> Path:
    path = data_root() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def workspace_root(run_id: str) -> Path:
    path = managed_root("workspaces") / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_directories(run_id: str) -> dict[str, Path]:
    root = workspace_root(run_id)
    paths = {
        "root": root,
        "adapter": root / "adapter",
        "cli_output": root / "cli-output",
        "logs": root / "logs",
    }
    for key in ("adapter", "logs"):
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths


def run_output_path(run_id: str) -> Path:
    return workspace_root(run_id) / "cli-output"


def mesh_output_path(run, output: str | None = None, *, read_only: bool = False) -> Path:
    """Resolve mesh and dedicated module retry results inside their assigned workspace."""
    from ..errors import ApiError
    from ..storage import secure_join

    if run.operation_id in MODULE_OPERATIONS:
        target = output if output is not None else (run.frozen_request or {}).get("output")
        name = Path(target).name if isinstance(target, str) else ""
        # allocate_retry_workspace assigns disjoint suffixes 2 through 1000.
        if not re.fullmatch(r"cli-output(?:-(?:[2-9]|[1-9][0-9]{1,2}|1000))?", name):
            raise ApiError(409, "MODULE_OUTPUT_INVALID", "Invalid module attempt directory.")
        assigned = secure_join(data_root(), f"workspaces/{run.id}/{name}")
        if target != str(assigned):
            raise ApiError(409, "MODULE_OUTPUT_INVALID", "Module output is outside its assigned workspace.")
        return assigned
    root = data_root() / "workspaces" / run.id if read_only else workspace_root(run.id)
    if not (run.frozen_request or {}).get("__mesh_source"):
        return root / "cli-output"
    chosen = Path(output or run.frozen_request["output"])
    try:
        return secure_join(root, str(chosen.relative_to(root)))
    except ValueError:
        raise ApiError(409, "MESH_OUTPUT_INVALID", "Mesh output is outside its assigned workspace.") from None


def published_root(project_id: str) -> Path:
    path = managed_root("published") / project_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_root() -> Path:
    return managed_root("cache")


def scratch_root() -> Path:
    return managed_root("scratch")


def upload_root(project_id: str) -> Path:
    path = scratch_root() / "uploads" / project_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def managed_data_root(project_id: str) -> Path:
    path = managed_root("managed-data") / project_id
    path.mkdir(parents=True, exist_ok=True)
    return path
