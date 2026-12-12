"""Runtime capability resolution for preflight and dispatch.

Every runtime fact (CLI interpreter, torch/CUDA, vc_reader, GPUs, Lasagna) is
probed by the science service inside the pinned CLI image.  The API host has no
CLI runtime and runs no probe itself.
"""

from __future__ import annotations

import os
import re

from sqlalchemy import select
from sqlalchemy.orm import Session
from studio_adapters.base import Capabilities, Issue
from studio_adapters.field_rules import requires_cuda_slim
from studio_adapters.registry import get_adapter

from ..errors import ApiError
from ..models import RuntimeProfile
from ..settings import settings
from . import science


def runtime() -> dict:
    """The CLI image's runtime probe; an unreachable service reads as no runtime."""
    try:
        return science.call("probe.runtime")
    except (ApiError, OSError, ValueError):
        return {}


def cuda_slim_sha256() -> str | None:
    """The GPU solver's sources as reported after a successful solve in the science image."""
    proof = runtime().get("cuda_slim")
    if not isinstance(proof, dict) or (proof.get("backend"), proof.get("recipe"), proof.get("precision")) != (
        "cuda-resident",
        "cuda-resident-fp64-v1",
        "float64",
    ):
        return None
    sha = proof.get("source_sha256")
    return sha if isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha) else None


def flattening_runtime(operation_id: str, parameters: dict) -> tuple[Issue | None, str | None]:
    if operation_id == "wf.prepared_mesh" and parameters.get("then_flatten") and parameters.get("flatten_cli_config"):
        try:
            parameters = science.call("probe.flatten_settings", path=parameters["flatten_cli_config"])
            choices = get_adapter("wf.export_sheets").contract["parameters"]
            if not isinstance(parameters, dict) or any(
                key not in {"flattening_method", "flattening_solver", "scope", "stages"}
                or value not in choices[key]["choices"]
                for key, value in parameters.items()
            ):
                raise ValueError("Invalid flattening settings")
        except (ApiError, OSError, ValueError):
            return Issue("FLATTEN_CONFIG_UNAVAILABLE", "Cannot inspect the chained export settings."), None
        operation_id = "wf.export_sheets"
    if (
        operation_id in {"wf.constant_sheet_flatten", "wf.surface_atlas", "wf.surface_probe"}
        or operation_id == "wf.surface_export"
        and parameters.get("app_run")
        or operation_id == "wf.export_sheets"
        and parameters.get("stages") != "ct"
        and (
            parameters.get("flattening_solver") in {"slim", "lscm-slim"}
            or (parameters.get("scope") or parameters.get("stages") == "uv")
            and not parameters.get("flattening_solver")
            or parameters.get("flattening_method") == "patches"
        )
    ):
        return Issue(
            "FLATTEN_BACKEND_UNSUPPORTED",
            "This historical flattening route requires Flatboi. Choose the native CUDA SLIM sheet route or explicit LSCM.",
        ), None
    if requires_cuda_slim(operation_id, parameters):
        if key := cuda_slim_sha256():
            return None, key
        return Issue(
            "FLATTEN_RUNTIME_UNAVAILABLE", "Native SLIM requires a working CUDA FP64 and cuDSS solver in the CLI image."
        ), None
    return None, None


def flattening_runtime_issue(operation_id: str, parameters: dict) -> Issue | None:
    return flattening_runtime(operation_id, parameters)[0]


def _torch_state(value: dict | None = None) -> tuple[str, bool, bool] | None:
    torch = (value if value is not None else runtime()).get("torch")
    return (str(torch[0]), torch[1] is True, torch[2] is True) if isinstance(torch, list) and len(torch) == 3 else None


def _lasagna_runtime_error(lasagna_python: str | None) -> str | None:
    try:
        return science.call("probe.lasagna", lasagna_python=lasagna_python)
    except (ApiError, OSError, ValueError) as error:
        return f"Cannot check Lasagna runtime: {getattr(error, 'message', error)}"


def science_identity_issue() -> Issue | None:
    from .plans import get_adapter_identity

    if identity := get_adapter_identity():
        probe = runtime()
        if probe.get("runtime_identity") != identity or probe.get("image") != identity["image"]:
            return Issue("SCIENCE_RUNTIME_MISMATCH", "The science service needs the current CLI image and contract.")
    return None


def run_runtime_issue(operation_id: str, parameters: dict, capabilities: Capabilities) -> Issue | None:
    if issue := science_identity_issue() or flattening_runtime_issue(operation_id, parameters):
        return issue
    return lasagna_runtime_issue(operation_id, parameters)


def lasagna_runtime_issue(operation_id: str, parameters: dict) -> Issue | None:
    from studio_adapters.field_rules import winding_surface

    if operation_id != "wf.run" or parameters.get("lasagna_input") or winding_surface(parameters):
        return None
    if not parameters.get("fibres") and parameters.get("prediction", "classical") == "classical":
        return None
    error = _lasagna_runtime_error(parameters.get("lasagna_python"))
    if error:
        return Issue(
            "LASAGNA_RUNTIME_UNAVAILABLE",
            f"Lasagna inference runtime is unavailable: {error} Select imported Lasagna or configure the isolated Lasagna runtime in the CLI image.",
            "lasagna_python",
        )
    return None


def vc_reader_ready(python: str | None = None) -> bool:
    """Streaming Lasagna transport in the CLI image (``python`` is kept for callers)."""
    return runtime().get("vc_reader") is True


def accelerators_from(
    gpus: list[str],
    torch_state: tuple[str, bool, bool] | None,
    *,
    system: str,
    machine: str,
) -> dict:
    if gpus:
        runtime = "torch state unknown"
        if torch_state:
            runtime = f"torch {torch_state[0]}, CUDA {'enabled' if torch_state[1] else 'disabled'}"
        cuda = {
            "available": bool(torch_state and torch_state[1]),
            "qualified": False,
            "devices": gpus,
            "reason": f"{len(gpus)}× {' + '.join(dict.fromkeys(gpus))} on {machine}/{system}; {runtime}",
        }
    else:
        cuda = {
            "available": bool(torch_state and torch_state[1]),
            "qualified": False,
            "devices": [],
            "reason": (
                "CUDA tensor operation succeeded in the CLI runtime; GPU names unavailable"
                if torch_state and torch_state[1]
                else f"no NVIDIA device on the API host ({machine}/{system})"
            ),
        }
    mps = bool(torch_state and torch_state[2])
    return {
        "cpu": {
            "available": True,
            "qualified": False,
            "note": f"CPU path on {machine}/{system}; timing qualification pending.",
        },
        "cuda": cuda,
        "mps": {
            "available": mps,
            "qualified": False,
            "reason": (
                "MPS tensor operation succeeded in the CLI runtime"
                if mps
                else f"MPS is not usable in the CLI runtime on {machine}/{system}"
            ),
        },
    }


def host_accelerators() -> dict:
    value = runtime()
    return accelerators_from(
        value.get("gpus") or [],
        _torch_state(value),
        system=value.get("system") or "CLI image unavailable",
        machine=value.get("machine") or "unknown",
    )


def build_capabilities(session: Session, *, include_unqualified: bool = True) -> Capabilities:
    profiles = {
        profile.name: {
            "id": profile.id,
            "kind": profile.kind,
            "platform": profile.platform,
            "python_executable": profile.python_executable,
            "cli_executable": profile.cli_executable,
            "cuda": profile.cuda,
            "status": profile.status,
            "capabilities": profile.capabilities,
        }
        for profile in session.scalars(select(RuntimeProfile).order_by(RuntimeProfile.name))
        if include_unqualified or profile.status in {"QUALIFIED", "AVAILABLE"}
    }
    value = runtime()
    torch_state = _torch_state(value)
    return Capabilities(
        python_executable=value.get("python_executable"),
        cli_executable=value.get("cli_executable"),
        cuda_available=bool(torch_state and torch_state[1]),
        mps_available=bool(torch_state and torch_state[2]),
        runtime_profiles=profiles,
        managed_roots=[str(path) for path in settings().managed_root_paths],
        native_tools=value.get("native_tools") or {},
        online=os.environ.get("STUDIO_OFFLINE", "0") != "1",
    )
