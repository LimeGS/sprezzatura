"""Runtime capability resolution for preflight and dispatch.

Every runtime fact (CLI interpreter, torch/CUDA, vc_reader, GPUs, Lasagna) is
probed by the science service inside the pinned CLI image.  The API host has no
CLI runtime and runs no probe itself.
"""

from __future__ import annotations

import os

from sqlalchemy import select
from sqlalchemy.orm import Session
from studio_adapters.base import Capabilities, Issue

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


def flatboi_app_run() -> str | None:
    """Flatboi launcher path inside the CLI image, as probed there; None when absent."""
    return runtime().get("flatboi")


def _torch_state(value: dict | None = None) -> tuple[str, bool, bool] | None:
    torch = (value if value is not None else runtime()).get("torch")
    return (str(torch[0]), torch[1] is True, torch[2] is True) if isinstance(torch, list) and len(torch) == 3 else None


def _lasagna_runtime_error(lasagna_python: str | None) -> str | None:
    try:
        return science.call("probe.lasagna", lasagna_python=lasagna_python)
    except (ApiError, OSError, ValueError) as error:
        return f"Cannot check Lasagna runtime: {getattr(error, 'message', error)}"


def run_runtime_issue(operation_id: str, parameters: dict, capabilities: Capabilities) -> Issue | None:
    if operation_id != "wf.run" or parameters.get("lasagna_input"):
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
