"""Extract explicit isosurfaces from a verified native prepared generation."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from . import EngineError, PreparedRun


def extract(
    run: PreparedRun,
    output: str | Path,
    *,
    levels: list[float] | tuple[float, ...],
    resume: bool = False,
    render: bool = False,
    stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Verify the current field and pass its immutable products to the mesh workflow.

    Levels are raw field values. Resume applies only to the separate mesh
    directory. A render requests CPU views, without assessing physical validity.
    """
    if not isinstance(run, PreparedRun):
        raise TypeError("expected a prepared run")
    if stop is not None and not callable(stop):
        raise TypeError("stop must be callable")
    workspace = Path(run.workspace).resolve()
    target = Path(output)
    resolved = target.resolve()
    if (
        target.is_symlink()
        or resolved.is_relative_to(workspace)
        or workspace.is_relative_to(resolved)
    ):
        raise ValueError("mesh output must be separate from the solver workspace")

    try:
        from winding_field.surface_workflow import run_surfaces
    except ImportError as exc:
        raise EngineError(
            "install the matching scientific core and CLI distributions"
        ) from exc

    receipt = run.execute("verify")
    if not receipt["converged"] or not receipt["verification"]["global_converged"]:
        raise ValueError("mesh extraction requires a converged field")

    # The scientific workflow validates the recipe, hashes the field and mask,
    # and binds the resolved inputs and levels to the mesh directory's RUN.json.
    recipe = {
        "schema": "winding-surfaces-v1",
        "field": receipt["field"],
        "geometry": receipt["geometry"],
        "levels": levels,
    }
    with TemporaryDirectory() as temporary:
        request = Path(temporary) / "surface.json"
        request.write_text(json.dumps(recipe, allow_nan=False), encoding="utf-8")
        return run_surfaces(request, resolved, resume=resume, render=render, stop=stop)
