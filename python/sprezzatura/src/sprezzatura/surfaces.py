"""Verified solver publications, level meshes, spiral corrections and sheet products."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from . import EngineError, GlobalField, PreparedRun
from .science import PathLike, Receipt


def _target(run: PreparedRun | GlobalField, output: PathLike) -> Path:
    if not isinstance(run, (PreparedRun, GlobalField)):
        raise TypeError("expected a prepared run or a global field")
    workspace = Path(run.workspace).resolve()
    target = Path(output).expanduser()
    resolved = target.resolve()
    if (
        target.is_symlink()
        or resolved.is_relative_to(workspace)
        or workspace.is_relative_to(resolved)
    ):
        raise ValueError("mesh output must be separate from the solver workspace")
    return resolved


def _verified(run: PreparedRun | GlobalField) -> Receipt:
    if isinstance(run, GlobalField):
        field = run.verify()
        return {
            "field": {
                "kind": "chunks",
                "path": str(Path(run.workspace) / "field/CHECKPOINT.json"),
                "sha256": field["checkpoint_sha256"],
                "support_policy": "observed",
            },
            "geometry": field["geometry"],
        }

    receipt = run.execute("verify")
    if not receipt["converged"] or not receipt["verification"]["global_converged"]:
        raise ValueError("mesh extraction requires a converged field")
    return {key: receipt[key] for key in ("field", "geometry")}


def extract(
    run: PreparedRun | GlobalField,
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
    if stop is not None and not callable(stop):
        raise TypeError("stop must be callable")
    resolved = _target(run, output)

    try:
        from winding_field.surface_workflow import run_surfaces
    except ImportError as exc:
        raise EngineError(
            "install the matching scientific core and CLI distributions"
        ) from exc

    # The scientific workflow validates the recipe, hashes the field and mask,
    # and binds the resolved inputs and levels to the mesh directory's RUN.json.
    recipe = {
        "schema": "winding-surfaces-v1",
        **_verified(run),
        "levels": levels,
    }
    with TemporaryDirectory() as temporary:
        request = Path(temporary) / "surface.json"
        request.write_text(json.dumps(recipe, allow_nan=False), encoding="utf-8")
        return run_surfaces(request, resolved, resume=resume, render=render, stop=stop)


@dataclass(frozen=True, kw_only=True)
class Spiral:
    """World-space axis and handedness shared by correction and extraction."""

    umbilicus: tuple[tuple[float, float, float], ...]
    h: Literal[-1, 1]
    sheet_step: float | None = None

    def _request(self, run: PreparedRun | GlobalField) -> Receipt:
        values = dict(_verified(run), umbilicus=self.umbilicus, h=self.h)
        if self.sheet_step is not None:
            values["sheet_step"] = self.sheet_step
        return values

    def correct(
        self,
        run: PreparedRun | GlobalField,
        output: PathLike,
        *,
        fibres: PathLike,
        geometry: PathLike | None = None,
        family: Literal["H", "V", "HV", "all"] = "H",
        settings: dict[str, Any] | None = None,
    ) -> Receipt:
        """Publish a separate AFV correction. The solver's field stays unchanged."""
        from winding_field.correction_workflow import correct_field

        if family not in ("H", "V", "HV", "all"):
            raise ValueError("invalid fibre family")
        target = _target(run, output)
        return correct_field(
            self._request(run),
            target,
            fibres=(
                str(fibres),
                str(geometry) if geometry is not None else None,
                family,
            ),
            settings=settings,
        )

    def extract(
        self,
        run: PreparedRun | GlobalField,
        output: PathLike,
        *,
        turns: tuple[int, int],
        correction: PathLike | None = None,
        resume: bool = False,
        workers: int = 1,
        phase: float = 0.5,
        nth: int = 6400,
        min_area_mm2: float = 1.0,
        smoothing_um: float = 1000.0,
    ) -> Receipt:
        """Write cylindrical grids for an inclusive turn interval."""
        from winding_field.correction_workflow import load_correction
        from winding_field.spiral_grid import extract_spiral

        target = _target(run, output)
        request = dict(
            self._request(run),
            phase=phase,
            nth=nth,
            min_area_mm2=min_area_mm2,
            smoothing_um=smoothing_um,
        )
        sidecar = None if correction is None else load_correction(correction, request)
        return extract_spiral(
            request, turns, target, workers=workers, resume=resume, correction=sidecar
        )


@dataclass(kw_only=True)
class _SheetRequest:
    """Resolved mesh-only request consumed directly by both sheet dispatchers."""

    mesh_bundle: str
    output: str
    source: str | None
    level: int
    voxel_um: float | None
    resume: bool
    stages: Literal["all", "uv", "ct"]
    scope: Literal["sheet", "patches"]
    resolved_flattening: Receipt
    surface_time_limit: float | None
    extra_surface_seconds: float | None
    levels: None = None
    resolved_field: None = None
    export_tifxyz: bool = True
    flattening_solver: str | None = None


def export_sheets(
    mesh: PathLike,
    output: PathLike,
    *,
    source: PathLike | None = None,
    level: int = 0,
    voxel_um: float | None = None,
    solver: Literal["native", "lscm"] = "native",
    scope: Literal["sheet", "patches"] = "sheet",
    stages: Literal["all", "uv", "ct"] = "all",
    resume: bool = False,
    pitch_um: float | None = None,
    cache: PathLike | None = None,
    settings: dict[str, Any] | None = None,
    surface_time_limit: float | None = None,
    extra_surface_seconds: float | None = None,
) -> Receipt:
    """Flatten an indexed mesh and write CT products with the installed exporters.

    Native selects resident CUDA SLIM. LSCM requires explicit selection and can
    split UV generation from CT rendering. Keep the same output and options for
    both stages. All settings go through the same validators as export-sheets.
    """
    if solver not in ("native", "lscm") or scope not in ("sheet", "patches"):
        raise ValueError("unknown sheet solver or scope")
    if type(resume) is not bool or stages not in ("all", "uv", "ct"):
        raise ValueError("invalid sheet resume or stage")
    if (
        type(level) is not int
        or level < 0
        or (
            voxel_um is not None
            and (type(voxel_um) not in (int, float) or not 0 < voxel_um < float("inf"))
        )
    ):
        raise ValueError("invalid CT level or voxel size")
    if stages != "uv" and not source:
        raise ValueError("a CT source is required for rendering")
    if pitch_um is not None and (
        type(pitch_um) not in (float, int) or not 0 < pitch_um < float("inf")
    ):
        raise ValueError("pitch_um must be finite and positive")
    if solver == "native":
        if stages != "all" or scope != "sheet":
            raise ValueError("native SLIM uses a complete sheet export")
        from winding_field.flattening import native_export as exporter
        from winding_field.flattening.flatboi import selected_backend

        if selected_backend() != "cuda":
            raise ValueError("the native SDK route requires WINDING_SLIM_BACKEND=cuda")
    else:
        if surface_time_limit is not None or extra_surface_seconds is not None:
            raise ValueError("surface time controls apply only to native SLIM")
        from winding_field.flattening import matrix_pipeline as exporter
    options = dict(settings or {})
    if "pitch_um" in options or "cache_dir" in options:
        raise ValueError("use pitch_um and cache as dedicated arguments")
    if pitch_um is not None:
        options["pitch_um"] = pitch_um
    if cache is not None:
        options["cache_dir"] = str(Path(cache).expanduser().absolute())
    if solver == "lscm" and "output_frame" not in options:
        from winding_field.surface_mesh import MeshReader

        with MeshReader(Path(mesh).expanduser().resolve()) as reader:
            metadata = reader.metadata
            options["output_frame"] = {
                "id": metadata["frame"],
                "origin_xyz_um": metadata["origin_xyz"],
                "voxel_um": metadata["voxel_um"],
            }
    request = _SheetRequest(
        mesh_bundle=str(mesh),
        output=str(output),
        source=str(source) if source is not None else None,
        level=level,
        voxel_um=voxel_um,
        resume=resume,
        stages=stages,
        scope=scope,
        resolved_flattening=options,
        surface_time_limit=surface_time_limit,
        extra_surface_seconds=extra_surface_seconds,
        flattening_solver="lscm" if solver == "lscm" else None,
    )
    return exporter.export_existing(request)
