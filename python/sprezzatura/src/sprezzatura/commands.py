"""Typed wrappers of every native workflow command. Generated; do not edit.

Regenerate with `python3 python/sprezzatura/generate_commands.py` after a change to
apps/native/catalogue.json. Each function runs the command in process through
:func:`sprezzatura.workflow.run`; see that module for configuration mappings,
cancellation and exit codes.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, Literal

from .workflow import Result, _wfrows
from .workflow import run as _run


def micrometre_mesh(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura micrometre-mesh`: Scale mesh positions, the physical frame and umbilicus to micrometres.
    Configuration: micrometre-mesh-v1.
    Guide: docs/ref/native-orientation.md.

    config: --config. Mesh conversion recipe JSON. Required.
    output: --output. New mesh directory. Required.
    """
    return _run(
        "micrometre-mesh",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def mesh_ct_chunks(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura mesh-ct-chunks`: List sorted CT chunk indices for triangle bounds.
    Configuration: mesh-ct-chunks-v1.
    Guide: docs/ref/native-orientation.md.

    config: --config. CT coverage recipe JSON. Required.
    output: --output. New chunk list directory. Required.
    """
    return _run(
        "mesh-ct-chunks",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def choose_human_seed(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura choose-human-seed`: Select an interior human seed and write its exclusion mask.
    Configuration: choose-human-seed-v1.
    Guide: docs/ref/native-orientation.md.

    config: --config. Seed selection recipe JSON. Required.
    output: --output. New seed directory. Required.
    """
    return _run(
        "choose-human-seed",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def save_cuts(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura save-cuts`: Record chart cuts from face ownership.
    Configuration: save-cuts-v1.
    Guide: docs/ref/native-orientation.md.

    config: --config. Chart ownership recipe JSON. Required.
    output: --output. New cuts directory. Required.
    """
    return _run(
        "save-cuts",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def materialize_predictions(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura materialize-predictions`: Assemble supported probability tiles in V,H order.
    Configuration: materialize-predictions-v1.
    Guide: docs/ref/native-orientation.md.

    config: --config. Prediction tiles recipe JSON. Required.
    output: --output. New prediction directory. Required.
    """
    return _run(
        "materialize-predictions",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def mesh_store(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura mesh-store`: Join keyed mesh tiles and publish a verified triangle store.
    Configuration: mesh-store-v1.
    Guide: docs/ref/native-orientation.md.

    config: --config. Mesh tiles recipe JSON. Required.
    output: --output. New mesh store directory. Required.
    """
    return _run(
        "mesh-store",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def stream_triangles(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura stream-triangles`: Export ordered XYZ batches from a verified mesh store.
    Configuration: stream-triangles-v1.
    Guide: docs/ref/native-orientation.md.

    config: --config. Triangle batch recipe JSON. Required.
    output: --output. New batch directory. Required.
    """
    return _run(
        "stream-triangles",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def build_ranges(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura build-ranges`: Index supported extrema of field chunks.
    Configuration: build-ranges-v1.
    Guide: docs/ref/native-orientation.md.

    config: --config. Field index recipe JSON. Required.
    output: --output. New index directory. Required.
    """
    return _run(
        "build-ranges",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def query_ranges(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura query-ranges`: Verify a field index and return the bounds of chunks intersecting a crop.
    Configuration: query-ranges-v1.
    Guide: docs/ref/native-orientation.md.

    config: --config. Indexed crop recipe JSON. Required.
    output: --output. New query directory. Required.
    """
    return _run(
        "query-ranges",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def remote_list(
    *,
    correlation: str | None = None,
    check: bool = True,
) -> Result:
    """`sprezzatura remote list`: List authenticated Studio MCP tools and their input schemas (WF_CURL).
    Guide: docs/ref/workflow-sdk.md.

    correlation: --correlation. X-Correlation-ID for this request.
    """
    return _run(
        "remote list",
        correlation=correlation,
        check=check,
    )


def remote_call(
    *,
    tool: str,
    arguments: str | Mapping[str, Any] | None = None,
    file: str | os.PathLike[str] | None = None,
    correlation: str | None = None,
    check: bool = True,
) -> Result:
    """`sprezzatura remote call`: Call one Studio MCP tool using SPREZZATURA_STUDIO_URL and the configured identity.
    Guide: docs/ref/workflow-sdk.md.

    tool: --tool. Tool name from remote list. Required.
    arguments: --arguments. MCP arguments as a JSON object. Omit for an empty object.
    file: --file. Read arguments from this JSON file instead of --arguments.
    correlation: --correlation. X-Correlation-ID for this request.
    """
    return _run(
        "remote call",
        tool=tool,
        arguments=arguments,
        file=file,
        correlation=correlation,
        check=check,
    )


def orient_grid(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura orient-grid`: Reorder a surface grid and its column ranges for display.
    Configuration: grid-orientation-v1.
    Guide: docs/ref/native-orientation.md.

    config: --config. Grid orientation recipe JSON. Required.
    output: --output. New grid directory. Required.
    """
    return _run(
        "orient-grid",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def classify_predicates(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura classify-predicates`: Classify CPU geometry predicates and retain unresolved rows.
    Configuration: predicates-v1.
    Guide: docs/ref/native-predicates.md.

    config: --config. Predicate batch recipe JSON. Required.
    output: --output. New result directory. Required.
    """
    return _run(
        "classify-predicates",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def assemble_patches(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura assemble-patches`: Register chart seams and place the welded UV coordinates.
    Configuration: patch-assembly-v1.
    Guide: docs/guides/surfaces/native-patches.md.

    config: --config. Patch assembly recipe JSON. Required.
    output: --output. New chart directory. Required.
    """
    return _run(
        "assemble-patches",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def scroll_site(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura scroll site`: Publish a viewer site from a directory of rendered levels.
    Configuration: scroll-site-v1.
    Guide: docs/ref/native-orientation.md.

    config: --config. Scroll site recipe JSON. Required.
    output: --output. New site directory. Required.
    """
    return _run(
        "scroll site",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def consensus(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura consensus`: Evaluate sparse consensus residuals and energy at a supplied field.
    Configuration: consensus-v1.
    Guide: docs/ref/consensus.md.

    config: --config. Consensus recipe JSON. Required.
    output: --output. New result directory. Required.
    """
    return _run(
        "consensus",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def doctor(
    *,
    check: bool = True,
) -> Result:
    """`sprezzatura doctor`: Report engine identity.
    Guide: docs/ref/diagnostics.md.
    """
    return _run(
        "doctor",
        check=check,
    )


def plan(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    source: str | os.PathLike[str] | None = None,
    voxel_um: float | None = None,
    frame: str | None = None,
    sheet_step: float | None = None,
    calibration: str | None = None,
    threshold: float | None = None,
    level: float | None = None,
    pitch_um: float | None = None,
    flattening: str | None = None,
    fibres: str | os.PathLike[str] | None = None,
    fibres_geometry: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    preconditioner: str | None = None,
    dtype: str | None = None,
    method: str | None = None,
    mode: str | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
    workers: int | None = None,
    chunk: int | None = None,
    halo: int | None = None,
    block_size: int | None = None,
    coarse_factor: int | None = None,
    reserve_bytes: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura plan`: Plan a recipe without running it.
    Configuration: sprezzatura-native-v1.
    Guide: docs/tutorials/native-workflow.md.

    config: --config. Configuration JSON (sprezzatura-native-v1 recipe).
    source: --source. Rank-3 ZYX CT array; inline recipe instead of --config.
    voxel_um: --voxel-um. Isotropic voxel size in micrometres (inline recipe).
    frame: --frame. Frame name (inline recipe).
    sheet_step: --sheet-step. Sheet step (inline recipe).
    calibration: --calibration. Calibration text (inline recipe).
    threshold: --threshold. CT threshold (inline recipe).
    level: --level. Surface level (inline recipe).
    pitch_um: --pitch-um. Surface pitch in micrometres (inline recipe, needs --level).
    flattening: --flattening. Surface flattening route (inline recipe, needs --level).
    fibres: --fibres. AFV fibre file (inline recipe).
    fibres_geometry: --fibres-geometry. Fibre geometry JSON (inline recipe, needs --fibres).
    device: --device. Solver device (inline recipe).
    preconditioner: --preconditioner. Solver preconditioner (inline recipe).
    dtype: --dtype. Solver precision (inline recipe).
    method: --method. Solver method (inline recipe).
    mode: --mode. Solver mode session|resident (inline recipe).
    rtol: --rtol. Solver relative tolerance (inline recipe).
    maxiter: --maxiter. Solver iteration limit (inline recipe).
    workers: --workers. Solver workers (inline recipe).
    chunk: --chunk. Solver chunk (inline recipe).
    halo: --halo. Solver halo (inline recipe).
    block_size: --block-size. Schwarz block size (inline recipe).
    coarse_factor: --coarse-factor. Coarse factor (inline recipe).
    reserve_bytes: --reserve-bytes. Reserved bytes (inline recipe).
    """
    return _run(
        "plan",
        config=config,
        source=source,
        voxel_um=voxel_um,
        frame=frame,
        sheet_step=sheet_step,
        calibration=calibration,
        threshold=threshold,
        level=level,
        pitch_um=pitch_um,
        flattening=flattening,
        fibres=fibres,
        fibres_geometry=fibres_geometry,
        device=device,
        preconditioner=preconditioner,
        dtype=dtype,
        method=method,
        mode=mode,
        rtol=rtol,
        maxiter=maxiter,
        workers=workers,
        chunk=chunk,
        halo=halo,
        block_size=block_size,
        coarse_factor=coarse_factor,
        reserve_bytes=reserve_bytes,
        check=check,
        config_dir=config_dir,
    )


def run(
    *,
    output: str | os.PathLike[str],
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    source: str | os.PathLike[str] | None = None,
    voxel_um: float | None = None,
    frame: str | None = None,
    sheet_step: float | None = None,
    calibration: str | None = None,
    threshold: float | None = None,
    level: float | None = None,
    pitch_um: float | None = None,
    flattening: str | None = None,
    fibres: str | os.PathLike[str] | None = None,
    fibres_geometry: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    preconditioner: str | None = None,
    dtype: str | None = None,
    method: str | None = None,
    mode: str | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
    workers: int | None = None,
    chunk: int | None = None,
    halo: int | None = None,
    block_size: int | None = None,
    coarse_factor: int | None = None,
    reserve_bytes: int | None = None,
    until: Literal["prepare", "field", "mesh", "flatten", "render"] | None = None,
    iterations: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura run`: Run a recipe up to a stage.
    Configuration: sprezzatura-native-v1.
    Guide: docs/tutorials/native-workflow.md.

    config: --config. Configuration JSON (sprezzatura-native-v1 recipe).
    source: --source. Rank-3 ZYX CT array; inline recipe instead of --config.
    voxel_um: --voxel-um. Isotropic voxel size in micrometres (inline recipe).
    frame: --frame. Frame name (inline recipe).
    sheet_step: --sheet-step. Sheet step (inline recipe).
    calibration: --calibration. Calibration text (inline recipe).
    threshold: --threshold. CT threshold (inline recipe).
    level: --level. Surface level (inline recipe).
    pitch_um: --pitch-um. Surface pitch in micrometres (inline recipe, needs --level).
    flattening: --flattening. Surface flattening route (inline recipe, needs --level).
    fibres: --fibres. AFV fibre file (inline recipe).
    fibres_geometry: --fibres-geometry. Fibre geometry JSON (inline recipe, needs --fibres).
    device: --device. Solver device (inline recipe).
    preconditioner: --preconditioner. Solver preconditioner (inline recipe).
    dtype: --dtype. Solver precision (inline recipe).
    method: --method. Solver method (inline recipe).
    mode: --mode. Solver mode session|resident (inline recipe).
    rtol: --rtol. Solver relative tolerance (inline recipe).
    maxiter: --maxiter. Solver iteration limit (inline recipe).
    workers: --workers. Solver workers (inline recipe).
    chunk: --chunk. Solver chunk (inline recipe).
    halo: --halo. Solver halo (inline recipe).
    block_size: --block-size. Schwarz block size (inline recipe).
    coarse_factor: --coarse-factor. Coarse factor (inline recipe).
    reserve_bytes: --reserve-bytes. Reserved bytes (inline recipe).
    output: --output. New output directory. Required.
    until: --until. Last stage.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "run",
        config=config,
        source=source,
        voxel_um=voxel_um,
        frame=frame,
        sheet_step=sheet_step,
        calibration=calibration,
        threshold=threshold,
        level=level,
        pitch_um=pitch_um,
        flattening=flattening,
        fibres=fibres,
        fibres_geometry=fibres_geometry,
        device=device,
        preconditioner=preconditioner,
        dtype=dtype,
        method=method,
        mode=mode,
        rtol=rtol,
        maxiter=maxiter,
        workers=workers,
        chunk=chunk,
        halo=halo,
        block_size=block_size,
        coarse_factor=coarse_factor,
        reserve_bytes=reserve_bytes,
        output=output,
        until=until,
        iterations=iterations,
        check=check,
        config_dir=config_dir,
    )


def prepare(
    *,
    output: str | os.PathLike[str],
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    source: str | os.PathLike[str] | None = None,
    voxel_um: float | None = None,
    frame: str | None = None,
    sheet_step: float | None = None,
    calibration: str | None = None,
    threshold: float | None = None,
    level: float | None = None,
    pitch_um: float | None = None,
    flattening: str | None = None,
    fibres: str | os.PathLike[str] | None = None,
    fibres_geometry: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    preconditioner: str | None = None,
    dtype: str | None = None,
    method: str | None = None,
    mode: str | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
    workers: int | None = None,
    chunk: int | None = None,
    halo: int | None = None,
    block_size: int | None = None,
    coarse_factor: int | None = None,
    reserve_bytes: int | None = None,
    iterations: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura prepare`: Run a recipe up to prepare.
    Configuration: sprezzatura-native-v1.
    Guide: docs/tutorials/native-workflow.md.

    config: --config. Configuration JSON (sprezzatura-native-v1 recipe).
    source: --source. Rank-3 ZYX CT array; inline recipe instead of --config.
    voxel_um: --voxel-um. Isotropic voxel size in micrometres (inline recipe).
    frame: --frame. Frame name (inline recipe).
    sheet_step: --sheet-step. Sheet step (inline recipe).
    calibration: --calibration. Calibration text (inline recipe).
    threshold: --threshold. CT threshold (inline recipe).
    level: --level. Surface level (inline recipe).
    pitch_um: --pitch-um. Surface pitch in micrometres (inline recipe, needs --level).
    flattening: --flattening. Surface flattening route (inline recipe, needs --level).
    fibres: --fibres. AFV fibre file (inline recipe).
    fibres_geometry: --fibres-geometry. Fibre geometry JSON (inline recipe, needs --fibres).
    device: --device. Solver device (inline recipe).
    preconditioner: --preconditioner. Solver preconditioner (inline recipe).
    dtype: --dtype. Solver precision (inline recipe).
    method: --method. Solver method (inline recipe).
    mode: --mode. Solver mode session|resident (inline recipe).
    rtol: --rtol. Solver relative tolerance (inline recipe).
    maxiter: --maxiter. Solver iteration limit (inline recipe).
    workers: --workers. Solver workers (inline recipe).
    chunk: --chunk. Solver chunk (inline recipe).
    halo: --halo. Solver halo (inline recipe).
    block_size: --block-size. Schwarz block size (inline recipe).
    coarse_factor: --coarse-factor. Coarse factor (inline recipe).
    reserve_bytes: --reserve-bytes. Reserved bytes (inline recipe).
    output: --output. New output directory. Required.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "prepare",
        config=config,
        source=source,
        voxel_um=voxel_um,
        frame=frame,
        sheet_step=sheet_step,
        calibration=calibration,
        threshold=threshold,
        level=level,
        pitch_um=pitch_um,
        flattening=flattening,
        fibres=fibres,
        fibres_geometry=fibres_geometry,
        device=device,
        preconditioner=preconditioner,
        dtype=dtype,
        method=method,
        mode=mode,
        rtol=rtol,
        maxiter=maxiter,
        workers=workers,
        chunk=chunk,
        halo=halo,
        block_size=block_size,
        coarse_factor=coarse_factor,
        reserve_bytes=reserve_bytes,
        output=output,
        iterations=iterations,
        check=check,
        config_dir=config_dir,
    )


def field(
    *,
    output: str | os.PathLike[str],
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    source: str | os.PathLike[str] | None = None,
    voxel_um: float | None = None,
    frame: str | None = None,
    sheet_step: float | None = None,
    calibration: str | None = None,
    threshold: float | None = None,
    level: float | None = None,
    pitch_um: float | None = None,
    flattening: str | None = None,
    fibres: str | os.PathLike[str] | None = None,
    fibres_geometry: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    preconditioner: str | None = None,
    dtype: str | None = None,
    method: str | None = None,
    mode: str | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
    workers: int | None = None,
    chunk: int | None = None,
    halo: int | None = None,
    block_size: int | None = None,
    coarse_factor: int | None = None,
    reserve_bytes: int | None = None,
    iterations: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura field`: Run a recipe up to field.
    Configuration: sprezzatura-native-v1.
    Guide: docs/tutorials/native-workflow.md.

    config: --config. Configuration JSON (sprezzatura-native-v1 recipe).
    source: --source. Rank-3 ZYX CT array; inline recipe instead of --config.
    voxel_um: --voxel-um. Isotropic voxel size in micrometres (inline recipe).
    frame: --frame. Frame name (inline recipe).
    sheet_step: --sheet-step. Sheet step (inline recipe).
    calibration: --calibration. Calibration text (inline recipe).
    threshold: --threshold. CT threshold (inline recipe).
    level: --level. Surface level (inline recipe).
    pitch_um: --pitch-um. Surface pitch in micrometres (inline recipe, needs --level).
    flattening: --flattening. Surface flattening route (inline recipe, needs --level).
    fibres: --fibres. AFV fibre file (inline recipe).
    fibres_geometry: --fibres-geometry. Fibre geometry JSON (inline recipe, needs --fibres).
    device: --device. Solver device (inline recipe).
    preconditioner: --preconditioner. Solver preconditioner (inline recipe).
    dtype: --dtype. Solver precision (inline recipe).
    method: --method. Solver method (inline recipe).
    mode: --mode. Solver mode session|resident (inline recipe).
    rtol: --rtol. Solver relative tolerance (inline recipe).
    maxiter: --maxiter. Solver iteration limit (inline recipe).
    workers: --workers. Solver workers (inline recipe).
    chunk: --chunk. Solver chunk (inline recipe).
    halo: --halo. Solver halo (inline recipe).
    block_size: --block-size. Schwarz block size (inline recipe).
    coarse_factor: --coarse-factor. Coarse factor (inline recipe).
    reserve_bytes: --reserve-bytes. Reserved bytes (inline recipe).
    output: --output. New output directory. Required.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "field",
        config=config,
        source=source,
        voxel_um=voxel_um,
        frame=frame,
        sheet_step=sheet_step,
        calibration=calibration,
        threshold=threshold,
        level=level,
        pitch_um=pitch_um,
        flattening=flattening,
        fibres=fibres,
        fibres_geometry=fibres_geometry,
        device=device,
        preconditioner=preconditioner,
        dtype=dtype,
        method=method,
        mode=mode,
        rtol=rtol,
        maxiter=maxiter,
        workers=workers,
        chunk=chunk,
        halo=halo,
        block_size=block_size,
        coarse_factor=coarse_factor,
        reserve_bytes=reserve_bytes,
        output=output,
        iterations=iterations,
        check=check,
        config_dir=config_dir,
    )


def mesh(
    *,
    output: str | os.PathLike[str],
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    source: str | os.PathLike[str] | None = None,
    voxel_um: float | None = None,
    frame: str | None = None,
    sheet_step: float | None = None,
    calibration: str | None = None,
    threshold: float | None = None,
    level: float | None = None,
    pitch_um: float | None = None,
    flattening: str | None = None,
    fibres: str | os.PathLike[str] | None = None,
    fibres_geometry: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    preconditioner: str | None = None,
    dtype: str | None = None,
    method: str | None = None,
    mode: str | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
    workers: int | None = None,
    chunk: int | None = None,
    halo: int | None = None,
    block_size: int | None = None,
    coarse_factor: int | None = None,
    reserve_bytes: int | None = None,
    iterations: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura mesh`: Run a recipe up to mesh.
    Configuration: sprezzatura-native-v1.
    Guide: docs/tutorials/native-workflow.md.

    config: --config. Configuration JSON (sprezzatura-native-v1 recipe).
    source: --source. Rank-3 ZYX CT array; inline recipe instead of --config.
    voxel_um: --voxel-um. Isotropic voxel size in micrometres (inline recipe).
    frame: --frame. Frame name (inline recipe).
    sheet_step: --sheet-step. Sheet step (inline recipe).
    calibration: --calibration. Calibration text (inline recipe).
    threshold: --threshold. CT threshold (inline recipe).
    level: --level. Surface level (inline recipe).
    pitch_um: --pitch-um. Surface pitch in micrometres (inline recipe, needs --level).
    flattening: --flattening. Surface flattening route (inline recipe, needs --level).
    fibres: --fibres. AFV fibre file (inline recipe).
    fibres_geometry: --fibres-geometry. Fibre geometry JSON (inline recipe, needs --fibres).
    device: --device. Solver device (inline recipe).
    preconditioner: --preconditioner. Solver preconditioner (inline recipe).
    dtype: --dtype. Solver precision (inline recipe).
    method: --method. Solver method (inline recipe).
    mode: --mode. Solver mode session|resident (inline recipe).
    rtol: --rtol. Solver relative tolerance (inline recipe).
    maxiter: --maxiter. Solver iteration limit (inline recipe).
    workers: --workers. Solver workers (inline recipe).
    chunk: --chunk. Solver chunk (inline recipe).
    halo: --halo. Solver halo (inline recipe).
    block_size: --block-size. Schwarz block size (inline recipe).
    coarse_factor: --coarse-factor. Coarse factor (inline recipe).
    reserve_bytes: --reserve-bytes. Reserved bytes (inline recipe).
    output: --output. New output directory. Required.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "mesh",
        config=config,
        source=source,
        voxel_um=voxel_um,
        frame=frame,
        sheet_step=sheet_step,
        calibration=calibration,
        threshold=threshold,
        level=level,
        pitch_um=pitch_um,
        flattening=flattening,
        fibres=fibres,
        fibres_geometry=fibres_geometry,
        device=device,
        preconditioner=preconditioner,
        dtype=dtype,
        method=method,
        mode=mode,
        rtol=rtol,
        maxiter=maxiter,
        workers=workers,
        chunk=chunk,
        halo=halo,
        block_size=block_size,
        coarse_factor=coarse_factor,
        reserve_bytes=reserve_bytes,
        output=output,
        iterations=iterations,
        check=check,
        config_dir=config_dir,
    )


def flatten(
    *,
    output: str | os.PathLike[str],
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    source: str | os.PathLike[str] | None = None,
    voxel_um: float | None = None,
    frame: str | None = None,
    sheet_step: float | None = None,
    calibration: str | None = None,
    threshold: float | None = None,
    level: float | None = None,
    pitch_um: float | None = None,
    flattening: str | None = None,
    fibres: str | os.PathLike[str] | None = None,
    fibres_geometry: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    preconditioner: str | None = None,
    dtype: str | None = None,
    method: str | None = None,
    mode: str | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
    workers: int | None = None,
    chunk: int | None = None,
    halo: int | None = None,
    block_size: int | None = None,
    coarse_factor: int | None = None,
    reserve_bytes: int | None = None,
    iterations: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura flatten`: Run a recipe up to flatten.
    Configuration: sprezzatura-native-v1.
    Guide: docs/tutorials/native-workflow.md.

    config: --config. Configuration JSON (sprezzatura-native-v1 recipe).
    source: --source. Rank-3 ZYX CT array; inline recipe instead of --config.
    voxel_um: --voxel-um. Isotropic voxel size in micrometres (inline recipe).
    frame: --frame. Frame name (inline recipe).
    sheet_step: --sheet-step. Sheet step (inline recipe).
    calibration: --calibration. Calibration text (inline recipe).
    threshold: --threshold. CT threshold (inline recipe).
    level: --level. Surface level (inline recipe).
    pitch_um: --pitch-um. Surface pitch in micrometres (inline recipe, needs --level).
    flattening: --flattening. Surface flattening route (inline recipe, needs --level).
    fibres: --fibres. AFV fibre file (inline recipe).
    fibres_geometry: --fibres-geometry. Fibre geometry JSON (inline recipe, needs --fibres).
    device: --device. Solver device (inline recipe).
    preconditioner: --preconditioner. Solver preconditioner (inline recipe).
    dtype: --dtype. Solver precision (inline recipe).
    method: --method. Solver method (inline recipe).
    mode: --mode. Solver mode session|resident (inline recipe).
    rtol: --rtol. Solver relative tolerance (inline recipe).
    maxiter: --maxiter. Solver iteration limit (inline recipe).
    workers: --workers. Solver workers (inline recipe).
    chunk: --chunk. Solver chunk (inline recipe).
    halo: --halo. Solver halo (inline recipe).
    block_size: --block-size. Schwarz block size (inline recipe).
    coarse_factor: --coarse-factor. Coarse factor (inline recipe).
    reserve_bytes: --reserve-bytes. Reserved bytes (inline recipe).
    output: --output. New output directory. Required.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "flatten",
        config=config,
        source=source,
        voxel_um=voxel_um,
        frame=frame,
        sheet_step=sheet_step,
        calibration=calibration,
        threshold=threshold,
        level=level,
        pitch_um=pitch_um,
        flattening=flattening,
        fibres=fibres,
        fibres_geometry=fibres_geometry,
        device=device,
        preconditioner=preconditioner,
        dtype=dtype,
        method=method,
        mode=mode,
        rtol=rtol,
        maxiter=maxiter,
        workers=workers,
        chunk=chunk,
        halo=halo,
        block_size=block_size,
        coarse_factor=coarse_factor,
        reserve_bytes=reserve_bytes,
        output=output,
        iterations=iterations,
        check=check,
        config_dir=config_dir,
    )


def render(
    *,
    output: str | os.PathLike[str],
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    source: str | os.PathLike[str] | None = None,
    voxel_um: float | None = None,
    frame: str | None = None,
    sheet_step: float | None = None,
    calibration: str | None = None,
    threshold: float | None = None,
    level: float | None = None,
    pitch_um: float | None = None,
    flattening: str | None = None,
    fibres: str | os.PathLike[str] | None = None,
    fibres_geometry: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    preconditioner: str | None = None,
    dtype: str | None = None,
    method: str | None = None,
    mode: str | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
    workers: int | None = None,
    chunk: int | None = None,
    halo: int | None = None,
    block_size: int | None = None,
    coarse_factor: int | None = None,
    reserve_bytes: int | None = None,
    iterations: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura render`: Run a recipe up to render.
    Configuration: sprezzatura-native-v1.
    Guide: docs/tutorials/native-workflow.md.

    config: --config. Configuration JSON (sprezzatura-native-v1 recipe).
    source: --source. Rank-3 ZYX CT array; inline recipe instead of --config.
    voxel_um: --voxel-um. Isotropic voxel size in micrometres (inline recipe).
    frame: --frame. Frame name (inline recipe).
    sheet_step: --sheet-step. Sheet step (inline recipe).
    calibration: --calibration. Calibration text (inline recipe).
    threshold: --threshold. CT threshold (inline recipe).
    level: --level. Surface level (inline recipe).
    pitch_um: --pitch-um. Surface pitch in micrometres (inline recipe, needs --level).
    flattening: --flattening. Surface flattening route (inline recipe, needs --level).
    fibres: --fibres. AFV fibre file (inline recipe).
    fibres_geometry: --fibres-geometry. Fibre geometry JSON (inline recipe, needs --fibres).
    device: --device. Solver device (inline recipe).
    preconditioner: --preconditioner. Solver preconditioner (inline recipe).
    dtype: --dtype. Solver precision (inline recipe).
    method: --method. Solver method (inline recipe).
    mode: --mode. Solver mode session|resident (inline recipe).
    rtol: --rtol. Solver relative tolerance (inline recipe).
    maxiter: --maxiter. Solver iteration limit (inline recipe).
    workers: --workers. Solver workers (inline recipe).
    chunk: --chunk. Solver chunk (inline recipe).
    halo: --halo. Solver halo (inline recipe).
    block_size: --block-size. Schwarz block size (inline recipe).
    coarse_factor: --coarse-factor. Coarse factor (inline recipe).
    reserve_bytes: --reserve-bytes. Reserved bytes (inline recipe).
    output: --output. New output directory. Required.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "render",
        config=config,
        source=source,
        voxel_um=voxel_um,
        frame=frame,
        sheet_step=sheet_step,
        calibration=calibration,
        threshold=threshold,
        level=level,
        pitch_um=pitch_um,
        flattening=flattening,
        fibres=fibres,
        fibres_geometry=fibres_geometry,
        device=device,
        preconditioner=preconditioner,
        dtype=dtype,
        method=method,
        mode=mode,
        rtol=rtol,
        maxiter=maxiter,
        workers=workers,
        chunk=chunk,
        halo=halo,
        block_size=block_size,
        coarse_factor=coarse_factor,
        reserve_bytes=reserve_bytes,
        output=output,
        iterations=iterations,
        check=check,
        config_dir=config_dir,
    )


def export_sheets(
    *,
    output: str | os.PathLike[str],
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    source: str | os.PathLike[str] | None = None,
    voxel_um: float | None = None,
    frame: str | None = None,
    sheet_step: float | None = None,
    calibration: str | None = None,
    threshold: float | None = None,
    level: float | None = None,
    pitch_um: float | None = None,
    flattening: str | None = None,
    fibres: str | os.PathLike[str] | None = None,
    fibres_geometry: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    preconditioner: str | None = None,
    dtype: str | None = None,
    method: str | None = None,
    mode: str | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
    workers: int | None = None,
    chunk: int | None = None,
    halo: int | None = None,
    block_size: int | None = None,
    coarse_factor: int | None = None,
    reserve_bytes: int | None = None,
    iterations: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura export-sheets`: Run a recipe up to export-sheets.
    Configuration: sprezzatura-native-v1.
    Guide: docs/tutorials/native-workflow.md.

    config: --config. Configuration JSON (sprezzatura-native-v1 recipe).
    source: --source. Rank-3 ZYX CT array; inline recipe instead of --config.
    voxel_um: --voxel-um. Isotropic voxel size in micrometres (inline recipe).
    frame: --frame. Frame name (inline recipe).
    sheet_step: --sheet-step. Sheet step (inline recipe).
    calibration: --calibration. Calibration text (inline recipe).
    threshold: --threshold. CT threshold (inline recipe).
    level: --level. Surface level (inline recipe).
    pitch_um: --pitch-um. Surface pitch in micrometres (inline recipe, needs --level).
    flattening: --flattening. Surface flattening route (inline recipe, needs --level).
    fibres: --fibres. AFV fibre file (inline recipe).
    fibres_geometry: --fibres-geometry. Fibre geometry JSON (inline recipe, needs --fibres).
    device: --device. Solver device (inline recipe).
    preconditioner: --preconditioner. Solver preconditioner (inline recipe).
    dtype: --dtype. Solver precision (inline recipe).
    method: --method. Solver method (inline recipe).
    mode: --mode. Solver mode session|resident (inline recipe).
    rtol: --rtol. Solver relative tolerance (inline recipe).
    maxiter: --maxiter. Solver iteration limit (inline recipe).
    workers: --workers. Solver workers (inline recipe).
    chunk: --chunk. Solver chunk (inline recipe).
    halo: --halo. Solver halo (inline recipe).
    block_size: --block-size. Schwarz block size (inline recipe).
    coarse_factor: --coarse-factor. Coarse factor (inline recipe).
    reserve_bytes: --reserve-bytes. Reserved bytes (inline recipe).
    output: --output. New output directory. Required.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "export-sheets",
        config=config,
        source=source,
        voxel_um=voxel_um,
        frame=frame,
        sheet_step=sheet_step,
        calibration=calibration,
        threshold=threshold,
        level=level,
        pitch_um=pitch_um,
        flattening=flattening,
        fibres=fibres,
        fibres_geometry=fibres_geometry,
        device=device,
        preconditioner=preconditioner,
        dtype=dtype,
        method=method,
        mode=mode,
        rtol=rtol,
        maxiter=maxiter,
        workers=workers,
        chunk=chunk,
        halo=halo,
        block_size=block_size,
        coarse_factor=coarse_factor,
        reserve_bytes=reserve_bytes,
        output=output,
        iterations=iterations,
        check=check,
        config_dir=config_dir,
    )


def resume(
    *,
    output: str | os.PathLike[str],
    until: Literal["prepare", "field", "mesh", "flatten", "render"] | None = None,
    iterations: int | None = None,
    check: bool = True,
) -> Result:
    """`sprezzatura resume`: Resume a workflow.
    Guide: docs/tutorials/native-workflow.md.

    output: --output. Existing output directory. Required.
    until: --until. Last stage.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "resume",
        output=output,
        until=until,
        iterations=iterations,
        check=check,
    )


def verify(
    *,
    output: str | os.PathLike[str],
    chunk: int | None = None,
    check: bool = True,
) -> Result:
    """`sprezzatura verify`: Verify a workflow (exit 3 when paused).
    Guide: docs/tutorials/native-workflow.md.

    output: --output. Existing output directory. Required.
    chunk: --chunk. Verification chunk 1..65536.
    """
    return _run(
        "verify",
        output=output,
        chunk=chunk,
        check=check,
    )


def status(
    *,
    output: str | os.PathLike[str],
    check: bool = True,
) -> Result:
    """`sprezzatura status`: Report workflow status.
    Guide: docs/tutorials/native-workflow.md.

    output: --output. Existing output directory. Required.
    """
    return _run(
        "status",
        output=output,
        check=check,
    )


def demo(
    *,
    output: str | os.PathLike[str],
    check: bool = True,
) -> Result:
    """`sprezzatura demo`: Run and verify the synthetic demo.
    Guide: docs/tutorials/native-volume.md.

    output: --output. New output directory. Required.
    """
    return _run(
        "demo",
        output=output,
        check=check,
    )


def sheets(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    iterations: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura sheets`: Extract sheets.
    Configuration: sheets.
    Guide: docs/guides/surfaces/native-sheets.md.

    config: --config. Configuration JSON (sheets recipe). Required.
    output: --output. New output directory. Required.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "sheets",
        config=config,
        output=output,
        iterations=iterations,
        check=check,
        config_dir=config_dir,
    )


def monitor(
    *,
    output: str | os.PathLike[str] | None = None,
    log: str | os.PathLike[str] | None = None,
    once: bool = False,
    interval: float | None = None,
    check: bool = True,
) -> Result:
    """`sprezzatura monitor`: Follow the event log (exit 5 warning, 6 failed).
    Guide: docs/guides/operations/native-events.md.

    output: --output. Workflow output whose log to read.
    log: --log. Event log file.
    once: --once. Print one snapshot and return.
    interval: --interval. Seconds between snapshots, 0.05..3600. Default 5.
    """
    return _run(
        "monitor",
        output=output,
        log=log,
        once=once,
        interval=interval,
        check=check,
    )


def report(
    *,
    output: str | os.PathLike[str] | None = None,
    log: str | os.PathLike[str] | None = None,
    check: bool = True,
) -> Result:
    """`sprezzatura report`: Summarise the event log.
    Guide: docs/guides/operations/native-events.md.

    output: --output. Workflow output whose log to read.
    log: --log. Event log file.
    """
    return _run(
        "report",
        output=output,
        log=log,
        check=check,
    )


def infer(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    provider: str | os.PathLike[str],
    checkpoint: str | os.PathLike[str],
    model: Literal["winding-surface", "sd2"],
    output: str | os.PathLike[str],
    device: str | list[str] | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura infer`: Model inference.
    Configuration: sprezzatura-native-v1.
    Guide: docs/guides/models/native-infer.md.

    config: --config. Configuration JSON (recipe). Required.
    provider: --provider. Absolute provider path. Required.
    checkpoint: --checkpoint. Model checkpoint. Required.
    model: --model. Model. Required.
    device: --device. Device cpu|cuda:N. Default cpu.
    output: --output. New output directory. Required.
    """
    return _run(
        "infer",
        config=config,
        provider=provider,
        checkpoint=checkpoint,
        model=model,
        device=device,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def infer_tiles(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    provider: str | os.PathLike[str],
    checkpoint: str | os.PathLike[str],
    model: Literal["winding-surface", "sd2", "fibre-maps"],
    output: str | os.PathLike[str],
    device: str | list[str] | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura infer-tiles`: Tiled model inference.
    Configuration: sprezzatura-native-v1.
    Guide: docs/guides/models/native-infer-tiles.md.

    config: --config. Configuration JSON (recipe). Required.
    provider: --provider. Absolute provider path. Required.
    checkpoint: --checkpoint. Model checkpoint. Required.
    model: --model. Model. Required.
    device: --device. Device cpu|cuda:N. Default cpu.
    output: --output. New output directory. Required.
    """
    return _run(
        "infer-tiles",
        config=config,
        provider=provider,
        checkpoint=checkpoint,
        model=model,
        device=device,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def fibres(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    checkpoint: str | os.PathLike[str],
    output: str | os.PathLike[str],
    precision_profile: str | os.PathLike[str] | None = None,
    provider: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura fibres`: Streamed fibre presence and tracing.
    Configuration: fibre-stream.
    Guide: docs/guides/field/native-fibres.md.

    precision_profile: --precision-profile. Validated precision profile for this invocation.
    config: --config. Configuration JSON (fibre stream). Required.
    provider: --provider. Absolute provider path. The default is the native worker sprezzatura-nn beside the program, or SPREZZATURA_PROVIDER.
    checkpoint: --checkpoint. Model checkpoint. Required.
    device: --device. Devices cuda:0[,cuda:1...]. Default cpu.
    output: --output. New output directory. Required.
    """
    return _run(
        "fibres",
        precision_profile=precision_profile,
        config=config,
        provider=provider,
        checkpoint=checkpoint,
        device=device,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def winding(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    checkpoint: str | os.PathLike[str],
    output: str | os.PathLike[str],
    precision_profile: str | os.PathLike[str] | None = None,
    provider: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura winding`: Streamed whole-scroll winding-surface inference.
    Configuration: winding-stream.
    Guide: docs/guides/field/native-winding.md.

    precision_profile: --precision-profile. Validated precision profile for this invocation.
    config: --config. Configuration JSON (winding stream). Required.
    provider: --provider. Absolute provider path. The default is the native worker sprezzatura-nn beside the program, or SPREZZATURA_PROVIDER.
    checkpoint: --checkpoint. Model checkpoint. Required.
    device: --device. Devices cuda:0[,cuda:1...]. Default cpu.
    output: --output. Scroll plan directory. Required.
    """
    return _run(
        "winding",
        precision_profile=precision_profile,
        config=config,
        provider=provider,
        checkpoint=checkpoint,
        device=device,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def scroll_plan(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura scroll plan`: Plan a scroll.
    Configuration: scroll.
    Guide: docs/guides/field/native-scroll.md.

    config: --config. Configuration JSON (scroll). Required.
    """
    return _run(
        "scroll plan",
        config=config,
        check=check,
        config_dir=config_dir,
    )


def scroll_prepare(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura scroll prepare`: Prepare a scroll grid.
    Configuration: scroll.
    Guide: docs/guides/field/native-prepare-grid.md.

    config: --config. Configuration JSON (scroll). Required.
    output: --output. Existing output directory. Required.
    """
    return _run(
        "scroll prepare",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def scroll_run(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    sweeps: int | None = None,
    keep_sweeps: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura scroll run`: Run a scroll volume.
    Configuration: volume.
    Guide: docs/tutorials/native-volume.md.

    config: --config. Configuration JSON (volume). Required.
    output: --output. Existing output directory. Required.
    sweeps: --sweeps. Sweeps.
    keep_sweeps: --keep-sweeps. Sweeps to keep, at least 1.
    """
    return _run(
        "scroll run",
        config=config,
        output=output,
        sweeps=sweeps,
        keep_sweeps=keep_sweeps,
        check=check,
        config_dir=config_dir,
    )


def scroll_solve(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    sweeps: int | None = None,
    keep_sweeps: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura scroll solve`: Solve a prepared scroll.
    Configuration: scroll.
    Guide: docs/guides/field/native-prepare-grid.md.

    config: --config. Configuration JSON (scroll). Required.
    output: --output. Existing output directory. Required.
    sweeps: --sweeps. Sweeps.
    keep_sweeps: --keep-sweeps. Sweeps to keep, at least 1.
    """
    return _run(
        "scroll solve",
        config=config,
        output=output,
        sweeps=sweeps,
        keep_sweeps=keep_sweeps,
        check=check,
        config_dir=config_dir,
    )


def scroll_tiles(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    iterations: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura scroll tiles`: Solve scroll tiles.
    Configuration: scroll.
    Guide: docs/guides/field/native-scroll.md.

    config: --config. Configuration JSON (scroll). Required.
    output: --output. Existing output directory. Required.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "scroll tiles",
        config=config,
        output=output,
        iterations=iterations,
        check=check,
        config_dir=config_dir,
    )


def scroll_verify(
    *,
    output: str | os.PathLike[str],
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    chunk: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura scroll verify`: Verify a merge (exit 4 outside tolerance) or global sweeps (exit 3 when paused).
    Configuration: scroll.
    Guide: docs/guides/field/native-stream-verify.md.

    config: --config. Original solve recipe for global sweeps. Omit for a merge or refinement.
    output: --output. Existing output directory. Required.
    chunk: --chunk. Merge or refinement verification chunk 1..65536. Incompatible with --config. Default 32.
    """
    return _run(
        "scroll verify",
        config=config,
        output=output,
        chunk=chunk,
        check=check,
        config_dir=config_dir,
    )


def scroll_merge(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura scroll merge`: Merge tiles with a merge recipe.
    Configuration: sprezzatura-native-v1.
    Guide: docs/guides/field/native-scroll.md.

    config: --config. Native recipe with tiles. Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "scroll merge",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def prepared_build(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    iterations: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura prepared build`: Build a prepared session from observations.
    Configuration: sprezzatura-native-v1.
    Guide: docs/ref/native.md.

    config: --config. Native recipe with observations. Required.
    output: --output. New output directory. Required.
    iterations: --iterations. Iteration budget (alias --native-iterations).
    """
    return _run(
        "prepared build",
        config=config,
        output=output,
        iterations=iterations,
        check=check,
        config_dir=config_dir,
    )


def prepared_mesh(
    *,
    output: str | os.PathLike[str],
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    source: str | os.PathLike[str] | None = None,
    voxel_um: float | None = None,
    frame: str | None = None,
    sheet_step: float | None = None,
    calibration: str | None = None,
    threshold: float | None = None,
    level: float | None = None,
    pitch_um: float | None = None,
    flattening: str | None = None,
    fibres: str | os.PathLike[str] | None = None,
    fibres_geometry: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    preconditioner: str | None = None,
    dtype: str | None = None,
    method: str | None = None,
    mode: str | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
    workers: int | None = None,
    chunk: int | None = None,
    halo: int | None = None,
    block_size: int | None = None,
    coarse_factor: int | None = None,
    reserve_bytes: int | None = None,
    iterations: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura prepared mesh`: Prepared mesh.
    Configuration: sprezzatura-native-v1.
    Guide: docs/ref/native.md.

    config: --config. Configuration JSON (sprezzatura-native-v1 recipe).
    source: --source. Rank-3 ZYX CT array; inline recipe instead of --config.
    voxel_um: --voxel-um. Isotropic voxel size in micrometres (inline recipe).
    frame: --frame. Frame name (inline recipe).
    sheet_step: --sheet-step. Sheet step (inline recipe).
    calibration: --calibration. Calibration text (inline recipe).
    threshold: --threshold. CT threshold (inline recipe).
    level: --level. Surface level (inline recipe).
    pitch_um: --pitch-um. Surface pitch in micrometres (inline recipe, needs --level).
    flattening: --flattening. Surface flattening route (inline recipe, needs --level).
    fibres: --fibres. AFV fibre file (inline recipe).
    fibres_geometry: --fibres-geometry. Fibre geometry JSON (inline recipe, needs --fibres).
    device: --device. Solver device (inline recipe).
    preconditioner: --preconditioner. Solver preconditioner (inline recipe).
    dtype: --dtype. Solver precision (inline recipe).
    method: --method. Solver method (inline recipe).
    mode: --mode. Solver mode session|resident (inline recipe).
    rtol: --rtol. Solver relative tolerance (inline recipe).
    maxiter: --maxiter. Solver iteration limit (inline recipe).
    workers: --workers. Solver workers (inline recipe).
    chunk: --chunk. Solver chunk (inline recipe).
    halo: --halo. Solver halo (inline recipe).
    block_size: --block-size. Schwarz block size (inline recipe).
    coarse_factor: --coarse-factor. Coarse factor (inline recipe).
    reserve_bytes: --reserve-bytes. Reserved bytes (inline recipe).
    output: --output. New output directory. Required.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "prepared mesh",
        config=config,
        source=source,
        voxel_um=voxel_um,
        frame=frame,
        sheet_step=sheet_step,
        calibration=calibration,
        threshold=threshold,
        level=level,
        pitch_um=pitch_um,
        flattening=flattening,
        fibres=fibres,
        fibres_geometry=fibres_geometry,
        device=device,
        preconditioner=preconditioner,
        dtype=dtype,
        method=method,
        mode=mode,
        rtol=rtol,
        maxiter=maxiter,
        workers=workers,
        chunk=chunk,
        halo=halo,
        block_size=block_size,
        coarse_factor=coarse_factor,
        reserve_bytes=reserve_bytes,
        output=output,
        iterations=iterations,
        check=check,
        config_dir=config_dir,
    )


def prepared_render(
    *,
    output: str | os.PathLike[str],
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    source: str | os.PathLike[str] | None = None,
    voxel_um: float | None = None,
    frame: str | None = None,
    sheet_step: float | None = None,
    calibration: str | None = None,
    threshold: float | None = None,
    level: float | None = None,
    pitch_um: float | None = None,
    flattening: str | None = None,
    fibres: str | os.PathLike[str] | None = None,
    fibres_geometry: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    preconditioner: str | None = None,
    dtype: str | None = None,
    method: str | None = None,
    mode: str | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
    workers: int | None = None,
    chunk: int | None = None,
    halo: int | None = None,
    block_size: int | None = None,
    coarse_factor: int | None = None,
    reserve_bytes: int | None = None,
    iterations: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura prepared render`: Prepared render.
    Configuration: sprezzatura-native-v1.
    Guide: docs/ref/native.md.

    config: --config. Configuration JSON (sprezzatura-native-v1 recipe).
    source: --source. Rank-3 ZYX CT array; inline recipe instead of --config.
    voxel_um: --voxel-um. Isotropic voxel size in micrometres (inline recipe).
    frame: --frame. Frame name (inline recipe).
    sheet_step: --sheet-step. Sheet step (inline recipe).
    calibration: --calibration. Calibration text (inline recipe).
    threshold: --threshold. CT threshold (inline recipe).
    level: --level. Surface level (inline recipe).
    pitch_um: --pitch-um. Surface pitch in micrometres (inline recipe, needs --level).
    flattening: --flattening. Surface flattening route (inline recipe, needs --level).
    fibres: --fibres. AFV fibre file (inline recipe).
    fibres_geometry: --fibres-geometry. Fibre geometry JSON (inline recipe, needs --fibres).
    device: --device. Solver device (inline recipe).
    preconditioner: --preconditioner. Solver preconditioner (inline recipe).
    dtype: --dtype. Solver precision (inline recipe).
    method: --method. Solver method (inline recipe).
    mode: --mode. Solver mode session|resident (inline recipe).
    rtol: --rtol. Solver relative tolerance (inline recipe).
    maxiter: --maxiter. Solver iteration limit (inline recipe).
    workers: --workers. Solver workers (inline recipe).
    chunk: --chunk. Solver chunk (inline recipe).
    halo: --halo. Solver halo (inline recipe).
    block_size: --block-size. Schwarz block size (inline recipe).
    coarse_factor: --coarse-factor. Coarse factor (inline recipe).
    reserve_bytes: --reserve-bytes. Reserved bytes (inline recipe).
    output: --output. New output directory. Required.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "prepared render",
        config=config,
        source=source,
        voxel_um=voxel_um,
        frame=frame,
        sheet_step=sheet_step,
        calibration=calibration,
        threshold=threshold,
        level=level,
        pitch_um=pitch_um,
        flattening=flattening,
        fibres=fibres,
        fibres_geometry=fibres_geometry,
        device=device,
        preconditioner=preconditioner,
        dtype=dtype,
        method=method,
        mode=mode,
        rtol=rtol,
        maxiter=maxiter,
        workers=workers,
        chunk=chunk,
        halo=halo,
        block_size=block_size,
        coarse_factor=coarse_factor,
        reserve_bytes=reserve_bytes,
        output=output,
        iterations=iterations,
        check=check,
        config_dir=config_dir,
    )


def prepared_surfaces(
    *,
    output: str | os.PathLike[str],
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    source: str | os.PathLike[str] | None = None,
    voxel_um: float | None = None,
    frame: str | None = None,
    sheet_step: float | None = None,
    calibration: str | None = None,
    threshold: float | None = None,
    level: float | None = None,
    pitch_um: float | None = None,
    flattening: str | None = None,
    fibres: str | os.PathLike[str] | None = None,
    fibres_geometry: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    preconditioner: str | None = None,
    dtype: str | None = None,
    method: str | None = None,
    mode: str | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
    workers: int | None = None,
    chunk: int | None = None,
    halo: int | None = None,
    block_size: int | None = None,
    coarse_factor: int | None = None,
    reserve_bytes: int | None = None,
    iterations: int | None = None,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura prepared surfaces`: Prepared surfaces.
    Configuration: sprezzatura-native-v1.
    Guide: docs/ref/native.md.

    config: --config. Configuration JSON (sprezzatura-native-v1 recipe).
    source: --source. Rank-3 ZYX CT array; inline recipe instead of --config.
    voxel_um: --voxel-um. Isotropic voxel size in micrometres (inline recipe).
    frame: --frame. Frame name (inline recipe).
    sheet_step: --sheet-step. Sheet step (inline recipe).
    calibration: --calibration. Calibration text (inline recipe).
    threshold: --threshold. CT threshold (inline recipe).
    level: --level. Surface level (inline recipe).
    pitch_um: --pitch-um. Surface pitch in micrometres (inline recipe, needs --level).
    flattening: --flattening. Surface flattening route (inline recipe, needs --level).
    fibres: --fibres. AFV fibre file (inline recipe).
    fibres_geometry: --fibres-geometry. Fibre geometry JSON (inline recipe, needs --fibres).
    device: --device. Solver device (inline recipe).
    preconditioner: --preconditioner. Solver preconditioner (inline recipe).
    dtype: --dtype. Solver precision (inline recipe).
    method: --method. Solver method (inline recipe).
    mode: --mode. Solver mode session|resident (inline recipe).
    rtol: --rtol. Solver relative tolerance (inline recipe).
    maxiter: --maxiter. Solver iteration limit (inline recipe).
    workers: --workers. Solver workers (inline recipe).
    chunk: --chunk. Solver chunk (inline recipe).
    halo: --halo. Solver halo (inline recipe).
    block_size: --block-size. Schwarz block size (inline recipe).
    coarse_factor: --coarse-factor. Coarse factor (inline recipe).
    reserve_bytes: --reserve-bytes. Reserved bytes (inline recipe).
    output: --output. New output directory. Required.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "prepared surfaces",
        config=config,
        source=source,
        voxel_um=voxel_um,
        frame=frame,
        sheet_step=sheet_step,
        calibration=calibration,
        threshold=threshold,
        level=level,
        pitch_um=pitch_um,
        flattening=flattening,
        fibres=fibres,
        fibres_geometry=fibres_geometry,
        device=device,
        preconditioner=preconditioner,
        dtype=dtype,
        method=method,
        mode=mode,
        rtol=rtol,
        maxiter=maxiter,
        workers=workers,
        chunk=chunk,
        halo=halo,
        block_size=block_size,
        coarse_factor=coarse_factor,
        reserve_bytes=reserve_bytes,
        output=output,
        iterations=iterations,
        check=check,
        config_dir=config_dir,
    )


def prepared_resume(
    *,
    output: str | os.PathLike[str],
    until: Literal["prepare", "field", "mesh", "flatten", "render"] | None = None,
    iterations: int | None = None,
    check: bool = True,
) -> Result:
    """`sprezzatura prepared resume`: Resume a prepared session.
    Guide: docs/ref/native.md.

    output: --output. Existing output directory. Required.
    until: --until. Last stage.
    iterations: --iterations. Iteration budget.
    """
    return _run(
        "prepared resume",
        output=output,
        until=until,
        iterations=iterations,
        check=check,
    )


def prepared_verify(
    *,
    output: str | os.PathLike[str],
    chunk: int | None = None,
    check: bool = True,
) -> Result:
    """`sprezzatura prepared verify`: Verify a prepared session.
    Guide: docs/ref/native.md.

    output: --output. Existing output directory. Required.
    chunk: --chunk. Verification chunk 1..65536.
    """
    return _run(
        "prepared verify",
        output=output,
        chunk=chunk,
        check=check,
    )


def prepare_chart(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura prepare-chart`: Prepare a chart.
    Configuration: prepare-chart.
    Guide: docs/guides/surfaces/native-disk.md.

    config: --config. Configuration JSON (prepare-chart). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "prepare-chart",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def export_lasagna(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura export-lasagna`: Export Lasagna products.
    Configuration: export-lasagna.
    Guide: docs/guides/surfaces/native-product-export.md.

    config: --config. Configuration JSON (export-lasagna). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "export-lasagna",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def tifxyz_guide(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura tifxyz-guide`: Project a tifxyz guide.
    Configuration: tifxyz-guide.
    Guide: docs/guides/surfaces/native-guide.md.

    config: --config. Configuration JSON (tifxyz-guide). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "tifxyz-guide",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def field_topology(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura field-topology`: Field topology.
    Configuration: field-topology.
    Guide: docs/guides/surfaces/native-topology.md.

    config: --config. Configuration JSON (field-topology). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "field-topology",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def split_charts(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura split-charts`: Split surface charts.
    Configuration: split-charts.
    Guide: docs/guides/surfaces/native-surface-charts.md.

    config: --config. Configuration JSON (split-charts). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "split-charts",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def recover_chart(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura recover-chart`: Recover a chart checkpoint.
    Configuration: recover-chart.
    Guide: docs/guides/surfaces/native-chart-recovery.md.

    config: --config. Configuration JSON (recover-chart). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "recover-chart",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def recover_tiles(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura recover-tiles`: Continue a tile export.
    Configuration: recover-tiles.
    Guide: docs/guides/surfaces/native-chart-recovery.md.

    config: --config. Configuration JSON (recover-tiles). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "recover-tiles",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def solve_arrival(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura solve-arrival`: Solve arrival times.
    Configuration: solve-arrival.
    Guide: docs/guides/models/native-arrival.md.

    config: --config. Configuration JSON (solve-arrival). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "solve-arrival",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def query_uvw(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura query-uvw`: Query UVW coordinates.
    Configuration: query-uvw.
    Guide: docs/guides/surfaces/native-uvw-query.md.

    config: --config. Configuration JSON (query-uvw). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "query-uvw",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def split_afv(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura split-afv`: Split an AFV file.
    Configuration: split-afv.
    Guide: docs/guides/field/native-split-afv.md.

    config: --config. Configuration JSON (split-afv). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "split-afv",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def export_afv(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura export-afv`: Export AFV.
    Configuration: export-afv.
    Guide: docs/guides/surfaces/native-product-export.md.

    config: --config. Configuration JSON (export-afv). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "export-afv",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def split_fibres(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura split-fibres`: Split fibres for evaluation.
    Configuration: split-fibres.
    Guide: docs/guides/models/native-evaluation.md.

    config: --config. Configuration JSON (split-fibres). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "split-fibres",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def split_geometry(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura split-geometry`: Split geometry for evaluation.
    Configuration: split-geometry.
    Guide: docs/guides/models/native-evaluation.md.

    config: --config. Configuration JSON (split-geometry). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "split-geometry",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def splice_turns(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura splice-turns`: Splice spiral turns.
    Configuration: splice-turns.
    Guide: docs/guides/surfaces/native-splice.md.

    config: --config. Configuration JSON (splice-turns). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "splice-turns",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def extract_range(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura extract-range`: Extract a W range.
    Configuration: extract-range.
    Guide: docs/guides/surfaces/native-range.md.

    config: --config. Configuration JSON (extract-range). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "extract-range",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def join_ranges(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura join-ranges`: Join W ranges.
    Configuration: join-ranges.
    Guide: docs/guides/surfaces/native-range.md.

    config: --config. Configuration JSON (join-ranges). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "join-ranges",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def cut_range(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura cut-range`: Cut a W range.
    Configuration: cut-range.
    Guide: docs/guides/surfaces/native-range.md.

    config: --config. Configuration JSON (cut-range). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "cut-range",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def recover_field(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura recover-field`: Recover a field.
    Configuration: recover-field.
    Guide: docs/guides/field/native-recovery.md.

    config: --config. Configuration JSON (recover-field). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "recover-field",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def spiral_quality(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura spiral-quality`: Spiral quality.
    Configuration: spiral-quality.
    Guide: docs/guides/surfaces/native-spiral-quality.md.

    config: --config. Configuration JSON (spiral-quality). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "spiral-quality",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def audit_surface(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura audit-surface`: Audit a surface.
    Configuration: audit-surface.
    Guide: docs/guides/surfaces/native-surface-audit.md.

    config: --config. Configuration JSON (audit-surface). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "audit-surface",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def calibrate_spiral(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura calibrate-spiral`: Calibrate a spiral.
    Configuration: calibrate-spiral.
    Guide: docs/guides/surfaces/native-calibration.md.

    config: --config. Configuration JSON (calibrate-spiral). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "calibrate-spiral",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def correct_field(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura correct-field`: Correct a field.
    Configuration: correct-field.
    Guide: docs/guides/field/native-correction.md.

    config: --config. Configuration JSON (correct-field). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "correct-field",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def export_spiral_crossings(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura export-spiral-crossings`: Export spiral crossings.
    Configuration: export-spiral-crossings.
    Guide: docs/guides/surfaces/native-crossings.md.

    config: --config. Configuration JSON (export-spiral-crossings). Required.
    output: --output. Existing output directory. Required.
    """
    return _run(
        "export-spiral-crossings",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def export_uvw(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura export-uvw`: Export UVW.
    Configuration: export-uvw.
    Guide: docs/guides/surfaces/native-uvw.md.

    config: --config. Configuration JSON (export-uvw). Required.
    output: --output. Existing output directory. Required.
    """
    return _run(
        "export-uvw",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def cut_handles(
    *,
    input: str | os.PathLike[str],
    output: str | os.PathLike[str],
    collar: float | None = None,
    check: bool = True,
) -> Result:
    """`sprezzatura cut-handles`: Cut mesh handles.
    Guide: docs/guides/surfaces/native-handles.md.

    input: --input. Input mesh. Required.
    collar: --collar. Collar width. Default 0.25.
    output: --output. New output directory. Required.
    """
    return _run(
        "cut-handles",
        input=input,
        collar=collar,
        output=output,
        check=check,
    )


def build_pyramid(
    *,
    component: str | os.PathLike[str],
    output: str | os.PathLike[str],
    check: bool = True,
) -> Result:
    """`sprezzatura build-pyramid`: Build a pyramid.
    Guide: docs/guides/surfaces/native-pyramid.md.

    component: --component. Component directory. Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "build-pyramid",
        component=component,
        output=output,
        check=check,
    )


def decimate_obj(
    *,
    input: str | os.PathLike[str],
    factor: int,
    output: str | os.PathLike[str],
    check: bool = True,
) -> Result:
    """`sprezzatura decimate-obj`: Decimate an OBJ mesh.
    Guide: docs/guides/surfaces/native-pyramid.md.

    input: --input. Input OBJ. Required.
    factor: --factor. Decimation factor. Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "decimate-obj",
        input=input,
        factor=factor,
        output=output,
        check=check,
    )


def fetch_zarr(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    online: bool = False,
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura fetch-zarr`: Stage pinned Zarr chunks.
    Configuration: fetch-zarr.
    Guide: docs/guides/field/native-fetch.md.

    config: --config. Configuration JSON (fetch manifest). Required.
    output: --output. Cache directory. Required.
    online: --online. Allow HTTPS staging.
    """
    return _run(
        "fetch-zarr",
        config=config,
        output=output,
        online=online,
        check=check,
        config_dir=config_dir,
    )


def verify_tifxyz(
    *,
    source: str | os.PathLike[str],
    check: bool = True,
) -> Result:
    """`sprezzatura verify-tifxyz`: Verify a tifxyz directory.
    Guide: docs/tutorials/native-volume.md.

    source: --source. tifxyz directory. Required.
    """
    return _run(
        "verify-tifxyz",
        source=source,
        check=check,
    )


def inspect(
    *,
    source: str | os.PathLike[str],
    check: bool = True,
) -> Result:
    """`sprezzatura inspect`: Report an array shape.
    Guide: docs/tutorials/native-workflow.md.

    source: --source. Array. Required.
    """
    return _run(
        "inspect",
        source=source,
        check=check,
    )


def hash(
    *,
    source: str | os.PathLike[str],
    check: bool = True,
) -> Result:
    """`sprezzatura hash`: SHA-256 of a file or directory.
    Guide: docs/tutorials/native-workflow.md.

    source: --source. File or directory. Required.
    """
    return _run(
        "hash",
        source=source,
        check=check,
    )


def worker(
    *,
    root: str | os.PathLike[str],
    assignment: str | os.PathLike[str] | None = None,
    queue: str | None = None,
    once: bool = False,
    check: bool = True,
) -> Result:
    """`sprezzatura worker`: Run one worker assignment or a queue.
    Configuration: worker.
    Guide: docs/ref/native-worker.md.

    root: --root. Worker root. Required.
    assignment: --assignment. Job JSON.
    queue: --queue. Queue subdirectory.
    once: --once. Process one queued job.
    """
    return _run(
        "worker",
        root=root,
        assignment=assignment,
        queue=queue,
        once=once,
        check=check,
    )


def wfrows(*words: str, check: bool = True) -> Result:
    """`sprezzatura wfrows`: Standalone WFROWS1 prepared solver; pass its own arguments after the word.
    Guide: docs/ref/native.md.
    """
    return _run(["wfrows", *words], check=check)


def wfrows_inspect(
    input: str | os.PathLike[str],
    *,
    spill_rows: bool = False,
    amg: bool = False,
    block_size: int | None = None,
    workers: int | None = None,
    coarse_factor: int | None = None,
    check: bool = True,
) -> Result:
    """Run `wfrows inspect`. See docs/ref/native.md."""
    return _wfrows(
        "inspect",
        input,
        spill_rows=spill_rows,
        amg=amg,
        block_size=block_size,
        workers=workers,
        coarse_factor=coarse_factor,
        check=check,
    )


def wfrows_plan(
    input: str | os.PathLike[str],
    *,
    spill_rows: bool = False,
    amg: bool = False,
    block_size: int | None = None,
    workers: int | None = None,
    coarse_factor: int | None = None,
    check: bool = True,
) -> Result:
    """Run `wfrows plan`. See docs/ref/native.md."""
    return _wfrows(
        "plan",
        input,
        spill_rows=spill_rows,
        amg=amg,
        block_size=block_size,
        workers=workers,
        coarse_factor=coarse_factor,
        check=check,
    )


def wfrows_canonical(
    input: str | os.PathLike[str],
    *,
    spill_rows: bool = False,
    amg: bool = False,
    block_size: int | None = None,
    workers: int | None = None,
    coarse_factor: int | None = None,
    check: bool = True,
) -> Result:
    """Run `wfrows canonical`. See docs/ref/native.md."""
    return _wfrows(
        "canonical",
        input,
        spill_rows=spill_rows,
        amg=amg,
        block_size=block_size,
        workers=workers,
        coarse_factor=coarse_factor,
        check=check,
    )


def wfrows_schedule(
    input: str | os.PathLike[str],
    *,
    spill_rows: bool = False,
    amg: bool = False,
    block_size: int,
    workers: int | None = None,
    coarse_factor: int | None = None,
    check: bool = True,
) -> Result:
    """Run `wfrows schedule`. See docs/ref/native.md."""
    return _wfrows(
        "schedule",
        input,
        spill_rows=spill_rows,
        amg=amg,
        block_size=block_size,
        workers=workers,
        coarse_factor=coarse_factor,
        check=check,
    )


def wfrows_solve(
    input: str | os.PathLike[str],
    directory: str | os.PathLike[str],
    iterations: int,
    *,
    spill_rows: bool = False,
    amg: bool = False,
    block_size: int | None = None,
    workers: int | None = None,
    coarse_factor: int | None = None,
    events: bool = False,
    check: bool = True,
) -> Result:
    """Run `wfrows solve`. See docs/ref/native.md."""
    return _wfrows(
        "solve",
        input,
        directory,
        iterations,
        spill_rows=spill_rows,
        amg=amg,
        block_size=block_size,
        workers=workers,
        coarse_factor=coarse_factor,
        events=events,
        check=check,
    )


def wfrows_resume(
    input: str | os.PathLike[str],
    directory: str | os.PathLike[str],
    iterations: int,
    *,
    spill_rows: bool = False,
    amg: bool = False,
    block_size: int | None = None,
    workers: int | None = None,
    coarse_factor: int | None = None,
    events: bool = False,
    check: bool = True,
) -> Result:
    """Run `wfrows resume`. See docs/ref/native.md."""
    return _wfrows(
        "resume",
        input,
        directory,
        iterations,
        spill_rows=spill_rows,
        amg=amg,
        block_size=block_size,
        workers=workers,
        coarse_factor=coarse_factor,
        events=events,
        check=check,
    )


def wfrows_resume_to(
    input: str | os.PathLike[str],
    directory: str | os.PathLike[str],
    target: int,
    *,
    spill_rows: bool = False,
    amg: bool = False,
    block_size: int | None = None,
    workers: int | None = None,
    coarse_factor: int | None = None,
    events: bool = False,
    check: bool = True,
) -> Result:
    """Run `wfrows resume-to`. See docs/ref/native.md."""
    return _wfrows(
        "resume-to",
        input,
        directory,
        target,
        spill_rows=spill_rows,
        amg=amg,
        block_size=block_size,
        workers=workers,
        coarse_factor=coarse_factor,
        events=events,
        check=check,
    )


def wfrows_verify(
    input: str | os.PathLike[str],
    directory: str | os.PathLike[str],
    *,
    spill_rows: bool = False,
    amg: bool = False,
    block_size: int | None = None,
    workers: int | None = None,
    coarse_factor: int | None = None,
    check: bool = True,
) -> Result:
    """Run `wfrows verify`. See docs/ref/native.md."""
    return _wfrows(
        "verify",
        input,
        directory,
        spill_rows=spill_rows,
        amg=amg,
        block_size=block_size,
        workers=workers,
        coarse_factor=coarse_factor,
        check=check,
    )


def wfrows_snapshot(
    input: str | os.PathLike[str],
    directory: str | os.PathLike[str],
    *,
    spill_rows: bool = False,
    amg: bool = False,
    block_size: int | None = None,
    workers: int | None = None,
    coarse_factor: int | None = None,
    check: bool = True,
) -> Result:
    """Run `wfrows snapshot`. See docs/ref/native.md."""
    return _wfrows(
        "snapshot",
        input,
        directory,
        spill_rows=spill_rows,
        amg=amg,
        block_size=block_size,
        workers=workers,
        coarse_factor=coarse_factor,
        check=check,
    )


def wfrows_seed(
    input: str | os.PathLike[str],
    directory: str | os.PathLike[str],
    seed: str | os.PathLike[str],
    *,
    spill_rows: bool = False,
    amg: bool = False,
    block_size: int | None = None,
    workers: int | None = None,
    coarse_factor: int | None = None,
    check: bool = True,
) -> Result:
    """Run `wfrows seed`. See docs/ref/native.md."""
    return _wfrows(
        "seed",
        input,
        directory,
        seed,
        spill_rows=spill_rows,
        amg=amg,
        block_size=block_size,
        workers=workers,
        coarse_factor=coarse_factor,
        check=check,
    )


def wfrows_restart(
    input: str | os.PathLike[str],
    source: str | os.PathLike[str],
    generation: str,
    directory: str | os.PathLike[str],
    *,
    spill_rows: bool = False,
    amg: bool = False,
    block_size: int | None = None,
    workers: int | None = None,
    coarse_factor: int | None = None,
    check: bool = True,
) -> Result:
    """Run `wfrows restart`. See docs/ref/native.md."""
    return _wfrows(
        "restart",
        input,
        source,
        generation,
        directory,
        spill_rows=spill_rows,
        amg=amg,
        block_size=block_size,
        workers=workers,
        coarse_factor=coarse_factor,
        check=check,
    )


__all__ = [
    "assemble_patches",
    "audit_surface",
    "build_pyramid",
    "build_ranges",
    "calibrate_spiral",
    "choose_human_seed",
    "classify_predicates",
    "consensus",
    "correct_field",
    "cut_handles",
    "cut_range",
    "decimate_obj",
    "demo",
    "doctor",
    "export_afv",
    "export_lasagna",
    "export_sheets",
    "export_spiral_crossings",
    "export_uvw",
    "extract_range",
    "fetch_zarr",
    "fibres",
    "field",
    "field_topology",
    "flatten",
    "hash",
    "infer",
    "infer_tiles",
    "inspect",
    "join_ranges",
    "materialize_predictions",
    "mesh",
    "mesh_ct_chunks",
    "mesh_store",
    "micrometre_mesh",
    "monitor",
    "orient_grid",
    "plan",
    "prepare",
    "prepare_chart",
    "prepared_build",
    "prepared_mesh",
    "prepared_render",
    "prepared_resume",
    "prepared_surfaces",
    "prepared_verify",
    "query_ranges",
    "query_uvw",
    "recover_chart",
    "recover_field",
    "recover_tiles",
    "remote_call",
    "remote_list",
    "render",
    "report",
    "resume",
    "run",
    "save_cuts",
    "scroll_merge",
    "scroll_plan",
    "scroll_prepare",
    "scroll_run",
    "scroll_site",
    "scroll_solve",
    "scroll_tiles",
    "scroll_verify",
    "sheets",
    "solve_arrival",
    "spiral_quality",
    "splice_turns",
    "split_afv",
    "split_charts",
    "split_fibres",
    "split_geometry",
    "status",
    "stream_triangles",
    "tifxyz_guide",
    "verify",
    "verify_tifxyz",
    "wfrows",
    "wfrows_canonical",
    "wfrows_inspect",
    "wfrows_plan",
    "wfrows_restart",
    "wfrows_resume",
    "wfrows_resume_to",
    "wfrows_schedule",
    "wfrows_seed",
    "wfrows_snapshot",
    "wfrows_solve",
    "wfrows_verify",
    "winding",
    "worker",
]
