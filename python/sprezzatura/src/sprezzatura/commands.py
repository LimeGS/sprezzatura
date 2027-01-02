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
    extractor: Literal["tetra", "surface-nets"] | None = None,
    sheet_lock: bool = False,
    slab_cells: int | None = None,
    surface_cuda: str | None = None,
    surface_precision: Literal["auto", "fp64", "mixed"] | None = None,
    cudss: str | None = None,
    tiff_compression_level: int | None = None,
    spill_rows: bool = False,
    robust_delta: float | None = None,
    local_rtol: float | None = None,
    local_maxiter: int | None = None,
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
    extractor: --extractor. Surface extractor (inline recipe, needs --level).
    sheet_lock: --sheet-lock. Enable bounded CT sheet locking (inline recipe, needs --level).
    slab_cells: --slab-cells. Z slab depth in cells for surface extraction (inline recipe, needs --level).
    surface_cuda: --surface-cuda. Pinned SHA-256 of trusted WF_SURFACE_CUDA_LIBRARY (inline recipe, needs --level).
    surface_precision: --surface-precision. GPU sparse direct precision (inline recipe, needs --level).
    cudss: --cudss. Pinned SHA-256 of trusted WF_SLIM_LIBRARY (inline recipe, needs --level).
    tiff_compression_level: --tiff-compression-level. Zlib deflate level 1..9 for TIFXYZ export (inline recipe, needs --level).
    spill_rows: --spill-rows. Page solver constraint rows to disk (inline recipe).
    robust_delta: --robust-delta. Huber sweep delta for relations solver (inline recipe).
    local_rtol: --local-rtol. Schwarz local relative tolerance (inline recipe).
    local_maxiter: --local-maxiter. Schwarz local iteration limit (inline recipe).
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
        extractor=extractor,
        sheet_lock=sheet_lock,
        slab_cells=slab_cells,
        surface_cuda=surface_cuda,
        surface_precision=surface_precision,
        cudss=cudss,
        tiff_compression_level=tiff_compression_level,
        spill_rows=spill_rows,
        robust_delta=robust_delta,
        local_rtol=local_rtol,
        local_maxiter=local_maxiter,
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
    extractor: Literal["tetra", "surface-nets"] | None = None,
    sheet_lock: bool = False,
    slab_cells: int | None = None,
    surface_cuda: str | None = None,
    surface_precision: Literal["auto", "fp64", "mixed"] | None = None,
    cudss: str | None = None,
    tiff_compression_level: int | None = None,
    spill_rows: bool = False,
    robust_delta: float | None = None,
    local_rtol: float | None = None,
    local_maxiter: int | None = None,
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
    extractor: --extractor. Surface extractor (inline recipe, needs --level).
    sheet_lock: --sheet-lock. Enable bounded CT sheet locking (inline recipe, needs --level).
    slab_cells: --slab-cells. Z slab depth in cells for surface extraction (inline recipe, needs --level).
    surface_cuda: --surface-cuda. Pinned SHA-256 of trusted WF_SURFACE_CUDA_LIBRARY (inline recipe, needs --level).
    surface_precision: --surface-precision. GPU sparse direct precision (inline recipe, needs --level).
    cudss: --cudss. Pinned SHA-256 of trusted WF_SLIM_LIBRARY (inline recipe, needs --level).
    tiff_compression_level: --tiff-compression-level. Zlib deflate level 1..9 for TIFXYZ export (inline recipe, needs --level).
    spill_rows: --spill-rows. Page solver constraint rows to disk (inline recipe).
    robust_delta: --robust-delta. Huber sweep delta for relations solver (inline recipe).
    local_rtol: --local-rtol. Schwarz local relative tolerance (inline recipe).
    local_maxiter: --local-maxiter. Schwarz local iteration limit (inline recipe).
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
        extractor=extractor,
        sheet_lock=sheet_lock,
        slab_cells=slab_cells,
        surface_cuda=surface_cuda,
        surface_precision=surface_precision,
        cudss=cudss,
        tiff_compression_level=tiff_compression_level,
        spill_rows=spill_rows,
        robust_delta=robust_delta,
        local_rtol=local_rtol,
        local_maxiter=local_maxiter,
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
    extractor: Literal["tetra", "surface-nets"] | None = None,
    sheet_lock: bool = False,
    slab_cells: int | None = None,
    surface_cuda: str | None = None,
    surface_precision: Literal["auto", "fp64", "mixed"] | None = None,
    cudss: str | None = None,
    tiff_compression_level: int | None = None,
    spill_rows: bool = False,
    robust_delta: float | None = None,
    local_rtol: float | None = None,
    local_maxiter: int | None = None,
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
    extractor: --extractor. Surface extractor (inline recipe, needs --level).
    sheet_lock: --sheet-lock. Enable bounded CT sheet locking (inline recipe, needs --level).
    slab_cells: --slab-cells. Z slab depth in cells for surface extraction (inline recipe, needs --level).
    surface_cuda: --surface-cuda. Pinned SHA-256 of trusted WF_SURFACE_CUDA_LIBRARY (inline recipe, needs --level).
    surface_precision: --surface-precision. GPU sparse direct precision (inline recipe, needs --level).
    cudss: --cudss. Pinned SHA-256 of trusted WF_SLIM_LIBRARY (inline recipe, needs --level).
    tiff_compression_level: --tiff-compression-level. Zlib deflate level 1..9 for TIFXYZ export (inline recipe, needs --level).
    spill_rows: --spill-rows. Page solver constraint rows to disk (inline recipe).
    robust_delta: --robust-delta. Huber sweep delta for relations solver (inline recipe).
    local_rtol: --local-rtol. Schwarz local relative tolerance (inline recipe).
    local_maxiter: --local-maxiter. Schwarz local iteration limit (inline recipe).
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
        extractor=extractor,
        sheet_lock=sheet_lock,
        slab_cells=slab_cells,
        surface_cuda=surface_cuda,
        surface_precision=surface_precision,
        cudss=cudss,
        tiff_compression_level=tiff_compression_level,
        spill_rows=spill_rows,
        robust_delta=robust_delta,
        local_rtol=local_rtol,
        local_maxiter=local_maxiter,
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
    extractor: Literal["tetra", "surface-nets"] | None = None,
    sheet_lock: bool = False,
    slab_cells: int | None = None,
    surface_cuda: str | None = None,
    surface_precision: Literal["auto", "fp64", "mixed"] | None = None,
    cudss: str | None = None,
    tiff_compression_level: int | None = None,
    spill_rows: bool = False,
    robust_delta: float | None = None,
    local_rtol: float | None = None,
    local_maxiter: int | None = None,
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
    extractor: --extractor. Surface extractor (inline recipe, needs --level).
    sheet_lock: --sheet-lock. Enable bounded CT sheet locking (inline recipe, needs --level).
    slab_cells: --slab-cells. Z slab depth in cells for surface extraction (inline recipe, needs --level).
    surface_cuda: --surface-cuda. Pinned SHA-256 of trusted WF_SURFACE_CUDA_LIBRARY (inline recipe, needs --level).
    surface_precision: --surface-precision. GPU sparse direct precision (inline recipe, needs --level).
    cudss: --cudss. Pinned SHA-256 of trusted WF_SLIM_LIBRARY (inline recipe, needs --level).
    tiff_compression_level: --tiff-compression-level. Zlib deflate level 1..9 for TIFXYZ export (inline recipe, needs --level).
    spill_rows: --spill-rows. Page solver constraint rows to disk (inline recipe).
    robust_delta: --robust-delta. Huber sweep delta for relations solver (inline recipe).
    local_rtol: --local-rtol. Schwarz local relative tolerance (inline recipe).
    local_maxiter: --local-maxiter. Schwarz local iteration limit (inline recipe).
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
        extractor=extractor,
        sheet_lock=sheet_lock,
        slab_cells=slab_cells,
        surface_cuda=surface_cuda,
        surface_precision=surface_precision,
        cudss=cudss,
        tiff_compression_level=tiff_compression_level,
        spill_rows=spill_rows,
        robust_delta=robust_delta,
        local_rtol=local_rtol,
        local_maxiter=local_maxiter,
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
    extractor: Literal["tetra", "surface-nets"] | None = None,
    sheet_lock: bool = False,
    slab_cells: int | None = None,
    surface_cuda: str | None = None,
    surface_precision: Literal["auto", "fp64", "mixed"] | None = None,
    cudss: str | None = None,
    tiff_compression_level: int | None = None,
    spill_rows: bool = False,
    robust_delta: float | None = None,
    local_rtol: float | None = None,
    local_maxiter: int | None = None,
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
    extractor: --extractor. Surface extractor (inline recipe, needs --level).
    sheet_lock: --sheet-lock. Enable bounded CT sheet locking (inline recipe, needs --level).
    slab_cells: --slab-cells. Z slab depth in cells for surface extraction (inline recipe, needs --level).
    surface_cuda: --surface-cuda. Pinned SHA-256 of trusted WF_SURFACE_CUDA_LIBRARY (inline recipe, needs --level).
    surface_precision: --surface-precision. GPU sparse direct precision (inline recipe, needs --level).
    cudss: --cudss. Pinned SHA-256 of trusted WF_SLIM_LIBRARY (inline recipe, needs --level).
    tiff_compression_level: --tiff-compression-level. Zlib deflate level 1..9 for TIFXYZ export (inline recipe, needs --level).
    spill_rows: --spill-rows. Page solver constraint rows to disk (inline recipe).
    robust_delta: --robust-delta. Huber sweep delta for relations solver (inline recipe).
    local_rtol: --local-rtol. Schwarz local relative tolerance (inline recipe).
    local_maxiter: --local-maxiter. Schwarz local iteration limit (inline recipe).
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
        extractor=extractor,
        sheet_lock=sheet_lock,
        slab_cells=slab_cells,
        surface_cuda=surface_cuda,
        surface_precision=surface_precision,
        cudss=cudss,
        tiff_compression_level=tiff_compression_level,
        spill_rows=spill_rows,
        robust_delta=robust_delta,
        local_rtol=local_rtol,
        local_maxiter=local_maxiter,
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
    extractor: Literal["tetra", "surface-nets"] | None = None,
    sheet_lock: bool = False,
    slab_cells: int | None = None,
    surface_cuda: str | None = None,
    surface_precision: Literal["auto", "fp64", "mixed"] | None = None,
    cudss: str | None = None,
    tiff_compression_level: int | None = None,
    spill_rows: bool = False,
    robust_delta: float | None = None,
    local_rtol: float | None = None,
    local_maxiter: int | None = None,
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
    extractor: --extractor. Surface extractor (inline recipe, needs --level).
    sheet_lock: --sheet-lock. Enable bounded CT sheet locking (inline recipe, needs --level).
    slab_cells: --slab-cells. Z slab depth in cells for surface extraction (inline recipe, needs --level).
    surface_cuda: --surface-cuda. Pinned SHA-256 of trusted WF_SURFACE_CUDA_LIBRARY (inline recipe, needs --level).
    surface_precision: --surface-precision. GPU sparse direct precision (inline recipe, needs --level).
    cudss: --cudss. Pinned SHA-256 of trusted WF_SLIM_LIBRARY (inline recipe, needs --level).
    tiff_compression_level: --tiff-compression-level. Zlib deflate level 1..9 for TIFXYZ export (inline recipe, needs --level).
    spill_rows: --spill-rows. Page solver constraint rows to disk (inline recipe).
    robust_delta: --robust-delta. Huber sweep delta for relations solver (inline recipe).
    local_rtol: --local-rtol. Schwarz local relative tolerance (inline recipe).
    local_maxiter: --local-maxiter. Schwarz local iteration limit (inline recipe).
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
        extractor=extractor,
        sheet_lock=sheet_lock,
        slab_cells=slab_cells,
        surface_cuda=surface_cuda,
        surface_precision=surface_precision,
        cudss=cudss,
        tiff_compression_level=tiff_compression_level,
        spill_rows=spill_rows,
        robust_delta=robust_delta,
        local_rtol=local_rtol,
        local_maxiter=local_maxiter,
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
    extractor: Literal["tetra", "surface-nets"] | None = None,
    sheet_lock: bool = False,
    slab_cells: int | None = None,
    surface_cuda: str | None = None,
    surface_precision: Literal["auto", "fp64", "mixed"] | None = None,
    cudss: str | None = None,
    tiff_compression_level: int | None = None,
    spill_rows: bool = False,
    robust_delta: float | None = None,
    local_rtol: float | None = None,
    local_maxiter: int | None = None,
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
    extractor: --extractor. Surface extractor (inline recipe, needs --level).
    sheet_lock: --sheet-lock. Enable bounded CT sheet locking (inline recipe, needs --level).
    slab_cells: --slab-cells. Z slab depth in cells for surface extraction (inline recipe, needs --level).
    surface_cuda: --surface-cuda. Pinned SHA-256 of trusted WF_SURFACE_CUDA_LIBRARY (inline recipe, needs --level).
    surface_precision: --surface-precision. GPU sparse direct precision (inline recipe, needs --level).
    cudss: --cudss. Pinned SHA-256 of trusted WF_SLIM_LIBRARY (inline recipe, needs --level).
    tiff_compression_level: --tiff-compression-level. Zlib deflate level 1..9 for TIFXYZ export (inline recipe, needs --level).
    spill_rows: --spill-rows. Page solver constraint rows to disk (inline recipe).
    robust_delta: --robust-delta. Huber sweep delta for relations solver (inline recipe).
    local_rtol: --local-rtol. Schwarz local relative tolerance (inline recipe).
    local_maxiter: --local-maxiter. Schwarz local iteration limit (inline recipe).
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
        extractor=extractor,
        sheet_lock=sheet_lock,
        slab_cells=slab_cells,
        surface_cuda=surface_cuda,
        surface_precision=surface_precision,
        cudss=cudss,
        tiff_compression_level=tiff_compression_level,
        spill_rows=spill_rows,
        robust_delta=robust_delta,
        local_rtol=local_rtol,
        local_maxiter=local_maxiter,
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
    extractor: Literal["tetra", "surface-nets"] | None = None,
    sheet_lock: bool = False,
    slab_cells: int | None = None,
    surface_cuda: str | None = None,
    surface_precision: Literal["auto", "fp64", "mixed"] | None = None,
    cudss: str | None = None,
    tiff_compression_level: int | None = None,
    spill_rows: bool = False,
    robust_delta: float | None = None,
    local_rtol: float | None = None,
    local_maxiter: int | None = None,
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
    extractor: --extractor. Surface extractor (inline recipe, needs --level).
    sheet_lock: --sheet-lock. Enable bounded CT sheet locking (inline recipe, needs --level).
    slab_cells: --slab-cells. Z slab depth in cells for surface extraction (inline recipe, needs --level).
    surface_cuda: --surface-cuda. Pinned SHA-256 of trusted WF_SURFACE_CUDA_LIBRARY (inline recipe, needs --level).
    surface_precision: --surface-precision. GPU sparse direct precision (inline recipe, needs --level).
    cudss: --cudss. Pinned SHA-256 of trusted WF_SLIM_LIBRARY (inline recipe, needs --level).
    tiff_compression_level: --tiff-compression-level. Zlib deflate level 1..9 for TIFXYZ export (inline recipe, needs --level).
    spill_rows: --spill-rows. Page solver constraint rows to disk (inline recipe).
    robust_delta: --robust-delta. Huber sweep delta for relations solver (inline recipe).
    local_rtol: --local-rtol. Schwarz local relative tolerance (inline recipe).
    local_maxiter: --local-maxiter. Schwarz local iteration limit (inline recipe).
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
        extractor=extractor,
        sheet_lock=sheet_lock,
        slab_cells=slab_cells,
        surface_cuda=surface_cuda,
        surface_precision=surface_precision,
        cudss=cudss,
        tiff_compression_level=tiff_compression_level,
        spill_rows=spill_rows,
        robust_delta=robust_delta,
        local_rtol=local_rtol,
        local_maxiter=local_maxiter,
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


def logs(
    *,
    output: str | os.PathLike[str] | None = None,
    log: str | os.PathLike[str] | None = None,
    level: str | None = None,
    attempt: str | None = None,
    stage: str | None = None,
    component: str | None = None,
    json: bool = False,
    heartbeats: bool = False,
    check: bool = True,
) -> Result:
    """`sprezzatura logs`: Print filtered timestamped log records from the event log.
    Guide: docs/guides/operations/native-events.md.

    output: --output. Workflow output whose log to read.
    log: --log. Event log file.
    level: --level. Minimum severity level (DEBUG, INFO, WARN, ERROR, CRITICAL).
    attempt: --attempt. Attempt number or 'all' (defaults to latest attempt).
    stage: --stage. Filter by exact pipeline stage name.
    component: --component. Filter by component name prefix.
    json: --json. Emit raw filtered JSON Lines records.
    heartbeats: --heartbeats. Include periodic heartbeat telemetry in text output.
    """
    return _run(
        "logs",
        output=output,
        log=log,
        level=level,
        attempt=attempt,
        stage=stage,
        component=component,
        json=json,
        heartbeats=heartbeats,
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


def extract_sheet(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura extract-sheet`: Extract a sheet-locked, fibre-aligned surface mesh and CT raster.
    Configuration: extract-sheet.
    Guide: docs/guides/surfaces/native-sheet-extract.md.

    config: --config. Configuration JSON (sprezzatura-sheet-extract-v1). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "extract-sheet",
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


def reconstruct(
    *,
    ct: str | os.PathLike[str],
    voxel_um: float,
    output: str | os.PathLike[str],
    z_range: str | None = None,
    crop: str | None = None,
    origin: str | None = None,
    frame: str | None = None,
    calibration: str | None = None,
    sheet_step: float | None = None,
    threshold: float | None = None,
    provider: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    solver_device: str | None = None,
    wsm: str | os.PathLike[str] | None = None,
    wsm_sha256: str | None = None,
    wsm_window: int | None = None,
    wsm_overlap: int | None = None,
    wsm_batch: int | None = None,
    wsm_ratio: int | None = None,
    wsm_air_max: float | None = None,
    fibres_model: str | os.PathLike[str] | None = None,
    fibres_sha256: str | None = None,
    tracer: Literal["ridge", "qual"] | None = None,
    fibres_window: int | None = None,
    fibres_border: int | None = None,
    fibres_batch: int | None = None,
    fibres_precision: Literal["fp32", "bf16"] | None = None,
    sheet_spacing_um: float | None = None,
    pair_lags: str | None = None,
    fibres_afv: str | os.PathLike[str] | None = None,
    fibres_geometry: str | os.PathLike[str] | None = None,
    field_spacing_um: float | None = None,
    chunk: int | None = None,
    halo: int | None = None,
    preconditioner: str | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
    local_rtol: float | None = None,
    local_maxiter: int | None = None,
    sweeps: int | None = None,
    spill_rows: bool = False,
    guards: Literal["off", "safe"] | None = None,
    robust_delta: float | None = None,
    min_normal_rate: float | None = None,
    unobserved_weight: float | None = None,
    jump_guard_turns: float | None = None,
    min_target_cosine: float | None = None,
    max_sheet_fraction: float | None = None,
    level: float | None = None,
    levels: str | None = None,
    spiral: bool = False,
    turns: int | None = None,
    umbilicus: str | None = None,
    handedness: int | None = None,
    phase: float | None = None,
    columns: int | None = None,
    stitch: bool = False,
    stitch_tolerance_um: float | None = None,
    flatten: Literal[
        "lscm", "slim", "cuda-slim", "fibre-slim", "turn-slim", "isospiral"
    ]
    | None = None,
    sheet_lock: bool = False,
    cudss: str | os.PathLike[str] | None = None,
    pitch_um: float | None = None,
    offsets: str | None = None,
    slab_cells: int | None = None,
    audit: bool = False,
    max_error_sheets: float | None = None,
    max_stretch: float | None = None,
    until: Literal["fibres", "winding", "field", "calibrate", "surfaces", "audit"]
    | None = None,
    level_range: str | None = None,
    batch_size: int | None = None,
    surface_side: Literal["mid", "recto", "verso"] | None = None,
    pixel_lock: bool = False,
    recto_edges: Literal["pair", "guarded"] | None = None,
    recto_threshold: float | None = None,
    turn_metric_limit: float | None = None,
    turn_metric_strict: bool = False,
    surface_cuda: str | os.PathLike[str] | None = None,
    surface_precision: Literal["auto", "fp64", "mixed"] | None = None,
    tiff_compression_level: int | None = None,
    no_write_npy: bool = False,
    check: bool = True,
) -> Result:
    """`sprezzatura reconstruct`: Run fibres, WSM, field solve, spiral calibration, surface extraction, flattening, render and audit from flags.
    Guide: docs/guides/field/native-reconstruct.md.

    ct: --ct. Input rank-3 ZYX CT volume (NPY or Zarr v2). Required.
    voxel_um: --voxel-um. Isotropic CT voxel spacing in micrometres. Required.
    output: --output. Output workspace directory. Required.
    z_range: --z-range. Half-open Z slice as Z0:Z1.
    crop: --crop. Half-open 3D box as Z0:Z1,Y0:Y1,X0:X1.
    origin: --origin. Full-CT XYZ origin in micrometres as X,Y,Z. Default 0,0,0.
    frame: --frame. Coordinate frame label. Default local/ct.
    calibration: --calibration. Calibration description text.
    sheet_step: --sheet-step. Field change per sheet. Default 1.
    threshold: --threshold. Optional classical CT threshold (defaults to Otsu).
    provider: --provider. Absolute path to model worker executable (defaults to sprezzatura-nn beside the CLI).
    device: --device. Inference device list (cpu, auto, cuda:0[,cuda:1...]). Default cpu.
    solver_device: --solver-device. Field solver device selection. Default cpu.
    wsm: --wsm. WSM checkpoint path (enables WSM inference).
    wsm_sha256: --wsm-sha256. WSM checkpoint SHA-256 or alias wsm-v3.
    wsm_window: --wsm-window. Nominal WSM window side in CT voxels. Default 192.
    wsm_overlap: --wsm-overlap. Nominal WSM window overlap in CT voxels. Default 32.
    wsm_batch: --wsm-batch. WSM windows per batch. Default 1.
    wsm_ratio: --wsm-ratio. CT voxels per field node when field-spacing-um is unset. Default 2.
    wsm_air_max: --wsm-air-max. Air threshold for WSM windows (negative disables air skipping). Default 0.
    fibres_model: --fibres-model. Qual V2 or fibre U-Net checkpoint path.
    fibres_sha256: --fibres-sha256. Fibre checkpoint SHA-256 or alias fibre-v2.
    tracer: --tracer. Fibre tracer selection. Default ridge.
    fibres_window: --fibres-window. Fibre window side in voxels.
    fibres_border: --fibres-border. Fibre window border in voxels. Default 16.
    fibres_batch: --fibres-batch. Fibre windows per batch.
    fibres_precision: --fibres-precision. Fibre inference precision.
    sheet_spacing_um: --sheet-spacing-um. Sheet spacing in micrometres for ridge consensus cut.
    pair_lags: --pair-lags. Comma-separated ridge pair lags in micrometres.
    fibres_afv: --fibres-afv. Existing AFV fibre archive.
    fibres_geometry: --fibres-geometry. Geometry JSON for fibres-afv.
    field_spacing_um: --field-spacing-um. Field node spacing in micrometres (integer multiple of voxel-um).
    chunk: --chunk. Schwarz chunk width in field nodes.
    halo: --halo. Schwarz halo width in field nodes.
    preconditioner: --preconditioner. Local solver preconditioner.
    rtol: --rtol. Global relative tolerance. Default 1e-08.
    maxiter: --maxiter. Global solver sweep budget.
    local_rtol: --local-rtol. Local solve relative tolerance.
    local_maxiter: --local-maxiter. Local solve iteration limit.
    sweeps: --sweeps. Maximum Schwarz sweeps for this invocation.
    spill_rows: --spill-rows. Page solver constraint rows to disk.
    guards: --guards. Sheet-jump guard preset. Default off.
    robust_delta: --robust-delta. Huber sweep delta override.
    min_normal_rate: --min-normal-rate. Monotonicity floor override in (0, 0.9].
    unobserved_weight: --unobserved-weight. Weight of unobserved winding nodes in (0, 1].
    jump_guard_turns: --jump-guard-turns. Cell jump guard threshold in sheets.
    min_target_cosine: --min-target-cosine. Minimum cosine between field gradient and target.
    max_sheet_fraction: --max-sheet-fraction. Render offset clearance fraction.
    level: --level. Single surface field level.
    levels: --levels. Comma-separated list of surface levels.
    spiral: --spiral. Enable spiral calibration and open-turn extraction.
    turns: --turns. Number of consecutive integer spiral turns when levels is omitted. Default 2.
    umbilicus: --umbilicus. Measured axis points in micrometres as X,Y,Z;X,Y,Z.
    handedness: --handedness. Spiral handedness (+1 or -1).
    phase: --phase. Spiral phase offset.
    columns: --columns. Columns per spiral turn. Default 256.
    stitch: --stitch. Stitch consecutive spiral turns or levels.
    stitch_tolerance_um: --stitch-tolerance-um. Stitch cut tolerance in micrometres. Default 0.2.
    flatten: --flatten. Flattening method. Default lscm.
    sheet_lock: --sheet-lock. Use Surface Nets extraction and bounded CT sheet locking.
    cudss: --cudss. Trusted libwf_cudss.so library for cuda-slim.
    pitch_um: --pitch-um. Output raster pitch in micrometres.
    offsets: --offsets. Comma-separated CT render offsets along normal in micrometres. Default 0.
    slab_cells: --slab-cells. Z slab depth in cells for surface extraction.
    audit: --audit. Run surface audit or spiral quality checks.
    max_error_sheets: --max-error-sheets. Surface audit error limit in sheets.
    max_stretch: --max-stretch. Surface audit stretch limit.
    until: --until. Stop after the named stage.
    level_range: --level-range. Inclusive integer level range LO:HI (uses extract-sheet).
    batch_size: --batch-size. Batch size when extracting multiple levels via extract-sheet.
    surface_side: --surface-side. Target sheet layer for sheet-lock. Default mid.
    pixel_lock: --pixel-lock. Enable Stage-2 pixel-level CT refinement during sheet locking.
    recto_edges: --recto-edges. Recto-edge sheet-lock mode (requires turn-slim).
    recto_threshold: --recto-threshold. CT threshold override for recto-edges.
    turn_metric_limit: --turn-metric-limit. Turn-metric stretch limit in (0, 1) for turn-slim.
    turn_metric_strict: --turn-metric-strict. Fail turn-slim when turn-metric stretch exceeds limit.
    surface_cuda: --surface-cuda. Trusted libwf_surface_cuda.so plugin for GPU surface extraction and flattening.
    surface_precision: --surface-precision. GPU sparse direct precision mode. Default auto.
    tiff_compression_level: --tiff-compression-level. Zlib deflate level 1..9 for TIFXYZ export. Default 6.
    no_write_npy: --no-write-npy. Skip writing xyz/normals/mask NPY arrays alongside TIFXYZ when using extract-sheet.
    """
    return _run(
        "reconstruct",
        ct=ct,
        voxel_um=voxel_um,
        output=output,
        z_range=z_range,
        crop=crop,
        origin=origin,
        frame=frame,
        calibration=calibration,
        sheet_step=sheet_step,
        threshold=threshold,
        provider=provider,
        device=device,
        solver_device=solver_device,
        wsm=wsm,
        wsm_sha256=wsm_sha256,
        wsm_window=wsm_window,
        wsm_overlap=wsm_overlap,
        wsm_batch=wsm_batch,
        wsm_ratio=wsm_ratio,
        wsm_air_max=wsm_air_max,
        fibres_model=fibres_model,
        fibres_sha256=fibres_sha256,
        tracer=tracer,
        fibres_window=fibres_window,
        fibres_border=fibres_border,
        fibres_batch=fibres_batch,
        fibres_precision=fibres_precision,
        sheet_spacing_um=sheet_spacing_um,
        pair_lags=pair_lags,
        fibres_afv=fibres_afv,
        fibres_geometry=fibres_geometry,
        field_spacing_um=field_spacing_um,
        chunk=chunk,
        halo=halo,
        preconditioner=preconditioner,
        rtol=rtol,
        maxiter=maxiter,
        local_rtol=local_rtol,
        local_maxiter=local_maxiter,
        sweeps=sweeps,
        spill_rows=spill_rows,
        guards=guards,
        robust_delta=robust_delta,
        min_normal_rate=min_normal_rate,
        unobserved_weight=unobserved_weight,
        jump_guard_turns=jump_guard_turns,
        min_target_cosine=min_target_cosine,
        max_sheet_fraction=max_sheet_fraction,
        level=level,
        levels=levels,
        spiral=spiral,
        turns=turns,
        umbilicus=umbilicus,
        handedness=handedness,
        phase=phase,
        columns=columns,
        stitch=stitch,
        stitch_tolerance_um=stitch_tolerance_um,
        flatten=flatten,
        sheet_lock=sheet_lock,
        cudss=cudss,
        pitch_um=pitch_um,
        offsets=offsets,
        slab_cells=slab_cells,
        audit=audit,
        max_error_sheets=max_error_sheets,
        max_stretch=max_stretch,
        until=until,
        level_range=level_range,
        batch_size=batch_size,
        surface_side=surface_side,
        pixel_lock=pixel_lock,
        recto_edges=recto_edges,
        recto_threshold=recto_threshold,
        turn_metric_limit=turn_metric_limit,
        turn_metric_strict=turn_metric_strict,
        surface_cuda=surface_cuda,
        surface_precision=surface_precision,
        tiff_compression_level=tiff_compression_level,
        no_write_npy=no_write_npy,
        check=check,
    )


def benchmark(
    *,
    output: str | os.PathLike[str],
    mode: Literal["synthetic", "real"] | None = None,
    stages: str | None = None,
    seconds: float | None = None,
    ct: str | os.PathLike[str] | None = None,
    at: str | None = None,
    voxel_um: float | None = None,
    field_spacing_um: float | None = None,
    scroll_shape: str | None = None,
    scroll_turns: int | None = None,
    occupied: float | None = None,
    air: int | None = None,
    provider: str | os.PathLike[str] | None = None,
    device: str | list[str] | None = None,
    solver_device: str | None = None,
    wsm: str | os.PathLike[str] | None = None,
    wsm_sha256: str | None = None,
    wsm_window: int | None = None,
    wsm_stride: int | None = None,
    wsm_ratio: int | None = None,
    wsm_batch: int | None = None,
    fibres_model: str | os.PathLike[str] | None = None,
    fibres_sha256: str | None = None,
    tracer: Literal["ridge", "qual"] | None = None,
    fibres_crop: int | None = None,
    fibres_window: int | None = None,
    fibres_border: int | None = None,
    fibres_batch: int | None = None,
    fibres_precision: Literal["bf16", "fp32"] | None = None,
    field_nodes: int | None = None,
    preconditioner: Literal["amg", "geometric", "jacobi", "schwarz", "schwarz-cuda"]
    | None = None,
    cuda_solver: str | os.PathLike[str] | None = None,
    scroll_iterations: int | None = None,
    mesh_nodes: int | None = None,
    sheet_lock: bool = False,
    flatten: Literal["fibre-slim", "slim", "cuda-slim", "lscm"] | None = None,
    cudss: str | os.PathLike[str] | None = None,
    surface_cuda: str | os.PathLike[str] | None = None,
    surface_precision: Literal["auto", "fp64", "mixed"] | None = None,
    pitch_um: float | None = None,
    keep: bool = False,
    check: bool = True,
) -> Result:
    """`sprezzatura benchmark`: Measure per-stage throughput (winding, fibres, field, mesh, slim) for a target duration and extrapolate whole-scroll ETAs.
    Guide: docs/guides/operations/benchmark.md.

    output: --output. New output directory for BENCHMARK.json and temporary scratch. Required.
    mode: --mode. Use generated spiral data or a real CT scan. Default synthetic.
    stages: --stages. Comma-separated stages to measure (winding,fibres,field,mesh,slim). Default winding,fibres,field,mesh,slim.
    seconds: --seconds. Target wall duration per stage in seconds. Default 120.
    ct: --ct. Input rank-3 ZYX CT scan for real mode.
    at: --at. Optional real crop centre as Z,Y,X.
    voxel_um: --voxel-um. CT voxel spacing in micrometres. Default 8.64.
    field_spacing_um: --field-spacing-um. Field spacing in micrometres (defaults to wsm-ratio * voxel-um).
    scroll_shape: --scroll-shape. Target scroll CT shape Z,Y,X for synthetic ETA scaling. Default 12750,9376,9376.
    scroll_turns: --scroll-turns. Target scroll turn count for surface and SLIM ETA scaling. Default 50.
    occupied: --occupied. Fixed papyrus occupancy fraction in (0, 1] (omit for measured 39-scroll band).
    air: --air. Air threshold for uint8 CT windows (0..254; -1 disables WSM air skip and maps to 0 for fibres). Default 0.
    provider: --provider. Absolute path to model worker executable (defaults to sprezzatura-nn beside the CLI).
    device: --device. Inference device list (cpu, cuda:0[,cuda:1...]). Default cpu.
    solver_device: --solver-device. Field solver device (cpu or cuda:0). Default cpu.
    wsm: --wsm. WSM checkpoint path (skips winding stage when omitted).
    wsm_sha256: --wsm-sha256. WSM checkpoint SHA-256 or alias wsm-v3.
    wsm_window: --wsm-window. WSM window side in CT voxels. Default 192.
    wsm_stride: --wsm-stride. WSM window stride in CT voxels. Default 160.
    wsm_ratio: --wsm-ratio. CT voxels per field node. Default 2.
    wsm_batch: --wsm-batch. WSM windows per batch. Default 2.
    fibres_model: --fibres-model. Fibre model checkpoint path (skips fibres stage when omitted).
    fibres_sha256: --fibres-sha256. Fibre checkpoint SHA-256 or alias fibre-v2.
    tracer: --tracer. Fibre tracer selection. Default ridge.
    fibres_crop: --fibres-crop. Fibre crop side in CT voxels. Default 384.
    fibres_window: --fibres-window. Fibre window side in CT voxels. Default 128.
    fibres_border: --fibres-border. Fibre window border in CT voxels. Default 16.
    fibres_batch: --fibres-batch. Fibre windows per batch. Default 4.
    fibres_precision: --fibres-precision. Fibre inference precision.
    field_nodes: --field-nodes. XY node extent of synthetic field benchmark grid (defaults to 64 on CPU, 128 on libwf_cuda, 512 on sprezzatura-scroll-cuda).
    preconditioner: --preconditioner. Field solver method (defaults to schwarz-cuda when sprezzatura-scroll-cuda is available on CUDA, geometric on CUDA fallback, and amg on CPU).
    cuda_solver: --cuda-solver. Optional path to sprezzatura-scroll-cuda for mixed-precision CUDA MG-PCG field benchmarking, or none to force libwf_cuda.so.
    scroll_iterations: --scroll-iterations. Assumed whole-scroll field solver iterations (defaults to 60 for amg, 40 for geometric, 5000 for jacobi, 16 for schwarz, 300 for schwarz-cuda).
    mesh_nodes: --mesh-nodes. XY node extent of synthetic mesh and SLIM grid. Default 64.
    sheet_lock: --sheet-lock. Include bounded CT sheet locking in the mesh stage.
    flatten: --flatten. Flattening method for the slim stage. Default fibre-slim.
    cudss: --cudss. Trusted libwf_cudss.so library for cuda-slim.
    surface_cuda: --surface-cuda. Trusted libwf_surface_cuda.so plugin for GPU surface extraction, sheet-lock, LSCM, SLIM, overlap and rasterization.
    surface_precision: --surface-precision. GPU sparse direct precision mode. Default auto.
    pitch_um: --pitch-um. Raster pitch in micrometres for SLIM rasterization timing.
    keep: --keep. Retain temporary scratch arrays and stage outputs.
    """
    return _run(
        "benchmark",
        output=output,
        mode=mode,
        stages=stages,
        seconds=seconds,
        ct=ct,
        at=at,
        voxel_um=voxel_um,
        field_spacing_um=field_spacing_um,
        scroll_shape=scroll_shape,
        scroll_turns=scroll_turns,
        occupied=occupied,
        air=air,
        provider=provider,
        device=device,
        solver_device=solver_device,
        wsm=wsm,
        wsm_sha256=wsm_sha256,
        wsm_window=wsm_window,
        wsm_stride=wsm_stride,
        wsm_ratio=wsm_ratio,
        wsm_batch=wsm_batch,
        fibres_model=fibres_model,
        fibres_sha256=fibres_sha256,
        tracer=tracer,
        fibres_crop=fibres_crop,
        fibres_window=fibres_window,
        fibres_border=fibres_border,
        fibres_batch=fibres_batch,
        fibres_precision=fibres_precision,
        field_nodes=field_nodes,
        preconditioner=preconditioner,
        cuda_solver=cuda_solver,
        scroll_iterations=scroll_iterations,
        mesh_nodes=mesh_nodes,
        sheet_lock=sheet_lock,
        flatten=flatten,
        cudss=cudss,
        surface_cuda=surface_cuda,
        surface_precision=surface_precision,
        pitch_um=pitch_um,
        keep=keep,
        check=check,
    )


def resources_inspect(
    *,
    json: bool = False,
    check: bool = True,
) -> Result:
    """`sprezzatura resources inspect`: Inspect local CPU, memory, disk and accelerator resources.
    Guide: docs/guides/operations/native-events.md.

    json: --json. Emit machine-readable JSON (default).
    """
    return _run(
        "resources inspect",
        json=json,
        check=check,
    )


def multi_turn(
    *,
    config: str | os.PathLike[str] | Mapping[str, Any],
    output: str | os.PathLike[str],
    check: bool = True,
    config_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """`sprezzatura multi-turn`: Run joint multi-turn cut maps, 3D CT/HV tracking, CT-first surfaces, or hybrid fusion.
    Configuration: sprezzatura-multi-turn-v1.
    Guide: docs/guides/surfaces/native-sheet-extract.md.

    config: --config. Configuration JSON (sprezzatura-multi-turn-v1). Required.
    output: --output. New output directory. Required.
    """
    return _run(
        "multi-turn",
        config=config,
        output=output,
        check=check,
        config_dir=config_dir,
    )


def scroll_whole_solve(
    *,
    ct: str | os.PathLike[str],
    output: str | os.PathLike[str],
    plan: str | os.PathLike[str] | None = None,
    winding_manifest: str | os.PathLike[str] | None = None,
    compact_dir: str | os.PathLike[str] | None = None,
    pairs: str | os.PathLike[str] | None = None,
    alpha_fib: float | None = None,
    min_pair_weight: float | None = None,
    huber_wsm: float | None = None,
    huber_pairs: float | None = None,
    max_lag: int | None = None,
    irls_steps: int | None = None,
    ct_voxel_um: float | None = None,
    ct_origin_xyz: str | None = None,
    frame: str | None = None,
    checkpoint: str | os.PathLike[str] | None = None,
    checkpoint_sha256: str | None = None,
    provider: str | os.PathLike[str] | None = None,
    cuda_solver: str | os.PathLike[str] | None = None,
    devices: str | None = None,
    superband_z: int | None = None,
    superband_halo: int | None = None,
    overlap_pack: int | None = None,
    delete_raw_npz: bool = False,
    prob_peaks: int | None = None,
    inpaint_passes: int | None = None,
    schwarz_sweeps: int | None = None,
    coarse_ds: int | None = None,
    out_dtype: Literal["fp32", "fp64"] | None = None,
    rtol: float | None = None,
    vram_util: float | None = None,
    precision: Literal["bf16", "fp32"] | None = None,
    layout: Literal["first", "last"] | None = None,
    algorithms: Literal["heuristic", "shared"] | None = None,
    grad_fp32: int | None = None,
    batch: int | None = None,
    readers: int | None = None,
    writers: int | None = None,
    resume: bool = False,
    check: bool = True,
) -> Result:
    """`sprezzatura scroll whole-solve`: Run Phase A compact SPZOBS1 whole-scroll packing and multi-GPU 2-level Schwarz solving.
    Guide: docs/guides/field/native-whole-scroll-cuda.md.

    ct: --ct. Input CT Zarr v2/v3 or NPY volume. Required.
    output: --output. Output run directory. Required.
    plan: --plan. Input winding-surface-scroll-v1 PLAN.json.
    winding_manifest: --winding-manifest. Existing winding_tiles.json (v1 or paged-v1) to skip inference.
    compact_dir: --compact-dir. Existing SPZOBS1 directory to skip inference and packing.
    pairs: --pairs. Optional SPZPAIR1 fibre constraints file.
    alpha_fib: --alpha-fib. Fibre constraint weight (50.0 with --pairs, 0.0 otherwise).
    min_pair_weight: --min-pair-weight. Minimum pair weight filter for --pairs. Default 0.0.
    huber_wsm: --huber-wsm. Huber threshold on WSM residuals (0 selects quadratic). Default 0.0.
    huber_pairs: --huber-pairs. Huber threshold on fibre pair residuals (0 selects quadratic). Default 0.0.
    max_lag: --max-lag. Maximum pair lag index to include from --pairs (0 to 255). Default 255.
    irls_steps: --irls-steps. IRLS outer iterations when Huber thresholds are positive. Default 1.
    ct_voxel_um: --ct-voxel-um. CT voxel spacing in micrometres (required without --plan).
    ct_origin_xyz: --ct-origin-xyz. CT physical origin X,Y,Z in micrometres. Default 0,0,0.
    frame: --frame. Optional scan frame label override.
    checkpoint: --checkpoint. WSM checkpoint path (required with --plan).
    checkpoint_sha256: --checkpoint-sha256. Trusted 64-hex SHA-256 of --checkpoint.
    provider: --provider. Trusted sprezzatura-nn executable (required with --plan).
    cuda_solver: --cuda-solver. Executable sprezzatura-scroll-cuda (or compatible legacy solver).
    devices: --devices. Comma-separated CUDA device ordinals. Default 0.
    superband_z: --superband-z. Field planes per super-band (0 selects monolithic mode). Default 0.
    superband_halo: --superband-halo. Z halo in field planes between super-bands. Default 64.
    overlap_pack: --overlap-pack. Overlap CPU packing of band k with inference of k+1 (0 or 1). Default 1.
    delete_raw_npz: --delete-raw-npz. Delete raw NPZ tiles after each SPZOBS1 pack step.
    prob_peaks: --prob-peaks. Enable 1D peak-density pitch scaling during pack (0 or 1). Default 1.
    inpaint_passes: --inpaint-passes. Harmonic inpaint passes for unobserved gaps. Default 32.
    schwarz_sweeps: --schwarz-sweeps. Red-Black 2-level Schwarz sweeps. Default 1.
    coarse_ds: --coarse-ds. Coarse downsample factor (0 selects automatic). Default 0.
    out_dtype: --out-dtype. Stitched field dtype. Default fp32.
    rtol: --rtol. Relative residual tolerance (1e-6 for fp32, 1e-8 for fp64).
    vram_util: --vram-util. Target fraction of free VRAM per GPU for band sizing. Default 0.78.
    precision: --precision. WSM inference precision. Default bf16.
    layout: --layout. WSM tensor layout. Default first.
    algorithms: --algorithms. cuDNN algorithm mode. Default heuristic.
    grad_fp32: --grad-fp32. Store WSM grad_phi_xyz in float32 (0 or 1). Default 1.
    batch: --batch. WSM inference batch size (1 to 64). Default 2.
    readers: --readers. WSM reader threads (1 to 64). Default 8.
    writers: --writers. WSM writer threads (1 to 16). Default 4.
    resume: --resume. Skip super-bands already covered by compact_manifest.json.
    """
    return _run(
        "scroll whole-solve",
        ct=ct,
        output=output,
        plan=plan,
        winding_manifest=winding_manifest,
        compact_dir=compact_dir,
        pairs=pairs,
        alpha_fib=alpha_fib,
        min_pair_weight=min_pair_weight,
        huber_wsm=huber_wsm,
        huber_pairs=huber_pairs,
        max_lag=max_lag,
        irls_steps=irls_steps,
        ct_voxel_um=ct_voxel_um,
        ct_origin_xyz=ct_origin_xyz,
        frame=frame,
        checkpoint=checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        provider=provider,
        cuda_solver=cuda_solver,
        devices=devices,
        superband_z=superband_z,
        superband_halo=superband_halo,
        overlap_pack=overlap_pack,
        delete_raw_npz=delete_raw_npz,
        prob_peaks=prob_peaks,
        inpaint_passes=inpaint_passes,
        schwarz_sweeps=schwarz_sweeps,
        coarse_ds=coarse_ds,
        out_dtype=out_dtype,
        rtol=rtol,
        vram_util=vram_util,
        precision=precision,
        layout=layout,
        algorithms=algorithms,
        grad_fp32=grad_fp32,
        batch=batch,
        readers=readers,
        writers=writers,
        resume=resume,
        check=check,
    )


def scroll_whole_extract(
    *,
    run: str | os.PathLike[str],
    levels: str,
    output: str | os.PathLike[str],
    z_band_planes: int | None = None,
    z_overlap_planes: int | None = None,
    no_sheet_lock: bool = False,
    pitch_um: float | None = None,
    offsets_um: str | None = None,
    sheet_step: float | None = None,
    audit: bool = False,
    max_error_sheets: float | None = None,
    max_stretch: float | None = None,
    check: bool = True,
) -> Result:
    """`sprezzatura scroll whole-extract`: Run Phase B multi-level sheet extraction and optional numerical audits from a Phase A receipt.
    Guide: docs/guides/field/native-whole-scroll-cuda.md.

    run: --run. Phase A output directory containing PHASE_A_RECEIPT.json. Required.
    levels: --levels. Comma-separated target levels or auto:N across [p05, p95]. Required.
    output: --output. Output sheets directory. Required.
    z_band_planes: --z-band-planes. Extraction Z-band height in field planes (0 selects monolithic). Default 72.
    z_overlap_planes: --z-overlap-planes. Overlap between Z extraction bands in field planes. Default 16.
    no_sheet_lock: --no-sheet-lock. Disable bounded CT sheet locking during extraction.
    pitch_um: --pitch-um. Output raster pitch in micrometres (defaults to CT spacing).
    offsets_um: --offsets-um. Comma-separated normal sampling offsets in micrometres (defaults to -p,0,+p).
    sheet_step: --sheet-step. Raw field units per turn. Default 1.0.
    audit: --audit. Run verify-tifxyz and audit-surface on every extracted sheet or tile.
    max_error_sheets: --max-error-sheets. Surface audit projection tolerance in sheets. Default 0.05.
    max_stretch: --max-stretch. Surface audit stretch tolerance. Default 2.0.
    """
    return _run(
        "scroll whole-extract",
        run=run,
        levels=levels,
        output=output,
        z_band_planes=z_band_planes,
        z_overlap_planes=z_overlap_planes,
        no_sheet_lock=no_sheet_lock,
        pitch_um=pitch_um,
        offsets_um=offsets_um,
        sheet_step=sheet_step,
        audit=audit,
        max_error_sheets=max_error_sheets,
        max_stretch=max_stretch,
        check=check,
    )


__all__ = [
    "assemble_patches",
    "audit_surface",
    "benchmark",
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
    "extract_sheet",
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
    "logs",
    "materialize_predictions",
    "mesh",
    "mesh_ct_chunks",
    "mesh_store",
    "micrometre_mesh",
    "monitor",
    "multi_turn",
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
    "reconstruct",
    "recover_chart",
    "recover_field",
    "recover_tiles",
    "remote_call",
    "remote_list",
    "render",
    "report",
    "resources_inspect",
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
    "scroll_whole_extract",
    "scroll_whole_solve",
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
