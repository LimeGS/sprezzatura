"""Whole-scroll fields from overlapping field-prior tiles, and full-resolution CT renders.

``winding-field scroll`` splits one scroll into overlapping ``run`` tiles on a single
global field grid, runs them, merges them into one chunk checkpoint that the existing
readers (``open_field``, ``prepared mesh``/``surfaces``) accept, and renders single
meshes against CT at a chosen pitch and level:

    counted-density  sheet density counted on Lasagna cos (October recipe) as a manifest
    plan      choose tile ROIs on one global grid and write TILES.json
    tiles     run/continue the planned tiles with bounded local concurrency
    merge     blend tiles into MERGED/field/CHECKPOINT.json, FIELD.json, LEVELS.json
    render-ct flatten and render one mesh bundle against CT at --render-pitch-um

Every tile is an ordinary ``winding-field run`` (imported fibres and Lasagna,
``--field-prior`` coarse field, ``--field-scope supported``); nothing here changes
how a tile is solved. The merge is not a global solve: tiles are first levelled against
each other on the nodes they share (one constant and one tilt per tile, all overlaps
solved together), then blended. Seams are measured and reported, never certified.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Literal

import numpy as np

from . import winding_surface_scroll
from .util import atomic_json, digest

from .scroll_afv import (
    _afv_geometry_and_bounds as _afv_geometry_and_bounds,
    _afv_box_supported as _afv_box_supported,
    split_afv as split_afv,
    AFV_APPLICATION_ID as AFV_APPLICATION_ID,
)
from .scroll_files import (
    _json as _json,
    PLAN_SCHEMA as PLAN_SCHEMA,
    MERGE_SCHEMA as MERGE_SCHEMA,
    JOINS as JOINS,
    FIELD_CHUNK as FIELD_CHUNK,
    OVERLAP_STEP as OVERLAP_STEP,
    DEFAULT_OVERLAP as DEFAULT_OVERLAP,
    SEAM_BINS as SEAM_BINS,
)
from .scroll_geometry import (
    _indexed_mesh as _indexed_mesh,
    DecimationRefused as DecimationRefused,
    _collapsible as _collapsible,
    decimate_bundle as decimate_bundle,
    decimate_arrays as decimate_arrays,
    micrometre_bundle as micrometre_bundle,
    mesh_ct_chunks as mesh_ct_chunks,
    prefetch_ct as prefetch_ct,
)
from .scroll_merge import (
    _check_winding_fields,
    _tile_done as _tile_done,
    _ramp as _ramp,
    _encode as _encode,
    _Tile as _Tile,
    tile_correction as tile_correction,
    _tile_sign as _tile_sign,
    _join_map as _join_map,
    _observed_gradient as _observed_gradient,
    pair_sign_coupling as pair_sign_coupling,
    _tile_anchor_stats as _tile_anchor_stats,
    _tile_radial_flux as _tile_radial_flux,
    _solve_component_z2_signs as _solve_component_z2_signs,
    _sync_join_signs as _sync_join_signs,
    pair_moments as pair_moments,
    join_tiles as join_tiles,
    _spawn as _spawn,
    _worker_init as _worker_init,
    _worker_tile as _worker_tile,
    _correction as _correction,
    _merge_chunk as _merge_chunk,
    _percentile as _percentile,
    merge as merge,
    CORRECTION_STEP as CORRECTION_STEP,
    JOIN_STEP as JOIN_STEP,
    JOIN_MINIMUM as JOIN_MINIMUM,
    JOIN_TILT_WEIGHT as JOIN_TILT_WEIGHT,
    _WORKER as _WORKER,
)


def _integer_ratio(field_um, level_um):
    ratio = field_um / level_um
    nearest = round(ratio)
    if nearest < 1 or abs(ratio - nearest) > 1e-9 * ratio:
        raise ValueError(
            f"field spacing {field_um} µm must be a whole multiple of the CT level spacing "
            f"{level_um} µm so tiles share one grid"
        )
    return int(nearest)


# --- plan -------------------------------------------------------------------------------


def tile_ranges(nodes, core, overlap):
    """Inclusive node ranges per axis: cores partition [0, nodes); tiles add overlap.

    ``core`` is the largest core. The axis takes as few tiles as that allows, and their
    cores share its 64-node chunks evenly, the larger ones last (the last chunk may be
    partial). A plain ``core`` + remainder split left a narrow tile beside a wide one:
    on the 2026-11-25 PHerc0175A dry-run box (256 nodes, overlap 32), cores 192 + 64
    (tile edges 224 / 96) put 9.31% of seam nodes over half a winding apart, and cores
    128 + 128 (edges 160 / 160) 1.77%.
    """
    if core % FIELD_CHUNK or core <= 0:
        raise ValueError(f"tile nodes must be positive multiples of {FIELD_CHUNK}")
    if overlap % OVERLAP_STEP or overlap < 0:
        raise ValueError(f"overlap nodes must be nonnegative multiples of {OVERLAP_STEP}")
    count = -(-nodes // core)
    base, extra = divmod(-(-nodes // FIELD_CHUNK), count)
    starts = [0]
    for k in range(count - 1):
        starts.append(starts[-1] + (base + (k >= count - extra)) * FIELD_CHUNK)
    out = []
    for k, start in enumerate(starts):
        end = (starts[k + 1] if k + 1 < count else nodes) - 1
        out.append(
            dict(
                core=(start, end),
                nodes=(max(0, start - overlap), min(nodes - 1, end + overlap)),
            )
        )
    if len(out) > 1 and out[-1]["nodes"][1] - out[-1]["nodes"][0] < 1:
        raise ValueError("last tile has fewer than two nodes; change --tile-nodes")
    return out


def global_grid(bounds, ratio, level_spacing_um, origin_xyz):
    """Global node grid over selected-level voxel bounds (ZYX, exclusive upper)."""
    lo = np.asarray(bounds[0::2], np.int64)
    hi = np.asarray(bounds[1::2], np.int64)
    if (hi <= lo).any():
        raise ValueError("bounds must be increasing z0 z1 y0 y1 x0 x1")
    shape = (hi - 1 - lo) // ratio + 1
    if (shape < 2).any():
        raise ValueError("bounds give fewer than two field nodes on an axis")
    spacing = float(level_spacing_um) * ratio
    origin = [float(origin_xyz[2 - i]) + int(lo[i]) * float(level_spacing_um) for i in range(3)]
    return dict(
        voxel_lo_zyx=lo.tolist(),
        ratio=int(ratio),
        shape_zyx=shape.tolist(),
        origin_zyx_um=origin,
        spacing_um=spacing,
    )


def _coarse_supported(coarse, grid, nodes_lo, nodes_hi):
    """True when the coarse field's observed support touches this tile's box."""
    if coarse is None:
        return True
    source, geometry = coarse
    spacing = np.asarray(geometry["spacing_xyz"], float)[::-1]
    origin = np.asarray(geometry["origin_xyz"], float)[::-1]
    lo_um = np.asarray(grid["origin_zyx_um"]) + np.asarray(nodes_lo) * grid["spacing_um"]
    hi_um = np.asarray(grid["origin_zyx_um"]) + np.asarray(nodes_hi) * grid["spacing_um"]
    first = np.maximum(0, np.floor((lo_um - origin) / spacing).astype(np.int64))
    last = np.minimum(
        np.asarray(source.shape) - 1, np.ceil((hi_um - origin) / spacing).astype(np.int64)
    )
    if (last < first).any():
        return False
    _, valid = source.read(first.tolist(), (last + 1).tolist())
    return bool(valid.any())


# --- tile size from GPU memory ------------------------------------------------------------

# A tile solved as one block holds its whole system on one GPU. Model, in float64: 121 bytes
# per node and 419 per fibre constraint row (the one-block PHerc0175A coarse), 25 %
# allocator overhead, plus the CUDA context. Fibre rows per node grow with the square of
# the field spacing (rows ~ fibre length / spacing, nodes ~ volume / spacing^3); at 34.56 um
# the densest measured PHerc0175A tile had 0.045 (752,370 rows on 256^3 nodes, 3.1 GB peak
# on the GPU), taken here with 1.5x margin. The model predicts 3.6 GB for that tile.
BYTES_PER_NODE = 121.0
BYTES_PER_FIBRE_ROW = 419.0
FIBRE_ROWS_PER_NODE_34UM = 0.045 * 1.5
ALLOCATOR_OVERHEAD = 1.25
GPU_RESERVE_BYTES = 0.5e9
GPU_USABLE = 0.85
# One block per tile: the solver settings the 34.56 um tiles were measured with.
ONE_BLOCK_RUN_ARGS = ("--rtol", "1e-7", "--maxiter", "50000", "--nonconvergence-policy", "continue")
# AMG (smoothed aggregation, built on the solve device) adds its hierarchy to the Jacobi
# footprint. Measured on a real 192^3 PHerc0175A tile (fibre weight 1000, one block, rtol
# 1e-7, GTX 1660): AMG peaked at 620 bytes per node on the GPU and 1,386 on the host
# (Jacobi: 183 and 415), and needed 618 CG iterations against Jacobi's 5,586, but each
# V-cycle iteration costs ~12x a Jacobi one: 196 s of solve against 142 s. Strong fibre
# pairs weaken the aggregation (41 iterations on a 128^3 tile with weak fibres), so Jacobi
# is the default and AMG stays opt-in (--tile-preconditioner auto or amg).
AMG_HIERARCHY_BYTES_PER_NODE = 350.0
# Below this tile edge the AMG setup is not paid back: auto uses Jacobi for smaller tiles.
AMG_MIN_TILE_NODES = 192
TILE_PRECONDITIONERS = ("auto", "amg", "jacobi")
TILE_KERNELS = ("eager", "fused", "native")


def tile_bytes_per_node(spacing_um, preconditioner="jacobi"):
    rows = FIBRE_ROWS_PER_NODE_34UM * (float(spacing_um) / 34.56) ** 2
    extra = AMG_HIERARCHY_BYTES_PER_NODE if preconditioner == "amg" else 0.0
    return ALLOCATOR_OVERHEAD * (BYTES_PER_NODE + extra + BYTES_PER_FIBRE_ROW * rows)


def auto_tile_nodes(memory_bytes, spacing_um, overlap, preconditioner="jacobi"):
    """Largest core (a multiple of 64 nodes) whose tile, core + 2*overlap nodes per axis,
    fits ``memory_bytes`` of GPU memory when solved as one block with ``preconditioner``."""
    per_node = tile_bytes_per_node(spacing_um, preconditioner)
    usable = GPU_USABLE * float(memory_bytes) - GPU_RESERVE_BYTES
    edge = int((max(usable, 0.0) / per_node) ** (1.0 / 3.0) + 1e-9)
    core = (edge - 2 * overlap) // FIELD_CHUNK * FIELD_CHUNK
    if core < FIELD_CHUNK:
        raise ValueError(
            f"{memory_bytes / 2**30:.1f} GiB per tile cannot hold a {FIELD_CHUNK}-node core "
            f"plus {overlap} overlap nodes per side as one block; use a larger GPU, fewer "
            "--jobs-per-gpu, a smaller --overlap-nodes or an explicit --tile-nodes"
        )
    tile = core + 2 * overlap
    return core, dict(
        preconditioner=preconditioner,
        bytes_per_node=per_node,
        tile_nodes_per_axis=tile,
        estimated_peak_bytes=tile**3 * per_node + GPU_RESERVE_BYTES,
    )


def auto_tile_size(memory_bytes, spacing_um, overlap, preconditioner="auto"):
    """Tile core and sizing for one GPU share. ``auto``: AMG with the largest tile that fits
    its memory model, as long as the tile is at least AMG_MIN_TILE_NODES per axis; below
    that, Jacobi with the largest tile that fits Jacobi's (smaller) footprint."""
    if preconditioner not in TILE_PRECONDITIONERS:
        raise ValueError(f"tile preconditioner must be one of {', '.join(TILE_PRECONDITIONERS)}")
    if preconditioner != "auto":
        return auto_tile_nodes(memory_bytes, spacing_um, overlap, preconditioner)
    try:
        core, sizing = auto_tile_nodes(memory_bytes, spacing_um, overlap, "amg")
    except ValueError:
        core, sizing = None, None
    if core is not None and sizing["tile_nodes_per_axis"] >= AMG_MIN_TILE_NODES:
        return core, sizing
    return auto_tile_nodes(memory_bytes, spacing_um, overlap, "jacobi")


def visible_gpus():
    """[(id, total memory bytes)] of the GPUs a child process may use.

    Queried in a short-lived interpreter so this process never holds a CUDA context.
    Ids follow CUDA_VISIBLE_DEVICES when it is set.
    """
    code = (
        "import json, torch\n"
        "n = torch.cuda.device_count() if torch.cuda.is_available() else 0\n"
        "print(json.dumps([torch.cuda.get_device_properties(i).total_memory for i in range(n)]))"
    )
    try:
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=True
        )
        memory = [int(v) for v in json.loads(done.stdout.strip().splitlines()[-1])]
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return []
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = (
        [v.strip() for v in visible.split(",") if v.strip()]
        if visible
        else [str(i) for i in range(len(memory))]
    )
    return list(zip(ids, memory))


_WINDING_PLAN_FLAGS = (
    ("winding_model_path", "--winding-model-path", lambda v: str(Path(v).resolve())),
    ("winding_tiles", "--winding-tiles", lambda v: str(Path(v).resolve())),
    ("winding_tile_size", "--winding-tile-size", str),
    ("winding_tile_stride", "--winding-tile-stride", str),
    ("phase_pair_weight", "--phase-pair-weight", repr),
    ("max_phase_span_turns", "--max-phase-span-turns", repr),
    ("embedding_pair_weight", "--embedding-pair-weight", repr),
    ("embedding_min_cosine", "--embedding-min-cosine", repr),
    ("afv_cut_phase_turns", "--afv-cut-phase-turns", repr),
    ("afv_cut_min_cosine", "--afv-cut-min-cosine", repr),
)


@dataclass(frozen=True, kw_only=True)
class ScrollPlan:
    """One global lattice, physical CT source and registered fibres."""

    source: str
    voxel_um: float
    field_spacing_um: float
    fibres: str
    output: str
    level: int = 0
    stride: int | None = None
    bounds: tuple[int, int, int, int, int, int] | None = None
    tile_nodes: int | str = "auto"
    gpu_memory_gib: float | None = None
    jobs_per_gpu: int = 1
    tile_preconditioner: Literal["jacobi", "amg", "auto"] = "jacobi"
    tile_kernel: Literal["eager", "fused", "native"] = "eager"
    tile_dtype: Literal["float32", "float64"] | None = None
    overlap_nodes: int = DEFAULT_OVERLAP
    surface_model: Literal["lasagna", "winding-surface"] = "lasagna"
    coarse: str | None = None
    fibres_geometry: str | None = None
    lasagna_input: str | None = None
    winding_model_path: str | None = None
    winding_tiles: str | None = None
    winding_tile_size: int | None = None
    winding_tile_stride: int | None = None
    phase_pair_weight: float | None = None
    max_phase_span_turns: float | None = None
    embedding_pair_weight: float | None = None
    embedding_min_cosine: float | None = None
    afv_cut_phase_turns: float | None = None
    afv_cut_min_cosine: float | None = None
    winding_inference: Literal["scroll", "tile"] = "scroll"
    winding_overlap: int | None = None
    winding_batch: int | None = None
    winding_air_max: float | None = None
    winding_compile: bool = False
    sweeps: int = 8
    device: str = "cuda"
    threads: int = 2
    import_workers: int = 0
    run_arg: tuple[str, ...] | None = None
    split_fibres: bool = True

    def execute(self) -> dict[str, Any]:
        if (
            self.tile_kernel not in TILE_KERNELS
            or self.tile_preconditioner not in TILE_PRECONDITIONERS
        ):
            raise ValueError("invalid tile kernel or preconditioner")
        if self.tile_dtype not in (None, "float32", "float64"):
            raise ValueError("invalid tile dtype")
        if self.bounds is not None and len(self.bounds) != 6:
            raise ValueError("bounds must contain six CT coordinates")
        if self.stride is not None and self.stride <= 0:
            raise ValueError("stride must be positive")
        return plan(self)


@dataclass(frozen=True, kw_only=True)
class ScrollTiles:
    """Run the same isolated tile workers for CLI and Python clients."""

    plan: str
    jobs: int | None = None
    gpus: str | None = None
    ids: tuple[str, ...] | None = None
    executable: tuple[str, ...] | None = None
    cache: str | None = None
    cleanup_surface_cache: bool = False

    def execute(self) -> dict[str, Any]:
        if self.jobs is not None and self.jobs < 1:
            raise ValueError("tile jobs must be positive")
        return run_tiles(self)


@dataclass(frozen=True, kw_only=True)
class ScrollMerge:
    """Publish one blended field plus overlap diagnostics."""

    plan: str
    output: str
    workers: int = max(1, (os.cpu_count() or 2) // 2)
    allow_missing: bool = False
    join: Literal["overlap", "coarse", "none"] = "overlap"
    coarse_sigma_mm: float = 0.5

    def execute(self) -> dict[str, Any]:
        if self.join not in JOINS or self.workers < 1:
            raise ValueError("invalid merge method or worker count")
        return merge(self)


def plan(args):
    from .surface_sources import FieldSource
    from .workflow import open_volume

    surface_model = getattr(args, "surface_model", "lasagna")
    if surface_model not in ("lasagna", "winding-surface"):
        raise ValueError("invalid --surface-model")
    winding_set = [
        attr for attr, _, _ in _WINDING_PLAN_FLAGS if getattr(args, attr, None) is not None
    ]
    if surface_model == "lasagna":
        if not getattr(args, "coarse", None) or not getattr(args, "lasagna_input", None):
            raise ValueError("lasagna scroll plans require --coarse and --lasagna-input")
        if winding_set:
            raise ValueError("--surface-model lasagna conflicts with winding-surface options")
    else:
        if getattr(args, "winding_inference", "scroll") not in ("scroll", "tile"):
            raise ValueError("--winding-inference must be scroll or tile")
        if getattr(args, "lasagna_input", None):
            raise ValueError("--surface-model winding-surface conflicts with --lasagna-input")
        if getattr(args, "winding_tiles", None) and any(
            getattr(args, k, None) is not None
            for k in ("winding_model_path", "winding_tile_size", "winding_tile_stride")
        ):
            raise ValueError(
                "--winding-tiles conflicts with --winding-model-path, --winding-tile-size and --winding-tile-stride"
            )

    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError("plan output must be a new directory")
    volume = open_volume(
        dict(
            source=args.source,
            voxel_um=args.voxel_um,
            level=args.level,
            cache=str(output.parent / (output.name + ".ct-cache")),
        )
    )
    try:
        spacing = np.asarray(volume.spacing_xyz, float)
        if not np.allclose(spacing, spacing[0], rtol=1e-9, atol=0):
            raise ValueError("scroll tiles require isotropic CT spacing")
        ratio = _integer_ratio(args.field_spacing_um, float(spacing[0]))
        # The per-tile winding path infers on its own CT-resolution grid; the scroll path
        # imports field-node windows, so its tiles prepare observations at the field ratio.
        scroll_winding = (
            surface_model == "winding-surface"
            and getattr(args, "winding_inference", "scroll") == "scroll"
            and not getattr(args, "winding_tiles", None)
        )
        stride = (
            args.stride
            if args.stride is not None
            else (1 if surface_model == "winding-surface" and not scroll_winding else ratio)
        )
        if scroll_winding and stride != ratio:
            raise ValueError("--winding-inference scroll prepares tiles at the field ratio")
        frame = digest(volume.identity)
        volume_origin = list(volume.origin_xyz)
        if ratio % stride:
            raise ValueError("--stride must divide the field/CT spacing ratio")
        shape = list(volume.shape)
        bounds = args.bounds or [0, shape[0], 0, shape[1], 0, shape[2]]
        for i in range(3):
            if not 0 <= bounds[2 * i] < bounds[2 * i + 1] <= shape[i]:
                raise ValueError("bounds outside the selected CT level")
        grid = global_grid(bounds, ratio, float(spacing[0]), volume.origin_xyz)
        ct = dict(
            source=str(args.source),
            voxel_um=args.voxel_um,
            level=args.level,
            level_spacing_um=float(spacing[0]),
            shape_zyx=shape,
            identity_sha256=hashlib.sha256(
                json.dumps(volume.identity, sort_keys=True, default=str).encode()
            ).hexdigest(),
        )
    finally:
        close = getattr(volume, "close", None)
        if close:
            close()

    coarse_dir = Path(args.coarse).resolve() if getattr(args, "coarse", None) else None
    coarse_meta = _json(coarse_dir / "FIELD.json") if coarse_dir is not None else None
    coarse = (
        FieldSource(
            dict(
                kind="chunks",
                path=str(coarse_dir / "field/CHECKPOINT.json"),
                sha256=coarse_meta["checkpoint_sha256"],
                support_policy="observed",
            ),
            coarse_meta["geometry"],
            # Hold the decoded coarse in memory across tiles: a one-block coarse is a single
            # chunk (PHerc0175A: 625 x 404 x 482 nodes, ~1.1 GB decoded); with a smaller budget
            # every tile decoded it again (336 tiles: 48 min of planning instead of seconds).
            cache_bytes=4 << 30,
        )
        if coarse_dir is not None
        else None
    )
    afv_geom = getattr(args, "fibres_geometry", None)
    afv_precomputed = (
        _afv_geometry_and_bounds(args.fibres, geometry_path=afv_geom) if coarse is None else None
    )

    tile_memory = None
    tile_nodes = args.tile_nodes
    if str(tile_nodes) == "auto":
        if args.gpu_memory_gib:
            memory = float(args.gpu_memory_gib) * 2**30
            source = "--gpu-memory-gib"
        else:
            gpus = visible_gpus()
            if not gpus:
                raise ValueError(
                    "--tile-nodes auto needs a visible GPU or --gpu-memory-gib (the memory of "
                    "each GPU that will run the tiles)"
                )
            memory = min(m for _, m in gpus)
            source = f"smallest of {len(gpus)} visible GPUs"
        if args.jobs_per_gpu < 1:
            raise ValueError("--jobs-per-gpu must be at least 1")
        tile_nodes, sizing = auto_tile_size(
            memory / args.jobs_per_gpu,
            grid["spacing_um"],
            args.overlap_nodes,
            args.tile_preconditioner,
        )
        tile_memory = dict(
            mode="auto",
            gpu_memory_bytes=int(memory),
            source=source,
            jobs_per_gpu=int(args.jobs_per_gpu),
            core_nodes=int(tile_nodes),
            **sizing,
        )
    else:
        tile_nodes = int(tile_nodes)
    # Fixed-size tiles are solved in 64-node blocks, where the AMG setup does not pay off.
    preconditioner = (
        tile_memory["preconditioner"]
        if tile_memory
        else ("jacobi" if args.tile_preconditioner == "auto" else args.tile_preconditioner)
    )
    precision = getattr(args, "tile_dtype", None)
    if precision is not None and args.tile_kernel != "native":
        raise ValueError("--tile-dtype requires --tile-kernel native")
    if precision == "float32" and preconditioner != "jacobi":
        raise ValueError("native float32 tiles require --tile-preconditioner jacobi")
    if args.tile_kernel == "native" and preconditioner != "jacobi" and args.device != "cpu":
        raise ValueError("native tiles on CUDA require --tile-preconditioner jacobi")
    axes = [tile_ranges(n, tile_nodes, args.overlap_nodes) for n in grid["shape_zyx"]]
    grid_origin_xyz = np.asarray(grid["origin_zyx_um"])[::-1]
    margin_um = 2 * grid["spacing_um"]
    tiles = []
    if coarse is not None:
        with coarse:
            for key in itertools.product(*(range(len(a)) for a in axes)):
                nodes_lo = [axes[i][k]["nodes"][0] for i, k in enumerate(key)]
                nodes_hi = [axes[i][k]["nodes"][1] for i, k in enumerate(key)]
                core_lo = [axes[i][k]["core"][0] for i, k in enumerate(key)]
                core_hi = [axes[i][k]["core"][1] for i, k in enumerate(key)]
                roi = []
                for i in range(3):
                    start = grid["voxel_lo_zyx"][i] + nodes_lo[i] * ratio
                    roi += [start, grid["voxel_lo_zyx"][i] + nodes_hi[i] * ratio + 1]
                tiles.append(
                    dict(
                        id="-".join(f"{k:03d}" for k in key),
                        key=list(key),
                        nodes_lo=nodes_lo,
                        nodes_hi=nodes_hi,
                        core_lo=core_lo,
                        core_hi=core_hi,
                        roi=roi,
                        supported=_coarse_supported(
                            (coarse, coarse_meta["geometry"]), grid, nodes_lo, nodes_hi
                        ),
                    )
                )
    else:
        for key in itertools.product(*(range(len(a)) for a in axes)):
            nodes_lo = [axes[i][k]["nodes"][0] for i, k in enumerate(key)]
            nodes_hi = [axes[i][k]["nodes"][1] for i, k in enumerate(key)]
            core_lo = [axes[i][k]["core"][0] for i, k in enumerate(key)]
            core_hi = [axes[i][k]["core"][1] for i, k in enumerate(key)]
            roi = []
            for i in range(3):
                start = grid["voxel_lo_zyx"][i] + nodes_lo[i] * ratio
                roi += [start, grid["voxel_lo_zyx"][i] + nodes_hi[i] * ratio + 1]
            t_lo_um = grid_origin_xyz + np.asarray(nodes_lo)[::-1] * grid["spacing_um"]
            t_hi_um = grid_origin_xyz + np.asarray(nodes_hi)[::-1] * grid["spacing_um"]
            tiles.append(
                dict(
                    id="-".join(f"{k:03d}" for k in key),
                    key=list(key),
                    nodes_lo=nodes_lo,
                    nodes_hi=nodes_hi,
                    core_lo=core_lo,
                    core_hi=core_hi,
                    roi=roi,
                    supported=_afv_box_supported(afv_precomputed, t_lo_um, t_hi_um, margin_um),
                )
            )
    if surface_model == "lasagna":
        run_args = [
            "--source", str(args.source),
            "--voxel-um", repr(args.voxel_um),
            "--level", str(args.level),
            "--stride", str(stride),
            "--field-spacing-um", repr(args.field_spacing_um),
            "--fibres", str(Path(args.fibres).resolve()),
            "--lasagna-input", str(Path(args.lasagna_input).resolve()),
            "--field-prior", str(coarse_dir),
            "--field-scope", "supported",
            # Tiles orient sheets from the scroll centre and use the coarse's spacing.
            "--field-prior-calibration", "inherit",
            "--sweeps", str(1 if tile_memory else args.sweeps),
            "--device", args.device,
            "--threads", str(args.threads),
            "--import-workers", str(args.import_workers),
            "--until", "field",
        ]  # fmt: skip
        if afv_geom:
            run_args += ["--fibres-geometry", str(Path(afv_geom).resolve())]
    else:
        run_args = [
            "--source", str(args.source),
            "--voxel-um", repr(args.voxel_um),
            "--level", str(args.level),
            "--stride", str(stride),
            "--field-spacing-um", repr(args.field_spacing_um),
            "--prediction", "winding-surface",
            "--field-orientation", "tile-sync",
            "--fibres", str(Path(args.fibres).resolve()),
        ]  # fmt: skip
        if afv_geom:
            run_args += ["--fibres-geometry", str(Path(afv_geom).resolve())]
        if coarse_dir is not None:
            run_args += [
                "--field-prior", str(coarse_dir),
                "--field-scope", "supported",
                "--field-prior-calibration", "inherit",
            ]  # fmt: skip
        scroll_flags = ("winding_model_path", "winding_tile_size", "winding_tile_stride")
        if scroll_winding:
            manifest = output / winding_surface_scroll.ROOT / "winding_tiles.json"
            run_args += ["--winding-tiles", str(manifest)]
        for attr, flag, fmt in _WINDING_PLAN_FLAGS:
            val = getattr(args, attr, None)
            if val is not None and not (scroll_winding and attr in scroll_flags):
                run_args += [flag, fmt(val)]
        run_args += [
            "--sweeps", str(1 if tile_memory else args.sweeps),
            "--device", args.device,
            "--threads", str(args.threads),
            "--import-workers", str(args.import_workers),
            "--until", "field",
        ]  # fmt: skip
    if tile_memory:
        # One block per tile: the largest tile edge is the solver block.
        edge = max(t["nodes_hi"][i] - t["nodes_lo"][i] + 1 for t in tiles for i in range(3))
        run_args += ["--field-chunk", str(edge), *ONE_BLOCK_RUN_ARGS]
    if preconditioner == "amg":
        run_args += ["--preconditioner", "amg"]
    if args.tile_kernel != "eager":
        run_args += ["--field-kernel", args.tile_kernel]
    if precision is not None:
        run_args += ["--field-dtype", precision]
    run_args += list(args.run_arg or [])
    document = dict(
        schema=PLAN_SCHEMA,
        created_unix=time.time(),
        ct=ct,
        grid=grid,
        field_chunk=FIELD_CHUNK,
        tile_nodes=tile_nodes,
        overlap_nodes=args.overlap_nodes,
        tile_memory=tile_memory,
        coarse=(
            dict(path=str(coarse_dir), checkpoint_sha256=coarse_meta["checkpoint_sha256"])
            if coarse_dir is not None
            else None
        ),
        run_args=run_args,
        tiles=tiles,
    )
    if surface_model == "winding-surface":
        document["surface_model"] = "winding-surface"
    output.mkdir(parents=True)
    if scroll_winding:
        size = args.winding_tile_size
        overlap = args.winding_overlap
        if overlap is None and args.winding_tile_stride is not None:
            overlap = (size or winding_surface_scroll.DEFAULT_WINDOW) - args.winding_tile_stride
        _, windows = winding_surface_scroll.plan_section(
            output,
            grid,
            tiles,
            volume_shape=shape,
            voxel_spacing_um=float(spacing[0]),
            origin_xyz=volume_origin,
            frame=frame,
            model_path=args.winding_model_path,
            window=size,
            overlap=overlap,
            batch=args.winding_batch,
            air_max=args.winding_air_max,
            compile_model=args.winding_compile,
        )
        document["winding_surface"] = dict(
            plan=f"{winding_surface_scroll.ROOT}/PLAN.json",
            manifest=f"{winding_surface_scroll.ROOT}/winding_tiles.json",
            windows=windows,
        )
    supported_tiles = [t for t in tiles if t["supported"]]
    if args.split_fibres and supported_tiles:
        origin = np.asarray(grid["origin_zyx_um"])[::-1]
        boxes = {
            t["id"]: (
                origin + np.asarray(t["nodes_lo"])[::-1] * grid["spacing_um"],
                origin + np.asarray(t["nodes_hi"])[::-1] * grid["spacing_um"],
            )
            for t in supported_tiles
        }
        split = split_afv(
            args.fibres,
            boxes,
            output / "fibres",
            margin_um,
            geometry_path=afv_geom,
            precomputed=afv_precomputed,
        )
        for tile in supported_tiles:
            tile["fibres"] = split[tile["id"]]
    atomic_json(output / "TILES.json", document)
    supported = len(supported_tiles)
    return dict(
        status="PLANNED",
        plan=str(output / "TILES.json"),
        grid_shape_zyx=grid["shape_zyx"],
        spacing_um=grid["spacing_um"],
        tiles=len(tiles),
        supported_tiles=supported,
    )


# --- tiles ------------------------------------------------------------------------------


def _run_until(run_args):
    """The stage a tile run stops after: the last --until wins, as in argparse."""
    until = "field"
    for k, arg in enumerate(run_args):
        if arg == "--until" and k + 1 < len(run_args):
            until = run_args[k + 1]
        elif arg.startswith("--until="):
            until = arg.split("=", 1)[1]
    return until


def _tile_prepared(run, until):
    """True when a plan that stops before the field (e.g. --run-arg=--until=fibres) left
    this tile at that stage: its inputs are ready for `scroll tiles` to solve later."""
    if until == "field":
        return False
    try:
        state = _json(run / "RUN.json")
    except (OSError, ValueError):
        return False
    return until in state.get("stages", {})


def _cleanup_tile_surface_cache(run):
    tiles_dir = Path(run) / "winding-surface-source" / "tiles"
    if not tiles_dir.is_dir():
        return
    for item in tiles_dir.glob("*.npz"):
        item.unlink(missing_ok=True)


def _plan_volume(root, document, name, cache=None):
    """Open the plan's CT: the shared ``cache`` when given, honouring a planned ``--offline``."""
    from .workflow import open_volume

    ct = document["ct"]
    return open_volume(
        dict(
            source=ct["source"],
            voxel_um=ct["voxel_um"],
            level=ct["level"],
            cache=str(Path(cache).resolve() if cache else Path(root) / "cache" / name),
            offline="--offline" in document.get("run_args", []),
        )
    )


def scroll_surface(args):
    """``scroll surface``: the plan's whole-scroll winding-surface inference."""
    root = Path(args.plan).resolve()
    document = _json(root / "TILES.json")
    if not document.get("winding_surface"):
        raise ValueError("this plan infers winding-surface per tile (--winding-inference tile)")
    if args.shard is None:
        gpus = (
            [g.strip() for g in args.gpus.split(",") if g.strip()]
            if args.gpus is not None
            else [g for g, _ in visible_gpus()]
        )
        return winding_surface_scroll.infer(
            root,
            gpus=gpus,
            executable=args.executable,
            device="cuda" if gpus else "cpu",
            volume=None if gpus else _plan_volume(root, document, "winding-surface", args.cache),
            cache=args.cache,
        )
    if not 0 <= args.shard < args.shards:
        raise ValueError("--shard must lie in 0..--shards-1")
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if os.environ.get("WINDING_SHARD_CUDA") == "1" and device != "cuda":
        raise ValueError("the requested winding shard has no visible CUDA device")
    volume = _plan_volume(root, document, f"winding-surface-{args.shard:03d}", args.cache)
    try:
        return winding_surface_scroll.run_shard(
            root,
            args.shard,
            args.shards,
            volume=volume,
            device=device,
            log=lambda line: print(line, file=sys.stderr, flush=True),
        )
    finally:
        close = getattr(volume, "close", None)
        if close:
            close()


def run_tiles(args):
    root = Path(args.plan).resolve()
    document = _json(root / "TILES.json")
    if document.get("schema") != PLAN_SCHEMA:
        raise ValueError("not a scroll tile plan")
    wanted = set(args.ids or [])
    queue = [t for t in document["tiles"] if t["supported"] and (not wanted or t["id"] in wanted)]
    for name in ("tiles", "logs", "status", "cache"):
        (root / name).mkdir(exist_ok=True)
    executable = (
        list(args.executable) if args.executable else [sys.executable, "-m", "winding_field"]
    )
    run_args = list(document.get("run_args", []))
    cleanup_surface = bool(getattr(args, "cleanup_surface_cache", False))
    on_cpu = "--device" in run_args and run_args[run_args.index("--device") + 1].startswith("cpu")
    if args.gpus is not None:
        gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    else:
        gpus = [] if on_cpu else [g for g, _ in visible_gpus()]
    until = _run_until(run_args)
    if document.get("winding_surface") and queue:
        surface = winding_surface_scroll.infer(
            root,
            import_native=True,
            gpus=gpus,
            executable=executable,
            device="cpu" if on_cpu else "cuda",
            volume=None if gpus else _plan_volume(root, document, "winding-surface", args.cache),
            cache=args.cache,
        )
        if surface["status"] != "READY":
            return dict(
                status="INCOMPLETE",
                winding_surface=surface,
                jobs=0,
                gpus=gpus,
                DONE=0,
                PREPARED=0,
                FAILED=0,
                STOPPED=0,
            )
        _check_winding_fields(root, queue)
    per_gpu = int((document.get("tile_memory") or {}).get("jobs_per_gpu", 1))
    jobs = args.jobs or (len(gpus) * per_gpu if gpus else 1)
    # Each tile process sees one GPU; tiles go to the least loaded one.
    load = {g: 0 for g in gpus}
    running = {}
    results = {}
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        for tile_id in running:
            (root / "tiles" / tile_id / "STOP").touch()

    previous = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        pending = list(queue)
        while pending or running:
            while pending and len(running) < jobs and not stopping:
                tile = pending.pop(0)
                run = root / "tiles" / tile["id"]
                if _tile_done(run):
                    if cleanup_surface:
                        _cleanup_tile_surface_cache(run)
                    results[tile["id"]] = "DONE"
                    continue
                if (run / "RUN.json").exists():
                    command = executable + ["field", str(run)]
                else:
                    roi = [str(v) for v in tile["roi"]]
                    run_args = list(document["run_args"])
                    if "fibres" in tile:
                        run_args[run_args.index("--fibres") + 1] = tile["fibres"]["path"]
                    command = executable + [
                        "run",
                        *run_args,
                        "--roi",
                        *roi,
                        "--cache",
                        str(
                            Path(args.cache).resolve()
                            if args.cache
                            else root / "cache" / tile["id"]
                        ),
                        "--output",
                        str(run),
                    ]
                log = open(root / "logs" / f"{tile['id']}.log", "ab")
                log.write(f"\n# {time.strftime('%FT%T')} {' '.join(command)}\n".encode())
                log.flush()
                gpu, env = None, None
                if gpus:
                    gpu = min(gpus, key=lambda g: load[g])
                    load[gpu] += 1
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
                    log.write(f"# GPU {gpu}\n".encode())
                    log.flush()
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
                running[tile["id"]] = (process, log, time.time(), gpu)
            if not running:
                break
            time.sleep(1.0)
            for tile_id, (process, log, started, gpu) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del running[tile_id]
                if gpu is not None:
                    load[gpu] -= 1
                run = root / "tiles" / tile_id
                if _tile_done(run):
                    state = "DONE"
                    if cleanup_surface:
                        _cleanup_tile_surface_cache(run)
                elif code == 0 and _tile_prepared(run, until):
                    state = "PREPARED"
                else:
                    state = "STOPPED" if stopping else "FAILED"
                results[tile_id] = state
                atomic_json(
                    root / "status" / f"{tile_id}.json",
                    dict(status=state, exit_code=code, seconds=time.time() - started),
                )
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
    counts = {
        s: sum(v == s for v in results.values()) for s in ("DONE", "PREPARED", "FAILED", "STOPPED")
    }
    if counts["DONE"] == len(queue):
        status = "TILES_DONE"
    elif counts["PREPARED"] and counts["DONE"] + counts["PREPARED"] == len(queue):
        # Every tile stopped where the plan asked (--until): rerun to solve them.
        status = "TILES_PREPARED"
    else:
        status = "INCOMPLETE"
    return dict(
        status=status,
        jobs=jobs,
        gpus=gpus,
        **counts,
    )


# Default time limit of one render-ct level, in active seconds (12 h). A whole-sheet solve
# of a 32 M-face PHerc0175A level, its small pieces and their publication took just over
# 4 h on one core; the 30 min default of `run` pauses such a level before it is flattened.
RENDER_TIME_LIMIT_S = 43200.0


@dataclass(frozen=True, kw_only=True)
class RenderCTRequest:
    """One CT render, shared by the CLI, native exports and spawned turn workers."""

    mesh: str
    source: str
    render_pitch_um: float
    output: str
    voxel_um: float | None = None
    level: int = 0
    local: str | None = None
    cache: str | None = None
    cache_gib: float | None = None
    offline: bool = False
    thickness_um: float = 70.0
    composite: str = "max"
    keep_layers: bool = False
    chart_faces: int = 1024
    flattening_method: str = "slim"
    flattening_scope: str | None = None
    surface_time_limit: float = RENDER_TIME_LIMIT_S
    extra_surface_seconds: float = 0.0
    flatten_workers: int = 1
    main_sheet_only: bool = False
    coverage_target: float = 1.0
    no_ct_texture: bool = False
    whole_png: bool = False
    decimate: int = 1
    decimate_min_faces: int = 50000
    prefetch_workers: int = 16


def render_ct(args: RenderCTRequest | argparse.Namespace, *, turn_stage=None, handoff=None):
    import shutil

    from .native_pipeline import render_mesh
    from .surface_mesh import MeshReader
    from .workflow import open_volume

    scope = args.flattening_scope or ("sheet" if args.flattening_method == "slim" else "charts")
    config = dict(
        source=args.source,
        voxel_um=args.voxel_um,
        level=args.level,
        local=args.local,
        cache=args.cache,
        offline=args.offline,
        render_pitch_um=args.render_pitch_um,
        chart_faces=args.chart_faces,
        flattening_method=args.flattening_method,
        flattening_scope=None if scope == "charts" else scope,
        surface_time_limit_s=args.surface_time_limit,
        coverage_target=args.coverage_target,
        # Not part of the identity: workers change speed, not the result.
        flatten_workers=args.flatten_workers,
        # Not part of the identity either: recorded in the output it extends.
        extra_surface_seconds=args.extra_surface_seconds,
        # 2.0: TIFXYZ and per-pixel XYZ are always written.
        export_tifxyz=True,
        render_keep_xyz=True,
        render_tiled=not args.whole_png,
    )
    if args.no_ct_texture:
        # Opt-in key: absent by default so existing render identities are unchanged.
        config["ct_texture"] = False
    if args.main_sheet_only:
        # Opt-in key, like ct_texture.
        config["main_sheet_only"] = True
    if args.keep_layers and (args.no_ct_texture or not args.thickness_um):
        raise ValueError("--keep-layers needs CT texture and --thickness-um above 0")
    if args.thickness_um and not args.no_ct_texture:
        # Without CT texture there is nothing to sample, so the default slab does not apply.
        config.update(render_thickness_um=float(args.thickness_um), render_composite=args.composite)
        if args.keep_layers:
            config["render_keep_layers"] = True
    if args.cache_gib is not None:
        config["cache_bytes"] = int(args.cache_gib * (1 << 30))
    output = Path(args.output)
    mesh = Path(args.mesh)
    receipts = {}
    started = time.time()
    if turn_stage == "ct":
        mesh = Path(handoff["mesh"])
        receipts.update(handoff["receipts"])
        # An extension belongs to the invocation and was recorded by the UV worker.
        config["extra_surface_seconds"] = 0
    else:
        mesh, units = micrometre_bundle(mesh, output.parent / (output.name + ".micrometres"))
        if units is not None:
            receipts["micrometres"] = units
        source_levels = _json(mesh / "MESH.json")["levels"]
        source_faces = sum(level["faces"] for level in source_levels)
        if args.decimate > 1 and source_faces < args.decimate_min_faces:
            # Small meshes are cheap to flatten as they are, and collapsing a few thousand
            # faces to a few hundred left PHerc0175A edge levels with no mappable chart.
            receipts["decimation"] = dict(
                factor=1, requested_factor=args.decimate, source_faces=source_faces,
                source_level=source_levels[0]["level"],
                reason=f"fewer than {args.decimate_min_faces} faces",
            )  # fmt: skip
        elif args.decimate > 1:
            try:
                mesh, receipts["decimation"] = decimate_bundle(
                    mesh, args.decimate, output.parent / (output.name + ".decimated")
                )
            except DecimationRefused as error:
                # Render the level from its full mesh rather than lose it.
                receipts["decimation"] = dict(
                    factor=1, requested_factor=args.decimate, source_faces=source_faces,
                    source_level=source_levels[0]["level"], reason=str(error),
                )  # fmt: skip
            receipts["decimation"]["seconds"] = time.time() - started
    with MeshReader(mesh) as reader:
        volume = open_volume({k: v for k, v in config.items() if v is not None})
        if (
            turn_stage != "uv"
            and volume.remote
            and not args.offline
            and args.prefetch_workers > 0
            and not args.no_ct_texture
        ):
            # Prefetch every touched chunk over parallel connections, then render offline:
            # an online render re-verifies each chunk against the source per epoch, one
            # HTTPS connection at a time (53 of 77 s on a PHerc0175A winding).
            t = time.time()
            # The slab reaches half its thickness to each side of the mesh.
            reach = math.ceil(args.thickness_um / 2 / min(volume.spacing_xyz))
            keys = mesh_ct_chunks(reader, volume, margin=1 + reach)
            need = len(keys) * math.prod(volume.chunks) * volume.dtype.itemsize
            config["cache_bytes"] = max(config.get("cache_bytes", 2 << 30), int(need * 1.25))
            volume.close()
            volume = open_volume({k: v for k, v in config.items() if v is not None})
            free = shutil.disk_usage(volume.cache).free
            if need > free:
                raise ValueError(f"CT prefetch needs {need >> 30} GiB, {free >> 30} GiB free")
            fetched = prefetch_ct(volume, keys, args.prefetch_workers)
            volume.close()
            config["offline"] = True
            volume = open_volume({k: v for k, v in config.items() if v is not None})
            receipts["prefetch"] = dict(
                chunks=len(keys), fetched_bytes=fetched, seconds=time.time() - t
            )
        try:
            if "spiral" in reader.metadata and isinstance(reader.metadata["spiral"], dict):
                sp = reader.metadata["spiral"]
                receipts["spiral"] = dict(turn=sp.get("turn"), level_s=sp.get("level_s"))
            options = {}
            if turn_stage:
                options["turn_stage"] = turn_stage
            if handoff is not None:
                options["parameterizer"] = handoff["parameterizer"]
            result = render_mesh(reader, output, volume, config, **options)
            if result.get("status") == "UV_READY":
                return dict(result, mesh=str(mesh), receipts=receipts)
        finally:
            volume.close()
    if receipts:
        result["scroll_render"] = receipts
        atomic_json(output / "SCROLL-RENDER.json", receipts)
    return result


# --- site -------------------------------------------------------------------------------


def build_pyramid(component, output, name):
    """Deep Zoom (DZI) pyramid from a tiled render component's per-tile PNGs."""
    from PIL import Image

    component, output = Path(component), Path(output)
    grid = _json(component / "RENDER.json")["grid"]
    height, width = grid["shape_yx"]
    size = grid["tile_pixels"]
    top = max(0, math.ceil(math.log2(max(width, height))))
    files = output / f"{name}_files"
    level = files / str(top)
    level.mkdir(parents=True, exist_ok=True)
    for png in (component / "png").glob("*.png"):
        y, x = (int(v) for v in png.stem.split("-"))
        target = level / f"{x // size}_{y // size}.png"
        if not target.exists():
            target.write_bytes(png.read_bytes())
    w, h = width, height
    for index in range(top - 1, -1, -1):
        source, target_dir = files / str(index + 1), files / str(index)
        target_dir.mkdir(exist_ok=True)
        w, h = math.ceil(w / 2), math.ceil(h / 2)
        for col in range(math.ceil(w / size)):
            for row in range(math.ceil(h / size)):
                target = target_dir / f"{col}_{row}.png"
                if target.exists():
                    continue
                canvas = Image.new("LA", (2 * size, 2 * size))
                found = False
                for dc in (0, 1):
                    for dr in (0, 1):
                        child = source / f"{2 * col + dc}_{2 * row + dr}.png"
                        if child.exists():
                            with Image.open(child) as image:
                                canvas.paste(image, (dc * size, dr * size))
                            found = True
                if found:
                    tile = canvas.resize((size, size), Image.BOX).crop(
                        (0, 0, min(size, w - col * size), min(size, h - row * size))
                    )
                    tile.save(target)
    (output / f"{name}.dzi").write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<Image xmlns="http://schemas.microsoft.com/deepzoom/2008" TileSize="{size}" '
        f'Overlap="0" Format="png"><Size Width="{width}" Height="{height}"/></Image>\n'
    )
    return dict(dzi=f"{name}.dzi", width=width, height=height, tile=size)


SITE_HTML = """<!doctype html><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{{margin:0;font:14px system-ui,sans-serif;display:flex;height:100vh;background:#111;color:#ddd}}
#list{{width:220px;overflow:auto;border-right:1px solid #333}}
#list a{{display:block;padding:6px 10px;color:#ddd;text-decoration:none;font-variant-numeric:tabular-nums}}
#list a.on{{background:#2a4a7a}} #list a small{{color:#999}} #view{{flex:1}}
h1{{font-size:15px;margin:10px}}
</style>
<div id="list"><h1>{title}</h1></div><div id="view"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.0/openseadragon.min.js"></script>
<script>
const levels = {levels};
const viewer = OpenSeadragon({{id:"view", prefixUrl:
  "https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.0/images/", showNavigator:true,
  maxZoomPixelRatio:4}});
const list = document.getElementById("list");
function show(i){{
  document.querySelectorAll("#list a").forEach((a,j)=>a.classList.toggle("on",j===i));
  const l = levels[i];
  // Inline Deep Zoom description: no XHR for the .dzi (works from file:// too).
  viewer.open({{Image:{{xmlns:"http://schemas.microsoft.com/deepzoom/2008",
    Url:l.dzi.replace(/\\.dzi$/,"_files/"), Format:"png", Overlap:"0", TileSize:String(l.tile),
    Size:{{Width:String(l.width), Height:String(l.height)}}}}}});
  location.hash = i;
}}
levels.forEach((l,i)=>{{const a=document.createElement("a"); a.href="#"+i;
  const label = l.label || ("W " + l.w.toFixed(2));
  a.innerHTML=label+" <small>"+l.status+" "+(100*l.coverage).toFixed(1)+"%</small>";
  a.onclick=e=>{{e.preventDefault(); show(i);}}; list.appendChild(a);}});
if (levels.length) show(Math.min(levels.length-1, parseInt(location.hash.slice(1))||0));
</script>
"""


def site(args):
    """Pyramids for every rendered level/component and one viewer page for the scroll."""
    renders, output = Path(args.renders), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sheets_levels = _json(renders / "SHEETS.json").get("levels", {})
    levels = []
    for level_dir in sorted(p for p in renders.iterdir() if (p / "LEVEL.json").is_file()):
        record = _json(level_dir / "LEVEL.json")
        if not record.get("components"):
            continue
        extra_doc = _json(level_dir / "SCROLL-RENDER.json")
        sheet_entry = sheets_levels.get(level_dir.name, {})
        piece_info = sheet_entry.get("piece", {})
        spiral_info = extra_doc.get("spiral") or (
            dict(turn=piece_info.get("turn"), level_s=piece_info.get("level_s"))
            if "level_s" in piece_info
            else None
        )
        label = None
        if spiral_info and spiral_info.get("level_s") is not None:
            w = float(spiral_info["level_s"])
            turn_num = spiral_info.get("turn")
            label = f"Turn {turn_num} (s {w:.2f})" if turn_num is not None else f"s {w:.2f}"
        elif "decimation" in extra_doc and "source_level" in extra_doc["decimation"]:
            w = extra_doc["decimation"]["source_level"]
        else:
            w = record["components"][0]["grid"]["level"]
        for component in record["components"]:
            folder = level_dir / component["path"]
            if not (folder / "png").is_dir():
                continue
            name = f"{level_dir.name}-{component['path']}"
            pyramid = build_pyramid(folder, output / "dzi", name)
            entry = dict(
                w=float(w),
                status=record["status"],
                coverage=float(record.get("coverage_fraction", 0.0)),
                dzi="dzi/" + pyramid["dzi"],
                width=pyramid["width"],
                height=pyramid["height"],
                tile=pyramid["tile"],
                source=str(level_dir),
            )
            if label is not None:
                entry["label"] = label
            levels.append(entry)
    levels.sort(key=lambda item: item["w"])
    atomic_json(output / "levels.json", levels)
    (output / "index.html").write_text(
        SITE_HTML.format(title=args.title, levels=json.dumps(levels, allow_nan=False))
    )
    return dict(status="SITE_READY", output=str(output), levels=len(levels))


# --- CLI --------------------------------------------------------------------------------


def _parser():
    parser = argparse.ArgumentParser(prog="winding-field scroll", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    p = sub.add_parser(
        "counted-density",
        help="count sheets on the Lasagna cos channel (October recipe) and write a manifest",
    )
    p.add_argument("--lasagna-input", required=True, help="Lasagna manifest with a cos group")
    p.add_argument("--output", required=True, help="directory (rerun to continue)")
    p.add_argument(
        "--bounds",
        type=int,
        nargs=6,
        metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
        help="level-0 (base grid) voxel bounds; default the whole cos array",
    )
    p.add_argument("--tile", type=int, default=192, help="cos voxels per tile edge (x64)")
    p.add_argument(
        "--device",
        default="cuda",
        help="torch device (default cuda); without CUDA it falls back to cpu with a warning",
    )
    p.add_argument(
        "--part",
        type=int,
        nargs=2,
        default=(0, 1),
        metavar=("K", "N"),
        help="compute every N-th tile starting at K (one process per GPU)",
    )
    p.add_argument(
        "--min-fill",
        type=float,
        default=0.01,
        help="skip tiles whose cos is nonzero on less than this fraction",
    )

    p = sub.add_parser("plan", help="choose overlapping tile ROIs on one global field grid")
    p.add_argument("--source", required=True)
    p.add_argument("--voxel-um", type=float, required=True)
    p.add_argument("--level", type=int, default=ScrollPlan.level)
    p.add_argument("--stride", type=int, help="observation stride (default: field/CT ratio)")
    p.add_argument("--field-spacing-um", type=float, required=True)
    p.add_argument("--bounds", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    p.add_argument(
        "--tile-nodes",
        default=ScrollPlan.tile_nodes,
        help="largest core nodes per axis (x64; an axis's cores share its 64-node chunks "
        "evenly), or auto (default): the largest tile that one GPU "
        "solves as one block (--gpu-memory-gib, else the smallest visible GPU); auto tiles "
        "run as one block with one sweep",
    )
    p.add_argument(
        "--gpu-memory-gib",
        type=float,
        help="with --tile-nodes auto: memory of each GPU that will run the tiles (default: "
        "detect on this machine)",
    )
    p.add_argument(
        "--jobs-per-gpu",
        type=int,
        default=ScrollPlan.jobs_per_gpu,
        help="with --tile-nodes auto: tiles solved at once on one GPU (memory is divided)",
    )
    p.add_argument(
        "--tile-preconditioner",
        choices=TILE_PRECONDITIONERS,
        default=ScrollPlan.tile_preconditioner,
        help="jacobi (default); auto: with --tile-nodes auto, AMG on the largest tile that "
        f"fits the GPU down to {AMG_MIN_TILE_NODES} nodes per axis, else Jacobi; amg forces "
        "AMG. AMG needs ~3.4x the GPU and host memory of Jacobi and was slower with strong "
        "fibres (docs/SCROLL.md)",
    )
    p.add_argument(
        "--tile-kernel",
        choices=TILE_KERNELS,
        default=ScrollPlan.tile_kernel,
        help="eager (default); fused: solve tiles with the fused Triton GPU kernels "
        "(run --field-kernel fused; CUDA only, same system and stopping rules). "
        "native selects C++ for each tile (CPU Jacobi or FP64 AMG, CUDA Jacobi)",
    )
    p.add_argument(
        "--tile-dtype",
        choices=("float32", "float64"),
        help="local precision for native tiles (default: float64). Use Jacobi for float32",
    )
    p.add_argument(
        "--overlap-nodes",
        type=int,
        default=ScrollPlan.overlap_nodes,
        help=f"extra nodes per side (x{OVERLAP_STEP}, default {DEFAULT_OVERLAP})",
    )
    p.add_argument(
        "--surface-model",
        choices=("lasagna", "winding-surface"),
        default=ScrollPlan.surface_model,
        help="surface prediction input for tiles: lasagna (default) or winding-surface",
    )
    p.add_argument("--coarse", default=None, help="completed coarse field run (the prior)")
    p.add_argument("--fibres", required=True)
    p.add_argument(
        "--fibres-geometry",
        default=None,
        help="optional geometry JSON for AFVs without header geometry (origin/spacing um)",
    )
    p.add_argument("--lasagna-input", default=None)
    p.add_argument("--winding-model-path", default=None)
    p.add_argument("--winding-tiles", default=None)
    p.add_argument("--winding-tile-size", type=int, default=None)
    p.add_argument("--winding-tile-stride", type=int, default=None)
    p.add_argument("--phase-pair-weight", type=float, default=None)
    p.add_argument("--max-phase-span-turns", type=float, default=None)
    p.add_argument("--embedding-pair-weight", type=float, default=None)
    p.add_argument("--embedding-min-cosine", type=float, default=None)
    p.add_argument("--afv-cut-phase-turns", type=float, default=None)
    p.add_argument("--afv-cut-min-cosine", type=float, default=None)
    p.add_argument(
        "--winding-inference",
        choices=("scroll", "tile"),
        default=ScrollPlan.winding_inference,
        help="scroll (default): one window grid for the whole plan, reduced to field nodes on "
        "the GPU and shared by every tile (scroll surface); tile: each tile infers its own "
        "CT-resolution windows (the 2.1 recipe)",
    )
    p.add_argument(
        "--winding-overlap",
        type=int,
        default=None,
        help=f"scroll inference: CT voxels shared by neighbouring windows (default "
        f"{winding_surface_scroll.DEFAULT_OVERLAP}; a multiple of the field/CT ratio)",
    )
    p.add_argument(
        "--winding-batch",
        type=int,
        default=None,
        help=f"scroll inference: windows per forward pass (default "
        f"{winding_surface_scroll.DEFAULT_BATCH})",
    )
    p.add_argument(
        "--winding-air-max",
        type=float,
        default=None,
        help="scroll inference: skip the model for windows with no CT sample above this value "
        "(default: off)",
    )
    p.add_argument(
        "--winding-compile",
        default=ScrollPlan.winding_compile,
        action="store_true",
        help="scroll inference: torch.compile the model (CUDA; first batch compiles)",
    )
    p.add_argument("--sweeps", type=int, default=ScrollPlan.sweeps)
    p.add_argument("--device", default=ScrollPlan.device)
    p.add_argument("--threads", type=int, default=ScrollPlan.threads)
    p.add_argument("--import-workers", type=int, default=ScrollPlan.import_workers)
    p.add_argument("--run-arg", action="append", help="extra flag passed to every tile run")
    p.add_argument(
        "--no-split-fibres",
        dest="split_fibres",
        default=ScrollPlan.split_fibres,
        action="store_false",
        help="give every tile the full AFV instead of a per-tile copy of its fibres",
    )
    p.add_argument("--output", required=True)

    p = sub.add_parser("tiles", help="run or continue the planned tiles")
    p.add_argument("plan")
    p.add_argument(
        "--jobs",
        type=int,
        help="tiles at once (default: GPUs x the plan's jobs per GPU, or 1 without GPUs)",
    )
    p.add_argument(
        "--gpus",
        help="comma-separated GPU ids for the tiles, one per tile process (default: all "
        "visible GPUs; empty string: none)",
    )
    p.add_argument("--ids", nargs="*")
    p.add_argument("--executable", nargs="+", help="command prefix (default: this Python)")
    p.add_argument(
        "--cache",
        help="one CT cache shared by every tile (e.g. a prefetched level, with --run-arg "
        "--offline at plan time); default: a private cache per tile",
    )
    p.add_argument(
        "--cleanup-surface-cache",
        default=ScrollTiles.cleanup_surface_cache,
        action="store_true",
        help="remove each completed tile's inferred winding-surface cache after it finishes",
    )

    p = sub.add_parser(
        "surface",
        help="run the plan's whole-scroll winding-surface inference (scroll tiles runs it first)",
    )
    p.add_argument("plan")
    p.add_argument("--gpus", help="comma-separated GPU ids, one shard each (default: all visible)")
    p.add_argument("--executable", nargs="+", help="command prefix (default: this Python)")
    p.add_argument("--cache", help="one CT cache shared by every shard (as scroll tiles --cache)")
    p.add_argument("--shard", type=int, help=argparse.SUPPRESS)
    p.add_argument("--shards", type=int, default=1, help=argparse.SUPPRESS)

    p = sub.add_parser("merge", help="blend completed tiles into one field checkpoint")
    p.add_argument("plan")
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=ScrollMerge.workers)
    p.add_argument("--allow-missing", default=ScrollMerge.allow_missing, action="store_true")
    p.add_argument(
        "--join",
        choices=JOINS,
        default=ScrollMerge.join,
        help="how tiles are made to agree before blending: overlap (default) gives each "
        "tile one constant and one tilt from all the nodes tiles share and keeps their "
        "sheet-following; coarse pulls each tile to the coarse field above "
        "--coarse-sigma-mm (crosses sheets where the coarse grid is wider than the sheet "
        "spacing); none blends the raw tiles",
    )
    p.add_argument(
        "--coarse-sigma-mm",
        type=float,
        default=ScrollMerge.coarse_sigma_mm,
        help="with --join coarse: replace each tile's (tile - coarse) content above this "
        "Gaussian scale by the coarse field before blending (0 disables)",
    )

    p = sub.add_parser("render-ct", help="flatten and render one mesh bundle against CT")
    p.add_argument("--mesh", required=True, help="single-level mesh bundle directory")
    p.add_argument("--source", required=True)
    p.add_argument("--voxel-um", type=float)
    p.add_argument("--level", type=int, default=RenderCTRequest.level)
    p.add_argument("--local")
    p.add_argument("--cache")
    p.add_argument("--cache-gib", type=float)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--render-pitch-um", type=float, required=True)
    p.add_argument(
        "--thickness-um",
        type=float,
        default=RenderCTRequest.thickness_um,
        help="render a slab this thick around the surface, one layer per render pitch along "
        "the normal (default 70: 9 layers at 8.64 um, about half the sheet spacing); "
        "0 renders the single surface layer",
    )
    p.add_argument(
        "--composite",
        default=RenderCTRequest.composite,
        choices=("max", "mean"),
        help="how the layers of the slab become the image (default: max)",
    )
    p.add_argument(
        "--keep-layers",
        action="store_true",
        help="also store every layer per tile (ct_layers); large",
    )
    p.add_argument("--chart-faces", type=int, default=RenderCTRequest.chart_faces)
    p.add_argument(
        "--flattening-method",
        default=RenderCTRequest.flattening_method,
        choices=("slim", "default"),
    )
    p.add_argument(
        "--flattening-scope",
        default=RenderCTRequest.flattening_scope,
        choices=("charts", "sheet"),
        help="sheet: one global LSCM+SLIM map per connected piece, no welded seams (default "
        "with --flattening-method slim); charts: weld ~1,000-face charts (default with "
        "--flattening-method default)",
    )
    p.add_argument(
        "--surface-time-limit",
        type=float,
        default=RenderCTRequest.surface_time_limit,
        help="cumulative active seconds for the level (default: 43200, 12 h). Part of the "
        "output identity: continue a paused output with the same value and "
        "--extra-surface-seconds",
    )
    p.add_argument(
        "--extra-surface-seconds",
        type=float,
        default=RenderCTRequest.extra_surface_seconds,
        help="add this many seconds to the time limit of an output that paused at "
        "TIME_LIMIT and continue it; repeat the same command with this flag (each use "
        "adds, and is recorded in the output)",
    )
    p.add_argument(
        "--flatten-workers",
        type=int,
        default=RenderCTRequest.flatten_workers,
        help="with --flattening-scope sheet: cut and seed pieces in N processes "
        "(same result as 1; use 1 when running many levels at once)",
    )
    p.add_argument(
        "--main-sheet-only",
        action="store_true",
        help="with --flattening-scope sheet: flatten and render only the piece with the "
        "largest area; the other pieces (and the faces the main piece gives up) are left "
        "unflattened and counted in LEVEL.json (sheet_flatten.skipped). The mesh is unchanged",
    )
    p.add_argument("--coverage-target", type=float, default=RenderCTRequest.coverage_target)
    p.add_argument(
        "--no-ct-texture",
        action="store_true",
        help="flatten and write TIFXYZ without sampling CT for the texture (skips the CT prefetch)",
    )
    p.add_argument(
        "--whole-png",
        action="store_true",
        help="write whole-canvas sheet/mask PNGs (100M-pixel bound) instead of per-tile PNGs",
    )
    p.add_argument(
        "--decimate",
        type=int,
        default=RenderCTRequest.decimate,
        help="collapse the mesh to 1/N of its faces before flattening (9 is ~1 um on 175A)",
    )
    p.add_argument(
        "--decimate-min-faces",
        type=int,
        default=RenderCTRequest.decimate_min_faces,
        help="render meshes with fewer faces without decimation",
    )
    p.add_argument(
        "--prefetch-workers",
        type=int,
        default=RenderCTRequest.prefetch_workers,
        help="parallel CT downloads before an offline render (0: render online as before)",
    )
    p.add_argument("--output", required=True)

    p = sub.add_parser("site", help="Deep Zoom pyramids and one viewer page for a scroll")
    p.add_argument("renders", help="directory of render-ct outputs (one per level)")
    p.add_argument("--title", default="scroll")
    p.add_argument("--output", required=True)
    return parser


def main(argv=None):
    from .cli_settings import parse_options

    args = parse_options(
        _parser(),
        argv,
        paths=(
            "source",
            "coarse",
            "fibres",
            "fibres_geometry",
            "lasagna_input",
            "winding_model_path",
            "winding_tiles",
            "output",
            "plan",
            "mesh",
            "local",
            "cache",
            "renders",
        ),
    )
    try:
        if args.action == "counted-density":
            from .counted_density import build

            result = build(args)
        elif args.action in ("plan", "tiles", "merge"):
            request_type = {"plan": ScrollPlan, "tiles": ScrollTiles, "merge": ScrollMerge}[
                args.action
            ]
            request = request_type(**{f.name: getattr(args, f.name) for f in fields(request_type)})
            result = request.execute()
        elif args.action == "site":
            result = site(args)
        elif args.action == "surface":
            result = scroll_surface(args)
        else:
            request = RenderCTRequest(
                **{f.name: getattr(args, f.name) for f in fields(RenderCTRequest)}
            )
            result = render_ct(request)
    except (ValueError, OSError) as error:
        print("scroll: " + str(error), file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False, default=float))
    if result.get("status") == "INCOMPLETE":
        return 3
    if args.action == "surface" and result.get("status") not in ("DONE", "READY"):
        return 3
    if args.action == "render-ct" and render_short(result):
        print("scroll: WARNING " + render_short(result), file=sys.stderr)
        return 4
    return 0


def render_short(result):
    """Why a render-ct result falls short of its coverage target, or None when it does not."""
    if result.get("status") == "PAUSED":
        reason = result.get("reason")
        text = (
            f"render paused ({reason}) before the level finished: no LEVEL.json; "
            "components already published are kept"
        )
        if reason == "TIME_LIMIT":
            limit = result.get("time_limit_s")
            used = "" if limit is None else f" (time limit {float(limit):.0f} s)"
            text += f"{used}. Repeat the same command with --extra-surface-seconds N to continue"
        return text
    if result.get("target_met") is False:
        # With --main-sheet-only the target is measured on the main piece alone.
        main = "selected_coverage_fraction" in result
        key = "selected_coverage_fraction" if main else "coverage_fraction"
        coverage = 100 * float(result.get(key, 0.0))
        target = 100 * float(result.get("coverage_target", 1.0))
        return (
            f"only {coverage:.1f}% of the {'main sheet' if main else 'mesh'} area was flattened "
            f"(target {target:.1f}%) after "
            f"{float(result.get('elapsed_s', 0.0)):.0f} s; raise --surface-time-limit or use "
            "--flattening-scope sheet"
        )
    return None


if __name__ == "__main__":
    raise SystemExit(main())
