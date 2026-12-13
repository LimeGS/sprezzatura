"""Whole-scroll spiral surfaces: one tifxyz per turn on a cylindrical theta x z grid.

A spiral turn is a level set of the derived scalar

    s(x) = W(x) / sheet_step - h * theta(x) / (2 * pi),      s = k + phase

where ``theta`` is measured in XY about the umbilicus polyline (from +X toward +Y,
interpolated in Z) and ``h`` is the handedness. ``s`` jumps by exactly ``h`` across
the half-plane theta = 0; field nodes within 1.5 Y spacings of that half-plane are
marked inadmissible so the isosurface never closes across the jump.
At an interior cut, a second, signed-theta section can recover missing columns
of adjacent turns on their original grid (see ``spiral_cut``).

The field is cut into jobs (a Z slab of ``slab`` field nodes plus one overlap row,
times a group of ``turns_per_job`` turns). Each job runs the native isosurface
kernel (``native_mesh.extract_mesh``) on the derived source into a scratch store,
rasterises every kept triangle onto a global grid (``nth`` theta columns, rows =
field Z nodes) and deletes the store. Stitching joins the per-slab rows of each
turn into ``turns/turn_<k>/{x,y,z}.tif`` + ``meta.json``.

This imposes an explicit angular hypothesis; it does not establish that a turn
follows one physical sheet. The grid is a cylindrical unwrap, not a flattening.
"""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import time


from .spiral_cut import centre_xy
from .surface_sources import FieldSource, chunk_cache_floor
from .util import atomic_json, file_sha
from .spiral_recipe import (
    _canonical as _canonical,
    _positive as _positive,
    _int as _int,
    spiral_recipe as spiral_recipe,
    VERSION as VERSION,
    RANGE_ONLY_KEYS as RANGE_ONLY_KEYS,
    DEFAULTS as DEFAULTS,
)
from .spiral_io import (
    _write_deterministic_npz as _write_deterministic_npz,
    _write_tiled_tiff as _write_tiled_tiff,
)
from .spiral_raster import (
    _filter_3d_components as _filter_3d_components,
    _gaussian_filter1d_exact as _gaussian_filter1d_exact,
    _gaussian_filter_2d_exact as _gaussian_filter_2d_exact,
    rasterise as rasterise,
    EPS as EPS,
    UNAMBIGUOUS_SPREAD_UM as UNAMBIGUOUS_SPREAD_UM,
)
from .spiral_slabs import (
    SpiralSource as SpiralSource,
    _CorrectedView as _CorrectedView,
    _corrected as _corrected,
    _correction_entry as _correction_entry,
    _jobs as _jobs,
    _job_id as _job_id,
    _rebase_key as _rebase_key,
    _border_vertex_indices as _border_vertex_indices,
    _border_vertices as _border_vertices,
    _extract_slab_direct as _extract_slab_direct,
    _read_store as _read_store,
    _level as _level,
    run_job as run_job,
)
from .spiral_quality import (
    turn_qc as turn_qc,
    _pair_gap as _pair_gap,
)
from .spiral_turns import (
    _fill_seam_rows as _fill_seam_rows,
    _pieces as _pieces,
    _deduplicate_faces as _deduplicate_faces,
    _orient_outward as _orient_outward,
    _weld_turn_slabs as _weld_turn_slabs,
    _append_bridge_patches as _append_bridge_patches,
    _prepare_turn as _prepare_turn,
    _read_turn_edges as _read_turn_edges,
    _cut_slab as _cut_slab,
    _grid_layout as _grid_layout,
    stitch_turn as stitch_turn,
)
from .spiral_join import (
    _weld_sheet_meshes as _weld_sheet_meshes,
    _write_combined_sheets as _write_combined_sheets,
)

_centre = centre_xy


def _splice_settings(settings):
    from .spiral_patches import SPLICE_DEFAULTS

    cfg = dict(SPLICE_DEFAULTS, **(settings or {}))
    unknown = set(cfg) - set(SPLICE_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown splice settings: {sorted(unknown)}")
    for name in ("erosion_cells", "blend_cells"):
        if type(cfg[name]) is not int or cfg[name] < 0:
            raise ValueError(f"splice {name} must be a non-negative integer")
    cfg["max_distance_um"] = _positive(cfg["max_distance_um"], "splice_max_distance_um")
    frac = _positive(cfg["min_quad_fraction"], "splice_min_quad_fraction")
    if frac > 1.0:
        raise ValueError("splice_min_quad_fraction must be in (0, 1]")
    cfg["min_quad_fraction"] = frac
    return cfg


def extract_spiral(
    request,
    turns,
    output,
    *,
    workers=1,
    turn_workers=None,
    validate_hashes=True,
    resume=False,
    keep_pieces=False,
    correction=None,
    splice_patches=None,
    splice_settings=None,
    splice_frame=None,
    ct=None,
):
    """Extract turns K0..K1 (inclusive) as one 3D surface + cylindrical tifxyz per turn.

    ``correction`` is an optional loaded field correction (``correction_workflow.
    load_correction``): every read then returns ``W + sheet_step * c``, so the turn is the
    level set of ``S + c``. Its sha256 and evaluating code enter the recipe, so resume
    refuses an output written with another correction or without one.

    ``splice_patches`` optionally supplies verified ``tifxyz`` patch directories; after
    the turns are written, satisfied patches are snapped onto a parallel
    ``turns_spliced/`` variant while leaving ``turns/`` untouched.

    ``ct`` is an optional ``(ct_line, step_um, identity)`` tuple used when
    ``request['phase'] == 'auto'`` to estimate the sheet phase from CT before extraction.
    """
    if (
        type(resume) is not bool
        or type(validate_hashes) is not bool
        or type(workers) is not int
        or workers < 1
        or (turn_workers is not None and (type(turn_workers) is not int or turn_workers < 1))
    ):
        raise ValueError("invalid spiral run settings")
    if not isinstance(request, dict) or not {"field", "geometry"} <= request.keys():
        raise ValueError("spiral recipe requires field and geometry")
    output = Path(output)
    if output.is_symlink():
        raise ValueError("spiral output cannot be a symlink")
    loaded_splice = None
    splice_cfg = None
    phase_calibration = None
    init_cache = max(256 << 20, chunk_cache_floor(request["field"], request["geometry"]))
    source = FieldSource(request["field"], request["geometry"], cache_bytes=init_cache)
    try:
        source.validate()
        if request.get("phase") == "auto":
            if ct is None:
                raise ValueError("phase='auto' requires CT source (--source or --scroll)")
            from .spiral_calibration import DEFAULTS as CAL_DEFAULTS, phase_from_ct

            prelim = spiral_recipe(dict(request, phase=0.5), source, list(turns))
            eval_source = (
                _CorrectedView(source, correction, prelim["sheet_step"])
                if correction is not None
                else source
            )
            phase_val, phase_report = phase_from_ct(
                eval_source,
                prelim["umbilicus"],
                prelim["h"],
                prelim["sheet_step"],
                ct[0],
                ct[1],
                CAL_DEFAULTS,
            )
            if phase_val is None:
                raise ValueError(
                    "automatic CT phase calibration was unusable: "
                    + str(phase_report.get("reason", "low coherence"))
                )
            phase_calibration = dict(phase_report, ct=ct[2])
            request = dict(request, phase=phase_val)
        recipe = spiral_recipe(request, source, list(turns))
        if correction is not None:
            recipe["correction"] = _correction_entry(correction)
        if splice_patches is not None:
            from . import spiral_patches as sp

            splice_cfg = _splice_settings(splice_settings)
            frame = splice_frame or {}
            loaded_splice = sp.load_patches(
                splice_patches,
                recipe["geometry"]["voxel_um"],
                patch_voxel_um=frame.get("voxel_um"),
                patch_origin_xyz_um=frame.get("origin_xyz_um"),
                erosion_cells=splice_cfg["erosion_cells"],
            )
            recipe["splice"] = dict(
                patches=sp.patches_identity(loaded_splice),
                settings=splice_cfg,
                code_sha256=file_sha(Path(__file__).with_name("spiral_patches.py")),
            )
        nz = source.shape[0]
        rows_origin = (float(source.origin[2]), float(source.spacing[2]))
        source.validate(hashes=validate_hashes)
        if workers > 1:
            source.close()
            source = None

        recipe_path = output / "SPIRAL_RECIPE.json"
        if resume:
            if not recipe_path.exists() or json.loads(recipe_path.read_text()) != recipe:
                raise ValueError("resume requires the identical spiral recipe in the same output")
        else:
            output.mkdir(parents=False, exist_ok=False)
            atomic_json(recipe_path, recipe)
        (output / "SPIRAL.json").unlink(missing_ok=True)
        shutil.rmtree(output / "work", ignore_errors=True)
        started = time.monotonic()
        jobs = _jobs(recipe, nz)
        field, geometry = request["field"], request["geometry"]
        k0, k1 = recipe["turns"]
        um = recipe["geometry"]["voxel_um"]

        def run_all(slab_pool, turn_pool):
            nonlocal source

            def each(pool, function, items):
                if pool is None:
                    return [function(*item) for item in items]
                return [f.result() for f in [pool.submit(function, *item) for item in items]]

            base_src = source if slab_pool is None else None
            job_suffix = (base_src,) if base_src is not None else ()
            results = each(
                slab_pool,
                run_job,
                [(field, geometry, recipe, job, output, correction) + job_suffix for job in jobs],
            )
            prepared = {
                p["turn"]: p
                for p in each(
                    turn_pool,
                    _prepare_turn,
                    [(output, recipe, k, rows_origin) for k in range(k0, k1 + 1)],
                )
            }
            patches, bridges = {}, {}
            if k0 < k1 and field.get("support_policy") != "stored":
                slabs = [
                    (
                        field,
                        geometry,
                        recipe,
                        output,
                        z,
                        min(z + recipe["slab"], nz),
                        correction,
                    )
                    + job_suffix
                    for z in range(0, nz, recipe["slab"])
                ]
                for updates, slab_bridges in each(slab_pool, _cut_slab, slabs):
                    for k, parts in updates.items():
                        patches.setdefault(k, []).extend(parts)
                    for k, parts in slab_bridges.items():
                        bridges.setdefault(k, []).extend(parts)
            if source is not None:
                source.close()
                source = None
            turn_tasks = [
                (
                    output,
                    recipe,
                    k,
                    rows_origin,
                    patches.get(k, ()),
                    bridges.get(k, ()),
                    prepared[k]["slabs"],
                )
                for k in range(k0, k1 + 1)
                if not prepared[k]["empty"]
            ]
            stitched = [s for s in each(turn_pool, stitch_turn, turn_tasks) if s is not None]
            present = {s["turn"] for s in stitched}
            pairs = each(
                slab_pool,
                _pair_gap,
                [(output, recipe, k, um) for k in sorted(present) if k + 1 in present],
            )
            return results, prepared, stitched, pairs

        eff_turn_workers = workers if turn_workers is None else turn_workers
        if workers == 1 and eff_turn_workers == 1:
            _, prepared, stitched, pairs = run_all(None, None)
        else:
            import multiprocessing

            ctx = multiprocessing.get_context("spawn")
            with ExitStack() as stack:
                slab_pool = (
                    stack.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=ctx))
                    if workers > 1
                    else None
                )
                if eff_turn_workers == 1:
                    turn_pool = None
                elif eff_turn_workers == workers:
                    turn_pool = slab_pool
                else:
                    turn_pool = stack.enter_context(
                        ProcessPoolExecutor(max_workers=eff_turn_workers, mp_context=ctx)
                    )
                _, prepared, stitched, pairs = run_all(slab_pool, turn_pool)
    finally:
        if source is not None:
            source.close()
    if not keep_pieces:
        shutil.rmtree(output / "pieces", ignore_errors=True)
    spliced_report = None
    if loaded_splice is not None:
        from . import spiral_patches as sp

        if stitched:
            spliced_report = sp.splice_turns(
                output,
                recipe,
                loaded_splice,
                max_distance_um=splice_cfg["max_distance_um"],
                min_quad_fraction=splice_cfg["min_quad_fraction"],
                blend_cells=splice_cfg["blend_cells"],
            )
        else:
            spliced_report = dict(
                patches=[
                    dict(id=p["id"], status="NO_TURNS", accepted_components=0, components=[])
                    for p in loaded_splice
                ],
                spliced_nodes_total=0,
                blended_nodes_total=0,
                turns=[],
            )
    per_sheet = None
    if recipe.get("turns_per_sheet", 1) > 1:
        if stitched:
            per_sheet = _write_combined_sheets(
                output, recipe, stitched, rows_origin, src_dir="turns", dest_dir="sheets"
            )
            if loaded_splice is not None:
                spliced_sheets = _write_combined_sheets(
                    output,
                    recipe,
                    stitched,
                    rows_origin,
                    src_dir="turns_spliced",
                    dest_dir="sheets_spliced",
                )
                if isinstance(spliced_report, dict):
                    spliced_report["sheets"] = spliced_sheets
        else:
            per_sheet = []
            if isinstance(spliced_report, dict):
                spliced_report["sheets"] = []
    shutil.rmtree(output / "work", ignore_errors=True)
    all_stats = [p["stats"] for p in prepared.values()]
    folds = (
        "nodes",
        "multi_hit_nodes",
        "multi_hit_sep_lt10um",
        "multi_hit_sep_10_80um",
        "multi_hit_sep_gt80um",
    )
    for turn in stitched:
        st = prepared[turn["turn"]]["stats"]
        counts = {f: int(st.get(f, 0)) for f in folds}
        total = max(counts["nodes"], 1)
        turn["multi_hit"] = dict(
            counts,
            share=round(counts["multi_hit_nodes"] / total, 4),
            sep_gt80um_share=round(counts["multi_hit_sep_gt80um"] / total, 4),
        )
    result = dict(
        status="SPIRAL_READY" if stitched else "EMPTY",
        version=VERSION,
        recipe_sha256=hashlib.sha256(_canonical(recipe).encode()).hexdigest(),
        turns_requested=recipe["turns"],
        turns_written=len(stitched),
        jobs=len(jobs),
        kept_area_mm2=round(sum(s["kept_area_mm2"] for s in all_stats), 3),
        dropped_components=sum(s["dropped_components"] for s in all_stats),
        dropped_area_mm2=round(sum(s["dropped_area_mm2"] for s in all_stats), 3),
        seam_rows_interpolated=sum(s["seam_rows"] for s in stitched),
        cut_recovered_nodes=sum(s["cut_recovered_nodes"] for s in stitched),
        per_turn=stitched,
        pairs=[p for p in pairs if p is not None],
        wall_s=round(time.monotonic() - started, 1),
        ignored_range_keys=sorted(set(request) & set(RANGE_ONLY_KEYS)),
        correction=None
        if correction is None
        else dict(sha256=correction.sha256, status=getattr(correction, "status", None)),
        **(dict(spliced=spliced_report) if spliced_report is not None else {}),
        **(dict(phase_calibration=phase_calibration) if phase_calibration is not None else {}),
        **(
            dict(
                turns_per_sheet=recipe["turns_per_sheet"],
                sheets_written=len(per_sheet or ()),
                per_sheet=per_sheet or [],
            )
            if recipe.get("turns_per_sheet", 1) > 1
            else {}
        ),
        physical_acceptance=False,
    )
    atomic_json(output / "SPIRAL.json", result)
    return result
