"""Installed command entry point."""

import importlib
import json
import os
from pathlib import Path
import signal
import sys

# OpenMP threads (PyTorch on CPU) that wait for work sleep instead of spinning, so several
# runs on one host do not starve each other: five concurrent field stages with 4 threads
# took 133-205 s with the default spin and 9 s with PASSIVE. Must be set before torch loads;
# an explicit user setting wins. Worker processes inherit it.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

from . import __version__
from .run_config import resolve_device
from .command_options import parse_command

TOOLS = {
    "field-advice": (
        "field_advice",
        "read-only consultative field progress; never triggers scientific work",
    ),
    "field-converge": (
        "field_convergence",
        "opt-in global field convergence; legacy routes remain unchanged",
    ),
    "constant-sheet": (
        "flattening.constant_sheet",
        "prepare, flatten, validate and render exact constant-W sheets",
    ),
    "sheet-atlas": (
        "flattening.sheet_atlas",
        "package and query side-by-side constant-W CT sheets",
    ),
    "surface-export": ("surface_export", "export a level set, flatten and sample CT"),
    "surface-atlas": ("surface_atlas", "build bounded surface charts and previews"),
    "surface-probe": ("surface_probe", "freeze a prior seed and inspect its surface"),
    "surface-geometry-check": (
        "surface_geometry_check",
        "export TIFXYZ and invoke a pinned geometry gate",
    ),
    "ct-visuals": ("ct_visuals", "render frozen CT planes and field contours"),
    "patch-visuals": ("flattening.patch_visuals", "evaluate and plot human-patch residuals"),
    "run-watch": ("run_watch", "supervise a job with timeout and storage limits"),
    "scroll": ("scroll", "whole-scroll fields from overlapping tiles; full-resolution CT renders"),
}


def Volume(*args, **kwargs):
    from .io import Volume as reader

    return reader(*args, **kwargs)


def resolve_source(*args, **kwargs):
    from .io import resolve_source as resolve

    return resolve(*args, **kwargs)


def tifxyz_exit_code(result):
    status = result.get("status")
    if status in ("READY", "TIFXYZ_VERIFIED", "COMPLETE", "PAUSED"):
        return 0
    if status in ("PARTIAL", "TIFXYZ_PARTIAL_VERIFIED"):
        return 2
    if status == "BLOCKED":
        reasons = result.get("tifxyz_result", result).get("reasons", [])
        if not reasons:
            return 1
        resource = {
            "RUNTIME_UNSUPPORTED",
            "RSS_OBSERVATION",
            "CPU_AFFINITY",
            "RTREE_UNAVAILABLE",
            "BUDGET_ENVELOPE",
            "WORKER_RESOURCE_EXIT",
            "ACCELERATOR_UNAVAILABLE",
        }
        return (
            75
            if any(
                r.get("code", "") in resource
                or r.get("code", "").endswith(("_LIMIT", "_BUDGET", "_HEADROOM"))
                for r in reasons
            )
            else 2
        )
    return 1


def dependency_preflight(config):
    """Inspect selected inference dependencies without installation or model execution."""
    from . import lasagna, models
    from .config import effective_surface_model, validate_config

    config = dict(config, prediction=config.get("prediction") or "qual-v2")
    validate_config(config)
    checks = {
        name: dict(status="NOT_REQUIRED")
        for name in ("lasagna_runtime", "lasagna_checkpoint", "fibre_checkpoint")
    }
    surface = effective_surface_model(config)
    weights = []
    if (
        surface == "lasagna"
        and not config.get("lasagna_input")
        and (config.get("fibres") or config["prediction"] != "classical")
    ):
        python = str(
            Path(config.get("lasagna_python") or lasagna.DEFAULT_PYTHON).expanduser().absolute()
        )
        runtime = dict(executable=python)
        try:
            lasagna.runtime_identity(python)
            runtime["status"] = "READY"
        except FileNotFoundError as error:
            runtime.update(status="MISSING", error=str(error))
        except (ValueError, OSError, RuntimeError) as error:
            runtime.update(status="INCOMPATIBLE", error=str(error))
        checks["lasagna_runtime"] = runtime
        weights.append(("lasagna_checkpoint", "lasagna", config.get("lasagna_model_path")))
    if surface == "winding-surface":
        if config.get("winding_tiles"):
            checks["winding_surface_checkpoint"] = dict(status="NOT_REQUIRED")
        else:
            weights.append(
                ("winding_surface_checkpoint", "winding-surface", config.get("winding_model_path"))
            )
    if not config.get("fibres") and config["prediction"] in ("sd2", "qual-v2"):
        weights.append(("fibre_checkpoint", config["prediction"], config.get("model_path")))
    for name, prediction, path in weights:
        check = dict(prediction=prediction)
        try:
            checkpoint = models.checkpoint(path, offline=True, prediction=prediction)
            check.update(status="READY", path=str(checkpoint))
        except FileNotFoundError as error:
            check.update(status="MISSING", error=str(error))
        except (ValueError, OSError) as error:
            check.update(status="INVALID", error=str(error))
        checks[name] = check
    return dict(
        ready=all(check["status"] in ("READY", "NOT_REQUIRED") for check in checks.values()),
        checks=checks,
    )


def _parse_command(argv):
    return parse_command(argv, TOOLS)


def _inspect(args):
    volume = Volume(args.source, voxel_um=args.voxel_um, level=args.level)
    try:
        result = volume.identity
    finally:
        volume.close()
    return result, False, False


def _doctor(args):
    import platform
    import torch

    result = dict(
        version=__version__,
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        cuda=torch.cuda.is_available(),
        reader="vc_reader-zarr-v2-checked-v1",
    )
    if any(value is not None for name, value in vars(args).items() if name != "command"):
        result["preflight"] = dependency_preflight(vars(args))
    return result, False, False


def _models(args):
    from .models import checkpoint, model_sha

    result = dict(
        path=str(checkpoint(args.path, prediction=args.prediction)),
        prediction=args.prediction,
        sha256=model_sha(args.prediction),
    )
    return result, False, False


def _run(args):
    from .workflow import run, plan, stage_path
    from .run_config import normalize_run

    values = vars(args).copy()
    command = values.pop("command")
    until = values.pop("until")
    stages = stage_path(values)
    until = until or stages[-1][0]
    if until not in dict(stages) and not (
        values["surface_output"] == "native" and until in ("mesh", "flatten", "assemble", "render")
    ):
        raise ValueError("--until " + until + " is incompatible with the selected surface output")
    config = normalize_run(values, source_resolver=resolve_source, device_resolver=resolve_device)
    direct = config["surface_output"] == "tifxyz" and command == "run"
    native = (
        config["surface_output"] == "native"
        and config["flattening_method"] != "original"
        and command == "run"
    )
    result = plan(config) if command == "plan" else run(config, until=until)
    return result, direct, native


def _export_uvw(args):
    from .uvw_pipeline import export_existing
    from .export_settings import field_request
    from .cli_settings import field_overrides

    if field_overrides(args):
        args.resolved_field = field_request(args)
    interrupted = False

    def handle_uvw(signum, frame):
        nonlocal interrupted
        interrupted = True

    previous = {sig: signal.signal(sig, handle_uvw) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        result = export_existing(args, stop=lambda: interrupted)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return result, False, False


def _extract_range(args):
    from .range_surface import extract_range
    from .export_settings import range_request

    request = range_request(args)
    correction = None
    if args.correction:
        from .correction_workflow import load_correction

        correction = load_correction(args.correction, request, allow_no_gain=args.allow_no_gain)
    result = extract_range(
        request,
        args.w_range,
        args.output,
        resume=args.resume,
        cache_bytes=args.cache_bytes,
        correction=correction,
    )
    return result, False, False


def _export_spiral_crossings(args):
    from .spiral_crossings import export as export_crossings
    from .export_settings import field_request

    if args.run:
        source = dict(run=str(Path(args.run).expanduser().resolve()))
    else:
        source = field_request(args)
        if not source:
            raise ValueError("--run or a field descriptor is required")
    result = export_crossings(
        source,
        args.output,
        fit_voxel_um=args.fit_voxel_um,
        workers=args.workers,
        device=args.device,
        **{
            key: getattr(args, key)
            for key in (
                "fit_origin_um",
                "seed_spacing",
                "max_ray_um",
                "max_crossings",
                "min_crossings",
                "edge_trim",
                "gap_tolerance",
                "step_um",
                "min_gap_um",
                "subnode_seeds",
                "support_mask",
                "support_mask_voxels",
                "retreat_tolerance",
                "edge_margin",
                "block_nodes",
                "z_range",
                "w_range",
            )
        },
    )
    return result, False, False


def _extract_spiral(args):
    from .spiral_grid import extract_spiral
    from .export_settings import range_request

    request = range_request(args)
    for key in (
        "phase",
        "nth",
        "min_area_mm2",
        "slab",
        "turns_per_job",
        "output_voxel_um",
        "output_origin_xyz_um",
        "turns_per_sheet",
        "grid_layout",
        "z_direction_is_top_to_bottom",
        "left_handed_coordinates",
        "spiral_outward_sense",
        "surface_side",
        "hv_offset_sheets",
    ):
        if key in vars(args):
            request[key] = vars(args)[key]
    selected = None
    if args.scroll:
        selected = resolve_source(
            args.scroll,
            None,
            args.scan,
            cache=args.cache,
            offline=args.offline,
        )
        has_orient_or_catalog = request.get("grid_layout") == "catalog" or any(
            k in request
            for k in (
                "z_direction_is_top_to_bottom",
                "left_handed_coordinates",
                "spiral_outward_sense",
            )
        )
        if has_orient_or_catalog:
            for key in ("z_direction_is_top_to_bottom", "left_handed_coordinates"):
                if key not in request and key in selected:
                    request[key] = selected[key]
        elif (
            request.get("h") is None
            and "z_direction_is_top_to_bottom" in selected
            and "left_handed_coordinates" in selected
        ):
            from .spiral_orientation import (
                handedness_from_sense,
                radial_w_sign,
                spiral_outward_sense_for,
            )
            from .surface_sources import FieldSource

            sense = spiral_outward_sense_for(
                selected["z_direction_is_top_to_bottom"],
                selected["left_handed_coordinates"],
            )
            with FieldSource(request["field"], request["geometry"]) as src:
                w_sign = radial_w_sign(src, request["umbilicus"])
            request["h"] = handedness_from_sense(sense, w_sign)
    correction = None
    if args.correction:
        from .correction_workflow import load_correction

        correction = load_correction(args.correction, request, allow_no_gain=args.allow_no_gain)
    splice_settings = {}
    for flag, key in (
        ("splice_erosion_cells", "erosion_cells"),
        ("splice_max_distance_um", "max_distance_um"),
        ("splice_min_quad_fraction", "min_quad_fraction"),
        ("splice_blend_cells", "blend_cells"),
    ):
        if flag in vars(args):
            splice_settings[key] = vars(args)[flag]
    splice_frame = dict(
        voxel_um=args.splice_patches_voxel_um,
        origin_xyz_um=args.splice_patches_origin_xyz_um,
    )
    ct = None
    volume = None
    if request.get("phase") == "auto":
        from .spiral_calibration import ct_line_from_volume

        ct_source = args.source or (selected["source"] if selected is not None else None)
        if not ct_source:
            raise ValueError("--phase auto requires --source or --scroll")
        ct_voxel_um = (
            args.voxel_um
            if args.voxel_um is not None
            else (selected.get("voxel_um") if selected is not None else None)
        )
        volume = Volume(ct_source, voxel_um=ct_voxel_um, level=args.level, cache=args.cache)
        ct = ct_line_from_volume(volume, float(request["geometry"]["voxel_um"]))
    try:
        result = extract_spiral(
            request,
            args.turns,
            args.output,
            workers=args.workers,
            turn_workers=args.turn_workers,
            validate_hashes=not args.no_validate_all_hashes,
            resume=args.resume,
            keep_pieces=args.keep_pieces,
            correction=correction,
            splice_patches=args.splice_patches,
            splice_settings=splice_settings or None,
            splice_frame=splice_frame,
            ct=ct,
        )
    finally:
        if volume is not None:
            volume.close()
    # Per-turn details are in SPIRAL.json.
    result = {
        k: v for k, v in result.items() if k not in ("per_turn", "per_sheet", "pairs", "spliced")
    }
    return result, False, False


def _correct_field(args):
    from .export_settings import range_request
    from .correction_workflow import DEFAULTS as CORRECTION_DEFAULTS, correct_field

    if not args.fibres_afv and not args.verified_patches:
        raise ValueError("give --fibres-afv, --verified-patches, or both")
    settings = {k: vars(args)[k] for k in CORRECTION_DEFAULTS if k in vars(args)}
    fibres = (
        (args.fibres_afv, args.fibres_afv_geometry, args.fibre_family) if args.fibres_afv else None
    )
    patch_frame = dict(
        voxel_um=args.verified_patches_voxel_um,
        origin_xyz_um=args.verified_patches_origin_xyz_um,
    )
    result = correct_field(
        range_request(args),
        args.output,
        fibres=fibres,
        verified_patches=args.verified_patches,
        patch_frame=patch_frame,
        settings=settings,
    )
    return result, False, False


def _calibrate_spiral(args):
    from .export_settings import range_request
    from .spiral_calibration import DEFAULTS, calibrate_spiral, ct_line_from_volume

    request = range_request(args)
    settings = {k: vars(args)[k] for k in DEFAULTS if k in vars(args)}
    fibres = None
    if args.fibres_afv:
        fibres = (args.fibres_afv, args.fibres_afv_geometry, args.fibre_family)
    correction = None
    if args.correction:
        from .correction_workflow import load_correction

        correction = load_correction(args.correction, request, allow_no_gain=args.allow_no_gain)
    selected = None
    if args.scroll:
        selected = resolve_source(
            args.scroll,
            None,
            args.scan,
            cache=args.cache,
            offline=args.offline,
        )
    orient_keys = (
        "z_direction_is_top_to_bottom",
        "left_handed_coordinates",
        "spiral_outward_sense",
    )
    orientation = {}
    if selected is not None:
        for key in ("z_direction_is_top_to_bottom", "left_handed_coordinates"):
            if key in selected:
                orientation[key] = selected[key]
    for key in orient_keys:
        if key in request:
            orientation[key] = request[key]
    for key in orient_keys:
        if key in vars(args):
            orientation[key] = vars(args)[key]
    ct_source = args.source or (selected["source"] if selected is not None else None)
    ct_voxel_um = (
        args.voxel_um
        if args.voxel_um is not None
        else (selected.get("voxel_um") if selected is not None else None)
    )
    ct = None
    volume = None
    if ct_source and not args.no_ct:
        volume = Volume(ct_source, voxel_um=ct_voxel_um, level=args.level, cache=args.cache)
        ct = ct_line_from_volume(volume, float(request["geometry"]["voxel_um"]))
    try:
        result = calibrate_spiral(
            request,
            args.output,
            fibres=fibres,
            ct=ct,
            orientation=orientation or None,
            correction=correction,
            settings=settings,
            apply_estimates=args.apply_estimates,
        )
    finally:
        if volume is not None:
            volume.close()
    result = dict(
        status="CALIBRATED",
        output=str(args.output),
        sheet_step=result["sheet_step"],
        h=result["h"]["value"],
    )
    return result, False, False


def _join_ranges(args):
    from .range_surface import join_ranges

    result = join_ranges(args.inputs, args.output)
    return result, False, False


def _cut_range(args):
    from .range_pieces import cut_range, read_columns

    result = cut_range(
        args.range,
        args.output,
        max_turns=args.max_turns,
        z_samples=args.z_samples,
        overlap_ticks=args.overlap_ticks,
        columns=read_columns(args.columns) if args.columns else None,
        resume=args.resume,
    )
    # The piece list can be long; the file has it.
    result = dict(
        {k: v for k, v in result.items() if k != "pieces"},
        pieces=len(result["pieces"]),
        pieces_with_geometry=sum(p["bundle"] is not None for p in result["pieces"]),
        pieces_file=str(Path(args.output).expanduser().absolute() / "PIECES.json"),
    )
    return result, False, False


def _export_sheets(args):
    stages = getattr(args, "stages", "all")
    if stages != "all" and args.run:
        raise ValueError("--stages requires an explicit mesh bundle or field source")
    if stages != "all" and args.flattening_method:
        raise ValueError("--stages requires --flattening-solver and --scope")
    if not args.run:
        if stages == "uv":
            if args.source is not None or args.level is not None or args.voxel_um is not None:
                raise ValueError(
                    "UV-only publication must not depend on the CT: omit --source, --level and --voxel-um"
                )
        else:
            if not args.source:
                raise ValueError("--source is required without --run")
            if args.level is None:
                args.level = 0
    from .flattening.native_export import available as native_route

    if args.run:
        from .flattening.run_sheet_export import export_run as export_existing
    elif args.flattening_method:
        if args.flattening_solver is not None or args.scope is not None:
            raise ValueError("--flattening-method cannot combine with --flattening-solver/--scope")
        if args.flattening_method == "patches":
            from .flattening.patches import export_existing
        else:
            from .flattening.original_pipeline import export_existing
    elif (
        stages == "all" and args.flattening_solver is None and args.scope is None and native_route()
    ):
        # Default: every level through the scroll render-ct sheet route.
        from .flattening.native_export import export_existing
    else:
        # Experimental matrix lane (LSCM is the platform default outside Linux x86_64).
        from .flattening.selection import DEFAULT_SCOPE, default_solver

        args.flattening_solver = args.flattening_solver or default_solver()
        args.scope = args.scope or DEFAULT_SCOPE
        from .flattening.matrix_pipeline import export_existing
    from .flattening import native_export as _native

    if args.turn_prep_workers is not None and (
        not args.turn_pipeline or args.turn_prep_workers < 1
    ):
        raise ValueError("--turn-prep-workers needs --turn-pipeline and a positive worker count")
    if args.turn_pipeline or args.turn_timings:
        from .spiral_sheets import spiral_root

        if (
            export_existing is not _native.export_existing
            or not args.mesh_bundle
            or spiral_root(Path(args.mesh_bundle).expanduser()) is None
        ):
            raise ValueError(
                "--turn-pipeline/--turn-timings require a native extract-spiral export"
            )
    if (
        export_existing is not _native.export_existing
        and not args.run
        and (args.surface_time_limit is not None or args.extra_surface_seconds is not None)
    ):
        raise ValueError(
            "--surface-time-limit/--extra-surface-seconds belong to the default "
            "render-ct route; omit --flattening-solver/--scope/--flattening-method"
        )
    from .export_settings import field_request, flattening_request
    from .cli_settings import field_overrides

    if (args.run or args.mesh_bundle) and field_overrides(args):
        raise ValueError("saved run/mesh sources cannot combine with field overrides")
    args.resolved_field = field_request(args)
    if not args.run:
        args.resolved_flattening = flattening_request(args)
        if (args.resolved_field is None) == (args.mesh_bundle is None):
            raise ValueError("exactly one field or mesh source required")
        if args.resolved_field is not None:
            from .surface_sources import FieldSource

            with FieldSource(
                args.resolved_field["field"], args.resolved_field["geometry"]
            ) as source:
                source.validate(hashes=True)
    result = export_existing(args)
    return result, False, False


def _tifxyz(args):
    from .tifxyz import _path, export_field, verify_export
    from .config import tifxyz_settings
    from .export_settings import tifxyz_request

    out = _path(Path(args.output).expanduser())
    interrupted = False

    def handle(signum, frame):
        nonlocal interrupted
        interrupted = True

    previous = {sig: signal.signal(sig, handle) for sig in (signal.SIGINT, signal.SIGTERM)}
    stop = lambda: interrupted or (out / "STOP").exists()
    try:
        if args.command == "verify-tifxyz":
            result = verify_export(out, stop=stop)
            if result.get("status") not in (
                "TIFXYZ_VERIFIED",
                "TIFXYZ_PARTIAL_VERIFIED",
                "PAUSED",
                "BLOCKED",
                "FAILED",
            ):
                raise ValueError("unexpected tifxyz verification result")
        else:
            source = _path(Path(args.field_run).expanduser())
            if out == source or source in out.parents:
                raise ValueError("standalone output must be outside the read-only field run")
            request = tifxyz_request(args)
            settings = tifxyz_settings(out, request, resume=args.resume)
            result = export_field(source, out, settings, resume=args.resume, stop=stop)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    result = dict(
        result,
        experimental=True,
        comparison_status="UNMEASURED",
        comparison_reason="reference OOM",
    )
    return result, True, False


def _demo(args):
    from .demo import synthetic
    from .workflow import run

    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError("demo output already exists; use resume")
    if args.device is None:
        import torch

        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    source = synthetic(output.with_name(output.name + "-ct.zarr"))
    config = dict(
        source=source,
        output=str(output),
        prediction=args.prediction,
        model_path=args.model_path,
        device=args.device,
        chunk=64,
        field_chunk=64,
        sweeps=1,
        seed_stride=4,
        chart_faces=1024,
        cache=str(output.with_name(output.name + "-cache")),
        reserve_bytes=0,
    )
    result = run(config)
    return result, False, False


def _continue_run(args):
    root = Path(args.run).expanduser().resolve()
    state = json.loads((root / "RUN.json").read_bytes())
    direct = state["config"].get("surface_output", "atlas") == "tifxyz" and args.command != "status"
    native = (
        state["config"].get("surface_output", "atlas") == "native"
        and state["config"].get("flattening_method") != "original"
        and args.command != "status"
    )
    if args.command == "status":
        result = state
        progress = root / "surfaces/STATUS.json"
        if progress.is_file():
            result = dict(state, native_progress=json.loads(progress.read_bytes()))
        afv_progress = root / "fibres/STATUS.json"
        try:
            detail = json.loads(afv_progress.read_bytes())
            if isinstance(detail, dict) and detail.get("schema") == "afv-import-progress-v1":
                json.dumps(detail, allow_nan=False)
                result = dict(result, afv_progress=detail)
        except (OSError, ValueError):
            pass  # Advisory progress must not hide the authoritative run state.
    else:
        from .execution import parse_assignments
        from .workflow import run

        result = run(
            state["config"],
            resume=True,
            until=("fibres" if state.get("preparation_only") else None)
            if args.command == "resume"
            else args.command,
            extra_surface_seconds=getattr(args, "extra_surface_seconds", 0.0),
            field_sweeps=getattr(args, "field_sweeps", None),
            offline=args.offline,
            device=resolve_device(args.device) if getattr(args, "device", None) else None,
            execution=parse_assignments(getattr(args, "set", None)) or None,
        )
    return result, direct, native


COMMANDS = {
    "inspect": _inspect,
    "doctor": _doctor,
    "models": _models,
    "run": _run,
    "plan": _run,
    "export-uvw": _export_uvw,
    "extract-range": _extract_range,
    "export-spiral-crossings": _export_spiral_crossings,
    "extract-spiral": _extract_spiral,
    "correct-field": _correct_field,
    "calibrate-spiral": _calibrate_spiral,
    "join-ranges": _join_ranges,
    "cut-range": _cut_range,
    "export-sheets": _export_sheets,
    "tifxyz": _tifxyz,
    "verify-tifxyz": _tifxyz,
    "demo": _demo,
    "resume": _continue_run,
    "status": _continue_run,
    "prepare": _continue_run,
    "fibres": _continue_run,
    "field": _continue_run,
    "mesh": _continue_run,
    "flatten": _continue_run,
    "assemble": _continue_run,
    "render": _continue_run,
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "prepared":
        from .field_workflow import main as prepared_main

        return prepared_main(argv[1:])
    if argv and argv[0] in TOOLS:
        module = importlib.import_module("." + TOOLS[argv[0]][0], __package__)
        try:
            return module.main(argv[1:])
        except (ValueError, OSError, RuntimeError) as error:
            print(f"winding-field {argv[0]}: {error}", file=sys.stderr)
            return 1
    args = _parse_command(argv)
    try:
        result, direct, native = COMMANDS[args.command](args)
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.command == "doctor" and not result.get("preflight", {}).get("ready", True):
            return 1
        if args.command == "export-sheets" and result.get("route") == "native-sheet":
            from .flattening.native_export import short

            if short(result):
                # Same contract as scroll render-ct: a level paused or under its target.
                print("winding-field: WARNING " + short(result), file=sys.stderr)
                return 4
        if native:
            native_result = result.get("native_result", result)
            if result.get("status") == "PAUSED" and native_result.get("reason") in (
                "TIME_LIMIT",
                "RSS_LIMIT",
                "RSS_OBSERVATION",
                "DISK_HEADROOM",
                "SCRATCH_LIMIT",
            ):
                return 75
            return (
                2
                if result.get("status") == "PARTIAL"
                else 1
                if result.get("status") == "FAILED"
                else 0
            )
        return tifxyz_exit_code(result) if direct else 0
    except (ValueError, OSError, RuntimeError) as error:
        print(f"winding-field: {error}", file=sys.stderr)
        return 1
