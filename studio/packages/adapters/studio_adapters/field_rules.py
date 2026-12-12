"""Field-solver settings the CLI refuses, checked before a plan is accepted.

Mirrors ``winding_field.config.validate_config`` for the
Schwarz, colour-batch, prior, orientation, disk-estimate and flattening-scope flags, plus the memory checks the
CLI makes when the field stage starts (``field.memory_plan``), so a plan that
the CLI would refuse is refused in preflight with the same reason instead of
failing as a run. Only operations whose frozen parser has these parameters
(``wf.run``, ``wf.plan``) are checked.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .base import Capabilities, Issue

FIELD_OPERATIONS = {"wf.run", "wf.plan"}
# 16 probes per node in the CLI's sheet check: 2 radii x 8 tangent directions.
SHEET_CHECK_PROBES = 16
LOCAL_WORKERS = (1, 64)
DEVICE = re.compile(r"^(cpu|mps|cuda(:\d+)?)$")


def _is_int(value: Any) -> bool:
    return type(value) is int


def _set(parameters: dict, name: str) -> bool:
    return parameters.get(name) is not None


def local_devices(value: Any) -> list[str] | None:
    """The CLI's ``--field-local-devices`` parse: comma-separated, blanks dropped."""
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return None


def winding_surface(parameters: dict) -> bool:
    if parameters.get("surface_model") is not None:
        return parameters["surface_model"] == "winding-surface"
    return parameters.get("prediction") == "winding-surface" or bool(
        parameters.get("winding_tiles") or parameters.get("winding_model_path")
    )


def _model_issues(operation_id: str, parameters: dict) -> list[Issue]:
    issues = []
    tiles = ("winding_model_path", "winding_tile_size", "winding_tile_stride")
    winding_flags = (
        *tiles,
        "winding_tiles",
        "phase_pair_weight",
        "max_phase_span_turns",
        "embedding_pair_weight",
        "embedding_min_cosine",
        "afv_cut_phase_turns",
        "afv_cut_min_cosine",
    )
    scroll = operation_id == "wf.scroll_plan"
    winding = parameters.get("surface_model") == "winding-surface" if scroll else winding_surface(parameters)
    if not winding:
        if scroll and (not parameters.get("coarse") or not parameters.get("lasagna_input")):
            issues.append(
                Issue(
                    "LASAGNA_INPUT_REQUIRED", "Lasagna scroll plans require a coarse field and Lasagna input.", "coarse"
                )
            )
        if (
            any(_set(parameters, name) for name in winding_flags)
            or parameters.get("prediction") == "winding-surface"
            or parameters.get("field_orientation") == "tile-sync"
        ):
            issues.append(Issue("WINDING_REQUIRED", "Select winding-surface to use these options.", "surface_model"))
        return issues
    if any(
        _set(parameters, name)
        for name in parameters
        if name.startswith("lasagna_")
        and (
            name in ("lasagna_input", "lasagna_geometry", "lasagna_model_path", "lasagna_python")
            or name.endswith("_downsample")
        )
    ):
        issues.append(
            Issue(
                "WINDING_LASAGNA_CONFLICT",
                "Winding-surface conflicts with Lasagna inputs or inference options.",
                "surface_model",
            )
        )
    if parameters.get("winding_tiles") and any(_set(parameters, name) for name in tiles):
        issues.append(Issue("WINDING_TILES_CONFLICT", "Choose imported tiles or model inference.", "winding_tiles"))
    stride = parameters.get("winding_tile_stride")
    size = parameters.get("winding_tile_size", 192)
    if (
        not _is_int(size)
        or not 16 <= size <= 512
        or (stride is not None and (not _is_int(stride) or not 8 <= stride < size))
    ):
        issues.append(
            Issue(
                "WINDING_TILE_SIZE",
                "Tile size must be 16–512. Stride must be at least 8 and below tile size.",
                "winding_tile_stride",
            )
        )
    return issues


def _long_pair_issues(parameters: dict) -> list[Issue]:
    lags = parameters.get("fibre_long_lags_um")
    if lags is None and parameters.get("fibre_long_weight") is None:
        return []
    if (
        not isinstance(lags, (list, tuple))
        or not lags
        or not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in lags)
        or any(left >= right for left, right in zip(lags, lags[1:]))
    ):
        return [
            Issue(
                "LONG_PAIR_LAGS", "Enter strictly increasing positive fibre lags in micrometres.", "fibre_long_lags_um"
            )
        ]
    weight = parameters.get("fibre_long_weight", parameters.get("fibre_weight", 1.0))
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
        return [Issue("LONG_PAIR_WEIGHT", "Long fibre pairs require a positive finite weight.", "fibre_long_weight")]
    scope = parameters.get("field_pair_scope", "global" if parameters.get("field_coarse_factor") else "block")
    if scope != "global" or parameters.get("field_scope") == "supported" or parameters.get("bounded_preparation"):
        return [
            Issue("LONG_PAIR_SCOPE", "Use global pairs, the full field and unbounded preparation.", "field_pair_scope")
        ]
    return []


def field_rule_issues(operation_id: str, parameters: dict, capabilities: Capabilities | None = None) -> list[Issue]:
    if operation_id == "wf.scroll_plan":
        return _model_issues(operation_id, parameters)
    if operation_id not in FIELD_OPERATIONS:
        return []
    issues = _model_issues(operation_id, parameters) + _long_pair_issues(parameters)

    def refuse(code: str, message: str, field: str) -> None:
        issues.append(Issue(code, message, field))

    # --flattening-scope sheet (CLI 2.0.1, cli.py): native surfaces flattened by SLIM; an
    # unset method resolves to SLIM on supported Linux native exports.
    if parameters.get("flattening_scope") == "sheet" and (
        parameters.get("surface_output", "native") != "native"
        or parameters.get("flattening_method") not in (None, "slim")
    ):
        refuse(
            "FLATTENING_SCOPE_NEEDS_NATIVE_SLIM",
            "flattening_scope sheet requires surface_output native and flattening_method slim",
            "flattening_scope",
        )

    coarse = parameters.get("field_coarse_factor") or 0
    if coarse == 1:
        refuse("FIELD_COARSE_FACTOR", "field_coarse_factor must be 0 (off) or at least 2", "field_coarse_factor")

    # Colour-batched Schwarz (CLI #128).
    colours = parameters.get("field_colours") or 0
    if colours not in (0, 8) or not _is_int(colours):
        refuse("FIELD_COLOURS", "field_colours must be 0 or 8", "field_colours")
    elif colours and not coarse:
        refuse("FIELD_COLOURS_NEEDS_COARSE", "field_colours 8 requires field_coarse_factor (Schwarz)", "field_colours")
    for name in ("field_local_workers", "field_local_devices"):
        if _set(parameters, name) and not colours:
            refuse("FIELD_LOCAL_NEEDS_COLOURS", f"{name} requires field_colours 8", name)
    workers = parameters.get("field_local_workers")
    if workers is not None and (not _is_int(workers) or not LOCAL_WORKERS[0] <= workers <= LOCAL_WORKERS[1]):
        refuse(
            "FIELD_LOCAL_WORKERS",
            f"field_local_workers must be an integer from {LOCAL_WORKERS[0]} to {LOCAL_WORKERS[1]}",
            "field_local_workers",
        )
    if _set(parameters, "field_local_devices"):
        devices = local_devices(parameters["field_local_devices"])
        if not devices:
            refuse(
                "FIELD_LOCAL_DEVICES",
                "field_local_devices must name at least one device, e.g. cuda:0,cuda:1",
                "field_local_devices",
            )
        elif bad := [item for item in devices if not DEVICE.match(item)]:
            refuse(
                "FIELD_LOCAL_DEVICES",
                f"field_local_devices: {bad} are not device names (cpu, cuda, cuda:N or mps)",
                "field_local_devices",
            )
        elif capabilities is not None:
            if any(item.startswith("cuda") for item in devices) and not capabilities.cuda_available:
                refuse(
                    "ACCELERATOR_UNAVAILABLE",
                    "field_local_devices names CUDA but CUDA is not usable in the CLI runtime",
                    "field_local_devices",
                )
            if "mps" in devices and not capabilities.mps_available:
                refuse(
                    "ACCELERATOR_UNAVAILABLE",
                    "field_local_devices names MPS but MPS is not usable in the CLI runtime",
                    "field_local_devices",
                )
    if colours == 8:
        # Colour batches need sweep checkpoints (the whole field in RAM); the CLI
        # falls back to block checkpoints, and then refuses, in these cases.
        if parameters.get("field_memory") == "disk":
            refuse(
                "FIELD_COLOURS_NEEDS_RAM",
                "field_colours 8 needs the whole field in RAM; field_memory disk uses block checkpoints",
                "field_memory",
            )
        if parameters.get("field_advice"):
            refuse(
                "FIELD_COLOURS_NEEDS_RAM",
                "field_colours 8 needs sweep checkpoints; field advice reads the checkpoint at every block",
                "field_advice",
            )
        if parameters.get("bounded_preparation"):
            refuse(
                "FIELD_COLOURS_NEEDS_RAM",
                "field_colours 8 needs sweep checkpoints; a bounded field admits one block at a time",
                "bounded_preparation",
            )

    # Disk pre-check scale (CLI #132): a measured compressed/uncompressed ratio.
    fraction = parameters.get("disk_estimate_fraction")
    if fraction is not None and (type(fraction) not in (int, float) or not 0 < fraction <= 1):
        refuse("DISK_ESTIMATE_FRACTION", "disk_estimate_fraction must be a number in (0, 1]", "disk_estimate_fraction")

    # Prior, scope and orientation (CLI #125, #126).
    prior = parameters.get("field_prior")
    if parameters.get("field_prior_calibration") == "inherit" and not prior:
        refuse("FIELD_PRIOR_REQUIRED", "field_prior_calibration inherit requires field_prior", "field_prior")
    if parameters.get("field_scope") == "supported":
        if not prior:
            refuse("FIELD_PRIOR_REQUIRED", "field_scope supported requires field_prior", "field_prior")
        if coarse:
            refuse(
                "FIELD_SCOPE_WITH_COARSE",
                "field_scope supported cannot be combined with field_coarse_factor (the coarse solve needs every chunk)",
                "field_scope",
            )
    orientation = parameters.get("field_orientation") or "radial"
    if orientation == "prior-gradient" and not prior:
        refuse(
            "FIELD_PRIOR_REQUIRED",
            "field_orientation prior-gradient requires field_prior (select a completed field run)",
            "field_prior",
        )
    share = parameters.get("field_orientation_max_disagreement")
    least = parameters.get("field_orientation_min_probes")
    if share is not None and (type(share) not in (int, float) or not 0 <= share <= 1):
        refuse(
            "FIELD_ORIENTATION_CHECK",
            "field_orientation_max_disagreement must be from 0 to 1",
            "field_orientation_max_disagreement",
        )
    if least is not None and (not _is_int(least) or not 0 <= least <= SHEET_CHECK_PROBES):
        refuse(
            "FIELD_ORIENTATION_CHECK",
            f"field_orientation_min_probes must be an integer from 0 to {SHEET_CHECK_PROBES}",
            "field_orientation_min_probes",
        )
    if (share is not None or least is not None) and orientation != "prior-gradient":
        refuse(
            "FIELD_ORIENTATION_CHECK",
            "the orientation sheet check requires field_orientation prior-gradient",
            "field_orientation",
        )
    if least is not None and (share is None or (type(share) in (int, float) and share >= 1)):
        refuse(
            "FIELD_ORIENTATION_CHECK",
            "field_orientation_min_probes requires field_orientation_max_disagreement below 1",
            "field_orientation_min_probes",
        )
    return issues


SURFACE_OPERATIONS = {"wf.prepared_mesh", "wf.prepared_render", "wf.prepared_surfaces", "wf.prepared_ranges"}


SPIRAL_FIELD_DESCRIPTOR = ("field_config", "field_path", "field_url")


def spiral_crossings_issues(parameters: dict) -> list[Issue]:
    """``export-spiral-crossings`` reads --run or a field descriptor (cli.py, CLI #152)."""
    issues: list[Issue] = []
    if not parameters.get("run") and not any(parameters.get(name) for name in SPIRAL_FIELD_DESCRIPTOR):
        issues.append(Issue("FIELD_SOURCE_REQUIRED", "export-spiral-crossings needs run or a field descriptor", "run"))
    ranges = parameters.get("w_range")
    if isinstance(ranges, (list, tuple)) and len(ranges) % 2 == 0:
        for index in range(0, len(ranges), 2):
            low, high = ranges[index], ranges[index + 1]
            if isinstance(low, (int, float)) and isinstance(high, (int, float)) and not low < high:
                issues.append(Issue("W_RANGE_ORDER", "each w_range band needs W0 < W1", "w_range"))
                break
    crossings = parameters.get("min_crossings")
    if _is_int(crossings) and crossings < 2:
        issues.append(Issue("MIN_CROSSINGS", "min_crossings must be at least 2", "min_crossings"))
    return issues


EXPORT_RUN_FIXED = ("source", "level", "voxel_um", "flattening_solver", "scope")


def export_run_issues(parameters: dict) -> list[Issue]:
    """``export-sheets --run`` takes its CT and field from the saved run and refuses manual
    inputs (flattening/run_sheet_export.export_run, CLI 165449d)."""
    if not parameters.get("run"):
        return []
    issues = [
        Issue("EXPORT_RUN_FIXED", f"--run uses the run's saved CT and field; omit {name}", name)
        for name in EXPORT_RUN_FIXED
        if parameters.get(name) is not None
    ]
    for name in ("field_config", "field_path", "field_url", "mesh_bundle"):
        if parameters.get(name):
            issues.append(Issue("EXPORT_RUN_FIXED", f"run and {name} are mutually exclusive", name))
    if parameters.get("flattening_method") not in (None, "original"):
        issues.append(
            Issue(
                "EXPORT_RUN_METHOD",
                "--run takes the default sheet route or flattening_method original",
                "flattening_method",
            )
        )
    if parameters.get("stages") not in (None, "all"):
        issues.append(Issue("EXPORT_RUN_FIXED", "--stages needs an explicit mesh bundle or field source", "stages"))
    if not parameters.get("levels"):
        issues.append(Issue("EXPORT_RUN_LEVELS", "--run needs levels (raw field isovalues)", "levels"))
    return issues


def surface_rule_issues(operation_id: str, parameters: dict) -> list[Issue]:
    """``prepared mesh|render|surfaces|ranges`` share one parser; the CLI refuses flags
    that belong to another action (surface_workflow.main, CLI #134)."""
    if operation_id in {"wf.calibrate_spiral", "wf.correct_field", "wf.extract_spiral"}:
        issues = []
        if not any(parameters.get(name) for name in ("config", "field_path", "field_url")):
            issues.append(
                Issue("FIELD_REQUIRED", "Provide a field recipe, a local field revision or a field URL.", "config")
            )
        if operation_id == "wf.correct_field" and not (
            parameters.get("fibres_afv") or parameters.get("verified_patches")
        ):
            issues.append(Issue("CORRECTION_INPUT", "Supply AFV fibres, verified patches or both.", "fibres_afv"))
        turns = parameters.get("turns")
        if (
            isinstance(turns, (list, tuple))
            and len(turns) == 2
            and all(_is_int(v) for v in turns)
            and turns[0] > turns[1]
        ):
            issues.append(Issue("TURN_ORDER", "First turn must be at most the last turn.", "turns"))
        return issues
    if operation_id == "wf.cut_range":
        issues = []
        for name, minimum in [("z_samples", 2), ("overlap_ticks", 0)]:
            if _set(parameters, name) and (not _is_int(parameters[name]) or parameters[name] < minimum):
                issues.append(Issue("CUT_LIMIT", f"{name} must be at least {minimum}.", name))
        return issues
    if operation_id == "wf.export_spiral_crossings":
        return spiral_crossings_issues(parameters)
    if operation_id == "wf.export_sheets":
        return export_run_issues(parameters)
    if operation_id not in SURFACE_OPERATIONS:
        return []
    issues: list[Issue] = []
    workers = parameters.get("ranges_workers")
    if operation_id == "wf.prepared_ranges":
        for name in ("tile_ranges", "parallel_levels", "resume", "then_flatten", "flatten_cli_config"):
            if parameters.get(name):
                issues.append(
                    Issue("RANGES_FLAG", f"prepared ranges takes config, output and ranges_workers; not {name}", name)
                )
        if workers is not None and (not _is_int(workers) or workers < 1):
            issues.append(Issue("RANGES_WORKERS", "ranges_workers must be a positive integer", "ranges_workers"))
        return issues
    if workers is not None:
        issues.append(Issue("RANGES_WORKERS", "ranges_workers applies to prepared ranges", "ranges_workers"))
    if operation_id == "wf.prepared_render" and parameters.get("tile_ranges"):
        issues.append(
            Issue("TILE_RANGES_UNSUPPORTED", "tile_ranges applies to mesh and surfaces, not render", "tile_ranges")
        )
    return issues


def requires_cuda_slim(operation_id: str, parameters: dict) -> bool:
    if (
        operation_id == "wf.prepared_mesh"
        and parameters.get("then_flatten")
        and not parameters.get("flatten_cli_config")
    ):
        return True
    if operation_id == "wf.export_sheets":
        return parameters.get("stages", "all") == "all" and not any(
            parameters.get(key) for key in ("scope", "flattening_solver", "flattening_method")
        )
    if operation_id == "wf.scroll_render_ct":
        return parameters.get("flattening_method", "slim") == "slim"
    return (
        operation_id in {"wf.run", "wf.flatten", "wf.assemble", "wf.render", "wf.resume"}
        and (operation_id != "wf.run" or parameters.get("until") not in {"prepare", "fibres", "field", "mesh"})
        and parameters.get("surface_output", "native") == "native"
        and parameters.get("flattening_method", "slim") == "slim"
    )
