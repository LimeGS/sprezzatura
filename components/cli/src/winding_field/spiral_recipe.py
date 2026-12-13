"""Validate cylindrical extraction recipes and bind every numerical module."""

from importlib.metadata import version
import json
import math
from pathlib import Path
import platform

import numpy as np


from . import geometry_native
from .spiral_cut import SEAM_HALF_WIDTH_CELLS
from .spiral_orientation import (
    handedness_from_sense,
    orientation_metadata,
    outward_sense_from_handedness,
    radial_w_sign,
    resolve_orientation,
)
from .util import file_sha


VERSION = "spiral-grid-v1"
RANGE_ONLY_KEYS = ("W_ref", "theta_ref", "samples_per_w", "max_edge_world", "ray_support")
DEFAULTS = dict(
    phase=0.5,
    nth=6400,
    min_area_mm2=1.0,
    slab=128,
    turns_per_job=12,
    tile=128,
    smoothing_um=1000.0,
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _int(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low},{high}]")
    return value


def spiral_recipe(request, source, turns):
    """Normalise a spiral request; the result is the run identity (no paths)."""
    allowed = {
        "field",
        "geometry",
        "umbilicus",
        "h",
        "sheet_step",
        "output_voxel_um",
        "output_origin_xyz_um",
        "turns_per_sheet",
        "grid_layout",
        "z_direction_is_top_to_bottom",
        "left_handed_coordinates",
        "spiral_outward_sense",
        "surface_side",
        "hv_offset_sheets",
    }
    allowed |= set(DEFAULTS) | set(RANGE_ONLY_KEYS)
    if not isinstance(request, dict) or set(request) - allowed:
        raise ValueError(f"unknown spiral recipe fields: {sorted(set(request) - allowed)}")
    h_val = request.get("h")
    if h_val is not None and (type(h_val) is not int or h_val not in (-1, 1)):
        raise ValueError("explicit handedness h must be -1 or +1")
    cp = np.asarray(request.get("umbilicus"), dtype=float)
    if (
        cp.ndim != 2
        or cp.shape[1:] != (3,)
        or len(cp) < 2
        or not np.isfinite(cp).all()
        or not np.all(np.diff(cp[:, 2]) > 0)
    ):
        raise ValueError("umbilicus requires finite world XYZ points in strictly increasing Z")
    if min(source.shape) < 2:
        raise ValueError("spiral source requires at least two samples on each axis")
    if (
        not isinstance(turns, (list, tuple))
        or len(turns) != 2
        or any(type(k) is not int for k in turns)
        or turns[0] > turns[1]
    ):
        raise ValueError("turns must be two integers K0 <= K1")
    turns_per_sheet = _int(request.get("turns_per_sheet", 1), "turns_per_sheet", 1, 256)
    grid_layout = request.get("grid_layout", "spiral")
    if grid_layout not in ("spiral", "catalog"):
        raise ValueError("grid_layout must be 'spiral' or 'catalog'")
    explicit_sense = request.get("spiral_outward_sense")
    orient = resolve_orientation(
        z_direction_is_top_to_bottom=request.get("z_direction_is_top_to_bottom"),
        left_handed_coordinates=request.get("left_handed_coordinates"),
        spiral_outward_sense=explicit_sense,
    )
    need_orient = grid_layout == "catalog" or any(v is not None for v in orient.values())
    orientation_entry = None
    if need_orient:
        w_sign = radial_w_sign(source, cp)
        if explicit_sense is not None:
            expected_h = handedness_from_sense(orient["spiral_outward_sense"], w_sign)
            if h_val is None:
                h_val = expected_h
            elif h_val != expected_h:
                raise ValueError(
                    f"explicit h={h_val} contradicts orientation spiral_outward_sense="
                    f"{orient['spiral_outward_sense']!r} with radial W sign {w_sign:+d} "
                    f"(expected h={expected_h:+d})"
                )
            outward_sense = orient["spiral_outward_sense"]
        elif orient["spiral_outward_sense"] is not None:
            if h_val is None:
                h_val = handedness_from_sense(orient["spiral_outward_sense"], w_sign)
                outward_sense = orient["spiral_outward_sense"]
            else:
                outward_sense = outward_sense_from_handedness(h_val, w_sign)
        else:
            if h_val is None:
                raise ValueError("explicit handedness h must be -1 or +1")
            outward_sense = outward_sense_from_handedness(h_val, w_sign)
        if grid_layout == "catalog":
            orientation_entry = orientation_metadata(
                z_direction_is_top_to_bottom=orient["z_direction_is_top_to_bottom"],
                outward_sense=outward_sense,
                left_handed_coordinates=orient["left_handed_coordinates"],
            )
    elif h_val is None:
        raise ValueError("explicit handedness h must be -1 or +1")

    surface_side = request.get("surface_side", "mid")
    if surface_side not in ("mid", "recto", "verso"):
        raise ValueError("surface_side must be 'mid', 'recto', or 'verso'")
    hv_offset = request.get("hv_offset_sheets")
    if hv_offset is not None:
        if (
            type(hv_offset) not in (int, float)
            or not math.isfinite(hv_offset)
            or abs(hv_offset) >= 1.0
        ):
            raise ValueError("hv_offset_sheets must be a finite number with abs < 1.0")
        hv_offset = float(hv_offset)
    if surface_side != "mid" and hv_offset is None:
        raise ValueError("hv_offset_sheets is required when surface_side is 'recto' or 'verso'")

    settings = {k: request.get(k, v) for k, v in DEFAULTS.items()}
    phase = settings["phase"]
    if type(phase) not in (int, float) or not 0 <= phase < 1:
        raise ValueError("phase must be in [0,1)")
    _int(settings["nth"], "nth", 64, 65536)
    _int(settings["slab"], "slab", 2, 4096)
    _int(settings["turns_per_job"], "turns_per_job", 1, 256)
    _int(settings["tile"], "tile", 2, 256)
    if type(settings["min_area_mm2"]) not in (int, float) or not settings["min_area_mm2"] >= 0:
        raise ValueError("min_area_mm2 must be nonnegative")
    _positive(settings["smoothing_um"], "smoothing_um")
    step = _positive(request.get("sheet_step", source.sheet_step), "sheet_step")
    out_um = _positive(request.get("output_voxel_um", source.voxel_um), "output_voxel_um")
    raw_origin = request.get("output_origin_xyz_um", [0.0, 0.0, 0.0])
    if (
        not isinstance(raw_origin, (list, tuple))
        or len(raw_origin) != 3
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in raw_origin)
    ):
        raise ValueError("output_origin_xyz_um must be three finite numbers [X, Y, Z]")
    out_origin_um = [float(v) for v in raw_origin]
    field = dict(request["field"])
    field.pop("path", None)
    if "mask" in field:
        field["mask"] = {"sha256": field["mask"]["sha256"]}
    here = Path(__file__)
    code_files = [
        "spiral_grid.py",
        "spiral_cut.py",
        "native_mesh.py",
        "surface_mesh.py",
        "spiral_recipe.py",
        "spiral_io.py",
        "spiral_slabs.py",
        "spiral_raster.py",
        "spiral_turns.py",
        "spiral_join.py",
        "spiral_quality.py",
    ]
    if grid_layout == "catalog" or turns_per_sheet > 1:
        code_files.append("spiral_orientation.py")
    recipe = dict(
        version=VERSION,
        field=field,
        geometry=source.identity["geometry"],
        umbilicus=cp.tolist(),
        h=h_val,
        sheet_step=step,
        phase=float(phase),
        turns=list(turns),
        output_voxel_um=out_um,
        output_origin_xyz_um=out_origin_um,
        nth=settings["nth"],
        min_area_mm2=float(settings["min_area_mm2"]),
        slab=settings["slab"],
        turns_per_job=settings["turns_per_job"],
        tile=settings["tile"],
        smoothing_um=float(settings["smoothing_um"]),
        seam_half_width_cells=SEAM_HALF_WIDTH_CELLS,
        numeric_contract=dict(
            **geometry_native.identity(),
            python=platform.python_version(),
            numpy=np.__version__,
            scikit_image=version("scikit-image"),
            code={n: file_sha(here.with_name(n)) for n in code_files},
        ),
    )
    if turns_per_sheet > 1:
        recipe["turns_per_sheet"] = turns_per_sheet
    if orientation_entry is not None:
        recipe["grid_layout"] = "catalog"
        recipe["orientation"] = orientation_entry
    if surface_side != "mid":
        recipe["surface_side"] = surface_side
        recipe["hv_offset_sheets"] = hv_offset
    return recipe
