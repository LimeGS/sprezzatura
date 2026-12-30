"""Settings specific to the direct geometry, projection and inspection readers."""

from recipe_options import RECIPE

Options = dict[str, tuple[str, str, str]]
REQ = "Required"
OPT = "Optional"
POS = "Positive number"
COUNT = "Nonnegative integer"
BOOL = "Boolean"
TRIPLE = "XYZ triple in µm"
SPACING = "Three positive XYZ spacings in µm"
PATH = "Path or pinned path object"
VOLUME = "Local array or remote Zarr descriptor"


def schema(value: str) -> tuple[str, str, str]:
    return (f"`{value}`", REQ, "Identify the input format. Use this exact string.")


def grid(name: str, shape: bool = False, *, extract: bool = False) -> Options:
    fields = {
        name: (
            "Object",
            REQ if name == "grid" else "Field placement",
            "Match the physical placement of this array.",
        ),
        name + ".origin_xyz": (
            TRIPLE,
            "[0,0,0]" if extract else REQ,
            "Use the position of sample index zero. Adjust it after a crop.",
        ),
        name + ".spacing_xyz": (
            SPACING,
            "[1,1,1]" if extract else REQ,
            "Use the physical distance between samples along each axis.",
        ),
    }
    if shape:
        fields[name + ".shape_zyx"] = (
            "Three dimensions in ZYX order",
            OPT,
            "The extraction reader does not compare this value with the array."
            if extract
            else "Match the array dimensions.",
        )
    return fields


COMMON: Options = {
    "field": (
        VOLUME,
        REQ,
        "Use the scalar ZYX field in the same frame as the surface.",
    ),
    "mask": (
        VOLUME,
        OPT,
        "Supply binary observation support on the field grid. Keep it separate from layer validity.",
    ),
    **grid("grid", True),
    "sheet_step": (POS, REQ, "Use the field change per sheet from calibration."),
    "level": (
        "Field value or integer turn index",
        REQ,
        "With a turn object, use a spiral index. Otherwise use raw field units.",
    ),
    "turn": (
        "Object",
        OPT,
        "Supply the calibrated axis, handedness and phase for a spiral.",
    ),
    **{
        k.removeprefix("surface."): v
        for k, v in RECIPE.items()
        if k.startswith("surface.turn.")
    },
    "turn_end": (
        "Final integer turn",
        OPT,
        "Use the inclusive upper bound of a calibrated turn interval.",
    ),
    "cache_dir": (
        "Directory",
        "Input-specific",
        "Use a separate local cache for remote volumes.",
    ),
    "online": (
        BOOL,
        "false",
        "Enable network reads only with a compatible build and authorized sources.",
    ),
    "max_cache_bytes": (
        COUNT,
        "0",
        "Limit local cache size for each remote source. Zero retains all chunks.",
    ),
}
AUDIT: Options = {
    "schema": schema("sprezzatura-surface-audit-v1"),
    **COMMON,
    "ct": (
        VOLUME,
        REQ,
        "Use the original scan. The render metadata supplies its placement and offsets.",
    ),
    "tifxyz": (
        PATH,
        REQ,
        "Use the complete native product directory with the corresponding metadata.",
    ),
    "pitch_um": (
        "Positive µm per pixel",
        REQ,
        "Supply the nominal square raster pitch to measure stretch.",
    ),
    "max_error_sheets": (
        "0 ≤ value < 0.5",
        REQ,
        "Set the maximum absolute projection error in sheets before you evaluate the result.",
    ),
    "max_stretch": (
        "Factor ≥1",
        REQ,
        "Bound both extension and compression. If the check fails, examine the worst regions.",
    ),
    "max_unobserved": (
        COUNT,
        "0",
        "Only with a mask. Count samples touching an unsupported corner. Require at least one fully supported vertex.",
    ),
    "diagnostic_maps": (
        BOOL,
        "false",
        "Keep maps for failure analysis. Requires a mask and turn_end.",
    ),
}
EXTRACTION: Options = {
    "schema": schema("sprezzatura-sheet-extract-v1"),
    **COMMON,
    **grid("grid", True, extract=True),
    "frame": ("Frame label", OPT, "Copy the reference frame into the receipt."),
    "calibration": (
        "Calibration label",
        OPT,
        "Record the scale and convention. This label does not rescale inputs.",
    ),
    "multi_turn": (
        BOOL,
        "false",
        "Use with turn and turn_end to construct a continuous interval.",
    ),
    "joint_checks": (
        BOOL,
        "false",
        "Require multiple increasing calibrated turns with both H and V fibre families.",
    ),
    "joint_tile_side": (
        "Integer 8–4096 pixels",
        "4096",
        "Only with joint checks. Reduce the side length to work with smaller tiles.",
    ),
    "local_calibration": (
        BOOL,
        "false",
        "Refine the guide with CT peaks. Requires joint checks, CT and the observation mask.",
    ),
    "require_mask": (
        BOOL,
        "false",
        "For strict corner support, supply a mask and enable this option. The default can bridge missing observations.",
    ),
    "jump_guard_turns": (
        "Finite number ≥0",
        "0",
        "Limit the span in one cell. With a turn object, use turns. Otherwise use raw W units. Zero disables this guard.",
    ),
    "guide_smooth_sigma": (
        "0–16 field cells",
        "0",
        "Smooth the extraction guide for noisy fields. Compare against zero to detect lost detail.",
    ),
    "min_component_faces": (
        COUNT,
        "0",
        "Filter small disconnected pieces by face count. The largest component remains.",
    ),
    "min_component_fraction": (
        "0–1",
        "0",
        "Compare the component face count with a fraction of the largest one.",
    ),
    "z_range": (
        "Half-open index pair",
        "All planes",
        "Select a Z crop of at least two planes within the field.",
    ),
    "z_band_planes": (
        "Integer ≥8",
        "Single volume",
        "Choose overlapping bands for a tall grid. Inspect seams.",
    ),
    "z_overlap_planes": (
        "Integer ≥4 below band height",
        "Smaller of 16 and floor(height / 4)",
        "For heights 8–15 explicitly select an overlap such as 4. Requires bands.",
    ),
    "ct": (VOLUME, OPT, "Supply registered CT for locking and sampling."),
    **grid("ct_grid", True, extract=True),
    "offsets_um": (
        "Nonempty list of signed µm",
        "`[0]`",
        "Select depths in output order along the normal. Include zero for the center.",
    ),
    "pitch_um": (
        "Positive µm per pixel",
        "Minimum CT spacing or minimum field spacing",
        "Select the raster scale. Smaller pixels require more memory.",
    ),
    "surface_prob": (
        VOLUME,
        OPT,
        "Supply a registered surface probability volume to add peak evidence.",
    ),
    **grid("surface_prob_grid", True, extract=True),
    "fibres": (
        PATH,
        OPT,
        "Supply SPZFIBR1 polylines for fibre evidence. Joint checks require both families.",
    ),
    "fibre_family": (
        "`H`, `V` or `HV`",
        "`HV`",
        "Restrict to one family only for a test of its contribution outside the joint route.",
    ),
    "surface_cuda": (
        PATH,
        "WF_SURFACE_CUDA_LIBRARY if set",
        "Select the compatible surface plugin for GPU execution.",
    ),
    "cudss": (
        PATH,
        "WF_SLIM_LIBRARY if set",
        "Select a compatible cuDSS library for fibre alignment.",
    ),
    "surface_precision": (
        "`auto`, `fp64` or `mixed`",
        "WF_SURFACE_PRECISION or auto",
        "Start with auto. Compare mixed results with FP64.",
    ),
    "sheet_lock": (
        "Boolean or object",
        "true",
        "Control mesh refinement. Compare with false on the same guide.",
    ),
    **{
        k.removeprefix("surface."): v
        for k, v in RECIPE.items()
        if k.startswith(("surface.sheet_lock.", "surface.fibre_align."))
    },
    "sheet_lock.surface_side": (
        "`mid`, `recto` or `verso`",
        "`mid`",
        "Select recto for V evidence or verso for H only with verified orientation.",
    ),
    "sheet_lock.pixel_lock": (
        BOOL,
        "true",
        "Refine the covered raster after mesh alignment. Inspect changes near boundaries.",
    ),
    "sheet_lock.min_pitch_um": (
        "Number in µm",
        "40",
        "Set the lower bound on local sheet pitch from the measured spacing.",
    ),
    "sheet_lock.max_pitch_um": (
        "Number in µm",
        "600",
        "Set the upper pitch bound above the lower bound.",
    ),
    "sheet_lock.sample_step_um": (
        "Number in µm",
        "0",
        "Use zero for half the minimum CT spacing. Smaller positive steps increase sampling cost.",
    ),
    "sheet_lock.ct_weight": (
        "Number",
        "1",
        "Weight the matched CT peak. Prefer nonnegative weights.",
    ),
    "sheet_lock.prob_weight": (
        "Number",
        "1",
        "Weight the surface probability peak when probabilities are available.",
    ),
    "sheet_lock.fibre_weight": (
        "Number",
        "2",
        "Weight the local fibre depth median. Examine the support count.",
    ),
    "sheet_lock.irls_iterations": (
        COUNT,
        "4",
        "Limit the number of robust smoothing passes.",
    ),
    "sheet_lock.anchor_weight": (
        "Number",
        "0.001",
        "Keep unsupported shifts near zero. Compare with nearby supported regions.",
    ),
    "sheet_lock.fibre_lateral_radius_um": (
        "Number in µm",
        "0",
        "Use automatic search at zero. Select a positive radius for a known fibre scale.",
    ),
    "fibre_align": (
        "Object",
        "Alignment defaults",
        "Adjust the flat chart with the local H and V directions.",
    ),
    "fibre_align.adaptive_hv": (
        BOOL,
        "false",
        "Weight local direction evidence by coverage and axial agreement.",
    ),
    "fibre_align.border_weight": (
        "0–100",
        "0",
        "Positive values require joint checks and the same turn axis. Penalize metric errors across the positive X ray.",
    ),
    "fibre_align.fibre_search_radius_um": (
        "Number in µm",
        "0",
        "Use zero for three times the median edge length. Compare local tangent coverage.",
    ),
}
GUIDE: Options = {
    "schema": schema("sprezzatura-guide-v1"),
    "field": ("Array path", REQ, "Use a local rank-three field that fits in memory."),
    "mask": (
        "Array path",
        "Full support",
        "Supply the binary support mask to exclude missing data.",
    ),
    "origin_xyz_um": (TRIPLE, REQ, "Locate field index zero in physical space."),
    "spacing_xyz_um": (SPACING, REQ, "Use field spacing after you resample."),
    "level": (
        "Finite field value",
        REQ,
        "Choose a supported level. Examine the projection preflight.",
    ),
    "pitch_um": ("Positive µm", REQ, "Set spacing between chart samples."),
    "stride": (
        "Integer ≥2",
        "Finest scheduled stride",
        "Increase for a smaller guide. Check coarse sampling near folds.",
    ),
    "max_pixels": (
        "Positive integer",
        "16777216",
        "Bound the raster size before allocation.",
    ),
    "ct": ("Array path", OPT, "Add registered CT to export a center layer."),
    "ct_origin_xyz_um": (
        TRIPLE,
        "Field origin",
        "Supply a different origin only with CT.",
    ),
    "ct_spacing_xyz_um": (
        SPACING,
        "Field spacing",
        "Supply different spacings only with CT.",
    ),
}
TOPOLOGY: Options = {
    "schema": schema("sprezzatura-field-topology-v1"),
    "probability": ("ZYX array path", REQ, "Supply finite probabilities from 0 to 1."),
    "directors": ("ZYX3 array path", REQ, "Supply a finite XYZ vector per node."),
    "support": ("Binary ZYX array path", OPT, "Mark unknown samples with zero."),
    "reference": ("ZYX field path", OPT, "Provide prior layer order for comparison."),
    "origin_xyz": (
        "XYZ triple in source voxels",
        REQ,
        "Locate the first grid node in the source.",
    ),
    "spacing_xyz": (
        "Three positive voxel steps",
        REQ,
        "Specify node spacing in the source frame.",
    ),
    "voxel_mm": (
        "Positive mm per voxel",
        REQ,
        "Convert source voxels to millimetres before you compute physical distances.",
    ),
    "patch_size_mm": (
        "Positive mm",
        "5",
        "Choose a local patch size that resolves direction changes.",
    ),
    "max_profiles": (
        COUNT,
        "2000",
        "Limit the number of sampled profiles for an initial inspection.",
    ),
    "profile_step_mm": (
        "Positive mm",
        "Smallest grid spacing in mm",
        "Keep 3–1048576 samples across the interval from −0.35 to +0.35 mm.",
    ),
    "seed": (
        COUNT,
        "20261012",
        "For a comparison of profile samples, keep the same seed.",
    ),
}
UVW: Options = {
    "field": (PATH, REQ, "Read the registered scalar W array."),
    "mask": (PATH, OPT, "Exclude unsupported field samples."),
    **grid("grid"),
    "reference": ("Object", REQ, "Use a chart with a known field value."),
    "reference.mesh": (
        PATH,
        REQ,
        "Supply a reference mesh with the intended UV coordinates.",
    ),
    "reference.w": (
        "Number",
        REQ,
        "Keep the reference W inside the selected interval.",
    ),
}
SURFACE: dict[str, Options] = {
    "extract-sheet": EXTRACTION,
    "audit-surface": AUDIT,
    "tifxyz-guide": GUIDE,
    "field-topology": TOPOLOGY,
    "query-uvw": {
        **UVW,
        "direction": (
            "`uvw_to_xyz` or `xyz_to_uvw`",
            REQ,
            "Choose the order of the input points. Use the inverse direction for a round trip.",
        ),
        "points": (
            "1–4096 triples",
            REQ,
            "Supply UVW or XYZ values in the selected input order.",
        ),
        "band": (
            "Two numbers enclosing reference.w",
            "Full numeric range",
            "Restrict queries to the intended interval around the reference.",
        ),
    },
    "export-uvw": {
        **UVW,
        "ct": (PATH, REQ, "Sample from the registered CT volume."),
        **grid("ct_grid"),
        "levels": (
            "1–16 distinct numbers",
            REQ,
            "Include the reference W within the minimum and maximum levels.",
        ),
        "reference.mesh": (
            PATH,
            "Alternative to map",
            "Use a reference mesh instead of a pinned original map.",
        ),
        "reference.map": (
            "Map path",
            "Alternative to mesh",
            "Use the Original map with the matching digest.",
        ),
        "reference.map_sha256": (
            "SHA-256 hex digest",
            "Required with map",
            "Pin the map before conversion.",
        ),
        "reference.span_um": ("Positive µm", REQ, "Set the square canvas extent."),
        "reference.u0_um": ("Number in µm", REQ, "Place the first U sample."),
        "reference.v_top_um": ("Number in µm", REQ, "Place the top V sample."),
        "output_frame": (
            "Object",
            REQ,
            "Identify the physical coordinates of the output.",
        ),
        "output_frame.id": (
            "Nonempty string",
            REQ,
            "Preserve a distinct frame identifier.",
        ),
        "output_frame.origin_xyz_um": (
            TRIPLE,
            REQ,
            "Specify the XYZ origin of the output.",
        ),
        "output_frame.voxel_um": (
            "Positive µm per voxel",
            REQ,
            "Set the conversion from physical coordinates to voxels.",
        ),
        "canvas_samples": (
            "Integer 2–1024",
            "512",
            "Select samples per side. Pitch equals span divided by the number of intervals.",
        ),
    },
}
