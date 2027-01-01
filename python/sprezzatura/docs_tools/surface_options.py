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
    "levels": (
        "1–1024 unique finite field values or turn indices",
        "One of level, levels or level_range",
        "Extract a batch of explicit levels or turns in one run.",
    ),
    "level_range": (
        "Inclusive [start, end] integer pair, up to 1024 levels",
        "One of level, levels or level_range",
        "Extract a contiguous integer sequence of levels or turns.",
    ),
    "batch_size": (
        "Integer ≥1",
        "All batch levels",
        "Requires levels or level_range. Limit how many levels run together in memory.",
    ),
    "write_npy": (
        BOOL,
        "true",
        "Write float64 XYZ and mask NPY arrays alongside TIFXYZ output.",
    ),
    "tiff_compression_level": (
        "Integer 1–9",
        "6",
        "Set the zlib deflate compression level for TIFXYZ output.",
    ),
    "flattening": (
        "`auto`, `fibre-slim`, `turn-slim`, `isospiral` or `spiral`",
        "`auto`",
        "Select the chart parameterization method. Auto picks turn-slim for single open turns and fibre-slim otherwise.",
    ),
    "multi_turn": (
        BOOL,
        "false",
        "Use with turn and turn_end to construct a continuous interval.",
    ),
    "turn_metric": (
        "Object",
        "Off",
        "Requires turn-slim. Optimize the raster grid to meet a triangle metric bound.",
    ),
    "turn_metric.iterations": (
        "Integer 0–512",
        "96",
        "Set optimization iterations per tile block.",
    ),
    "turn_metric.limit": (
        "Number in (0, 1)",
        "0.01",
        "Set the relative metric error bound for triangle acceptance.",
    ),
    "turn_metric.strict": (
        BOOL,
        "false",
        "Fail the run if any block still exceeds the metric limit.",
    ),
    "turn_metric.coarse_stride": (
        "Integer 0–24 pixels",
        "0",
        "Set the coarse initialization stride in pixels. Zero selects automatic stride.",
    ),
    "turn_metric.tile_side": (
        "Integer 8–4096 pixels",
        "4096",
        "Set the tile block side length for metric optimization.",
    ),
    "material_fit": (
        "Object",
        "Off",
        "Requires turn-slim, write_npy, sheet_lock and pixel_lock. Fit the raster to paired material evidence.",
    ),
    "material_fit.iterations": (
        "Integer 0–512",
        "32",
        "Set optimization iterations for paired material fitting.",
    ),
    "material_fit.max_shift_px": (
        "Number in [0, 8] pixels",
        "0.5",
        "Bound vertex displacement in output pixels around the initial material point.",
    ),
    "material_fit.tether": (
        "Number in [0, 100]",
        "0.025",
        "Weight the tether pull toward the initial material coordinates.",
    ),
    "material_fit.normal_weight": (
        "Number in [0, 100]",
        "0.12",
        "Weight normal-direction alignment during material fitting.",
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
    "phase_calibration": (
        "Boolean or object",
        "false",
        "Requires turn and CT unless a frozen lattice loads. Calibrate unwrapped field phase before extraction.",
    ),
    "phase_calibration.enabled": (
        BOOL,
        "true inside object",
        "Set false to disable phase calibration without removal of the object.",
    ),
    "phase_calibration.mode": (
        "`ct`, `validate`, `fuse` or `hv`",
        "`ct`",
        "Select CT density, H/V quadrature or combined phase evidence.",
    ),
    "phase_calibration.lattice_type": (
        "`cartesian` or `scroll`",
        "`cartesian`",
        "Choose a Cartesian 3D lattice or a sheet-adapted contour graph.",
    ),
    "phase_calibration.lattice": (
        "Path to phase_lattice.json",
        OPT,
        "Load a frozen phase lattice bundle instead of a new solve.",
    ),
    "phase_calibration.level_band": (
        "Ordered finite [lo, hi] pair",
        "Derived from requested levels",
        "Fix the calibration level domain independently of extracted levels.",
    ),
    "phase_calibration.lattice_spacing_um": (
        "Number in [40, 20000] µm",
        "1000",
        "Set isotropic Cartesian calibration lattice spacing.",
    ),
    "phase_calibration.lattice_spacing_xyz_um": (
        "Three numbers in [40, 20000] µm",
        "lattice_spacing_um",
        "Override Cartesian lattice spacing per XYZ axis.",
    ),
    "phase_calibration.scroll_step_turns": (
        "Number in [0.25, 4] turns",
        "1",
        "Set radial contour level step for the scroll lattice.",
    ),
    "phase_calibration.scroll_tangent_step_um": (
        "Number in [20, 20000] µm",
        "500",
        "Set tangential arc-length sample step for the scroll lattice.",
    ),
    "phase_calibration.scroll_z_step_um": (
        "Number in [20, 20000] µm",
        "250",
        "Set axial Z-slice spacing for the scroll lattice.",
    ),
    "phase_calibration.max_lattice_nodes": (
        "Integer 8–2000000",
        "250000",
        "Bound total nodes in the calibration lattice.",
    ),
    "phase_calibration.band_turns": (
        "Finite number ≥0 in turns",
        "6",
        "Set half-width around requested levels to probe. Zero probes the full field.",
    ),
    "phase_calibration.min_pitch_um": (
        "Positive number in µm",
        "40",
        "Reject probes with local sheet pitch below this bound.",
    ),
    "phase_calibration.max_pitch_um": (
        "Number ≥ min_pitch_um in µm",
        "600",
        "Reject probes with local sheet pitch above this bound.",
    ),
    "phase_calibration.min_coherence": (
        "Number in (0, 0.99]",
        "0.15",
        "Require at least this first-harmonic coherence for CT probes.",
    ),
    "phase_calibration.hv_min_coherence": (
        "Number in (0, 0.99]",
        "0.15",
        "Require at least this first-harmonic coherence for H/V quadrature probes.",
    ),
    "phase_calibration.hv_weight": (
        "Number in [0, 10]",
        "0.5",
        "Weight H/V quadrature relative to CT density in fuse mode.",
    ),
    "phase_calibration.hv_min_radial_cos": (
        "Number in [0, 0.99]",
        "0.3",
        "Require minimum radial polarity alignment for H/V probes and open-sheet anchors.",
    ),
    "phase_calibration.hv_patch_radius": (
        "Integer 2–8 voxels",
        "4",
        "Set tangent patch half-width in CT voxels for H/V anisotropy.",
    ),
    "phase_calibration.smoothness": (
        "Number in [0.01, 1e6]",
        "1",
        "Weight Laplacian smoothness across the calibration lattice.",
    ),
    "phase_calibration.radial_smoothness_scale": (
        "Number in [0.01, 1]",
        "1 cartesian, 0.25 scroll",
        "Scale cross-sheet radial smoothness relative to tangential smoothness.",
    ),
    "phase_calibration.max_edge_dphi_turns": (
        "Number in (0.05, 0.5]",
        "0.5 cartesian, 0.3 scroll",
        "Veto spanning-tree edges whose wrapped phase difference exceeds this limit.",
    ),
    "phase_calibration.huber_turns": (
        "Positive number in turns",
        "0.15",
        "Set the Huber transition scale for robust phase regression.",
    ),
    "phase_calibration.irls_iterations": (
        "Integer 1–16",
        "4",
        "Limit outer robust phase-fitting passes.",
    ),
    "phase_calibration.max_correction_turns": (
        "Number in (0, 10] turns",
        "1.5",
        "Limit the magnitude of the phase shift correction.",
    ),
    "phase_calibration.max_slope_ratio": (
        "Number in (0, 0.5]",
        "0.25",
        "Bound the phase-correction gradient relative to the raw field gradient.",
    ),
    "phase_calibration.tangent_rays": (
        BOOL,
        "true",
        "Average the first harmonic over a five-ray tangent bundle to reduce pore noise.",
    ),
    "phase_calibration.open_sheet_anchors": (
        BOOL,
        "true",
        "Detect air-material-air open-sheet anchors to hold components on the nearest integer branch.",
    ),
    "phase_calibration.anchor_air_ct_max": (
        "Number in [0, 255]",
        "80",
        "Set maximum CT intensity for flanking air troughs in open-sheet anchors.",
    ),
    "phase_calibration.anchor_material_ct_min": (
        "Number in [anchor_air_ct_max, 255]",
        "100",
        "Set minimum peak CT intensity inside an open-sheet anchor.",
    ),
    "phase_calibration.anchor_min_contrast": (
        "Number in [1, 255]",
        "25",
        "Set minimum peak-to-trough CT contrast for an open-sheet anchor.",
    ),
    "phase_calibration.anchor_min_coherence": (
        "Number in (0, 0.99]",
        "0.35",
        "Require at least this first-harmonic coherence for an open-sheet anchor.",
    ),
    "phase_calibration.anchors": (
        "Array of objects or [x, y, z, target_level] tuples",
        "Empty",
        "Pin absolute unwrapped turn levels at explicit 3D points.",
    ),
    "phase_calibration.anchors[].xyz": (
        TRIPLE,
        REQ,
        "Specify the 3D anchor coordinate in physical µm.",
    ),
    "phase_calibration.anchors[].target_level": (
        "Finite number",
        REQ,
        "Set the unwrapped target sheet level at this anchor.",
    ),
    "phase_calibration.anchors[].weight": (
        POS,
        "1",
        "Weight this anchor constraint in the lattice solve.",
    ),
    "phase_calibration.unanchored_policy": (
        "`extrapolate`, `zero` or `fail`",
        "`extrapolate`",
        "Choose how to handle components without physical anchors.",
    ),
    "phase_calibration.lattice_out": (
        "New directory path",
        OPT,
        "Publish the solved phase lattice bundle atomically to a separate directory.",
    ),
    "phase_calibration.save_lattice": (
        BOOL,
        "false",
        "Write frozen phase-lattice arrays and manifest into the output directory.",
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
    "grid_smooth_sigma_px": (
        "Number in [0, 64] pixels",
        "0",
        "Smooth rasterized XYZ coordinates in UV space after the sheet lock step. Zero disables smoothing.",
    ),
    "grid_smooth_max_normal_um": (
        "Finite number ≥0 in µm",
        "0",
        "Cap normal displacement during UV grid smoothing. Zero leaves normal shift uncapped.",
    ),
    "orient_grid_normals": (
        BOOL,
        "true when grid_smooth_sigma_px > 0, else false",
        "Propagate continuous outward normal orientation across the raster grid.",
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
    "sheet_lock.recto_edges": (
        "`pair` or `guarded`",
        OPT,
        "Requires single-level turn-slim with CT, active recto lock, no surface_prob, pixel_lock false and zero side offset.",
    ),
    "sheet_lock.recto_threshold": (
        "Positive finite number",
        "80",
        "Requires recto_edges. Set the CT intensity threshold for opposed edge detection.",
    ),
    "sheet_lock.pixel_lock_stride": (
        "Integer 1–8 pixels",
        "1",
        "Subsample Stage-2 pixel lock profiles and upsample shifts to full resolution.",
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
    "fibre_align.max_edge_ratio": (
        "0 or number in [1.5, 100]",
        "0",
        "Excise long bridge faces above this ratio to median edge length before SLIM. Zero disables excision.",
    ),
    "fibre_align.outer_scaffold": (
        BOOL,
        "true",
        "Surround the outer chart boundary with a low-weight barrier ring during SLIM.",
    ),
    "fibre_align.check_uv_overlaps": (
        BOOL,
        "true",
        "Run a global 2D UV triangle self-overlap check on the flat chart.",
    ),
    "fibre_align.anderson": (
        BOOL,
        "true",
        "Enable safeguarded Anderson acceleration inside SLIM.",
    ),
    "fibre_align.allow_bisect": (
        BOOL,
        "true",
        "Allow geodesic bisection as a last-resort seed fallback.",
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
