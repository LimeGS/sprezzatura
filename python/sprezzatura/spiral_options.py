"""JSON controls for spiral calibration, correction, inspection and extraction."""

_Options = dict[str, tuple[str, str, str]]
_AXIS = (
    "At least two XYZ points in µm",
    "Required",
    "List points on the scroll axis in strictly increasing Z order.",
)
_H = (
    "`1` or `-1`",
    "Required",
    "Use the calibrated handedness. Keep the same convention across turns.",
)
_STEP = (
    "Positive raw field units per turn",
    "Required",
    "Use the measured field difference between adjacent sheets.",
)
_ORIGIN = (
    "Three finite XYZ values in µm",
    "Required",
    "Locate field node zero in the physical coordinate frame.",
)
_SPACING = (
    "Three positive XYZ values in µm",
    "Required",
    "Use the physical distances between adjacent field nodes.",
)
_TRUE_FALSE = "`true` or `false`"
_SCALE = "Positive distance in µm"
_LIMIT = "Integer 1 to 8388608"
_SOURCE = "Path or object with `path` and `sha256`"
_FAMILIES = "`H`, `V`, `HV` or `all`"

_FIBRES: _Options = {
    "chains": (
        "File path",
        "Optional path",
        "Supply `[id,x,y,z]` or `[id,x,y,z,family]` rows. Use XYZ in µm. Keep each integer ID below 2^53 in magnitude. Use one tag per ID, 0 for unknown, 1 for H or 2 for V. Keep points in traversal order. Limit the array to 8388608 rows.",
    ),
    "fibres_afv": (
        "AFV path",
        "Alternative to `chains`",
        "Use an AFV source to read fibre traces directly. Omit `chains`.",
    ),
    "fibres_geometry": (
        "Geometry path",
        "Optional with `fibres_afv`",
        "Supply geometry for an AFV database without a complete grid.",
    ),
}
_FIT: _Options = {
    "settings.fibre_step_um": (
        _SCALE,
        "`100`",
        "Set the distance between samples on a fibre. Reduce it to preserve short features.",
    ),
    "settings.fibre_r_min_um": (
        _SCALE,
        "`1000`",
        "Exclude fibre samples too close to the axis for reliable angles.",
    ),
    "settings.max_fibres": (
        _LIMIT,
        "`60000`",
        "Limit the number of chains. Keep the seed constant for comparisons.",
    ),
    "settings.seed": (
        "Nonnegative integer",
        "`0`",
        "Repeat the random sample and bootstrap selection.",
    ),
    "settings.hv_pair_radius_um": (
        _SCALE,
        "`200`",
        "Limit the distance between H and V samples for an offset estimate.",
    ),
    "settings.min_hv_pairs": (
        _LIMIT,
        "`12`",
        "Require enough matched pairs before use of the H/V estimate.",
    ),
}
_VOLUME = "Local array path or local or remote volume object"
_CALIBRATE: _Options = {
    "field": (
        _VOLUME,
        "Required",
        "Use the raw ZYX field for axis detection. Supply at least two samples per axis. The same source options apply to `mask`, `corrected_field` and `ct`.",
    ),
    "mask": (
        _VOLUME,
        "Optional",
        "Supply 0 or 1 at each node of the raw field grid.",
    ),
    "corrected_field": (
        _VOLUME,
        "Optional",
        "Use an aligned correction for measurements. Axis detection still uses the raw field.",
    ),
    "origin_xyz_um": (_ORIGIN[0], "`[0,0,0]`", _ORIGIN[2]),
    "spacing_xyz_um": (_SPACING[0], "`[1,1,1]`", _SPACING[2]),
    "geometry_sheet_step": (
        _STEP[0],
        "`1`",
        "Set the initial scale for core detection and the fallback sheet step.",
    ),
    "umbilicus": (
        _AXIS[0],
        "Automatic detection",
        "Supply a known axis in increasing Z order to bypass core detection.",
    ),
    "settings": (
        "Object",
        "Optional",
        "Keep calibration tuning keys inside this object.",
    ),
    "apply_estimates": (
        _TRUE_FALSE,
        "`false`",
        "Review the report first. Enable this option to transfer available estimates into the recipe.",
    ),
    **_FIBRES,
    "family": (
        _FAMILIES,
        "`H`",
        "Supply only with fibres. Use `HV` for labelled H and V chains. The `H` and `V` filters also accept unlabelled chains. Use `all` for all families.",
    ),
    "ct": (
        _VOLUME,
        "Optional",
        "Supply registered intensities to estimate pitch and phase. Use at least three samples per axis.",
    ),
    "ct_origin_xyz_um": (
        _ORIGIN[0],
        "Field origin",
        "Set the CT origin for a shifted CT grid. Requires `ct`.",
    ),
    "ct_spacing_xyz_um": (
        _SPACING[0],
        "Field spacing",
        "Supply the actual CT resolution with `ct`.",
    ),
    "sheet_step": (
        _STEP[0],
        "Geometry step unless estimates apply",
        "An explicit step takes precedence. Automatic selection prefers the CT estimate, then the fibre estimate.",
    ),
    "h": (
        _H[0],
        "Optional",
        "Set a known sign or derive one from the orientation. An explicit sense must agree with this sign.",
    ),
    "phase": (
        "Fraction of a turn from 0 inclusive to 1 exclusive",
        "Optional",
        "Override the CT phase with a known phase.",
    ),
    "hv_offset_sheets": (
        "Signed number strictly between -1 and 1 sheet",
        "Optional",
        "Supply a measured H/V offset to override the automatic estimate.",
    ),
    "orientation": (
        "Object",
        "Optional",
        "Record the acquisition convention to determine the sign relative to the radial field direction.",
    ),
    "orientation.z_direction_is_top_to_bottom": (
        _TRUE_FALSE,
        "Optional",
        "Specify whether increasing Z runs from top to bottom. Supply both orientation flags for a catalog estimate.",
    ),
    "orientation.left_handed_coordinates": (
        _TRUE_FALSE,
        "Optional",
        "Identify the handedness of the coordinate system.",
    ),
    "orientation.spiral_outward_sense": (
        "`CW` or `ACW`",
        "Optional",
        "Specify clockwise or anticlockwise outward travel. The explicit sense can determine `h` without automatic estimates.",
    ),
    "settings.slab_um": (
        _SCALE,
        "`2000`",
        "Set the Z interval for automatic axis samples. Include at least two planes with enclosed cores.",
    ),
    "settings.smooth_um": (
        _SCALE,
        "`10000`",
        "Set the smoothing width of the axis. Reduce it for a rapidly changing axis.",
    ),
    "settings.inner_w": (
        "Positive raw field interval or `null`",
        "Three times `geometry_sheet_step`",
        "Limit the field interval for inner core detection.",
    ),
    "settings.max_jump_um": (
        _SCALE,
        "`3000`",
        "Reject isolated core positions far from their local median.",
    ),
    "settings.plane_stride": (
        _LIMIT,
        "`2`",
        "Sample every Nth node in each plane. Use 1 to preserve narrow cores.",
    ),
    "settings.min_core_nodes": (
        _LIMIT,
        "`50`",
        "Reject small candidate core components.",
    ),
    **_FIT,
    "settings.min_turn": (
        "Positive number of turns",
        "`0.25`",
        "Reject short angular spans from the fibre estimate.",
    ),
    "settings.ct_window_um": (
        _SCALE,
        "`2000`",
        "Use windows long enough to contain multiple pitch periods.",
    ),
    "settings.min_pitch_um": (
        _SCALE,
        "`60`",
        "Set the lower pitch limit below `max_pitch_um`.",
    ),
    "settings.max_pitch_um": (
        _SCALE,
        "`400`",
        "Set the upper pitch limit above `min_pitch_um`.",
    ),
    "settings.ct_planes": (
        "Integer 1 to 65536",
        "`8`",
        "Increase the number of CT planes to sample more axial positions.",
    ),
    "settings.bootstrap": (
        "Integer 1 to 100000",
        "`200`",
        "Increase the replicate count for a more stable uncertainty estimate.",
    ),
    "cache_dir": (
        "Nonempty directory path",
        "Required for remote data unless set per source",
        "Use a cache outside the output. Resolve relative paths from the recipe directory.",
    ),
    "online": (
        _TRUE_FALSE,
        "`false`",
        "Permit retrieval of missing remote data. Keep disabled to require a local cache.",
    ),
    "max_cache_bytes": (
        "Nonnegative integer bytes",
        "`0`",
        "Use zero to retain all chunks. Set a positive limit for eviction.",
    ),
    "field.path": (
        "Local array path",
        "Required for a local object",
        "Use a local descriptor for a checksum. Omit `url`.",
    ),
    "field.sha256": (
        "SHA-256 digest",
        "Optional local pin",
        "Verify the local array identity before calibration.",
    ),
    "field.url": (
        "Remote Zarr URL",
        "Required for a remote object",
        "Use a remote descriptor with a cache directory. Omit the local path keys.",
    ),
    "field.format": (
        "`auto`, `v2` or `v3`",
        "`auto`",
        "Select an explicit Zarr version for a known store.",
    ),
    "field.cache_dir": (
        "Nonempty directory path",
        "Top-level value",
        "Override the shared cache directory for this source.",
    ),
    "field.online": (
        _TRUE_FALSE,
        "Top-level value",
        "Permit online access for this remote source only.",
    ),
    "field.max_cache_bytes": (
        "Nonnegative integer bytes",
        "Top-level value",
        "Override the cache limit for this source.",
    ),
    "field.allow_sparse_404": (
        _TRUE_FALSE,
        "`true`",
        "Use `false` to reject missing chunks instead of accepting sparse data.",
    ),
    "field.metadata_sha256": (
        "SHA-256 digest",
        "Optional",
        "Pin remote metadata. Supply at most one metadata digest per source.",
    ),
    "field.zarray_sha256": (
        "SHA-256 digest",
        "Optional",
        "Pin `.zarray` for Zarr v2. This key selects v2 in automatic mode.",
    ),
    "field.zarr_json_sha256": (
        "SHA-256 digest",
        "Optional",
        "Pin `zarr.json` for Zarr v3. This key selects v3 in automatic mode.",
    ),
}

_CORRECT: _Options = {
    "field": (
        _SOURCE,
        "Required",
        "Use a ZYX field with at least two nodes along each axis.",
    ),
    "mask": (
        _SOURCE,
        "Optional",
        "Supply 0 or 1 at each field node. Zero excludes a sample.",
    ),
    "origin_xyz_um": _ORIGIN,
    "spacing_xyz_um": _SPACING,
    "umbilicus": _AXIS,
    "sheet_step": _STEP,
    "h": _H,
    **{
        key: (_SOURCE, condition, advice)
        for key, (_, condition, advice) in _FIBRES.items()
    },
    "family": (
        _FAMILIES,
        "`all`",
        "Supply only with fibres. Use both labelled families for automatic H/V calibration.",
    ),
    "verified_patches": (
        "Array of distinct TIFXYZ paths or objects with `path` and `sha256`",
        "Optional",
        "Use reviewed patches for training. Supply supported patches or training chains. Even chain IDs also train the model. Odd chain IDs supply the independent test.",
    ),
    "apply": (
        _TRUE_FALSE,
        "`false`",
        "Enable to write a corrected field. Review the gain decision before use.",
    ),
    "allow_no_gain": (
        _TRUE_FALSE,
        "`false`",
        "Permit diagnostic application after `NO_GAIN`. Keep disabled for accepted results.",
    ),
    "settings": (
        "Object",
        "Optional",
        "Each tuning key can also appear at the top level. Specify each key only once.",
    ),
    **_FIT,
    "settings.model": (
        "`lattice` or `affine`",
        "`lattice`",
        "Use a lattice for local variations. Use an affine model for a global linear trend.",
    ),
    "settings.lattice_spacing_um": (
        _SCALE,
        "`2000`",
        "Increase spacing to reduce the number of lattice nodes.",
    ),
    "settings.max_lattice_nodes": (
        "Integer 1 to 20000",
        "`20000`",
        "Limit lattice size to the available resources.",
    ),
    "settings.smoothness": (
        "Positive number",
        "`1`",
        "Increase to penalize local changes in the lattice correction.",
    ),
    "settings.support_weight": (
        "Positive number",
        "`18`",
        "Set the minimum node support. The lattice needs a cell with eight supported corners.",
    ),
    "settings.gradient_cap": (
        "Positive fraction of sheet density",
        "`0.2`",
        "Reject fits with excessive correction gradients. Review calibration before an increase.",
    ),
    "settings.delta": (
        "Positive residual in sheets",
        "`0.3`",
        "Set the robust loss transition. Reduce it to limit outlier influence.",
    ),
    "settings.lags_um": (
        "Array of positive distances in µm",
        "`[1000,2000,4000]`",
        "Choose test separations along fibres. Allow at most 256 distinct lags with the decision lag.",
    ),
    "settings.decision_lag_um": (
        _SCALE,
        "`2000`",
        "Select the lag for the gain decision. The test always includes this lag. GAIN requires at least 30 held-out chains with a pair at this lag.",
    ),
    "settings.bootstrap": (
        "Integer 1 to 100000",
        "`1000`",
        "Set the number of replicates for the held-out comparison.",
    ),
    "settings.patch_step_um": (
        _SCALE,
        "`200`",
        "Control sample spacing on verified patches.",
    ),
    "settings.patch_erosion_cells": (
        "Integer 0 to 4096 cells",
        "`2`",
        "Remove uncertain patch boundaries before sample selection.",
    ),
    "settings.patch_weight": (
        "Positive number",
        "`4`",
        "Set the contribution of verified patches to the fit.",
    ),
    "settings.hv_offset_um": (
        "Finite signed distance in µm, `auto` or `null`",
        "Off",
        "Use V-labelled fibres for an offset. Automatic estimation uses training chains only and needs a usable H/V estimate.",
    ),
    "settings.dislocation_span_sheets": (
        "Positive span in sheets",
        "Off",
        "Report held-out pieces at or above this span. The report lists up to 64 pieces in order of decreasing span.",
    ),
}

_CROSSINGS: _Options = {
    "schema": (
        "`sprezzatura-native-crossings-v1`",
        "Optional",
        "Identify the field crossing request.",
    ),
    "field": (
        _SOURCE,
        "Required",
        "Use a ZYX field. Each dimension must have 2 to 2^40 nodes.",
    ),
    "grid": (
        "Object",
        "Required",
        "Describe the field geometry independently of the fit voxels.",
    ),
    "grid.shape_zyx": (
        "Three integer extents",
        "Required",
        "Match the exact field shape in ZYX order.",
    ),
    "grid.origin_xyz": _ORIGIN,
    "grid.spacing_xyz": _SPACING,
    "mask": (
        _SOURCE,
        "Optional",
        "Use finite nonzero values for support on the field grid. Match the shape of `field`.",
    ),
    "sheet_step": (
        "Nonzero raw field units per turn",
        "Required",
        "Normalize the field to turns. Keep the sign of the calibration.",
    ),
    "fit_voxel_um": (
        _SCALE,
        "Required",
        "Specify the isotropic voxel size of the fit coordinates.",
    ),
    "fit_origin_um": (
        _ORIGIN[0],
        "`[0,0,0]`",
        "Locate fit voxel zero in the field frame.",
    ),
    "seed_spacing": (
        "Positive distance in fit voxels",
        "`60`",
        "Reduce the spacing for more rays. Keep at most 2^24 seed positions per axis.",
    ),
    "subnode_seeds": (
        _TRUE_FALSE,
        "`false`",
        "Use fractional field indices to avoid rounding the seed stride to whole field nodes.",
    ),
    "z_range": (
        "Increasing pair in fit voxels",
        "All seeds",
        "Include the lower Z limit and exclude the upper limit. This selects seeds only.",
    ),
    "w_range": (
        "Nonempty array of increasing W pairs",
        "All levels",
        "Select inclusive crossing bands after the edge trim. Use `[[1,4],[7,12]]` for two bands.",
    ),
    "max_ray_um": (
        _SCALE,
        "`4000`",
        "Split the length between both directions. Round each half up to whole steps. Limit each half to 4194304 steps.",
    ),
    "step_um": (
        _SCALE,
        "Half the smallest field spacing",
        "If a ray skips levels, reduce the sampling step.",
    ),
    "edge_margin": (
        "Integer 0 to 1048576 nodes",
        "`2`",
        "Erode support around invalid nodes before seed selection. Use zero to disable erosion.",
    ),
    "edge_trim": (
        "Integer 0 to 65536 crossings",
        "`2`",
        "Remove uncertain crossings from each end. Keep enough crossings to meet the minimum.",
    ),
    "gap_tolerance": (
        "Positive fraction",
        "`0.25`",
        "Limit the relative deviation from the median gap between crossings.",
    ),
    "retreat_tolerance": (
        "Nonnegative number of turns",
        "`0.05`",
        "Stop on a larger backward step or a backward level crossing.",
    ),
    "min_crossings": (
        "Integer 2 to 65536",
        "`3`",
        "Discard shorter sequences. Keep this limit at or below `max_crossings`.",
    ),
    "max_crossings": (
        "Integer from `min_crossings` to 65536",
        "`32`",
        "Limit the sequence around the crossing nearest the seed.",
    ),
    "min_gap_um": (_SCALE, "Off", "Reject a sequence with a smaller median gap."),
    "support_mask": (
        _SOURCE,
        "Optional",
        "Use finite nonzero values in fit coordinates to restrict ray samples. This volume can use its own grid.",
    ),
    "support_mask_voxels": (
        "Positive distance in fit voxels",
        "`1`",
        "Set the support mask voxel size. Supply only with `support_mask`.",
    ),
    "block_nodes": (
        "Integer 1 to 1048576 nodes",
        "`48`",
        "Reduce the seed block edge length to limit memory. Allow room for the ray halo.",
    ),
}

_TURN: _Options = {
    "turns[].turn": (
        "Integer -2147483647 to 2147483647",
        "Required",
        "Give each turn a unique index. Use consecutive indices for comparisons between neighbours.",
    ),
    "turns[].tifxyz": (
        _SOURCE,
        "Alternative to `xyz` and `mask`",
        "Supply a TIFXYZ directory. Legacy turns supply their own row and recovery data.",
    ),
    "turns[].xyz": (
        _SOURCE,
        "Required without `tifxyz`",
        "Supply a grid with shape `[rows,columns,3]` in XYZ µm. Use 3 to 65536 columns and up to 65536 rows. Limit each grid to 16777216 nodes.",
    ),
    "turns[].mask": (
        _SOURCE,
        "Required with `xyz`",
        "Use a binary array with one entry per row and column.",
    ),
    "turns[].first_row": (
        "Integer 0 to 2147483647",
        "`0` for a native grid",
        "Specify the global row at the start of a crop. Omit for legacy TIFXYZ.",
    ),
    "turns[].recovered": (
        _SOURCE,
        "Optional",
        "Mark recovered nodes with a binary grid of the same size. Mark only valid nodes. Omit for legacy TIFXYZ.",
    ),
}

_QUALITY: _Options = {
    "schema": (
        "`sprezzatura-spiral-quality-v1`",
        "Optional",
        "Identify a turn quality request.",
    ),
    "umbilicus": _AXIS,
    "z_step_um": (
        _SCALE,
        "Required",
        "Give the physical pitch between successive rows.",
    ),
    "turns": (
        "Array of 1 to 32768 turns",
        "Required",
        "Provide at least one row per turn. Review geometric diagnostics with the CT before acceptance.",
    ),
    **_TURN,
}

_SPLICE: _Options = {
    "schema": (
        "`sprezzatura-splice-v1`",
        "Required",
        "Identify the patch placement and hole repair recipe.",
    ),
    "umbilicus": (
        _AXIS[0],
        "Required",
        "Use increasing Z order and coordinate magnitudes at most 1e12 µm.",
    ),
    "h": (
        _H[0],
        "Required",
        "The next turn across the last column is `k + h`. The seam starts at positive X.",
    ),
    "z_origin_um": (
        "Signed coordinate with magnitude at most 1e12 µm",
        "Required",
        "Locate global row zero. Preserve this origin for crops.",
    ),
    "z_step_um": ("1e-9 to 1e12 µm", "Required", "Give the distance between rows."),
    "turns": (
        "Array of 1 to 1024 turns",
        "Required",
        "Use one width and at least two rows per turn. Limit all base turns together to 16777216 nodes.",
    ),
    **_TURN,
    "patches": (
        "Array of 0 to 65536 patch objects",
        "Required",
        "Supply at least one patch unless `fill_max_nodes` is positive. Use an empty array for hole repair alone. Input order resolves ties.",
    ),
    "patches[].tifxyz": (
        _SOURCE,
        "Alternative to `xyz` and `mask`",
        "Use a native TIFXYZ patch. Keep the same physical frame as the turns.",
    ),
    "patches[].xyz": (
        _SOURCE,
        "Required without `tifxyz`",
        "Supply XYZ in µm. Use 2 to 65536 rows and columns and at most 16777216 nodes.",
    ),
    "patches[].mask": (
        _SOURCE,
        "Required with `xyz`",
        "Use a binary patch mask with the same row and column counts.",
    ),
    "max_distance_um": (
        "Nonnegative finite distance in µm",
        "`150`",
        "Limit placement error. An adjacent turn also limits the distance to less than 49.5 percent of the local gap.",
    ),
    "min_quad_fraction": (
        "Fraction above 0 and at most 1",
        "`0.90`",
        "Require this fraction of overlap cells to pass placement tests.",
    ),
    "blend_cells": (
        "Integer 0 to 65536 cells",
        "`16`",
        "Taper displacement into nearby nodes. Use zero to disable the taper.",
    ),
    "fill_max_nodes": (
        "Integer 0 to 1024 nodes",
        "`0`",
        "Enable harmonic repair for small enclosed holes. Examine each repair against the CT.",
    ),
    "write_mesh": (
        _TRUE_FALSE,
        "`false`",
        "Export an open seam OBJ per turn. Empty or invalid geometry can stop export.",
    ),
}

_EXTRACT: _Options = {
    "schema": (
        "`sprezzatura-extract-range-v1`",
        "Optional",
        "Identify a radial range extraction request.",
    ),
    "field": (
        _SOURCE,
        "Required",
        "Use a scalar ZYX grid with 2 to 2^50 nodes per axis.",
    ),
    "mask": (
        _SOURCE,
        "Optional",
        "Give a binary support array with the field shape. Exclude unreliable samples.",
    ),
    "origin_xyz": _ORIGIN,
    "spacing_xyz": _SPACING,
    "umbilicus": _AXIS,
    "h": (
        _H[0],
        "Required",
        "Use the sign of angular change per turn. The ray points along positive X at W equal to -60.",
    ),
    "sheet_step": _STEP,
    "w_range": (
        "Two increasing decimal numbers or strings in turns",
        "Required",
        "Include both endpoints. Each value times `samples_per_w` must give an integer tick of magnitude at most 2^50. Limit the span to 1999996 intervals.",
    ),
    "samples_per_w": (
        "Integer 4 to 1000000 ticks per turn",
        "`1000`",
        "Increase for finer angular resolution. Keep the same spacing for ranges that you intend to join.",
    ),
    "max_edge_world": (
        "Positive distance in µm or `null`",
        "No edge limit",
        "Reject long edges across gaps. The test also includes the diagonal.",
    ),
    "ray_support": (
        "`all` or `root`",
        "`all`",
        "Use `all` to reject gaps anywhere on the ray. Use `root` to permit gaps away from the intersection.",
    ),
    "block_ticks": (
        "Integer 1 to 128 ticks",
        "`16`",
        "Choose the checkpoint size. Keep the same size on resume.",
    ),
    "cache_bytes": (
        "Integer 0 to 1073741824 bytes",
        "`33554432`",
        "Cache plane data. Use zero for individual cell reads. Allow extra memory for decoding and mesh records.",
    ),
}

_JOIN: _Options = {
    "schema": (
        "`sprezzatura-join-ranges-v1`",
        "Optional",
        "Identify a range join request.",
    ),
    "inputs": (
        "Array of at least two range directory paths or objects with `path` and `sha256`",
        "Required",
        "Use identical recipes. Adjacent ranges must share an endpoint or overlap. Common nodes must match exactly. Limit the joined span to 1999996 tick intervals.",
    ),
}

_CUT: _Options = {
    "schema": (
        "`sprezzatura-cut-range-v1`",
        "Optional",
        "Identify a range partition request.",
    ),
    "input": (
        _SOURCE,
        "Required",
        "Use a complete range directory from extraction or a join.",
    ),
    "max_turns": (
        "Positive decimal number or string in turns",
        "`3`",
        "Set a width of at most 2^50 whole ticks on the source lattice. Include the overlap on both sides.",
    ),
    "z_samples": (
        "Integer of at least 2 samples",
        "All Z samples",
        "Reduce the depth to fit each piece in memory. Adjacent Z pieces share a boundary plane.",
    ),
    "overlap_ticks": (
        "Nonnegative integer ticks",
        "`0`",
        "Add context on each side within the source bounds. Twice the overlap must be less than the width in ticks.",
    ),
    "columns": (
        "Nonempty array of increasing W pairs",
        "Full range",
        "Give ordered intervals on the source lattice. Adjacent intervals can share an endpoint. Keep all intervals inside the input and limit the job to 10000 pieces.",
    ),
}

SPIRAL: dict[str, dict[str, tuple[str, str, str]]] = {
    "calibrate-spiral": _CALIBRATE,
    "correct-field": _CORRECT,
    "export-spiral-crossings": _CROSSINGS,
    "spiral-quality": _QUALITY,
    "splice-turns": _SPLICE,
    "extract-range": _EXTRACT,
    "join-ranges": _JOIN,
    "cut-range": _CUT,
}
