"""Command-specific JSON options for the native volume and sheet workflows."""

_Options = dict[str, tuple[str, str, str]]

# Layout validates geometry and refinement dependencies without opening the sources.
_LAYOUT: _Options = {
    "schema": (
        "`sprezzatura-scroll-v1`",
        "Required",
        "Use the tile layout schema for both planning and execution.",
    ),
    "shape_zyx": (
        "Three integers, 2 to 2147483647",
        "Required",
        "Give the full CT dimensions before the crop.",
    ),
    "bounds": (
        "`[z0,z1,y0,y1,x0,x1]` in CT voxels",
        "Full CT",
        "Select a crop inside the CT. Include each lower index and exclude each upper index.",
    ),
    "origin_xyz": (
        "Three finite values in µm",
        "Required",
        "Give the position of voxel zero in the full CT. The planner adds the crop offset.",
    ),
    "level_spacing_um": (
        "Positive scalar in µm",
        "Required",
        "Use the isotropic CT spacing at the selected resolution.",
    ),
    "field_spacing_um": (
        "Positive scalar in µm",
        "Required",
        "Use 1 to 2147483647 CT steps per node. The ratio must be integral within a relative tolerance of 1e-9. Keep at least two field nodes per axis.",
    ),
    "tile_nodes": (
        "Positive multiple of 64 up to 2147483647",
        "Required",
        "Limit the core size along each axis. Allow space for the overlap. The plan permits at most 8192 tiles.",
    ),
    "overlap_nodes": (
        "Multiple of 16 from 0 to 2147483647",
        "Required",
        "Extend each side to the grid boundary at most. Use positive overlap to join multiple tiles. Each expanded axis needs at least two nodes.",
    ),
    "refine": (
        "`true` or `false`",
        "`false`",
        "Set `true` for a global solve after the merge. Supply `observations` and omit `winding`. Only this mode accepts global terms and `refinement_solver`.",
    ),
}

_OBSERVATIONS: _Options = {
    "observations.target": (
        "ZYX × 3 array path",
        "Required with observations",
        "Use finite XYZ field derivatives in raw units per µm. Include the sheet calibration once.",
    ),
    "observations.weights": (
        "Positive finite ZYX array path",
        "Required with observations",
        "Reduce the weight where the measurement is uncertain. Keep each weight above zero.",
    ),
    "observations.observed": (
        "Binary ZYX array path",
        "Required with observations",
        "Mark observed nodes for coverage. A zero does not remove the node from the solve.",
    ),
}

_WINDING: _Options = {
    "winding.probability": (
        "ZYX array path, 0 to 1",
        "Required with winding",
        "Use predictions on the field grid. Use the same grid for phase and normal.",
    ),
    "winding.phase": (
        "ZYX array path",
        "Required with winding",
        "Supply the predicted phase in turns for the same samples.",
    ),
    "winding.normal": (
        "ZYX × 3 array path",
        "Required with winding",
        "Supply the XYZ components of the predicted normal at each node.",
    ),
    "winding.sign": (
        "`1` or `-1`",
        "`1`",
        "Reverse the orientation only if the prediction uses the opposite sign convention.",
    ),
}

_TERMS: _Options = {
    "pairs": (
        "Integer N × 2 array path",
        "Optional",
        "Connect nodes by flat C-order indices on the full ZYX field grid.",
    ),
    "pair_weight": (
        "Nonnegative number",
        "`3`",
        "Set the penalty for all pairs. Supply `pairs` with this key.",
    ),
    "fixed": (
        "ZYX array path in raw field units",
        "Optional",
        "Use finite values for hard anchors. Store NaN at each free node.",
    ),
    "reference": (
        "Finite ZYX array path in raw field units",
        "Optional",
        "Supply preferred field values with `reference_weight` for a soft constraint.",
    ),
    "reference_weight": (
        "Nonnegative scalar or ZYX array file",
        "Required with reference",
        "Supply a file path, even for a uniform scalar. Use zero where the reference has no effect.",
    ),
}

_TILES: _Options = {
    **_LAYOUT,
    "frame": (
        "Nonblank string",
        "Required",
        "Identify the common coordinate frame of all tiles.",
    ),
    "calibration": (
        "Nonblank string",
        "Required",
        "Identify the calibration shared by the CT and the field.",
    ),
    "sheet_step": (
        "Positive raw field increment",
        "Required",
        "Give the calibrated field change for one sheet.",
    ),
    "ct": (
        "Full ZYX CT array path",
        "Required unless observations or winding supply the field",
        "Use the original CT. The engine samples it at the field stride for classical preparation. A secondary CT requires `surface`.",
    ),
    "threshold": (
        "Finite CT intensity",
        "Automatic Otsu",
        "Set a common intensity cut for classical CT tiles only. Omit for automatic selection per tile.",
    ),
    "observations": (
        "Object on the planned field grid",
        "Optional",
        "Use prepared measurements instead of CT preparation. Omit `winding`.",
    ),
    **_OBSERVATIONS,
    "winding": (
        "Object on the planned field grid",
        "Optional",
        "Use aligned predictions instead of CT preparation. Omit `observations`.",
    ),
    **_WINDING,
    "solver": (
        "Native solver object",
        "Native defaults",
        "Configure each tile separately from the global refinement. Each expanded tile must fit 67108864 vector components.",
    ),
    "merge": (
        "`true` or `false`",
        "`true`",
        "If the full grid exceeds 67108864 nodes, use `false` for independent tile fields. A surface or refinement needs the merge.",
    ),
    "surface": (
        "Native surface object",
        "Optional",
        "Extract one level after the merge or refinement. Supply CT for intensity sampling.",
    ),
    "surface.level": (
        "Finite raw level or integer turn",
        "Required with surface",
        "Select one level in the joined field. Use a turn number with `surface.turn`.",
    ),
    "refinement_solver": (
        "Native CPU session solver object",
        "Session defaults with `refine`",
        "Configure the global solve from the merged seed. Set `refine` to `true` for this object or any global terms.",
    ),
    "refinement_solver.mode": (
        "`session`",
        "`session`",
        "Use the CPU session for global refinement.",
    ),
    **_TERMS,
}

_SWEEPS: _Options = {
    "schema": (
        "`sprezzatura-native-v1`",
        "Required",
        "Use the native recipe schema for grid preparation and global sweeps.",
    ),
    "frame": (
        "Nonblank string",
        "Required",
        "Name the coordinate frame shared by the grid and all inputs.",
    ),
    "calibration": (
        "Nonblank string",
        "Required",
        "Record the scale and winding convention for the recipe receipt.",
    ),
    "sheet_step": (
        "Positive raw field increment",
        "Required",
        "Give the calibrated field change per sheet.",
    ),
    "grid": (
        "Object",
        "Required",
        "Declare the shape, origin and spacing of the full field grid.",
    ),
    "grid.shape_zyx": (
        "Three integers of at least 2",
        "Required",
        "Use the full field shape. Supply explicit `grid.origin_xyz` and `grid.spacing_xyz` in µm.",
    ),
    "grid.origin_xyz": (
        "Three finite values in µm",
        "Required",
        "Locate field index zero in physical space.",
    ),
    "grid.spacing_xyz": (
        "Three positive values in µm",
        "Required",
        "Specify the physical distance between field nodes along each axis.",
    ),
    "solver": (
        "Schwarz controls",
        "Optional",
        "Use this set of keys for disk sweeps. Omit `solver.mode`. Preparation forwards the controls to the solve recipe.",
    ),
    "solver.method": (
        "`schwarz`",
        "`schwarz`",
        "Solve windows on a common grid. Use tiles for independent local fields.",
    ),
    "solver.dtype": (
        "`float64`",
        "`float64`",
        "Keep double precision for the window solves.",
    ),
    "solver.device": (
        "`cpu`, `auto`, `cuda:N` or a list of 1 to 8 distinct `cuda:N` strings",
        "`cpu`",
        "Use a nonnegative ordinal with no leading zeros for `N`. On Linux, `auto` requires 1–8 visible CUDA devices with identical compute capability and total memory. Select ordinals explicitly for a subset. Keep the same order on resume.",
    ),
    "solver.workers": (
        "Integer 1 to 8",
        "`1` on CPU",
        "Increase CPU concurrency only if the windows fit in memory together. Omit on CUDA.",
    ),
    "solver.preconditioner": (
        "`jacobi`, `geometric`, `auto`, `amg` or `spectral`",
        "`jacobi`",
        "Start with Jacobi. CUDA also supports geometric with resident rows. Examine the fixed mask of each window before a spectral solve.",
    ),
    "solver.chunk": (
        "Integer 1 to 67108864 nodes",
        "`32`",
        "Set the core edge length. Reduce it until three times the number of nodes in each window with halo is at most 67108864.",
    ),
    "solver.halo": (
        "`1` node",
        "`1`",
        "Include one adjacent node at each internal window boundary.",
    ),
    "solver.maxiter": (
        "Integer 0 to 1000000 sweeps",
        "`32`",
        "Set the total sweep limit. Use `--sweeps` for an absolute override on resume.",
    ),
    "solver.rtol": (
        "Number strictly between 0 and 1",
        "`1e-8`",
        "Set the global relative residual tolerance. Check global convergence before extraction.",
    ),
    "solver.local_maxiter": (
        "Integer 1 to 1000000 iterations",
        "`4000`",
        "Increase if individual window solves exhaust their iteration budget.",
    ),
    "solver.local_rtol": (
        "Number strictly between 0 and 1",
        "`1e-12`",
        "Use a tighter local tolerance than the global target to limit window error.",
    ),
    "solver.spill_rows": (
        "`true` or `false`",
        "`false`",
        "Page dense window rows to disk to reduce memory use. Omit for geometric CUDA solves.",
    ),
    "solver.robust_delta": (
        "Positive finite number",
        "Off",
        "If outliers can distort the solution, apply Huber weights. Each constraint group must be `-1`.",
    ),
    "solver.min_normal_rate": (
        "Fraction above 0 and at most 0.9",
        "Off",
        "Add a quadratic penalty for insufficient progress along the target direction. Examine the target orientation first.",
    ),
    "initial": (
        "Finite ZYX array path in raw field units",
        "Optional",
        "Start from an existing estimate. Fixed values take precedence.",
    ),
    **_TERMS,
    "constraints": (
        "Native stencil NPZ path",
        "Optional",
        "Use explicit stencil rows on this grid. Omit `fibres`.",
    ),
    "fibres": (
        "AFV, Qual or SPZPAIR1 object",
        "Optional",
        "Supply one source for fibre constraints. Omit `constraints`. Use the native fibre settings for the selected source.",
    ),
}

_PREPARE: _Options = {
    **_SWEEPS,
    "ct": (
        "Aligned ZYX array path",
        "One source required",
        "Choose exactly one of `ct`, `presence`, `winding` or `winding_manifest`. Use CT intensities for classical preparation.",
    ),
    "threshold": (
        "Finite CT intensity",
        "Global patch Otsu",
        "Supply a tested cutoff for the CT source only. Use the same intensity units as the input.",
    ),
    "presence": (
        "Object",
        "One source required",
        "If directional predictions are unavailable, use an aligned probability map.",
    ),
    "presence.probability": (
        "ZYX array path, 0 to 1",
        "Required with presence",
        "Use probabilities of at least 0.5 for positive samples.",
    ),
    "presence.validity": (
        "Boolean ZYX array path",
        "Optional",
        "Mark damaged samples as invalid. Examine the loss of support within the 40-node halo.",
    ),
    "winding": (
        "Object",
        "One source required",
        "Use predictions already on the field grid. Prepare does not crop these arrays.",
    ),
    **_WINDING,
    "winding.embedding": (
        "ZYX × C array path, C positive",
        "Optional for winding cuts",
        "Supply the embedding for fibre comparisons. Enable winding cuts.",
    ),
    "winding.feather": (
        "ZYX array path",
        "Optional for winding cuts",
        "Supply aligned blend weights for the cut checks.",
    ),
    "winding.confidence_weights": (
        "`true` or `false`",
        "`false`",
        "Use the nested form for aligned winding only. Omit the equivalent top-level key.",
    ),
    "winding_manifest": (
        "Winding tile manifest path",
        "One source required",
        "Use registered tiles for a mosaic. Match the frame and lattice. Use a paged manifest for large signed inventories.",
    ),
    "winding_confidence_weights": (
        "`true` or `false`",
        "`false`",
        "Use probability and direction coherence to vary observed weights from 0.05 to 1. Use only with a winding source.",
    ),
    "winding_robust_sync": (
        "`true` or `false`",
        "`false`",
        "Use with a manifest to reduce weak overlap contributions to sign selection. The radial test assumes a Z axis.",
    ),
    "unobserved_weight": (
        "Number above 0 and at most 1",
        "`1e-3`",
        "Reduce this weight to limit the influence of unobserved regions in a winding solve.",
    ),
    "inpaint_target_passes": (
        "Integer 0 to 64",
        "`0`",
        "Diffuse the adjusted winding targets into gaps. Each pass uses six neighbours and preserves observed values.",
    ),
    "ct_pitch": (
        "Native CT pitch object",
        "Off",
        "Use registered CT to estimate local pitch along winding normals. Omit `prob_peaks`.",
    ),
    "ct_pitch.ct_grid": (
        "XYZ origin and positive XYZ spacing in µm",
        "Field geometry",
        "Give `origin_xyz` and `spacing_xyz` for a separate CT lattice. Otherwise the pitch CT must match the field shape.",
    ),
    "prob_peaks": (
        "`true` or native peak options object",
        "Off if absent",
        "If CT probes are unsuitable, use winding probability peaks for pitch. Omit `ct_pitch`. The parser rejects `false`.",
    ),
    "fast_fsync": (
        "`true` or `false`",
        "`false`",
        "Defer raw block synchronization until the end of the block pass. Keep the default for per-block synchronization.",
    ),
}

_SOLVE: _Options = {
    **_SWEEPS,
    "observations": (
        "Prepared grid object",
        "Required",
        "Use the three aligned arrays from preparation. Start from `complete/solve.json` to keep pinned inputs.",
    ),
    **_OBSERVATIONS,
    "fibres.winding_manifest": (
        "Registered winding manifest path",
        "Optional for AFV cuts",
        "Use tile predictions for AFV winding cuts. Use the aligned object below for a single grid.",
    ),
    "fibres.winding": (
        "Aligned prediction object",
        "Optional for AFV cuts",
        "Supply the cut inputs here only when the AFV route uses winding cuts.",
    ),
    "fibres.winding.probability": (
        "ZYX probability array path",
        "Required with `fibres.winding`",
        "Supply prediction support for the cut test.",
    ),
    "fibres.winding.phase": (
        "ZYX phase array path in turns",
        "Required with `fibres.winding`",
        "Use the phase map that corresponds to the probability map.",
    ),
    "fibres.winding.embedding": (
        "ZYX × C embedding array path",
        "Optional",
        "Supply feature vectors for a cosine cut test.",
    ),
    "fibres.winding.feather": (
        "ZYX weight array path",
        "Optional",
        "Supply blend weights for aligned cut inputs.",
    ),
}

_BATCH: _Options = {
    "surface.levels": (
        "Array of 1 to 32768 finite raw levels or turn indices",
        "Required for a batch",
        "Use strictly increasing or strictly decreasing values. Omit `surface.level`. With `surface.turn`, use integers with magnitude below 2^52 that preserve the phase and side offset.",
    ),
    "stitch": (
        "Object with only `tolerance_um`",
        "Off",
        "Join at least two consecutive integer turns. Supply compatible `surface.turn` and `surface.spiral` geometry. Omit `surface.recover_cut`.",
    ),
    "stitch.tolerance_um": (
        "Positive finite distance in µm",
        "Required with stitch",
        "Set the seam tolerance. Use at least 2 rows and 20 columns per turn. Limit the joined raster to 65536 columns and 16777216 pixels.",
    ),
}

_RUN: _Options = {
    "schema": (
        "`sprezzatura-volume-v1`",
        "Required",
        "Use this wrapper to prepare or reuse observations, solve globally and project the result.",
    ),
    "source": (
        "Local JSON path string",
        "Required",
        "Select a `sprezzatura-native-v1` recipe for `scroll prepare` or `scroll solve`. The presence of `observations` skips preparation.",
    ),
    "ct": (
        "ZYX array path or pinned descriptor",
        "Source CT if present, otherwise required",
        "Supply the registered intensity volume for sampling. Resolve an override relative to the wrapper.",
    ),
    "ct_grid": (
        "Geometry object",
        "Field geometry",
        "Supply the original CT geometry if the rendering CT differs from the field grid. A shared CT must retain its original calibration.",
    ),
    "ct_grid.origin_xyz": (
        "Three finite values in µm",
        "Required with `ct_grid`",
        "Locate CT voxel zero in the same physical frame as the field.",
    ),
    "ct_grid.spacing_xyz": (
        "Three positive values in µm",
        "Required with `ct_grid`",
        "Use the sampling interval of the rendering CT along each axis.",
    ),
    "surface": (
        "Native surface object",
        "Required",
        "Set `slab_cells` and exactly one of `level` and `levels`. Projection requires global convergence.",
    ),
    "surface.level": (
        "Finite raw field level or integer turn",
        "Required for one projection without `levels`",
        "Use one known level to check extraction before a batch. Omit `stitch` on this route.",
    ),
    "surface.slab_cells": (
        "Integer 1 to Z minus 1",
        "Required",
        "Choose a slab depth in field cells. Allow one extra plane of nodes in memory. Include three components per node for a target guard.",
    ),
    "surface.target": (
        "ZYX × 3 array path or pinned descriptor",
        "Observation target with `min_target_cosine`",
        "Override the guard target only with an aligned calibrated vector field. Supply the cosine guard with this key.",
    ),
    **_BATCH,
}

_SHEETS: _Options = {
    "schema": (
        "`sprezzatura-native-v1`",
        "Required",
        "Use a native field or reconstruction recipe. Omit `mesh` and `tifxyz` inputs. Supply the field origin and spacing explicitly.",
    ),
    "ct": (
        "Registered CT array source",
        "Required",
        "Use one intensity source for all projections. Supply `ct_grid` for a separate CT geometry.",
    ),
    "surface": (
        "Native surface object",
        "Required",
        "Share the field across projections. Replace the single level with `levels`.",
    ),
    "surface.slab_cells": (
        "Integer 1 to Z minus 1",
        "Optional",
        "Use slabs to limit memory during extraction. A supplied field can go directly to slab projection.",
    ),
    **_BATCH,
}

VOLUME: dict[str, dict[str, tuple[str, str, str]]] = {
    "scroll run": _RUN,
    "scroll prepare": _PREPARE,
    "scroll solve": _SOLVE,
    "scroll tiles": _TILES,
    "scroll plan": _TILES,
    "sheets": _SHEETS,
}
