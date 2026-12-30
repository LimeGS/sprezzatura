"""JSON fields for auxiliary native workflow commands."""

AUXILIARY: dict[str, dict[str, tuple[str, str, str]]] = {
    "solve-arrival": {
        "directors": (
            "Path to a finite `[Z,Y,X,3]` array",
            "Required",
            "Supply XYZ sheet normals with norm at least 1e-8 on supported nodes. Use direct paths relative to the request. Omit `schema`.",
        ),
        "spacing_xyz": (
            "Three positive XYZ numbers in physical units",
            "Required",
            "Supply calibrated pitch. Use at least two nodes per axis and at most 2147483647 nodes in total.",
        ),
        "seeds": (
            "Path to a boolean ZYX mask",
            "Required unless both exterior masks are present",
            "Set at least one supported seed to true for zero arrival. Omit `material`, `observed_air` and `verified_exterior`.",
        ),
        "material": (
            "Path to a boolean ZYX mask",
            "Required without `seeds`",
            "Mark the material. Keep these samples separate from observed air.",
        ),
        "observed_air": (
            "Path to a boolean ZYX mask",
            "Required without `seeds`",
            "Select air connected to an X or Y boundary by six-neighbour steps. The Z faces alone do not identify exterior air.",
        ),
        "verified_exterior": (
            "Path to a boolean ZYX mask",
            "Boundary search",
            "For a crop, supply verified exterior samples. Only their intersection with `observed_air` supplies seeds. Omit `seeds`.",
        ),
        "support": (
            "Path to a boolean ZYX mask",
            "Full grid except negative chart labels",
            "Exclude unsupported samples. Keep every seed inside the support.",
        ),
        "charts": (
            "Path to a ZYX integer array within the signed 64-bit range",
            "Zero everywhere",
            "Use separate labels to prevent crossings without direct transitions. Negative labels remove support.",
        ),
        "transitions": (
            "Array of `[integer, integer, number]` triples",
            "`[]`",
            "Specify source chart, destination chart and offset. Each link permits both directions. Keep cycle error at or below 1e-8.",
        ),
        "c_parallel": (
            "Positive number or array path, cost per length",
            "0.002",
            "Set tangential travel cost. Match up to three dimensions from the right of ZYX. A dimension of one repeats.",
        ),
        "c_perp": (
            "Positive number or array path, cost per length",
            "1",
            "Set normal travel cost. Increase this value relative to `c_parallel` to discourage crossings. Use the same array rules.",
        ),
        "maxiter": (
            "Positive integer",
            "500",
            "Increase the limit for a long path. Check `converged` because the solver also publishes an incomplete estimate.",
        ),
        "tolerance": (
            "Positive number in arrival units",
            "1e-5",
            "Limit the maximum absolute update. Convergence also requires an unchanged set of reachable nodes.",
        ),
        "chunk": (
            "Positive integer in supported nodes",
            "32768",
            "Reduce the block size to reduce temporary memory. Each stencil uses 2600 bytes.",
        ),
        "max_cache_bytes": (
            "Nonnegative integer in bytes",
            "256 MiB",
            "Cache complete stencil blocks for repeated updates. Zero forces the solver to calculate every block again.",
        ),
    },
    "split-afv": {
        "schema": (
            "`sprezzatura-split-afv-v1`",
            "Required",
            "Select whole fibres by physical bounds.",
        ),
        "afv": (
            "Nonempty path to an AFV v1 archive",
            "Required",
            "Close the writer and complete the SQLite checkpoint. Resolve relative paths from the request directory.",
        ),
        "sha256": (
            "64 lowercase hexadecimal digits",
            "None",
            "Verify the original archive against a trusted digest.",
        ),
        "geometry": (
            "Path to a JSON file of at most 65536 bytes",
            "Required without an embedded frame",
            "Supply `source`, `origin_xyz_um` and positive `spacing_xyz_um`. Both XYZ triples and the source must match any embedded frame.",
        ),
        "margin_um": (
            "Nonnegative number in µm",
            "0",
            "Extend each face of every box to include nearby fibres. The same fibre can occur in multiple tiles.",
        ),
        "boxes": (
            "Nonempty object with tile IDs as keys",
            "Required",
            "Use 1 to 200 ASCII letters, digits, underscores, periods or hyphens per ID. Exclude `.` and `..`.",
        ),
        "boxes.*": (
            "Pair of XYZ triples in µm",
            "Required per tile",
            "Specify the low and high corners in order on each axis. A fibre qualifies if its bounds touch or overlap the expanded box.",
        ),
    },
    "split-fibres": {
        "schema": (
            "`sprezzatura-fibre-split-v1`",
            "Required",
            "Group related fibres before a candidate evaluation.",
        ),
        "afv_sha256": (
            "64 lowercase hexadecimal digits",
            "Required",
            "Record the archive digest. Verify the archive separately because this command reads only the request.",
        ),
        "records": (
            "Array of fibre objects",
            "Required",
            "Include each fibre once. Each record must have exactly the three fields below.",
        ),
        "records[].fibre_id": (
            "Unique nonnegative integer",
            "Required per record",
            "Use the same identifier as the calibration list.",
        ),
        "records[].length_mm": (
            "Nonnegative number in mm",
            "Required per record",
            "The longest fibre sets the family stratum. The next strata start at 1.5, 3.5, 7.5, 15 and 25 mm.",
        ),
        "records[].source_lineage": (
            "Array of pairs of nonempty strings",
            "Required per record",
            "Use source and trace identifiers. Shared pairs link families transitively. An empty array keeps the family in training.",
        ),
        "calibration_ids": (
            "Array of existing fibre IDs",
            "Required",
            "List calibration fibres to keep their entire families in training. Supply `[]` when none apply.",
        ),
        "seed": (
            "Signed integer",
            "20261012",
            "Keep this seed to reproduce the family order within each stratum.",
        ),
        "reserved_fraction": (
            "Number above 0 and below 1",
            "0.2",
            "Reserve this fraction of eligible families per stratum. The count rounds to the nearest integer with ties upward. Small strata can reserve none.",
        ),
    },
    "split-geometry": {
        "schema": (
            "`sprezzatura-geometry-split-v1`",
            "Required",
            "Form candidate spatial groups. Development assignments take priority over validation and test assignments.",
        ),
        "frame": (
            "Nonblank string",
            "Required",
            "Identify the common voxel coordinate system.",
        ),
        "collections": (
            "Object with nonempty collection IDs as keys",
            "Required",
            "Group collections by box overlap and common surface IDs. Limit the run to 50000000 box comparisons.",
        ),
        "collections.*": (
            "Nonempty array of finite XYZ triples in voxels",
            "Required per collection",
            "Supply the points that determine the collection bounds.",
        ),
        "surface_ids": (
            "Object with existing collection IDs as keys",
            "None",
            "Associate each owner with an array of nonempty surface IDs. Shared surfaces connect collections even across a spatial gap.",
        ),
        "buffer_voxels": (
            "Nonnegative number in voxels",
            "256",
            "Expand both boxes on each side for overlap tests. A gap of twice this value still permits contact.",
        ),
        "development_ids": (
            "Array of existing collection IDs",
            "Required",
            "Reserve the entire connected group for development. Supply `[]` for no explicit assignments.",
        ),
        "min_z": (
            "Number in voxels or `null`",
            "None",
            "Assign a group to development if any collection starts below this Z coordinate.",
        ),
        "development_z_context": (
            "Increasing pair of Z coordinates in voxels or `null`",
            "None",
            "Assign groups that intersect this interval to development. Include the lower bound and exclude the upper bound.",
        ),
        "development_boxes": (
            "Array of box objects",
            "None",
            "Mark previous development regions. A box overlap or an ID match assigns the group to development.",
        ),
        "development_boxes[].id": (
            "Nonempty string",
            "Required per box",
            "Match a collection or surface ID to identify previous use.",
        ),
        "development_boxes[].min_xyz": (
            "Three finite XYZ numbers in voxels",
            "Required per box",
            "Set the lower corner of the development region.",
        ),
        "development_boxes[].max_xyz": (
            "Three finite XYZ numbers in voxels",
            "Required per box",
            "Set the upper corner at or above each corresponding lower coordinate.",
        ),
    },
    "recover-field": {
        "schema": (
            "`sprezzatura-recover-field-v1`",
            "Required",
            "Recover a historical `winding-block-solve-v1` checkpoint. Use `scroll solve` directly for a native Schwarz workspace.",
        ),
        "source": (
            "Direct path to an offline snapshot directory",
            "Required",
            "Stop the writer and supervisor. Preserve the lock files. Resolve relative paths from the request directory. Avoid symbolic links.",
        ),
        "checkpoint_sha256": (
            "64 lowercase hexadecimal digits",
            "Required",
            "Verify `CHECKPOINT.json` against a trusted record.",
        ),
        "run_sha256": (
            "64 lowercase hexadecimal digits",
            "Required for a managed snapshot",
            "Verify `RUN.json` against a trusted record. Omit this key for a detached tile.",
        ),
        "detached_tile": (
            "Boolean",
            "`false`",
            "Select a standalone tile with embedded geometry and no `RUN.json`. Omit `inputs`, `restart_solver` and `committed_seed`.",
        ),
        "inputs": (
            "Object",
            "Field and mask recovery only",
            "Supply the original prepared files for a managed restart. Match the historical inventory and every digest. The importer verifies the initial state at sweep zero.",
        ),
        "inputs.target": (
            "Path to a float32 or float64 `[Z,Y,X,3]` array",
            "Required in `inputs`",
            "Supply the original XYZ gradient targets. The importer converts observations to float32.",
        ),
        "inputs.weights": (
            "Path to a float32 or float64 ZYX array",
            "Required in `inputs`",
            "Supply the original positive observation weights.",
        ),
        "inputs.observed": (
            "Path to a boolean ZYX array",
            "Required in `inputs`",
            "Verify the stored observation mask and supply support for unvisited cores.",
        ),
        "inputs.fixed": (
            "Path to a float32 or float64 ZYX array",
            "Required only when present in the snapshot identity",
            "Supply the original anchors with NaN for free nodes. Keep this file for the new solve.",
        ),
        "inputs.constraints": (
            "Path to a stencil NPZ file",
            "Required only when present in the snapshot identity",
            "Supply the original constraints. Keep this file for the new solve.",
        ),
        "committed_seed": (
            "Boolean",
            "`false`",
            "Enable for unfinished sweeps or a trilinear coarse checkpoint. Supply managed `inputs` and at least one committed core in standard sequential order. The importer discards pending corrections.",
        ),
        "restart_solver": (
            "Object",
            "Native sweep defaults",
            "With managed `inputs`, select resources for verification and the new solve. Keep the original chunk size and gauge.",
        ),
        "restart_solver.device": (
            "`cpu`, `auto`, `cuda:N` or a list of 1 to 8 distinct `cuda:N` strings",
            "`cpu`",
            "Use visible ordinals in canonical decimal form. Automatic selection requires 1–8 visible devices with identical compute capability and total memory. On mixed hosts, select ordinals explicitly. CUDA needs a working plugin during recovery.",
        ),
        "restart_solver.workers": (
            "Integer from 1 to 8",
            "1 on CPU",
            "Select parallel CPU windows. Omit this key for CUDA.",
        ),
        "restart_solver.preconditioner": (
            "`jacobi`, `auto`, `geometric`, `amg`, `spectral`",
            "`jacobi`",
            "Use Jacobi for a baseline. Use AMG or automatic selection for CPU experiments. Check fixed masks before spectral solves. CUDA accepts Jacobi or resident geometric solves.",
        ),
        "restart_solver.spill_rows": (
            "Boolean",
            "`false`",
            "Page dense rows to disk to reduce memory use. With CUDA, use Jacobi and a plugin that supports row replay.",
        ),
    },
    "consensus": {
        "schema": (
            "`consensus-v1`",
            "Required",
            "Evaluate constraint residuals and energy for a supplied field.",
        ),
        "field": (
            "Path to a nonempty finite numeric ZYX array file",
            "Required",
            "Select the field to evaluate. Resolve relative paths from the request directory. Exclude boolean data.",
        ),
        "constraints": (
            "Path to a stencil NPZ file",
            "Required",
            "Match `shape_zyx` to the field. Include `nodes`, `coefficients`, `weights`, `targets` and `groups`. Use group `-1` for independent rows and nonnegative labels for consensus. Include `indptr_v1` only for CSR rows.",
        ),
        "center_weights": (
            "Path to a nonnegative numeric vector file with one value per row",
            "Constraint weights",
            "Override the group means for residuals only. A zero mass leaves the group uncentred. Energy still uses the original weights.",
        ),
    },
}
