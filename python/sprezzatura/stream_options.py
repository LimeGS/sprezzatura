"""JSON fields for native CT streams, prediction and verified Zarr downloads."""

_REMOTE: dict[str, tuple[str, str, str]] = {
    "ct": (
        "Local path or object",
        "Required",
        "Use a rank-three uint8 ZYX array. Select local NPY or Zarr, or supply a remote Zarr object.",
    ),
    "ct.path": (
        "Nonempty path",
        "Required for a local object",
        "Resolve relative paths from the configuration directory. Omit remote keys.",
    ),
    "ct.sha256": (
        "64 lowercase hexadecimal digits",
        "None",
        "Verify the local CT source.",
    ),
    "cache_dir": (
        "Nonempty directory path",
        "Required for remote CT unless set in `ct`",
        "Use a persistent cache for offline runs. Resolve relative paths from the configuration directory.",
    ),
    "online": (
        "Boolean",
        "`false`",
        "Set `true` to download missing remote metadata and chunks.",
    ),
    "max_cache_bytes": (
        "Nonnegative integer in bytes",
        "`0`",
        "Use a positive limit for chunk eviction. Zero disables the limit.",
    ),
    "ct.url": (
        "Vesuvius Challenge public S3 URL or Hugging Face dataset resolve URL",
        "Required for a remote object",
        "Select a Zarr array root. Omit local keys. Use `ct.format` to specify the version.",
    ),
    "ct.cache_dir": (
        "Nonempty directory path",
        "Top-level `cache_dir`",
        "Use a separate directory for this remote array.",
    ),
    "ct.online": (
        "Boolean",
        "Top-level `online`",
        "Override network access for this array.",
    ),
    "ct.max_cache_bytes": (
        "Nonnegative integer in bytes",
        "Top-level `max_cache_bytes`",
        "Override the chunk cache limit. Zero disables eviction.",
    ),
    "ct.format": (
        "`auto`, `v2`, `v3`",
        "`auto`",
        "Select a known version to avoid detection. Automatic detection uses cached metadata or tries v3 before v2.",
    ),
    "ct.allow_sparse_404": (
        "Boolean",
        "`true`",
        "Permit the declared fill value for absent chunks. Set `false` to reject a missing chunk.",
    ),
    "ct.zarr_json_sha256": (
        "64 lowercase hexadecimal digits",
        "None",
        "Verify remote `zarr.json`. This selects v3 in automatic mode. Supply only one metadata digest.",
    ),
    "ct.zarray_sha256": (
        "64 lowercase hexadecimal digits",
        "None",
        "Verify remote `.zarray`. This selects v2 in automatic mode. Supply only one metadata digest.",
    ),
    "ct.metadata_sha256": (
        "64 lowercase hexadecimal digits",
        "None",
        "Verify the remote metadata for either version. Omit both version-specific digests.",
    ),
}

_FIBRES: dict[str, tuple[str, str, str]] = {
    "schema": (
        "`sprezzatura-fibres-v1`",
        "Required",
        "Identify the fibre stream request.",
    ),
    "ct.lo": (
        "Three nonnegative ZYX integers",
        "`[0,0,0]`",
        "Start the selection here. Use an object for a crop. Select 4 to 16777216 samples per axis.",
    ),
    "ct.hi": (
        "Three nonnegative ZYX integers",
        "CT shape",
        "Stop before this position on each axis. Stay within the source.",
    ),
    "spacing_xyz": (
        "Three positive XYZ numbers in µm",
        "Required",
        "Supply measured CT pitch. For ridge tracing, the largest pitch must be at most 1.05 times the smallest.",
    ),
    "window": (
        "Multiple of 64 from 64 to 512 samples",
        "128",
        "Set the prediction cube width. Decrease it to reduce device memory use.",
    ),
    "border": (
        "Even integer from 0 to 96 samples",
        "16",
        "Exclude the edge of each prediction. Use less than half the window. Ridge tracing requires at least eight samples.",
    ),
    "batch": (
        "Integer from 1 to 64 windows",
        "4",
        "Increase the batch when device memory permits.",
    ),
    "precision": (
        "`bf16`, `fp32`",
        "`bf16`",
        "Use `fp32` for a full precision comparison.",
    ),
    "engine": (
        "`eager`, `compile`",
        "`eager`",
        "If the provider supports compilation, use `compile` for repeated predictions.",
    ),
    "air": (
        "Integer from 0 to 254",
        "0",
        "Skip windows with a maximum CT value at or below this threshold. Verify that this threshold excludes only air.",
    ),
    "readers": (
        "Integer from 1 to 64",
        "One quarter of host threads, limited to 1 through 8",
        "Increase the decoder count if CT reads delay prediction.",
    ),
    "tracers": (
        "Integer from 1 to 256",
        "Host threads minus readers, limited to 1 through 256",
        "Decrease the worker count to reduce host memory use.",
    ),
    "trace_block": (
        "Integer from 16 to 512 cells",
        "256",
        "Set the tracing block width. The block and both halos must fit in 640 cells.",
    ),
    "trace_halo": (
        "Integer from 0 to 128 cells",
        "16",
        "Increase the context on each side of a tracing block when paths break near edges.",
    ),
    "tracer": (
        "`ridge`, `qual`",
        "`ridge`",
        "Use `ridge` for near-isotropic CT and link controls. Use `qual` for the Qual path rules.",
    ),
    "sheet_lock": (
        "Boolean",
        "`true`",
        "Enable neighbour checks. For Qual, also enable sheet normal and path checks.",
    ),
    "source_check": (
        "Boolean",
        "`true`",
        "For Qual, check traces against probabilities before the pooling step. Disable for a comparison.",
    ),
    "pair_lags_um": (
        "Zero to eight increasing numbers in µm",
        "`[250,500,1000,2000]`",
        "For ridge pairs, select distances from twice the largest pitch through 100000 µm. Use `[]` to omit pairs.",
    ),
    "sheet_spacing_um": (
        "Number from four times the largest pitch through 2000 µm",
        "105.6",
        "For ridge consensus, supply the measured sheet spacing.",
    ),
    "tracing": (
        "Object",
        "Active tracer defaults",
        "Supply only active controls. Qual controls require `sheet_lock`. Consensus controls require both `sheet_lock` and `tracing.consensus`.",
    ),
    "tracing.schema": (
        "`tracing-v1`",
        "Required in `tracing`",
        "Identify the tracing profile.",
    ),
    "tracing.consensus": (
        "Boolean",
        "`true`",
        "With `sheet_lock`, cut paths where neighbours indicate a sheet change.",
    ),
    "tracing.thin": (
        "0 to 1e6 samples, below `reach`",
        "0.6",
        "Remove weaker ridge nodes within this distance.",
    ),
    "tracing.reach": (
        "1e-6 to 1e6 samples",
        "3.5",
        "Limit the length of a ridge link to avoid gaps.",
    ),
    "tracing.lateral": (
        "0 to 1e6 samples per sample",
        "0.5",
        "Limit lateral motion along a ridge link.",
    ),
    "tracing.off_plane": (
        "0 to 1e6 samples per sample",
        "0.2",
        "Limit motion along the sheet normal for ridge links.",
    ),
    "tracing.slack": (
        "0 to 1e6 samples",
        "0.1",
        "Allow measurement noise on both ridge offsets.",
    ),
    "tracing.turn_degrees": (
        "Degrees above 0 and below 90",
        "35",
        "Limit fibre direction changes across ridge links.",
    ),
    "tracing.normal_degrees": (
        "Degrees above 0 and below 90",
        "30",
        "Limit changes in the sheet normal across ridge links.",
    ),
    "tracing.greedy": (
        "Boolean",
        "`true`",
        "Choose the least expensive compatible ridge links first. Set `false` for mutual nearest links.",
    ),
    "tracing.thin_lateral": (
        "0 to 1e6 samples",
        "1.5",
        "Remove weaker parallel ridge nodes within this lateral distance. Zero disables this check.",
    ),
    "tracing.dedup": (
        "0 or 1e-6 to 1e6 samples",
        "1.8",
        "Remove ridge nodes near a longer chain before the bridge step. Zero disables removal.",
    ),
    "tracing.bridge_reach": (
        "0 or 1e-6 to 1e6 samples",
        "24",
        "Limit the gap between ridge ends. At zero, omit all other bridge controls.",
    ),
    "tracing.bridge_turn_degrees": (
        "Degrees above 0 and below 90",
        "45",
        "Limit the angle between ridge end directions across a gap.",
    ),
    "tracing.bridge_lateral": (
        "0 to 1e6 samples per sample",
        "0.35",
        "Limit lateral offset per sample across a ridge gap.",
    ),
    "tracing.bridge_off_plane": (
        "0 to 1e6 samples per sample",
        "0.15",
        "Limit normal offset per sample across a ridge gap.",
    ),
    "tracing.bridge_slack": (
        "0 to 1e6 samples",
        "1.2",
        "Allow this additional offset across a ridge gap.",
    ),
    "tracing.bridge_tail": (
        "Positive number through 1e6 samples",
        "8",
        "Use this arc length to estimate each ridge end direction.",
    ),
    "tracing.bridge_normal_degrees": (
        "Degrees above 0 and below 90",
        "55",
        "Limit changes in the sheet normal across a ridge gap.",
    ),
    "tracing.bridge_kink_degrees": (
        "Degrees above 0 through 90",
        "40",
        "Limit the angle between a ridge end and the gap direction.",
    ),
    "tracing.min_length_um": (
        "0 to 1e6 µm",
        "150",
        "Reject shorter ridge paths or shorter pieces after Qual consensus.",
    ),
    "tracing.kink_flank_um": (
        "Positive number through 1e6 µm",
        "69.12",
        "Measure ridge direction on each side of a possible kink.",
    ),
    "tracing.kink_degrees": (
        "Degrees above 0 and below 180",
        "50",
        "Cut ridge paths at turns above this angle.",
    ),
    "tracing.passes": (
        "Integer from 0 to 64",
        "3",
        "Repeat ridge consensus after cuts. At zero, omit the remaining ridge consensus controls.",
    ),
    "tracing.radius": (
        "1e-6 to 1e6 sheet spacings",
        "2.5",
        "Search for ridge consensus neighbours within this radius.",
    ),
    "tracing.window": (
        "Positive number through 1e6 sheet spacings",
        "3",
        "Set the arc distance between positions for ridge consensus.",
    ),
    "tracing.step": (
        "1e-6 to 1e6 sheet spacings",
        "2/11",
        "Set the sample interval along a fibre for ridge consensus.",
    ),
    "tracing.threshold": (
        "Positive number through 1e6 sheet spacings",
        "0.5",
        "Detect a sheet change from this normal shift in ridge consensus.",
    ),
    "tracing.sustain": (
        "0 to 1e6 sheet spacings",
        "1",
        "Reject shorter shifts during ridge consensus.",
    ),
    "tracing.cross_degrees": (
        "Degrees above 0 and below 90",
        "45",
        "Exclude neighbours with smaller crossing angles from ridge consensus.",
    ),
    "tracing.min_common": (
        "Integer from 1 to 65536",
        "3",
        "Require this many common neighbours at both ends of the ridge consensus window.",
    ),
    "tracing.drop": (
        "Ridge 0 to 1e6 steps, Qual integer from 0 to 65536 points",
        "Ridge 1, Qual 4",
        "Remove this much on each side of a ridge consensus cut or Qual path cut.",
    ),
    "tracing.cut_min_length_um": (
        "0 to 1e6 µm",
        "0",
        "Discard shorter pieces after ridge consensus cuts.",
    ),
    "tracing.slab_sigma": (
        "1e-6 to 640 cells",
        "3",
        "Set the smoothing scale for the Qual slab tensor.",
    ),
    "tracing.signed_sigma": (
        "1e-6 to 640 cells",
        "0.5",
        "Smooth the signed difference between Qual fibre families.",
    ),
    "tracing.agree_degrees": (
        "Positive number through 1e6 degrees",
        "20",
        "Reject Qual normals that differ by more than this angle.",
    ),
    "tracing.slab_ratio": (
        "1 to 1e6",
        "2",
        "Require this ratio of the two largest Qual slab eigenvalues.",
    ),
    "tracing.cross_min": (
        "0 to 1",
        "0.6",
        "Reject Qual directions with a smaller cross product norm.",
    ),
    "tracing.family_weight": (
        "0 to 1e6",
        "0.01",
        "Require this local weight from each Qual fibre family.",
    ),
    "tracing.normal_step": (
        "Integer from 1 to 8 cells",
        "2",
        "Increase the Qual normal grid interval to reduce computation.",
    ),
    "tracing.off_plane_degrees": (
        "Positive number through 1e6 degrees",
        "20",
        "Limit the angle of a Qual step out of the sheet plane.",
    ),
    "tracing.drift_limit": (
        "Positive number through 1e6 cells",
        "1",
        "Limit Qual path drift along the sheet normal.",
    ),
    "tracing.drift_window": (
        "Integer from 1 to 65536 points",
        "12",
        "Measure Qual drift across this many points.",
    ),
    "tracing.min_points": (
        "Integer from 2 to 65536 points",
        "8",
        "Reject shorter Qual path sections.",
    ),
    "tracing.seed_normal": (
        "Boolean",
        "`true`",
        "Require a normal at each Qual seed.",
    ),
    "tracing.radius_um": (
        "1e-6 to 1e6 µm",
        "250",
        "Search for Qual consensus neighbours within this radius.",
    ),
    "tracing.layer_um": (
        "Positive number through 1e6 µm",
        "150",
        "Exclude more distant neighbours along the normal during Qual consensus.",
    ),
    "tracing.shift_um": (
        "Positive number through 1e6 µm",
        "35",
        "Detect a sheet change at this normal shift during Qual consensus.",
    ),
    "tracing.drop_length_um": (
        "0 to 1e6 µm",
        "100",
        "Remove this length around a Qual consensus cut.",
    ),
    "tracing.sample_um": (
        "0.01 to 1e6 µm",
        "35",
        "Set the Qual consensus sample interval along a path.",
    ),
    "tracing.agreement": (
        "Above 0 through 1",
        "2/3",
        "Require this fraction of Qual consensus neighbours to agree.",
    ),
    "tracing.window_0_um": (
        "Positive number through 1e6 µm",
        "300",
        "Set the first Qual consensus window length.",
    ),
    "tracing.window_1_um": (
        "Positive number through 1e6 µm",
        "600",
        "Set the second Qual consensus window length.",
    ),
    "tracing.min_neighbours": (
        "Integer from 1 to 65536",
        "3",
        "Require this many neighbours for Qual consensus.",
    ),
}

_WINDING: dict[str, tuple[str, str, str]] = {
    "schema": (
        "`sprezzatura-winding-v1`",
        "Required",
        "Identify the stream request. Supply a separate `winding-surface/PLAN.json` in the output directory.",
    ),
    "batch": (
        "Integer from 1 to 64 windows",
        "Plan `batch`",
        "Override the plan to fit device memory.",
    ),
    "engine": (
        "`eager`, `compile`",
        "`compile` if plan `compile` is true, otherwise `eager`",
        "Override the plan for a provider with different compilation support.",
    ),
    "readers": (
        "Integer from 1 to 64",
        "Half the host threads, limited to 1 through 64",
        "Increase the decoder count if CT reads delay prediction.",
    ),
    "writers": (
        "Integer from 1 to 16",
        "One quarter of host threads, limited to 1 through 16",
        "Increase the writer count if archive output delays prediction.",
    ),
    "robust_sync": (
        "Boolean",
        "`false`",
        "Enable robust sign alignment when adjacent tiles disagree.",
    ),
    "fast_fsync": (
        "Boolean",
        "`false`",
        "Defer file synchronization until manifest publication. Keep the default for earlier synchronization.",
    ),
    "sparse_air": (
        "Boolean",
        "`false`",
        "Skip the worker for air windows and mark them in the manifest. Use only with compatible readers.",
    ),
}

_FETCH: dict[str, tuple[str, str, str]] = {
    "schema": (
        "`sprezzatura-zarr-fetch-v1`",
        "Required",
        "Identify a verified Zarr v2 download.",
    ),
    "source": (
        "`s3://vesuvius-challenge-open-data/` or `https://vesuvius-challenge-open-data.s3.amazonaws.com/` plus array path",
        "Required",
        "Use 1 to 2048 path characters without a final slash. Use letters, digits, dots, underscores or hyphens in each component. Exclude `.` and `..` components. Limit each component to 255 characters.",
    ),
    "zarray_sha256": (
        "64 lowercase hexadecimal digits",
        "Required",
        "Pin the `.zarray` metadata file. Limit the file to 1 MiB.",
    ),
    "lo_zyx": (
        "Three nonnegative ZYX integers",
        "Required",
        "Start the crop at this sample.",
    ),
    "hi_zyx": (
        "Three nonnegative ZYX integers",
        "Required",
        "Stop before this position. Select a nonempty region within the array.",
    ),
    "chunks": (
        "Object with 1 to 100000 entries",
        "Required",
        "Include exactly the chunks that intersect the crop.",
    ),
    "chunks.*": (
        "64 lowercase hexadecimal digits",
        "Required per chunk",
        "Map each chunk key to its SHA-256 digest. Use up to 64 digits, dots and slashes per key. Limit each chunk to 257 MiB.",
    ),
    "max_bytes": (
        "Positive integer in bytes",
        "8 GiB",
        "Limit the download size. Include metadata and complete chunks in the budget.",
    ),
}

_INFER: dict[str, tuple[str, str, str]] = {
    "schema": (
        "`sprezzatura-native-v1`",
        "Required",
        "Use the native recipe subset for prediction.",
    ),
    "frame": (
        "Nonblank string",
        "Required",
        "Identify the physical coordinate frame.",
    ),
    "calibration": (
        "Nonblank string",
        "Required",
        "Record the source of the CT calibration.",
    ),
    "sheet_step": (
        "Positive number in grid physical units",
        "Required",
        "Supply the measured distance between neighbouring sheets.",
    ),
    "grid": (
        "Object",
        "Required",
        "Describe the selected CT samples in physical coordinates.",
    ),
    "ct": (
        "Local path or object",
        "Required",
        "Select a rank-three ZYX CT array. Use uint8 for models other than `winding-surface`.",
    ),
    "ct.path": (
        "Nonempty path",
        "Required for an object",
        "Use a local NPY or Zarr source. Resolve relative paths from the configuration directory.",
    ),
    "ct.sha256": (
        "64 lowercase hexadecimal digits",
        "None",
        "Pin a local source to detect changes.",
    ),
    "ct.lo": (
        "Three nonnegative ZYX integers",
        "No crop",
        "Supply with `ct.hi` for an inclusive lower bound. Match the crop shape to the grid.",
    ),
    "ct.hi": (
        "Three nonnegative ZYX integers",
        "No crop",
        "Supply with `ct.lo` for an exclusive upper bound within the source.",
    ),
    "surface": (
        "Native recipe object",
        "Recipe defaults",
        "Use the native surface settings for a resident CPU reconstruction. Omit cuDSS and omit this object for nonresident prediction.",
    ),
    "solver": (
        "Native recipe object",
        "Recipe defaults",
        "Use the native CPU solver settings. Omit this object for nonresident prediction.",
    ),
}

_SINGLE: dict[str, tuple[str, str, str]] = {
    "grid.origin_xyz": (
        "Three XYZ numbers in physical units",
        "`[0,0,0]`",
        "Set the origin at the first selected CT sample.",
    ),
    "grid.spacing_xyz": (
        "Three positive XYZ numbers in physical units",
        "`[1,1,1]`",
        "Supply CT pitch in the same unit as `sheet_step`.",
    ),
    "grid.shape_zyx": (
        "Three ZYX integers of at least 2",
        "Required",
        "Keep the total sample count at or below one third of the resident array limit.",
    ),
    "ct.key": (
        "Nonempty string",
        "None",
        "Select an NPZ member at `ct.path`. Omit both crop bounds.",
    ),
}

_TILED: dict[str, tuple[str, str, str]] = {
    "grid.origin_xyz": (
        "Three XYZ numbers in physical units",
        "Required",
        "Set the origin at the first selected CT sample.",
    ),
    "grid.spacing_xyz": (
        "Three positive XYZ numbers in physical units",
        "Required",
        "Supply CT pitch in the same unit as `sheet_step`.",
    ),
    "grid.shape_zyx": (
        "Three ZYX integers from 2 through `2^48`",
        "Required",
        "Limit the product to `(INT64_MAX-256)/8`. Above 22369621 samples, use a separate bounded solve. Qual also requires a supported grid for a resident solve.",
    ),
    "inference_tiles": (
        "Object",
        "Required",
        "Use at most 16384 tiles. For `sd2` and `fibre-maps`, use fixed cores of 32 and 48 samples respectively. Both use a halo of 40 samples. Omit `schwarz` for `fibre-maps`.",
    ),
    "inference_tiles.invalid_value": (
        "Number",
        "None",
        "Mask CT samples equal to this value to exclude missing data.",
    ),
    "inference_tiles.shape_zyx": (
        "Three ZYX integers from 2 through 192",
        "`[192,192,192]`",
        "For `winding-surface`, decrease tile dimensions to reduce memory use.",
    ),
    "inference_tiles.overlap_zyx": (
        "Three nonnegative ZYX integers below each tile dimension",
        "One third of each tile dimension rounded down",
        "For `winding-surface`, use at least one sample on each axis with multiple tiles.",
    ),
}

WINDING_PLAN: dict[str, tuple[str, str, str]] = {
    "schema": (
        "`winding-surface-scroll-v1`, `winding-surface-scroll-paged-v1`",
        "Required",
        "Use the paged form for a large window list.",
    ),
    "recipe": (
        "`atlas-winding-scroll-reduced-v1`",
        "Required",
        "Identify the reduced winding model recipe.",
    ),
    "ratio": (
        "Integer from 1 to 64",
        "Required",
        "Set the number of CT samples per field interval.",
    ),
    "voxel_spacing_um": (
        "Positive number in µm",
        "Required",
        "Supply the measured CT pitch.",
    ),
    "origin_xyz": (
        "Three XYZ numbers in µm",
        "Required",
        "Specify the CT origin in the selected frame.",
    ),
    "frame": (
        "String",
        "Required",
        "Identify the physical coordinate frame.",
    ),
    "batch": (
        "Integer from 1 to 64 windows",
        "Required",
        "The stream request can override this prediction batch.",
    ),
    "compile": (
        "Boolean",
        "`false`",
        "The stream request can override compilation with `engine`.",
    ),
    "invalid_value": (
        "`null` or integer from 0 to 255",
        "None",
        "Classify a window as air if every sample equals this value.",
    ),
    "air_max": (
        "`null` or number",
        "None",
        "Classify a window as air if its maximum does not exceed this value.",
    ),
    "windows": (
        "Nonempty array of window objects",
        "Required for a single document",
        "List CT windows. For a paged plan, omit this key and put the objects in page arrays.",
    ),
    "windows[].id": (
        "`wZ_Y_X` with three nonnegative integers",
        "Required per window",
        "Give each window a unique numeric grid key.",
    ),
    "windows[].lo_zyx": (
        "Three nonnegative ZYX integers",
        "Required per window",
        "Start each window at the same remainder modulo `ratio` on each axis.",
    ),
    "windows[].shape_zyx": (
        "Three ZYX integers from twice `ratio` through 1024",
        "Required per window",
        "Specify the window size in CT samples. Stay within the source.",
    ),
    "count": (
        "Integer from 1 to 1048576",
        "Required for a paged plan",
        "Supply the total number of windows across pages.",
    ),
    "pages": (
        "Ordered array of SHA-256 digests",
        "Required for a paged plan",
        "Pin each `windows-N.json` file from zero. Use 2048 windows per page except for a shorter final page. Limit each page to 16 MiB.",
    ),
}

STREAM: dict[str, dict[str, tuple[str, str, str]]] = {
    "fibres": {**_REMOTE, **_FIBRES},
    "winding": {**_REMOTE, **_WINDING},
    "fetch-zarr": _FETCH,
    "infer": {**_INFER, **_SINGLE},
    "infer-tiles": {**_INFER, **_TILED},
}
