"""CLI domains for the two flag-driven workflows.

The parser is in apps/native/workflow.cpp. The options in engine/include/wf
supply the initial values. The matching workflow implementations generate
recipes, so validation also depends on the downstream readers.
"""

_SHARED: dict[str, tuple[str, str, str]] = {
    "device": (
        "`cpu`, `auto`, or 1–16 comma-separated worker names such as `cuda:0,cuda:1`",
        "`cpu`",
        "Select inference workers. Use `auto` for visible CUDA devices. It requires 1–16 GPUs. A repeated name increases concurrency.",
    ),
    "wsm-sha256": (
        "`wsm-v3` or 64 lowercase hexadecimal digits",
        "`wsm-v3` unless the single-model environment pin applies",
        "Pin the WSM weights. With only this model active, `SPREZZATURA_NN_CHECKPOINT_SHA256` can supply the digest. An explicit value takes priority.",
    ),
    "fibres-sha256": (
        "`fibre-v2` or 64 lowercase hexadecimal digits",
        "`fibre-v2` unless the single-model environment pin applies",
        "Pin the fibre weights. With only this model active, `SPREZZATURA_NN_CHECKPOINT_SHA256` can supply the digest. An explicit value takes priority.",
    ),
    "tracer": (
        "`ridge`, `qual`",
        "`ridge`",
        "Select `ridge` for ridge measurements and links. Select `qual` to trace the predicted fibre presence maps.",
    ),
    "fibres-border": (
        "Even integer from 0 to 96 voxels, below half the window width",
        "16",
        "Exclude the edge of each prediction window. Use at least 8 for `ridge`. More overlap increases the work.",
    ),
    "fibres-precision": (
        "`fp32`, `bf16`",
        "`fp32` for `cpu`, otherwise `bf16`",
        "Use full precision for a reference run. Use `bf16` on a compatible worker after comparison with the reference.",
    ),
    "surface-cuda": (
        "Shared library path",
        "No surface plug-in",
        "Select a trusted `libwf_surface_cuda.so` for supported surface operations. The field solver device does not select this library.",
    ),
    "surface-precision": (
        "`auto`, `fp64`, `mixed`",
        "`auto`",
        "Select the precision for supported GPU surface solves. Compare `mixed` with `fp64` before use. This option alone does not enable the plug-in.",
    ),
}


_RECONSTRUCT: dict[str, tuple[str, str, str]] = {
    "ct": (
        "Local rank-3 Z,Y,X NPY file, Zarr v2 array or regular unsharded Zarr v3 array",
        "Required",
        "Select the calibrated volume or one pyramid level. Use uint8 CT for model inference. Keep inputs outside the workspace.",
    ),
    "voxel-um": (
        "Positive number in µm per voxel",
        "Required",
        "Use the isotropic spacing of the selected CT level. Resample anisotropic data before use.",
    ),
    "output": (
        "Named directory with an existing parent",
        "Required",
        "Use a new directory for changed inputs. Repeat the same request to resume. Inspect `RECONSTRUCT.json` and the stage receipts.",
    ),
    "z-range": (
        "`Z0:Z1` in voxels",
        "All Z slices",
        "Restrict depth but keep the full Y,X extent. Start at zero or above. Exclude the upper bound. Apply the same axis limits as for `--crop`. Omit `--crop`.",
    ),
    "crop": (
        "`Z0:Z1,Y0:Y1,X0:X1` in voxels",
        "Full volume unless `--z-range` is set",
        "Use an in-bounds region for a local test. Exclude each upper bound. Keep at least two samples per axis. Fibre inference needs four. WSM needs twice the ratio. Omit `--z-range`.",
    ),
    "origin": (
        "Three comma-separated numbers X,Y,Z in µm",
        "`0,0,0`",
        "Supply the origin of the full array. The workflow adds the crop displacement to the field origin.",
    ),
    "frame": (
        "Nonblank text",
        "`local/ct`",
        "Name the coordinate frame. Use the same label for products on the same scan grid.",
    ),
    "calibration": (
        "Nonblank text",
        "Label from the isotropic voxel spacing",
        "Record the calibration identity for traceability. Set the numerical scale with `--voxel-um`.",
    ),
    "sheet-step": (
        "Positive number in field units per sheet",
        "1",
        "Set the expected field change across one sheet. Use that scale for levels and errors.",
    ),
    "threshold": (
        "Finite CT intensity",
        "Otsu threshold",
        "Supply a measured cutoff if the automatic split is unsuitable for the classical route. WSM bypasses this setting.",
    ),
    "provider": (
        "Absolute path to an executable worker",
        "`SPREZZATURA_PROVIDER`, then adjacent `sprezzatura-nn`, then `../bin/sprezzatura-nn`",
        "If discovery fails, specify a compatible worker. Supply only with `--wsm` or `--fibres-model`.",
    ),
    "solver-device": (
        "`cpu`, `auto`, or one `cuda:N` with a nonnegative ordinal",
        "`cpu`",
        "Select the Schwarz solver separately. Use `auto` with 1–8 visible GPUs of the same profile. Use one explicit ordinal on a mixed host.",
    ),
    "wsm": (
        "Local WSM checkpoint path",
        "Classical CT preparation",
        "Use a compatible winding-surface model for predicted observations. Verify the pin and the crop coverage.",
    ),
    "wsm-window": (
        "Integer side in CT voxels",
        "192",
        "Use a window that fits worker memory. Each actual dimension must be from twice the ratio to 1024 voxels. The last window can change size.",
    ),
    "wsm-overlap": (
        "Nonnegative integer CT voxels below the window size on tiled axes",
        "32",
        "Increase overlap for more shared samples at a higher cost. The step rounds down to a ratio multiple, with a minimum of one ratio.",
    ),
    "wsm-batch": (
        "Integer from 1 to 64 windows",
        "1",
        "Increase the batch only if the worker has memory for more equal-size windows.",
    ),
    "wsm-ratio": (
        "Integer from 1 to 64 CT voxels per field step",
        "2",
        "Reduce the ratio for a finer WSM field. Explicit `--field-spacing-um` takes priority.",
    ),
    "wsm-air-max": (
        "Finite CT intensity",
        "0",
        "Skip windows whose maximum is at most this threshold. For dark material, use a negative value to process all windows.",
    ),
    "fibres-model": (
        "Local fibre checkpoint path",
        "No fibre inference",
        "Use to trace fibres from CT. Only a nonempty ridge pair product enters the solve on this route. Omit `--fibres-afv`.",
    ),
    "fibres-window": (
        "0 or a multiple of 64 from 64 to 512 voxels",
        "0 selects 64 if the longest selected axis is at most 64, otherwise 128",
        "Use a smaller window to reduce memory. Keep the border below half the side.",
    ),
    "fibres-batch": (
        "0 or integer from 1 to 64 windows",
        "0 selects 1 for `cpu`, otherwise 4",
        "Reduce the batch if the fibre worker exceeds available memory.",
    ),
    "sheet-spacing-um": (
        "Number from four voxel spacings to 2000 µm",
        "105.6 µm",
        "Use a measured sheet distance for the ridge consensus cut. Omit with `qual`.",
    ),
    "pair-lags": (
        "1–8 strictly increasing comma-separated distances from two voxel spacings to 100000 µm",
        "`250,500,1000,2000`",
        "Select arc lengths for pairs on ridge traces. Use shorter distances for short tracks. Omit with `qual`.",
    ),
    "fibres-afv": (
        "Local AFV database path",
        "No imported fibre archive",
        "Reuse a calibrated fibre archive instead of `--fibres-model`. Confirm that its frame matches the CT.",
    ),
    "fibres-geometry": (
        "Local geometry JSON path",
        "Embedded AFV geometry, if present",
        "Supply with `--fibres-afv` when the archive lacks geometry. If both sources specify geometry, they must agree.",
    ),
    "field-spacing-um": (
        "1–64 times the voxel spacing in µm, integral ratio within relative tolerance `1e-6`",
        "WSM ratio times voxel spacing, or one voxel on the classical route",
        "Set a physical grid spacing for WSM. The classical route validates this option if present but retains the CT spacing.",
    ),
    "chunk": (
        "0 or integer up to 67108864 field nodes",
        "0 selects the longest field dimension, limited to 16–64",
        "Set the Schwarz core width. Reduce it to limit memory. The largest clipped window with halos must fit 22369621 nodes.",
    ),
    "halo": (
        "0 or 1 field node",
        "1",
        "Use one adjacent node per side. Zero omits the explicit override and retains one node.",
    ),
    "preconditioner": (
        "CPU `jacobi`, `geometric`, `spectral`, `amg`, `auto`. CUDA `jacobi`, `geometric`",
        "`jacobi`",
        "Use Jacobi for a baseline. Compare multigrid on a representative crop. CUDA geometric requires resident rows.",
    ),
    "rtol": (
        "Relative tolerance strictly between 0 and 1",
        "`1e-8`",
        "Use a smaller value for a stricter global residual test. The workflow requires global convergence before extraction.",
    ),
    "maxiter": (
        "Integer from 0 to 1000000 global sweeps",
        "32",
        "Set the recipe budget for a new run. To continue a saved solve, increase `--sweeps` instead.",
    ),
    "local-rtol": (
        "Relative tolerance strictly between 0 and 1",
        "`1e-12`",
        "Control convergence inside each Schwarz window. Before you relax this tolerance, examine the global residual.",
    ),
    "local-maxiter": (
        "Integer from 1 to 1000000 iterations",
        "4000",
        "Increase the local PCG budget if a window exhausts it. Check conditioning and constraints first.",
    ),
    "sweeps": (
        "Integer from 0 to 1000000",
        "`--maxiter`",
        "Set an absolute sweep target for this invocation. Increase it after a pause. It cannot precede the stored cursor.",
    ),
    "spill-rows": (
        "Flag without a value",
        "Off",
        "Page constraint rows to disk to reduce memory pressure. Reserve scratch space. Omit for CUDA geometric.",
    ),
    "guards": (
        "`off`, `safe`",
        "`off`",
        "Use `safe` to test rejection of sheet jumps. It also changes weighting and synchronization on the WSM route. Inspect lost coverage.",
    ),
    "robust-delta": (
        "Positive number",
        "Disabled, or 0.25 with `safe`",
        "Set the Huber transition for robust rows. Reduce it to limit the influence of large discrepancies.",
    ),
    "min-normal-rate": (
        "Positive fraction up to 0.9",
        "Disabled, or 0.1 with `safe`",
        "Set a floor on the normal rate to discourage local reversals. Examine the observed support.",
    ),
    "unobserved-weight": (
        "Positive weight up to 1",
        "About `1e-3`, or `1e-4` with `safe`",
        "Reduce the contribution of unobserved WSM nodes. The classical route ignores this setting.",
    ),
    "jump-guard-turns": (
        "Positive number of sheets",
        "Disabled, or 0.5 with `safe`",
        "Screen abrupt changes within field cells. Look for holes after each change.",
    ),
    "min-target-cosine": (
        "Number from −1 to 1 inclusive",
        "Disabled, or 0.5 with `safe`",
        "Raise this alignment floor to reject more cells whose gradient disagrees with the target.",
    ),
    "max-sheet-fraction": (
        "Positive fraction up to 1",
        "Disabled, or 0.45 with `safe`",
        "Limit render offsets relative to the local sheet spacing. Reduce it to restrict sampling near adjacent sheets.",
    ),
    "level": (
        "One finite field value",
        "Upper median of finite observed values for a single surface",
        "Select a crossing on the field. Check its position first. Omit with `--levels` or `--spiral`.",
    ),
    "levels": (
        "1–32768 comma-separated finite values in strictly increasing or decreasing order",
        "No explicit batch",
        "Use for multiple surfaces. Omit `--level`. With `--spiral`, use integer turn indices of magnitude below 2⁵² that preserve phase.",
    ),
    "spiral": (
        "Flag without a value",
        "Off",
        "Use for open turns around an axis. This selects spiral projection. Omit `--level`, `--pitch-um` and GPU or fibre SLIM modes.",
    ),
    "turns": (
        "Positive integer, at most 32768 generated levels",
        "2",
        "Set the spiral batch size without `--levels`. Subtract half the count rounded down from the rounded upper median of raw W. For a sheet step other than 1, prefer explicit calibrated indices in `--levels`.",
    ),
    "umbilicus": (
        "At least two X,Y,Z points in µm, for example `'10,15,0;10,15,80'`",
        "Estimate the axis for `--spiral`",
        "Supply measured points in strictly increasing Z order. Cover all field planes. Quote the list for the shell.",
    ),
    "handedness": (
        "`1`, `+1`, `-1`",
        "Estimate for `--spiral`",
        "If calibration is ambiguous, supply the measured sign. Verify the direction against the scan.",
    ),
    "phase": (
        "Number from 0 inclusive to 1 exclusive",
        "0.5, or the phase from the inferred handedness record",
        "Set the fractional offset added to each spiral turn index. Check where the selected phase crosses the sheet.",
    ),
    "columns": (
        "Integer from 20 to 65536 columns per turn",
        "256",
        "Increase for finer angular sampling. Limit the raster to 65536 rows and 16777216 pixels. A stitched raster also has a total width limit of 65536.",
    ),
    "stitch": (
        "Flag without a value",
        "Off",
        "Join adjacent open turns. Use `--spiral` and at least two consecutive integer turn indices. A batch of ordinary levels fails validation.",
    ),
    "stitch-tolerance-um": (
        "Positive number in µm",
        "0.2",
        "Set the seam tolerance for `--stitch`. Before you increase this tolerance, examine the seam.",
    ),
    "flatten": (
        "`lscm`, `slim`, `cuda-slim`, `fibre-slim`, `turn-slim`, `isospiral`",
        "`lscm`",
        "Use LSCM for an initial chart, SLIM for refinement and fibre SLIM for alignment. CUDA SLIM needs a library. Spiral overrides LSCM or SLIM and rejects the other modes.",
    ),
    "sheet-lock": (
        "Flag without a value",
        "Off",
        "Select Surface Nets with an unmasked guide and bounded CT refinement. Even with `--guards safe`, the guide can retain nodes that fail jump or orientation tests. Examine displacement and support near contacts.",
    ),
    "cudss": (
        "Shared library path",
        "None",
        "Supply a trusted cuDSS library for `cuda-slim` or `fibre-slim` only. CUDA SLIM requires this option or `--surface-cuda`.",
    ),
    "pitch-um": (
        "Positive number in µm per pixel",
        "CT spacing, or field spacing for audit without sheet lock",
        "Set an explicit pitch to compare charts at the same scale. A finer pitch needs more pixels. Omit for spiral projection.",
    ),
    "offsets": (
        "1–1024 comma-separated signed distances in µm",
        "`0`",
        "Sample CT along the normal in list order. Include zero for a center layer. Examine the normal direction and each layer mask.",
    ),
    "slab-cells": (
        "Integer from 1 to the field Z extent minus one",
        "Smaller of 32 and Z minus one. Omitted with sheet lock.",
        "Limit Z cells per slab for tetrahedral extraction. Reduce for wide planes. Surface Nets still loads the field.",
    ),
    "audit": (
        "Flag without a value",
        "Off unless `--until audit`",
        "Check field agreement for one ordinary surface or spiral quality for turns. Ordinary `--levels` gives only TIFXYZ verification. Review physical identity separately.",
    ),
    "max-error-sheets": (
        "Number from 0 inclusive to 0.5 exclusive, in sheets",
        "0.05",
        "Limit the projection error for an ordinary single-surface audit. Choose the tolerance before comparison.",
    ),
    "max-stretch": (
        "Ratio at least 1",
        "1.5",
        "Bound chart stretch in an ordinary single-surface audit. Smaller limits allow less distortion.",
    ),
    "until": (
        "`fibres`, `winding`, `field`, `calibrate`, `surfaces`, `audit`",
        "Through surfaces, plus audit if requested",
        "Stop after the named stage. The first two require their models. Calibration requires `--spiral`. An earlier stop takes priority over `--audit`.",
    ),
}


_BENCHMARK: dict[str, tuple[str, str, str]] = {
    "output": (
        "New named directory with an existing parent",
        "Required",
        "Use a new directory for each measurement. Inspect `BENCHMARK.json` for failed, skipped or cancelled stages.",
    ),
    "mode": (
        "`synthetic`, `real`",
        "`synthetic`",
        "Use synthetic inputs for repeatable comparisons. Real mode measures inference on CT and uses the CT shape for scaling. Other stages remain synthetic.",
    ),
    "stages": (
        "Comma-separated distinct names in execution order",
        "`winding,fibres,field,mesh,slim`",
        "Select one or more names from the default list. Run `field,mesh,slim` without models. Inference stages without checkpoints report `SKIPPED`.",
    ),
    "seconds": (
        "Number from 0.5 to 3600 seconds per stage",
        "120",
        "Set a target duration. A pass can run past it. Use a longer target to reduce the effect of startup costs.",
    ),
    "ct": (
        "Local rank-3 Z,Y,X NPY, Zarr v2 or regular unsharded Zarr v3 array, each extent at least 2",
        "Required for real mode, forbidden for synthetic mode",
        "Supply the scan even for a real run without inference. Use uint8 for model stages. The WSM window must fit each axis.",
    ),
    "at": (
        "Three comma-separated nonnegative voxel indices Z,Y,X",
        "Volume center",
        "Center inference crops on representative material. The crop shifts to stay in bounds. Repeat over several regions to assess variability.",
    ),
    "voxel-um": (
        "Positive number in µm per voxel",
        "8.64",
        "Set the isotropic CT spacing for inference and the time estimate. Match the chosen scan level.",
    ),
    "field-spacing-um": (
        "Number in µm at least equal to CT spacing",
        "WSM ratio times CT spacing",
        "Set the field grid scale for the synthetic stages and time estimate. This does not change the WSM ratio.",
    ),
    "scroll-shape": (
        "Three comma-separated integer dimensions Z,Y,X, each at least 16 CT voxels",
        "`12750,9376,9376`",
        "Set the target dimensions for synthetic extrapolation. Real mode uses the CT dimensions instead.",
    ),
    "scroll-turns": (
        "Integer from 1 to 500",
        "50",
        "Set the target turn count for the mesh and flattening time estimates. Prefer a measured count.",
    ),
    "occupied": (
        "Positive fraction up to 1",
        "39-scroll band, mean 0.243",
        "Replace the occupancy assumptions for time estimates with a measured fraction. The value does not select CT samples.",
    ),
    "air": (
        "Integer from −1 to 255, at most 254 for active fibre inference",
        "0",
        "Set the air cutoff for inference. Use `-1` to disable the WSM cutoff. Fibre inference uses 0 in that case.",
    ),
    "provider": (
        "Absolute path to an executable worker",
        "`SPREZZATURA_PROVIDER`, then adjacent `sprezzatura-nn`, then `../bin/sprezzatura-nn`",
        "Select a compatible worker for active model stages. The other stages do not need a worker.",
    ),
    "wsm": (
        "WSM checkpoint path",
        "Skip `winding`",
        "Supply the model to measure winding inference with `winding` selected. Use the same checkpoint on each machine.",
    ),
    "wsm-window": (
        "Integer from 64 to 512 CT voxels, at least twice the ratio",
        "192",
        "Match the inference window to the workload. Reduce the side if the selected scan or worker cannot fit the window.",
    ),
    "wsm-stride": (
        "Integer from 16 to the window side in CT voxels, divisible by the ratio",
        "160",
        "Reduce the stride to increase overlap. Use the production stride for a comparable window count.",
    ),
    "wsm-ratio": (
        "Integer from 1 to 64 CT voxels per field step",
        "2",
        "Match the production lattice. The stride must be a multiple and the window at least twice this value.",
    ),
    "wsm-batch": (
        "Integer from 1 to 64 windows",
        "2",
        "Match worker concurrency to the target run. Reduce the batch if inference exceeds available memory.",
    ),
    "fibres-model": (
        "Fibre checkpoint path",
        "Skip `fibres`",
        "Supply the model to measure prediction and tracing with `fibres` selected. Confirm the checkpoint pin.",
    ),
    "fibres-crop": (
        "Integer from 64 to 2048 CT voxels",
        "384",
        "Choose the side of the fibre test cube. The shortest CT dimension limits the actual side.",
    ),
    "fibres-window": (
        "Multiple of 64 from 64 to 512 CT voxels",
        "128",
        "Match the prediction window to the target run. A larger window needs more memory.",
    ),
    "fibres-batch": (
        "Integer from 1 to 64 windows",
        "4, reduced to 1 for `cpu`",
        "Set the fibre worker batch for a GPU test. The benchmark limits a single `cpu` selection to one window.",
    ),
    "solver-device": (
        "`cpu` or one `cuda:N`, N from 0 to 1024 in canonical decimal form",
        "`cpu`",
        "Select a visible device for the field solver. The model workers use a separate list.",
    ),
    "field-nodes": (
        "Integer from 16 to 1024 nodes on each X,Y axis",
        "64 on CPU, 128 on internal CUDA, 512 on `schwarz-cuda`",
        "For comparisons, use the same side on each backend. Z is half the side rounded down and limited to 16–64 nodes.",
    ),
    "preconditioner": (
        "CPU `amg`, `geometric`, `jacobi`, `schwarz`. CUDA `geometric`, `jacobi`, `schwarz-cuda`",
        "CPU `amg`. CUDA `schwarz-cuda` with an executable solver, otherwise `geometric`",
        "Select the solver used for the target workload. Use `jacobi` for a baseline. `schwarz-cuda` requires the external executable.",
    ),
    "cuda-solver": (
        "Executable path or `none`",
        "`SPREZZATURA_CUDA_SOLVER`, then adjacent or sibling `bin` executable if available",
        "Set the path to `sprezzatura-scroll-cuda` for `schwarz-cuda`. Use `none` with CUDA to select the internal solver.",
    ),
    "scroll-iterations": (
        "Integer from 1 to 1000000",
        "`jacobi` 5000, `schwarz-cuda` 300, `schwarz` 16, `geometric` 40, `amg` 60",
        "Use a measured iteration count for the whole-scroll estimate. This does not set the pass budget.",
    ),
    "mesh-nodes": (
        "Integer from 24 to 512 nodes on each X,Y axis",
        "64",
        "Set the synthetic mesh and chart grid size. Z is half the side rounded down and limited to 16–48 nodes.",
    ),
    "sheet-lock": (
        "Flag without a value",
        "Off",
        "Include bounded CT locking in the synthetic mesh timing. Compare with the same mesh size and locking off.",
    ),
    "flatten": (
        "`fibre-slim`, `slim`, `cuda-slim`, `lscm`",
        "`fibre-slim`",
        "Choose the chart method for the `slim` stage. Use `lscm` for a baseline, SLIM for refinement or fibre SLIM for alignment.",
    ),
    "cudss": (
        "Shared library path",
        "None",
        "Select a trusted cuDSS library for CUDA SLIM or fibre SLIM. CUDA SLIM requires this path or `--surface-cuda`.",
    ),
    "pitch-um": (
        "Positive number in µm per pixel",
        "CT voxel spacing",
        "Use the target output pixel spacing to measure rasterization cost. A finer grid needs more memory.",
    ),
    "keep": (
        "Flag without a value",
        "Off",
        "Keep synthetic CT and model workspaces for diagnosis. Allow extra storage. Keep real scan results private.",
    ),
}


_WHOLE_SOLVE: dict[str, tuple[str, str, str]] = {
    "ct": (
        "Local rank-3 Z,Y,X NPY file, Zarr v2 array or regular unsharded Zarr v3 array",
        "Required",
        "Select the calibrated CT volume or one pyramid level. Keep inputs outside the run directory.",
    ),
    "output": (
        "Named directory with an existing parent",
        "Required",
        "Store `compact_obs`, `schwarz_<dtype>`, `field_range.json`, and `PHASE_A_RECEIPT.json` here.",
    ),
    "plan": (
        "Path to a `winding-surface-scroll-v1` `PLAN.json`",
        "Optional",
        "Supply exactly one of `--plan`, `--winding-manifest`, or `--compact-dir`.",
    ),
    "winding-manifest": (
        "Path to `winding_tiles.json` (`winding-tiles-v1` or `winding-tiles-paged-v1`)",
        "Optional",
        "Skip inference and pack an existing signed winding tile manifest directly.",
    ),
    "compact-dir": (
        "Path to an existing `SPZOBS1` directory",
        "Optional",
        "Skip inference and packing when `compact_manifest.json` already exists.",
    ),
    "pairs": (
        "Path to an `SPZPAIR1` fibre pair file",
        "No fibre constraints",
        "Add streaming fibre pair constraints to the multi-GPU Schwarz solve.",
    ),
    "alpha-fib": (
        "Nonnegative finite number",
        "`50.0` with `--pairs`, `0.0` otherwise",
        "Set the fibre pair constraint weight in the Schwarz objective.",
    ),
    "min-pair-weight": (
        "Nonnegative finite number",
        "`0.0`",
        "Discard fibre pairs below this minimum weight.",
    ),
    "huber-wsm": (
        "Nonnegative finite number",
        "`0.0`",
        "Set the Huber threshold on WSM residuals. Zero keeps a quadratic objective.",
    ),
    "huber-pairs": (
        "Nonnegative finite number",
        "`0.0`",
        "Set the Huber threshold on fibre pair residuals. Zero keeps a quadratic objective.",
    ),
    "max-lag": (
        "Integer from 0 to 255",
        "`255`",
        "Limit the fibre pair lag index read from `--pairs`.",
    ),
    "irls-steps": (
        "Integer at least 1",
        "`1`",
        "When Huber thresholds are positive, set the outer IRLS iteration count.",
    ),
    "ct-voxel-um": (
        "Positive finite number in µm per voxel",
        "From `--plan`, required otherwise",
        "When you omit `--plan`, supply the isotropic CT spacing.",
    ),
    "ct-origin-xyz": (
        "Three comma-separated numbers X,Y,Z in µm",
        "`0,0,0`",
        "When you omit `--plan`, supply the CT origin.",
    ),
    "frame": (
        "Nonblank text",
        "From `--plan` or manifest, or `compact`",
        "Override the coordinate frame label stored in `PHASE_A_RECEIPT.json`.",
    ),
    "checkpoint": (
        "Local WSM checkpoint path",
        "Required with `--plan`",
        "Select the pinned winding-surface checkpoint for streaming inference.",
    ),
    "checkpoint-sha256": (
        "64 lowercase hexadecimal digits",
        "`SPREZZATURA_NN_CHECKPOINT_SHA256` if set",
        "Pin the WSM checkpoint digest before worker launch.",
    ),
    "provider": (
        "Executable worker path",
        "`SPREZZATURA_PROVIDER`, then adjacent `sprezzatura-nn`, then `../bin/sprezzatura-nn`",
        "Override model worker discovery when you run `--plan`.",
    ),
    "cuda-solver": (
        "Executable path",
        "`SPREZZATURA_CUDA_SOLVER`, then adjacent or sibling `bin` `sprezzatura-scroll-cuda` (or legacy `paris4_wsm_ridge_global_cuda`)",
        "Select `sprezzatura-scroll-cuda` or a compatible legacy solver executable.",
    ),
    "devices": (
        "Comma-separated nonnegative CUDA ordinals, e.g. `0,1`",
        "`0`",
        "Select GPUs for streaming WSM inference and multi-GPU 2-level Schwarz solving.",
    ),
    "superband-z": (
        "Nonnegative integer field planes",
        "`0`",
        "Use `0` for monolithic packing. Set a positive height for sub-2 TB overlapping super-bands.",
    ),
    "superband-halo": (
        "Nonnegative integer field planes",
        "`64`",
        "Set the overlap halo between super-bands. Automatic minimum applies for sign alignment and `prob-peaks`.",
    ),
    "overlap-pack": (
        "`0` or `1`",
        "`1`",
        "Overlap CPU `SPZOBS1` packing of band `k` with GPU inference of band `k+1`.",
    ),
    "delete-raw-npz": (
        "Flag without a value",
        "Off",
        "Delete raw `.npz` tiles after each `SPZOBS1` pack step completes.",
    ),
    "prob-peaks": (
        "`0` or `1`",
        "`1`",
        "Enable 1D `surface_prob` peak-density pitch scaling during packing.",
    ),
    "inpaint-passes": (
        "Integer from 0 to 100000",
        "`32`",
        "Set harmonic inpaint passes for unobserved gaps.",
    ),
    "schwarz-sweeps": (
        "Integer at least 1",
        "`1`",
        "Set the Red-Black 2-level Schwarz sweep count.",
    ),
    "coarse-ds": (
        "Nonnegative integer",
        "`0`",
        "Use `0` for automatic coarse downsampling, or supply an explicit factor.",
    ),
    "out-dtype": (
        "`fp32`, `fp64`",
        "`fp32`",
        "Select the stitched `field.npy` floating-point precision.",
    ),
    "rtol": (
        "Finite number strictly between 0 and 1",
        "`1e-6` for `fp32`, `1e-8` for `fp64`",
        "Set the relative residual tolerance for the Schwarz band solver.",
    ),
    "vram-util": (
        "Finite number in `(0.1, 0.95]`",
        "`0.78`",
        "Set the target fraction of free VRAM per GPU used for band sizing.",
    ),
    "precision": (
        "`bf16`, `fp32`",
        "`bf16`",
        "Pass `SPREZZATURA_NN_PRECISION` to model workers. The parent environment stays unchanged.",
    ),
    "layout": (
        "`first`, `last`",
        "`first`",
        "Pass `SPREZZATURA_NN_LAYOUT` to model workers. The parent environment stays unchanged.",
    ),
    "algorithms": (
        "`heuristic`, `shared`",
        "`heuristic`",
        "Pass `SPREZZATURA_NN_ALGORITHMS` to model workers. The parent environment stays unchanged.",
    ),
    "grad-fp32": (
        "`0` or `1`",
        "`1`",
        "Pass `SPREZZATURA_NN_GRAD_FP32` to model workers to store gradients in float32.",
    ),
    "batch": (
        "Integer from 1 to 64",
        "`2`",
        "Set the WSM inference batch size.",
    ),
    "readers": (
        "Integer from 1 to 64",
        "`8`",
        "Set the WSM CT reader thread count.",
    ),
    "writers": (
        "Integer from 1 to 16",
        "`4`",
        "Set the WSM tile writer thread count.",
    ),
    "resume": (
        "Flag without a value",
        "Off",
        "Skip super-bands already covered by `compact_manifest.json`.",
    ),
}

_WHOLE_EXTRACT: dict[str, tuple[str, str, str]] = {
    "run": (
        "Existing Phase A output directory containing `PHASE_A_RECEIPT.json`",
        "Required",
        "Read field, mask, CT, and grid metadata from the Phase A receipt.",
    ),
    "levels": (
        "Comma-separated finite numbers or `auto:N` across `[p05, p95]`",
        "Required",
        "Select target field levels for `extract-sheet`.",
    ),
    "output": (
        "Named directory with an existing parent",
        "Required",
        "Store `extract_*.json`, `level_*`, optional audit products, and `EXTRACT_SUMMARY.json` here.",
    ),
    "z-band-planes": (
        "Nonnegative integer field planes",
        "`72`",
        "Use `0` for monolithic extraction or a positive band height for Z-band tiles.",
    ),
    "z-overlap-planes": (
        "Nonnegative integer below `--z-band-planes`",
        "`16`",
        "Set the Z overlap between extraction bands.",
    ),
    "no-sheet-lock": (
        "Flag without a value",
        "Off",
        "Disable bounded CT sheet locking during extraction.",
    ),
    "pitch-um": (
        "Positive finite number in µm per pixel",
        "CT voxel spacing from receipt",
        "Set the output raster pitch for extracted sheets.",
    ),
    "offsets-um": (
        "Comma-separated finite numbers in µm",
        "`-pitch,0,+pitch`",
        "Set the normal CT sampling offsets in micrometres.",
    ),
    "sheet-step": (
        "Positive finite number",
        "`1.0`",
        "Set raw winding field units per turn.",
    ),
    "audit": (
        "Flag without a value",
        "Off",
        "Run `verify-tifxyz` and `audit-surface` on every extracted sheet or tile.",
    ),
    "max-error-sheets": (
        "Positive finite number",
        "`0.05`",
        "Set the surface audit projection tolerance in sheets.",
    ),
    "max-stretch": (
        "Finite number at least 1.0",
        "`2.0`",
        "Set the surface audit stretch tolerance.",
    ),
}

RECONSTRUCTION: dict[str, dict[str, tuple[str, str, str]]] = {
    "reconstruct": {**_SHARED, **_RECONSTRUCT},
    "benchmark": {**_SHARED, **_BENCHMARK},
    "scroll whole-solve": _WHOLE_SOLVE,
    "scroll whole-extract": _WHOLE_EXTRACT,
}
