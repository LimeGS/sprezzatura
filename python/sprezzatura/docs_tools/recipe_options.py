"""Decision tables for inline_document and read_recipe, including nested readers."""

from __future__ import annotations

# Values, default (or requirement), selection guidance. The CLI changes spelling
# for the inline form. A JSON profile can also change the resident defaults.
_BOOL = "Boolean"
_REQUIRED = "Required"
_OPTIONAL = "Optional"
_ABSENT = "Omit to disable"
_POS = "Positive number"
_COUNT = "Nonnegative integer"
_AXIS = "At least two XYZ triples in µm, strictly increasing Z"
_RATIO = "Number in (0, 1]"
_DIGEST = "64 lowercase SHA-256 hex digits"
_XYZ = "Three XYZ numbers in µm"
_GRID = "Three positive XYZ spacings in µm"
_FILE = "Path or file descriptor"
_ARRAY = "Path or array descriptor"

INLINE: dict[str, tuple[str, str, str]] = {
    "source": (
        "Rank-3 NPY or Zarr v2 or regular unsharded v3 path, ZYX",
        "Required inline",
        "Use a local CT volume with zero origin and uniform spacing. Use JSON for crops or other grids.",
    ),
    "voxel-um": (
        "Positive µm per voxel",
        "Required inline",
        "Use the measured spacing on all three axes. Never substitute the output pixel pitch.",
    ),
    "frame": (
        "Nonblank string",
        "Required inline",
        "Name the coordinate system shared by the volume and its products.",
    ),
    "calibration": (
        "Nonblank string",
        "Required inline",
        "Record how you established the scale and winding convention. This label does not change the numbers.",
    ),
    "sheet-step": (
        "Positive raw field units per turn",
        "Required inline",
        "Use 1 for a field in turns. Preserve the calibrated scale for other units.",
    ),
    "threshold": (
        "CT minimum ≤ value < maximum",
        "Patch-based Otsu estimate",
        "Only intensities above this value count as material. Override after you examine bright and dark regions.",
    ),
    "level": (
        "Finite raw field value",
        "No surface",
        "Choose a supported crossing inside the field range. Supply it for inline mesh, flatten or render work.",
    ),
    "pitch-um": (
        "Positive µm per pixel",
        "Voxel spacing",
        "Requires --level. Start near CT spacing. Smaller pixels increase raster cost but cannot add scan detail.",
    ),
    "flattening": (
        "`lscm`, `slim`, `fibre-slim`",
        "`lscm`",
        "Requires --level. Use LSCM for an initial chart, SLIM for refinement or fibre-SLIM for frame alignment. Other routes need JSON.",
    ),
    "extractor": (
        "`tetra` or `surface-nets`",
        "`tetra`",
        "Requires --level. Use tetrahedra for bounded slabs or Surface Nets for a smooth guide.",
    ),
    "sheet-lock": (
        "Switch without a value",
        "Off",
        "Requires --level. Enable bounded CT sheet locking and select Surface Nets.",
    ),
    "slab-cells": (
        "Integer 1–(Z−1)",
        "No slabs",
        "Requires --level. Limit tetrahedral extraction memory along Z.",
    ),
    "surface-cuda": (
        _DIGEST,
        _OPTIONAL,
        "Requires --level. Pin WF_SURFACE_CUDA_LIBRARY for supported GPU surface operations.",
    ),
    "surface-precision": (
        "`auto`, `fp64` or `mixed`",
        "`auto`",
        "Requires --level. Choose the GPU surface solver precision. Compare mixed results against FP64.",
    ),
    "cudss": (
        _DIGEST,
        _OPTIONAL,
        "Requires --level. Pin WF_SLIM_LIBRARY for cuda-slim or fibre-slim.",
    ),
    "tiff-compression-level": (
        "Integer 1–9",
        "6",
        "Requires --level. Set the zlib deflate compression level for TIFXYZ output.",
    ),
    "fibres": (
        "AFV v1 path",
        _OPTIONAL,
        "Add registered fibre equalities. Check their frame before use. Incompatible with resident Schwarz.",
    ),
    "fibres-geometry": (
        "Geometry JSON path",
        "Embedded frame",
        "Requires --fibres. Supply source, origin_xyz_um and spacing_xyz_um if the archive lacks geometry.",
    ),
    "device": (
        "`cpu` or `cuda:N`",
        "`cpu`",
        "Use a decimal GPU ordinal with no initial zeros from 0 to 2147483647 for resident PCG with WF_CUDA_LIBRARY. Use CPU for sessions.",
    ),
    "preconditioner": (
        "`jacobi`, `auto`, `amg`, `geometric`, `spectral`",
        "`jacobi`",
        "Start with Jacobi. Compare auto, AMG or geometric on large FP64 solves. Spectral excludes Schwarz. FP32 needs Jacobi. CUDA also permits FP64 geometric. Sessions permit Jacobi or small unpartitioned AMG.",
    ),
    "dtype": (
        "`float64` or `float32`",
        "`float64`",
        "Use FP64 for tight tolerances. FP32 requires resident PCG with Jacobi. Verify the residual before use.",
    ),
    "method": (
        "`pcg`, `schwarz`, `relations`",
        "`pcg`",
        "Start with PCG. Use Schwarz for local grid solves or relations for robust observations and lower bounds in JSON. Both alternatives require resident CPU FP64.",
    ),
    "mode": (
        "`resident` or `session`",
        "`resident`",
        "Use resident for a solve in memory. Select session for checkpointed WFROWS1 work with CPU FP64 and the PCG method setting.",
    ),
    "rtol": (
        "Number in (0, 1)",
        "1e-8 resident, 1e-12 session",
        "Relative residual target. Sessions accept only 1e-12. Choose a tolerance the selected precision can reach.",
    ),
    "maxiter": (
        "Integer 0–1000000",
        "4000",
        "Set the solve budget. Zero permits no updates. For sessions use --iterations to override the absolute target.",
    ),
    "workers": (
        "Integer 1–32",
        "1",
        "Use more than one worker only with a positive block size. Compare elapsed time and memory.",
    ),
    "chunk": (
        "Positive integer in nodes",
        "32",
        "Resident Schwarz only. Choose the subdomain edge to fit each local solve in memory.",
    ),
    "halo": (
        "Nonnegative integer in nodes",
        "4",
        "Resident Schwarz only. If any dimension exceeds the chunk, use positive overlap. Larger halos increase local work.",
    ),
    "block-size": (
        "0 or integer 1–node count",
        "0",
        "Positive values select ordered blocks of flat node indices in a Jacobi session. This differs from the resident Schwarz chunk.",
    ),
    "coarse-factor": (
        "0 or integer ≥2",
        "0",
        "Enable a coarse correction for resident Schwarz or a partitioned session. Sessions cap the factor at 65536. Zero disables it.",
    ),
    "reserve-bytes": (
        "Nonnegative integer in bytes",
        "0",
        "Leave space on the output volume for other work. This setting does not reserve RAM.",
    ),
    "robust-delta": (
        _POS,
        _ABSENT,
        "Apply Huber outlier weights for the relations method. Supply a positive threshold.",
    ),
    "local-rtol": (
        "Number in (0, 1)",
        "1e-12",
        "Resident Schwarz only. Set the relative residual target for each local window solve.",
    ),
    "local-maxiter": (
        "Integer 1–1000000",
        "4000",
        "Resident Schwarz only. Limit iterations for each local window solve.",
    ),
    "spill-rows": (
        "Switch without a value",
        "Off",
        "Page constraint rows to disk to reduce resident memory use.",
    ),
}

RECIPE: dict[str, tuple[str, str, str]] = {
    "schema": (
        "`sprezzatura-native-v1`",
        _REQUIRED,
        "Select this reader for a full native recipe. The inline and historical schemas have different keys.",
    ),
    "frame": (INLINE["frame"][0], _REQUIRED, INLINE["frame"][2]),
    "calibration": (INLINE["calibration"][0], _REQUIRED, INLINE["calibration"][2]),
    "sheet_step": (INLINE["sheet-step"][0], _REQUIRED, INLINE["sheet-step"][2]),
    "grid": (
        "Object",
        _REQUIRED,
        "Declare the solve or import lattice, even with a supplied mesh or TIFXYZ grid.",
    ),
    "grid.shape_zyx": (
        "Three ZYX integers ≥2",
        _REQUIRED,
        "Count nodes in storage order. A resident solve must accommodate three target values per node.",
    ),
    "grid.origin_xyz": (
        _XYZ,
        "[0, 0, 0]",
        "Locate the first sample after a crop. Supply explicitly with map_grid.",
    ),
    "grid.spacing_xyz": (
        _GRID,
        "[1, 1, 1]",
        "Enter the calibrated physical step per axis. Supply explicitly with map_grid.",
    ),
    "map_grid": (
        "Object",
        "Same as grid",
        "Use for CT or predictions at a separate resolution. The map must contain the entire solver grid. Excludes prepared observations and imported products.",
    ),
    "map_grid.shape_zyx": (
        "Three ZYX integers ≥2",
        _REQUIRED,
        "Match the source arrays before you resample.",
    ),
    "map_grid.origin_xyz": (
        _XYZ,
        _REQUIRED,
        "Locate the first source sample in the same frame as grid.",
    ),
    "map_grid.spacing_xyz": (
        _GRID,
        _REQUIRED,
        "Preserve the native map resolution when the solve uses a coarser grid.",
    ),
    "ct": (
        _ARRAY + ", ZYX",
        "Required for classical CT or TIFXYZ",
        "Use alone for classical observations. With another route it supplies sampling intensities. Supply surface.level unless you import a mesh or TIFXYZ.",
    ),
    "threshold": (
        INLINE["threshold"][0],
        INLINE["threshold"][1],
        "Only for classical CT. " + INLINE["threshold"][2],
    ),
    "ct_grid": (
        "Object",
        "map_grid or grid",
        "Only for a separate sampling CT. Omit with a prediction receipt. If the CT uses a different calibration, set both fields.",
    ),
    "ct_grid.origin_xyz": (
        _XYZ,
        "[0, 0, 0] inside ct_grid",
        "Locate the first retained CT voxel.",
    ),
    "ct_grid.spacing_xyz": (
        _GRID,
        "[1, 1, 1] inside ct_grid",
        "Set the true voxel spacing for interpolation.",
    ),
    "observations": (
        "Object",
        "Alternative input",
        "Use prepared gradients, positive weights and support directly on grid.",
    ),
    "observations.target": (
        _ARRAY + ", ZYX×3",
        _REQUIRED,
        "Supply XYZ gradient components in raw field units per µm.",
    ),
    "observations.weights": (
        _ARRAY + ", positive ZYX",
        _REQUIRED,
        "Assign finite positive weights even at unsupported nodes. Reduce their influence with smaller weights.",
    ),
    "observations.observed": (
        _ARRAY + ", binary ZYX",
        _REQUIRED,
        "Mark observed nodes with 1. Keep unsupported nodes at 0.",
    ),
    "winding": (
        "Object",
        "Alternative input",
        "Use one aligned set of winding model outputs.",
    ),
    "winding.sign": (
        "Integer −1 or 1",
        "1",
        "Reverse the orientation only if calibration supports the opposite sign.",
    ),
    "winding.confidence_weights": (
        _BOOL,
        "false",
        "Use continuous confidence weighting. Do not duplicate winding_confidence_weights.",
    ),
    "winding_tiles": (
        "Nonempty array of objects",
        "Alternative input",
        "When each tile needs a placement and sign synchronization, use overlapping aligned predictions.",
    ),
    "winding_tiles[].lo": (
        "Three nonnegative ZYX indices",
        _REQUIRED,
        "Set the first tile node relative to the prediction grid.",
    ),
    "winding_manifest": (
        _FILE,
        "Alternative input",
        "Read a winding_tiles.json manifest and its referenced products. Keep the original directory layout.",
    ),
    "winding_confidence_weights": (
        _BOOL,
        "false",
        "When relative prediction quality matters, use continuous confidence weights for winding inputs.",
    ),
    "winding_robust_sync": (
        _BOOL,
        "false",
        "If overlaps include weak predictions, use probability-weighted sign synchronization with winding_tiles or winding_manifest.",
    ),
    "unobserved_weight": (
        _RATIO,
        "0.001",
        "Set the positive weight in unsupported winding regions. Larger values give gap targets more influence.",
    ),
    "inpaint_target_passes": (
        "Integer 0–64",
        "0",
        "Diffuse winding targets into gaps after pitch correction. Check support separately. Zero disables diffusion.",
    ),
    "prediction_receipt": (
        "File descriptor with sha256",
        _OPTIONAL,
        "Check pinned winding-surface or sd2 products against the receipt. Pin each prediction array. A supplied CT must match the full receipt CT.",
    ),
    "presence": (
        "Object",
        "Alternative input",
        "Use one aligned presence probability volume that does not include winding phase.",
    ),
    "presence.probability": (
        _ARRAY + ", ZYX in [0, 1]",
        _REQUIRED,
        "Supply calibrated presence probabilities such as the SD2 output.",
    ),
    "presence.validity": (
        _ARRAY + ", boolean ZYX",
        "All valid",
        "Exclude invalid source samples from observation generation.",
    ),
    "lasagna": (
        "Object",
        "Alternative input",
        "Decode calibrated gradient and orientation maps.",
    ),
    "lasagna.grad_mag": (_ARRAY, _REQUIRED, "Supply the encoded gradient magnitude."),
    "lasagna.nx": (_ARRAY, _REQUIRED, "Supply the encoded X normal component."),
    "lasagna.ny": (
        _ARRAY,
        _REQUIRED,
        "Supply the encoded Y normal component at the same scale as nx.",
    ),
    "lasagna.cos": (
        _ARRAY,
        _REQUIRED,
        "Supply the encoded cosine map from the same prediction set.",
    ),
    "lasagna.validity": (
        _ARRAY + ", boolean ZYX",
        _REQUIRED,
        "Mark valid nodes on the requested source grid.",
    ),
    "lasagna.encode_scale": (
        _POS,
        _REQUIRED,
        "Match the encoding scale used to store the maps.",
    ),
    "lasagna.grad_mag_factor": (
        _POS,
        _REQUIRED,
        "Recover the gradient magnitude with grad_mag_factor divided by encode_scale.",
    ),
    "lasagna.presence": (
        _ARRAY,
        _OPTIONAL,
        "Use only with a matching `lasagna.sampling.scaledown.presence` level.",
    ),
    "lasagna.sampling": (
        "Object",
        "Aligned maps",
        "Use to sample channels stored at different pyramid levels.",
    ),
    "lasagna.sampling.base_shape_zyx": (
        "Three positive integers below 2^53",
        _REQUIRED,
        "Use the full base extent before you scale it.",
    ),
    "lasagna.sampling.origin_xyz": (
        _XYZ,
        _REQUIRED,
        "Locate the first sample of the base grid.",
    ),
    "lasagna.sampling.spacing_xyz": (
        _GRID,
        _REQUIRED,
        "Specify base spacing before level selection.",
    ),
    "lasagna.sampling.scaledown": (
        "Object",
        _REQUIRED,
        "Set the level of each stored channel group.",
    ),
    "lasagna.sampling.crops": (
        "Array of [x, y, z, sizeX, sizeY, sizeZ]",
        "Empty",
        "Restrict sampling to boxes with nonnegative integer starts and positive integer sizes inside the base.",
    ),
}

for _channel in ("grad_mag", "normals", "cos", "presence"):
    RECIPE["lasagna.sampling.scaledown." + _channel] = (
        "Integer 0–30",
        "Required with lasagna.presence" if _channel == "presence" else _REQUIRED,
        f"Choose the base-2 scale exponent of the {_channel} data. Use 0 at base resolution.",
    )

for _prefix in ("winding", "winding_tiles[]"):
    for _key, _shape, _use in (
        ("probability", "ZYX in [0, 1]", "Identify probable sheet material."),
        ("normal", "ZYX×3", "Use raw XYZ normal components in the declared frame."),
        ("phase", "ZYX in turns", "Supply the aligned phase for local differences."),
        (
            "embedding",
            "ZYX×channels, channels ≥1",
            "Use with winding cuts to test similarity across a candidate pair.",
        ),
        (
            "feather",
            "nonnegative ZYX",
            "Use with winding cuts to weight samples near tile boundaries.",
        ),
    ):
        RECIPE[f"{_prefix}.{_key}"] = (
            _ARRAY + ", " + _shape,
            _OPTIONAL if _key in ("embedding", "feather") else _REQUIRED,
            _use,
        )

RECIPE.update(
    {
        "ct_pitch": (
            "Object",
            _ABSENT,
            "Correct winding gradient magnitudes from local CT periodicity. Choose either ct_pitch or prob_peaks.",
        ),
        "ct_pitch.ct": (
            _FILE + ", rank-3 CT",
            _REQUIRED,
            "Use an NPY or Zarr volume with at least two samples per axis. This source does not enable rendering.",
        ),
        "ct_pitch.ct_grid": (
            "Object",
            "Prediction grid",
            "Supply both fields if pitch CT and predictions use different grids.",
        ),
        "ct_pitch.ct_grid.origin_xyz": (
            _XYZ,
            _REQUIRED,
            "Locate the first CT sample in the prediction frame.",
        ),
        "ct_pitch.ct_grid.spacing_xyz": (
            _GRID,
            _REQUIRED,
            "Use the spacing of the pitch CT.",
        ),
        "ct_pitch.min_pitch_um": (
            "Positive µm",
            "60",
            "Exclude peaks below the plausible sheet spacing.",
        ),
        "ct_pitch.max_pitch_um": (
            "µm above min_pitch_um",
            "400",
            "Exclude distant peaks that could span several sheets.",
        ),
        "ct_pitch.window_um": (
            "µm ≥ twice max_pitch_um",
            "1200",
            "Choose a CT profile long enough to compare repeated structures.",
        ),
        "prob_peaks": (
            "`true` or object",
            _ABSENT,
            "If the CT pitch estimate is unreliable, use peaks in winding probabilities. Omit to disable.",
        ),
        "prob_peaks.window_um": (
            "Positive µm",
            "1000",
            "Span several plausible sheets along the target normal.",
        ),
        "prob_peaks.sample_step_um": (
            "Nonnegative µm",
            "0",
            "Zero selects half the smallest observation spacing. Reduce the step to resolve narrow peaks.",
        ),
        "prob_peaks.min_height": (
            _RATIO,
            "0.20",
            "Raise this floor to exclude weak probability peaks.",
        ),
        "prob_peaks.min_peak_distance_um": (
            "Nonnegative µm",
            "48",
            "Separate adjacent peaks. Increase if one sheet produces duplicate peaks.",
        ),
    }
)

for _method in ("ct_pitch", "prob_peaks"):
    _ct = _method == "ct_pitch"
    for _key, _entry in {
        "probe_spacing_um": (
            "Positive µm",
            "192",
            "Reduce probe spacing to track local changes at a higher computation cost.",
        ),
        "min_prominence": (
            _RATIO,
            "0.20" if _ct else "0.10",
            "Require contrast above a trough. Raise to reject ambiguous peaks.",
        ),
        "min_coherence": (
            _RATIO,
            "0.85",
            "Require consistent normal directions along the probe.",
        ),
        "min_obs_fraction": (
            _RATIO,
            "0.15",
            "Require a minimum fraction of observed samples before you accept a probe.",
        ),
        "min_scale": (
            _RATIO,
            "0.60",
            "Reject smaller gradient scale factors. Move toward 1 to limit reductions.",
        ),
        "max_scale": (
            "Number ≥1",
            "1.80",
            "Reject larger gradient scale factors. Move toward 1 to limit increases.",
        ),
        "smooth_passes": (
            "Integer 0–64",
            "6" if _ct else "12",
            "Smooth the scale on the probe lattice. Set 0 to examine unsmoothed effects.",
        ),
        "prior_weight": (
            "Nonnegative number",
            "0.05" if _ct else "0",
            "Favor scale 1 at unmeasured probes. Zero removes this penalty.",
        ),
    }.items():
        RECIPE[f"{_method}.{_key}"] = _entry

RECIPE.update(
    {
        "fixed": (
            _ARRAY + ", ZYX",
            _OPTIONAL,
            "Use hard field anchors at known nodes and NaN elsewhere.",
        ),
        "initial": (
            _ARRAY + ", ZYX",
            _OPTIONAL,
            "Start a resident solve near a previous field. This is not a session checkpoint.",
        ),
        "pairs": (
            _ARRAY + ", integer N×2",
            _OPTIONAL,
            "Supply pairs of flat node indices that should have equal field values.",
        ),
        "pair_weight": (
            "Nonnegative number",
            "3",
            "Requires pairs. Raise to increase the penalty for unequal field values.",
        ),
        "reference": (
            _ARRAY + ", ZYX",
            _OPTIONAL,
            "Supply a soft prior field with reference_weight. Excludes resident Schwarz.",
        ),
        "reference_weight": (
            _ARRAY + ", nonnegative scalar or ZYX",
            "Required with reference",
            "Set the influence of the reference globally or per node.",
        ),
        "constraints": (
            "NPZ " + _FILE,
            _OPTIONAL,
            "Use explicit stencils instead of fibres. Supply nodes, coefficients, shape_zyx, weights, targets and groups. Add indptr_v1 for CSR. Excludes resident Schwarz.",
        ),
        "lower": (
            "NPZ " + _FILE,
            _OPTIONAL,
            "Use one-sided lower bounds with relations. Supply nodes, coefficients, weights and targets. Add indptr_v1 for CSR.",
        ),
        "fibres": (
            "Object",
            _OPTIONAL,
            "Choose one of afv, fibre_pairs or qual. Excludes explicit constraints and resident Schwarz.",
        ),
        "fibres.afv": (
            "AFV v1 " + _FILE,
            "Alternative fibre input",
            "Use registered curves to generate equality rows.",
        ),
        "fibres.geometry": (
            "JSON " + _FILE,
            "Embedded AFV frame",
            "Supply source, origin_xyz_um and spacing_xyz_um when the AFV geometry is absent.",
        ),
        "fibres.source": (
            "Source name",
            _OPTIONAL,
            "Make sure that the AFV source agrees with the expected identity.",
        ),
        "fibres.profile": (
            "`recipe-v1` or `afv-v1`",
            "`recipe-v1`",
            "Choose AFV weight 3 or 1 respectively. Explicit weight takes precedence.",
        ),
        "fibres.weight": (
            _POS,
            "AFV profile, Qual 3, fibre_pairs 250",
            "Set the scale of the generated fibre penalties. Compare residuals and crossings before you increase it.",
        ),
        "fibres.max_pairs": (
            "Positive integer",
            "AFV 1048576, fibre_pairs 67108864",
            "Limit generated rows. AFV permits at most 2^53 short and long pairs together. Pair streams also have a storage limit.",
        ),
        "fibres.lags_um": (
            "1–64 positive distances in µm",
            "Short AFV pairs only",
            "Add pairs along a curve over longer intervals after you verify continuity.",
        ),
        "fibres.long_weight": (
            _POS,
            "1",
            "Requires lags_um. Adjust the influence of long AFV pairs.",
        ),
        "fibres.winding": (
            "Object",
            _OPTIONAL,
            "Supply aligned cut data for AFV with prepared observations. Excludes fibres.winding_manifest.",
        ),
        "fibres.winding.probability": (
            _FILE + ", ZYX in [0, 1]",
            _REQUIRED,
            "Use the surface probability for the prepared grid.",
        ),
        "fibres.winding.phase": (
            _FILE + ", ZYX in turns",
            _REQUIRED,
            "Measure phase changes across the candidate pair.",
        ),
        "fibres.winding.embedding": (
            _FILE + ", ZYX×channels",
            _OPTIONAL,
            "Use embedding similarity as an additional cut test.",
        ),
        "fibres.winding.feather": (
            _FILE + ", nonnegative ZYX",
            _OPTIONAL,
            "Reduce influence at tile boundaries.",
        ),
        "fibres.winding_manifest": (
            _FILE,
            _OPTIONAL,
            "Use a winding manifest instead of fibres.winding for AFV cuts with prepared observations.",
        ),
        "fibres.winding_cuts": (
            _BOOL,
            "AFV with aligned predictions true, otherwise false",
            "Filter pairs that cross winding changes. Requires aligned winding inputs. Retained AFV cut data requires true.",
        ),
        "fibres.cut_phase_turns": (
            "Positive turns",
            "0.45",
            "Set the hard phase threshold with winding cuts. Smaller values remove more connections.",
        ),
        "fibres.cut_min_cosine": (
            "Number in [−1, 1]",
            "0.25",
            "Set only with winding cuts and embeddings. Reject dissimilar endpoints on candidate phase jumps.",
        ),
        "fibres.fibre_pairs": (
            "SPZPAIR1 " + _FILE,
            "Alternative fibre input",
            "Read an existing stream of weighted endpoint pairs.",
        ),
        "fibres.spacing_um": (
            _GRID,
            "Required with fibre_pairs",
            "Match the spacing in the fibre receipt.",
        ),
        "fibres.origin_um": (
            _XYZ,
            "[0, 0, 0]",
            "Locate sample zero of the fibre pair stream.",
        ),
        "fibres.min_weight": (
            "Number in [0, 1]",
            "0.2",
            "Discard pair records below the confidence threshold.",
        ),
        "fibres.lags": (
            "Nonempty list of integers 0–255",
            "All",
            "Select lag indices in the pair receipt, not physical distances.",
        ),
        "fibres.lag_scales": (
            "At most 256 positive scales",
            "1 per lag",
            "Weight stream pairs by lag index. Cover every selected index.",
        ),
        "fibres.soft_phase_turns": (
            "0 or positive turns below cut_phase_turns",
            "0",
            "Start gradual attenuation before a hard stream cut. Requires winding_cuts.",
        ),
        "fibres.path_cuts": (
            _BOOL,
            "false",
            "Integrate phase along pair chords to detect intermediate jumps. Requires stream winding cuts.",
        ),
        "fibres.require_support": (
            _BOOL,
            "true",
            "Unless you want unsupported constraints, keep the support check for stream pairs.",
        ),
        "fibres.qual": (
            _ARRAY + ", two channels in [0, 1]",
            "Alternative fibre input",
            "Use aligned Qual probabilities on the source grid.",
        ),
        "fibres.layout": (
            "`2ZYX` or `ZYX2`",
            "`2ZYX`",
            "Match the Qual channel axis to the stored array.",
        ),
        "fibres.downsample": (
            "Integer 2 or 4",
            "2",
            "Use 4 for coarser Qual processing. Determine whether thin traces remain.",
        ),
        "fibres.support": (
            _ARRAY + ", boolean ZYX",
            "Observation support",
            "Use an explicit mask to remove unsupported Qual samples.",
        ),
        "field": (
            _ARRAY + ", ZYX",
            "Alternative input",
            "Import a field to omit the solve. Omit solver and constraint settings.",
        ),
        "mask": (
            _ARRAY + ", binary ZYX",
            "All supported",
            "Use only with field. Mark unsupported nodes before extraction.",
        ),
        "mesh": (
            "Indexed OBJ " + _FILE,
            "Alternative input",
            "Skip the solve and surface extraction. Include UV coordinates to reuse a chart.",
        ),
        "tifxyz": (
            "TIFXYZ directory or descriptor",
            "Alternative input",
            "Resample an existing physical grid. Requires CT. Omit mesh, level and projection settings.",
        ),
        "merge": (
            "Object",
            "Alternative input",
            "Join field tiles without a new global solve. Check seams and residuals separately.",
        ),
        "merge.tiles": (
            "1–65536 tile objects",
            _REQUIRED,
            "List registered field tiles in a reproducible order.",
        ),
        "merge.tiles[].lo": (
            "Three nonnegative ZYX indices",
            _REQUIRED,
            "Locate the first tile sample on the global grid.",
        ),
        "merge.tiles[].field": (
            _ARRAY + ", ZYX",
            _REQUIRED,
            "Use raw field values at the shared sheet scale.",
        ),
        "merge.tiles[].mask": (
            _ARRAY + ", binary ZYX",
            _OPTIONAL,
            "Exclude unsupported nodes in this tile.",
        ),
        "merge.overlap": (
            "Integer 0–67108864 nodes",
            _REQUIRED,
            "Match the blending ramps to the shared extent.",
        ),
        "merge.join": (
            "`overlap`, `coarse`, `none`",
            "`overlap`",
            "Fit on shared samples, align to a coarse prior, or retain calibrated input levels respectively.",
        ),
        "merge.align_signs": (
            _BOOL,
            "true for overlap only",
            "Enable only with overlap to resolve orientation differences.",
        ),
        "merge.prior": (
            _ARRAY + ", ZYX",
            "Required for coarse",
            "Provide a common field for coarse alignment or overlap sign synchronization.",
        ),
        "merge.prior_grid": (
            "Object",
            "grid geometry",
            "Supply with prior if its dimensions differ. Omit if there is no prior.",
        ),
        "merge.prior_grid.origin_xyz": (
            _XYZ,
            "[0, 0, 0] inside prior_grid",
            "Locate the first prior node.",
        ),
        "merge.prior_grid.spacing_xyz": (
            _GRID,
            "[1, 1, 1] inside prior_grid",
            "Supply the true coarse step for interpolation.",
        ),
        "merge.phase_weights": (
            _ARRAY + ", global ZYX in [0, 1]",
            _OPTIONAL,
            "Use reliable samples for circular phase calibration and interior level estimates.",
        ),
        "merge.coarse_sigma_mm": (
            "Nonnegative mm",
            "0.5",
            "Set smoothing for the coarse join only. This distance uses millimetres.",
        ),
    }
)

RECIPE.update(
    {
        "solver": (
            "Object",
            "Resident CPU PCG",
            "Configure a solve only. Omit for an imported field, merge, mesh or TIFXYZ.",
        ),
        "solver.profile": (
            "`native-v1` or `python-v1`",
            "`native-v1`",
            "Select resident defaults before overrides. Use python-v1 to reproduce Python defaults. Sessions reject this key.",
        ),
        "solver.method": INLINE["method"],
        "solver.mode": INLINE["mode"],
        "solver.device": INLINE["device"],
        "solver.dtype": INLINE["dtype"],
        "solver.preconditioner": (
            INLINE["preconditioner"][0],
            "Jacobi except AMG for python-v1 Schwarz",
            INLINE["preconditioner"][2],
        ),
        "solver.rtol": (
            INLINE["rtol"][0],
            "1e-8 native, 1e-5 Python or 1e-6 Python Schwarz, 1e-12 session",
            "Set a relative residual target. A session accepts only 1e-12. Check achieved error independently.",
        ),
        "solver.maxiter": (
            "Integer 0–1000000",
            "4000 except 50 for python-v1 Schwarz",
            "Limit solver updates or each inner relations solve. An explicit --iterations value overrides the session target.",
        ),
        "solver.workers": INLINE["workers"],
        "solver.block_size": INLINE["block-size"],
        "solver.spill_rows": (
            _BOOL,
            "false",
            "Use paged rows and vectors for a large Jacobi session. Observation preparation still needs memory.",
        ),
        "solver.reserve_bytes": INLINE["reserve-bytes"],
        "solver.field_atol": (
            _POS,
            _ABSENT,
            "Request a field error certificate in resident CPU FP64. Set a tolerance appropriate to the field units. Explicit zero is invalid.",
        ),
        "solver.robust_delta": (
            _POS,
            "Quadratic loss",
            "Use relations to limit the effect of outlying stencil residuals with a Huber transition. Omit for quadratic observations.",
        ),
        "solver.outer_iterations": (
            "Integer 1–1000000",
            "20",
            "Limit outer relations updates. Increase only after you examine inner convergence.",
        ),
        "solver.chunk": INLINE["chunk"],
        "solver.halo": INLINE["halo"],
        "solver.local_rtol": (
            _POS,
            "1e-3 native, 1e-8 Python",
            "Control the local Schwarz residual. A smaller value requires more accurate tile solves.",
        ),
        "solver.local_maxiter": (
            _COUNT,
            "4000",
            "Limit each local Schwarz solve. Determine whether local updates stop too early.",
        ),
        "solver.coarse_factor": (
            INLINE["coarse-factor"][0],
            "0 except 8 for python-v1 Schwarz",
            INLINE["coarse-factor"][2],
        ),
        "solver.coarse_kind": (
            "`trilinear` or `aggregation`",
            "`trilinear`",
            "Select interpolated coarse corrections or aggregate groups for resident Schwarz. Enable a coarse factor first.",
        ),
        "solver.direct_coarse_limit": (
            _COUNT,
            "200000",
            "Limit the coarse system size for direct factorization in resident Schwarz. Lower the limit to reduce factor storage.",
        ),
        "solver.restricted": (
            _BOOL,
            "false",
            "Set true for Schwarz updates at owned nodes only instead of the full overlap.",
        ),
        "solver.reuse_local": (
            _BOOL,
            "true",
            "Retain local Schwarz setups to avoid repeated work. Disable to reduce retained memory.",
        ),
        "surface": (
            "Object",
            "No surface on a field route",
            "Select a field level or customize the processing of an imported surface.",
        ),
        "surface.level": (
            "Raw field value or integer turn index with magnitude below 2^52",
            "Required for a field surface",
            "Choose a crossing inside supported data. With turn, supply an integer index before phase and side corrections. Omit for mesh or TIFXYZ.",
        ),
        "surface.extractor": (
            "`tetra` or `surface-nets`",
            "`tetra`",
            "Use tetrahedra for bounded slabs or Surface Nets for a smooth guide. Sheet locking selects Surface Nets even if tetra is set.",
        ),
        "surface.unmasked_guide": (
            _BOOL,
            "false",
            "Set true only with explicit surface-nets to bridge gaps. This mode ignores mask exclusions from both jump and orientation guards. The excised_nodes count can include retained nodes. Treat unsupported regions as estimates.",
        ),
        "surface.slab_cells": (
            "Integer 1–(Z−1)",
            "No slabs",
            "Limit tetrahedral extraction memory along Z. Use standalone field, mask and target arrays. Surface Nets still loads the field.",
        ),
        "surface.jump_guard_turns": (
            "Positive turns",
            _ABSENT,
            "Mask cells with excessive field variation. Compare coverage with the guard on and off.",
        ),
        "surface.min_target_cosine": (
            "Number in [−1, 1]",
            _ABSENT,
            "Mask cells where the field gradient disagrees with the target. Larger values demand closer alignment.",
        ),
        "surface.target": (
            _ARRAY + ", ZYX×3",
            "Prepared target on a solve",
            "Use only with min_target_cosine. Supply for imported or merged fields when this check is active.",
        ),
        "surface.max_sheet_fraction": (
            _RATIO,
            _ABSENT,
            "Clear pixels whose sampling offsets exceed this fraction of local sheet spacing. Use with a field and CT.",
        ),
        "surface.pitch_um": (
            "Positive µm per pixel",
            "Smallest CT or source spacing",
            "Use for a regular chart. Omit with explicit dimensions, spiral or TIFXYZ. Fibre-SLIM uses pitch instead of width and height.",
        ),
        "surface.width": (
            "Integer ≥2 pixels",
            "Derived",
            "Set with height instead of pitch for a regular UV raster. Keep the product at or below 22369621 pixels.",
        ),
        "surface.height": (
            "Integer ≥2 pixels",
            "Derived",
            "Set with width to control raster size. Inspect distortion if the aspect ratio changes.",
        ),
        "surface.offsets_um": (
            "1–1024 signed distances in µm",
            "[0]",
            "Requires CT. List offsets along the normal in output order. Include zero for the center layer.",
        ),
        "surface.flattening": (
            "`lscm`, `slim`, `cuda-slim`, `fibre-slim`, `existing`, `spiral`",
            "spiral with spiral object, otherwise lscm",
            "Use LSCM for an initial chart, SLIM for refinement or fibre-SLIM for frame alignment. Select existing for OBJ UVs or spiral for cylindrical sampling. Omit with TIFXYZ.",
        ),
        "surface.seed": (
            "`lscm`, `existing`, `mvc`, `tutte`, `pca`, `arap`",
            "`lscm`",
            "Only for slim or cuda-slim. Reuse valid OBJ UVs with existing. Try a disk seed if LSCM fails. Compare overlap and stretch.",
        ),
        "surface.iterations": (
            "Integer 1–10000",
            "200",
            "Limit slim or cuda-slim refinement. Examine convergence before you increase the budget.",
        ),
        "surface.rtol": (
            "Number in [0, 1)",
            "1e-6",
            "Control the relative stopping test for slim or cuda-slim. Zero selects a fixed budget for this test.",
        ),
        "surface.cudss": (
            _DIGEST,
            _OPTIONAL,
            "Pin WF_SLIM_LIBRARY for cuda-slim or fibre-slim. For cuda-slim supply this or surface_cuda. cuDSS takes priority for cuda-slim refinement.",
        ),
        "surface.surface_cuda": (
            _DIGEST,
            _OPTIONAL,
            "Pin WF_SURFACE_CUDA_LIBRARY for supported GPU operations. This can also change the backend of slim. Both plugin variables require canonical absolute paths.",
        ),
        "surface.surface_precision": (
            "`auto`, `fp64`, `mixed`",
            "`auto`",
            "Choose the GPU surface solver precision. Compare mixed results against FP64 before you rely on them.",
        ),
        "surface.tiff_compression_level": (
            "Integer 1–9",
            "6",
            "Set the zlib deflate compression level for TIFXYZ output. Lower values write faster with larger files.",
        ),
        "surface.turn": (
            "Object",
            _ABSENT,
            "Extract a calibrated open turn instead of a raw isovalue.",
        ),
        "surface.turn.umbilicus": (
            _AXIS,
            _REQUIRED,
            "Supply an axis that covers the field heights.",
        ),
        "surface.turn.h": (
            "Integer −1 or 1",
            _REQUIRED,
            "Use the measured winding sense. Check progression around the axis.",
        ),
        "surface.turn.phase": (
            "Number in [0, 1) turns",
            "0.5",
            "Add a calibrated phase to the integer turn index. Make sure that the sum preserves the increment.",
        ),
        "surface.turn.surface_side": (
            "`mid`, `recto`, `verso`",
            "`mid`",
            "Use mid without side calibration. Recto subtracts half the signed offset. Verso adds half.",
        ),
        "surface.turn.hv_offset_sheets": (
            "Number in (−1, 1) sheets",
            "Required for recto or verso",
            "Use measured signed separation between the two sides.",
        ),
        "surface.spiral": (
            "Object",
            _ABSENT,
            "Required exactly for spiral projection. Omit regular chart dimensions.",
        ),
        "surface.spiral.umbilicus": (
            _AXIS,
            _REQUIRED,
            "Cover the full Z interval from row zero through the last row.",
        ),
        "surface.spiral.columns": (
            "Integer 3–65536",
            _REQUIRED,
            "Set angular resolution around the axis. Keep rows times columns at or below 16777216.",
        ),
        "surface.spiral.rows": (
            "Integer 2–65536",
            _REQUIRED,
            "Choose enough heights to span the intended cylindrical band.",
        ),
        "surface.spiral.z_start": (
            "Signed µm",
            _REQUIRED,
            "Set the physical height at row zero.",
        ),
        "surface.spiral.z_step": (
            "Positive µm",
            _REQUIRED,
            "Choose the distance between adjacent rows. Keep the final height within the axis.",
        ),
        "surface.spiral.seam_radians": (
            "Signed radians",
            "0",
            "Place the seam away from the region of interest. Measure from +X toward +Y.",
        ),
        "surface.spiral.min_radius": (
            "Nonnegative µm",
            "0",
            "Exclude intersections nearer to the axis.",
        ),
        "surface.spiral.max_radius": (
            "µm above min_radius",
            "No upper bound",
            "Exclude distant surfaces outside the radial band.",
        ),
        "surface.spiral.min_area_mm2": (
            "Nonnegative mm²",
            "0",
            "Remove small components before projection. Preserve narrow pieces when needed.",
        ),
        "surface.spiral.smoothing_um": (
            "Nonnegative µm",
            "1000",
            "Reduce axis noise. Make sure that smoothing preserves real curvature.",
        ),
        "surface.recover_cut": (
            "Object",
            _ABSENT,
            "Use with both turn and spiral for compatible seam geometry. Select at least one flank.",
        ),
        "surface.recover_cut.head": (
            _BOOL,
            "false",
            "Attempt to fill the head flank from the adjacent turn.",
        ),
        "surface.recover_cut.tail": (
            _BOOL,
            "false",
            "Attempt to fill the tail flank from the adjacent turn.",
        ),
        "surface.recover_cut.tolerance_um": (
            "Positive µm",
            _REQUIRED,
            "Set the physical matching tolerance. Examine the seam before you accept recovered samples.",
        ),
        "surface.sheet_lock": (
            "Boolean or object",
            "false",
            "Select Surface Nets. Use the CT to refine a field surface. Without a CT the mesh gets no CT shifts.",
        ),
        "surface.sheet_lock.enabled": (
            _BOOL,
            "true inside object",
            "Set false to compare the same settings with the lock off.",
        ),
        "surface.sheet_lock.max_shift_sheets": (
            "Positive sheets",
            "0.35",
            "Limit normal motion relative to local sheet spacing.",
        ),
        "surface.sheet_lock.max_shift_um": (
            "Positive µm",
            "120",
            "Limit mesh motion in physical units even where spacing is large.",
        ),
        "surface.sheet_lock.ct_sigma_um": (
            "Positive µm",
            "14",
            "Match the CT peak filter width to observed sheet thickness.",
        ),
        "surface.sheet_lock.smoothness": (
            "Number",
            "4",
            "Prefer nonnegative weights. Increase for smoother displacement across the mesh.",
        ),
        "surface.sheet_lock.huber_um": (
            "Positive µm",
            "15",
            "Set the transition for robust smoothing of shift differences.",
        ),
        "surface.sheet_lock.surface_side": (
            "`mid`, `recto`, `verso`",
            "`mid`",
            "Keep mid without side evidence. This recipe passes CT evidence only to mesh locking.",
        ),
        "surface.sheet_lock.side_offset_um": (
            "Signed µm",
            "0",
            "Add a calibrated normal offset instead of assuming a side separation.",
        ),
        "surface.sheet_lock.pixel_lock": (
            _BOOL,
            "true",
            "Use with CT and fibre-slim to refine covered raster pixels after mesh locking.",
        ),
        "surface.sheet_lock.pixel_max_shift_um": (
            "Positive µm",
            "25",
            "Limit the extra shift at each pixel.",
        ),
        "surface.sheet_lock.pixel_smoothness": (
            "Number",
            "2",
            "Use a nonnegative smoothing weight to suppress isolated pixel shifts.",
        ),
        "surface.sheet_lock.pixel_iterations": (
            _COUNT,
            "24",
            "Limit smoothing sweeps. CPU refinement runs at least one. Use pixel_lock false to disable.",
        ),
        "surface.sheet_lock.pixel_max_stretch": (
            "0 or number in [1.05, 10]",
            "1.45",
            "Limit stretch relative to the output pitch. Zero disables the pixel guard.",
        ),
        "surface.sheet_lock.anti_fold_min_cos": (
            "Number in [0, 0.99]",
            "0.35",
            "Limit face rotation during displacement. Zero disables the guard.",
        ),
        "surface.sheet_lock.mesh_max_stretch": (
            "0 or number in [1.05, 10]",
            "1.45",
            "Limit stretch relative to the input mesh. Zero disables the mesh guard.",
        ),
        "surface.fibre_align": (
            "Object",
            "Fibre-SLIM defaults",
            "Use only with fibre-slim. This workflow passes mesh normals and optional axis data, without explicit fibre tracks.",
        ),
        "surface.fibre_align.align_weight": (
            "Nonnegative number",
            "0.25",
            "Balance local frame alignment against distortion.",
        ),
        "surface.fibre_align.iterations": (
            _COUNT,
            "80",
            "Budget local and global updates per connected component.",
        ),
        "surface.fibre_align.rtol": (
            "Number in [0, 1)",
            "1e-6",
            "Set the relative energy decrease threshold.",
        ),
        "surface.fibre_align.umbilicus": (
            "List of XYZ triples in µm",
            "Axis from turn (if present)",
            "Supply the axis to orient the positive V direction.",
        ),
        "surface.fibre_align.frame_smooth_passes": (
            _COUNT,
            "6",
            "Smooth local frame orientations before you flatten the mesh.",
        ),
        "surface.fibre_align.max_p95_stretch": (
            _POS,
            _ABSENT,
            "Reject a chart if its 95th percentile stretch exceeds this bound.",
        ),
        "surface.fibre_align.solver": (
            "`auto`, `direct`, `amg`",
            "`auto`",
            "Start with auto. Compare direct factorization with AMG for memory and convergence.",
        ),
    }
)

# Source descriptors are alternatives to path strings. Keep the specific
# receipt requirements distinct from the generic optional checksum.
for _path, (_kind, _, _) in tuple(RECIPE.items()):
    if (
        _ARRAY not in _kind
        and _FILE not in _kind
        and _path not in {"prediction_receipt", "tifxyz"}
    ):
        continue
    _pin = _path == "prediction_receipt"
    RECIPE[_path + ".path"] = (
        "Nonempty path",
        "Required in descriptor",
        "Resolve relative paths from the recipe directory. Keep the input unchanged.",
    )
    RECIPE[_path + ".sha256"] = (
        _DIGEST,
        _REQUIRED if _pin else _OPTIONAL,
        "Pin the full artifact. Receipt-bound prediction maps also require a digest.",
    )
    if _ARRAY in _kind:
        RECIPE[_path + ".key"] = (
            "NPZ member name without .npy",
            _OPTIONAL,
            "Read one archived array. Omit for a crop or a standalone slab input.",
        )
        RECIPE[_path + ".lo"] = (
            "Nonnegative indices in storage order",
            "Required with hi",
            "Start an NPY or Zarr crop here, inclusive. Adjust the physical origin separately.",
        )
        RECIPE[_path + ".hi"] = (
            "Indices above lo on each axis",
            "Required with lo",
            "Stop before these indices. Supply one interval per axis. Omit key.",
        )
