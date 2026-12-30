"""Operator decisions for the standalone workflow, keyed by full command name."""

# A number identifies the primary teaching stage. It is not a legal --until value.
STAGES = {
    1: "calibration",
    2: "predictions",
    3: "preparation",
    4: "field",
    5: "extraction",
    6: "flattening",
    7: "rendering",
    8: "verification",
    9: "review",
}
USE: dict[str, tuple[int, str]] = {
    "resources inspect": (
        1,
        "Read the visible CPU and GPU resources before you select devices.",
    ),
    "multi-turn": (
        5,
        "Extract and compare consecutive turns when one raw level cannot identify the full sheet.",
    ),
    "doctor": (
        1,
        "Record the engine identity before you compare results from different installations.",
    ),
    "demo": (
        1,
        "Examine the local executable with synthetic data before you supply a scan.",
    ),
    "inspect": (
        1,
        "Read the source dimensions before you choose crop bounds. Verify the axis order separately.",
    ),
    "hash": (
        1,
        "Pin an input before reuse. Compare the digest with an independent trusted record.",
    ),
    "fetch-zarr": (
        1,
        "Stage only the chunks in a pinned manifest when the full volume cannot fit locally.",
    ),
    "micrometre-mesh": (
        1,
        "Convert a mesh and its reference geometry together before you compare positions in micrometres.",
    ),
    "mesh-ct-chunks": (
        1,
        "Estimate the CT chunks touched by triangle bounds before you request data.",
    ),
    "plan": (
        1,
        "Examine the selected recipe stages before you allocate a workspace. Omitted stages cannot be stop targets.",
    ),
    "scroll plan": (
        1,
        "Examine a scroll plan before you solve tiles. A volume recipe for scroll run uses a different reader.",
    ),
    "reconstruct": (
        1,
        "Start from CT with command-line controls. If the surface level is unknown, stop at the field first.",
    ),
    "benchmark": (
        1,
        "Compare throughput on the same hardware and workload. Check numerical accuracy separately.",
    ),
    "infer": (
        2,
        "Use one provider invocation for an input that fits in memory. Retain its frozen recipe.",
    ),
    "infer-tiles": (
        2,
        "Select tiled inference for a larger region or fibre maps. Check support where windows overlap.",
    ),
    "fibres": (
        2,
        "Trace fibre observations from a compatible checkpoint. Check both families before you build constraints.",
    ),
    "winding": (
        2,
        "Produce winding observations in windows when a single model invocation cannot cover the volume.",
    ),
    "materialize-predictions": (
        2,
        "Assemble supported tiles when the next reader needs dense maps. Preserve the V,H channel order.",
    ),
    "prepare": (
        3,
        "Examine the observations and their frame before you commit resources to the field solve.",
    ),
    "prepared build": (
        3,
        "Supply target observations to build a session through the field stage. Use a recipe file.",
    ),
    "scroll prepare": (
        3,
        "Build a disk-backed observation grid. Retain the complete directory and its solve recipe together.",
    ),
    "split-afv": (
        3,
        "Separate AFV data for downstream processing. Examine the input frame before you use a subset.",
    ),
    "tifxyz-guide": (
        3,
        "Use registered TIFXYZ geometry as a guide. Exclude pixels without valid coordinates.",
    ),
    "run": (
        4,
        "Execute the route selected by one recipe. Use a new directory. For a partial run, select a stop stage.",
    ),
    "field": (
        4,
        "Stop before extraction to check residuals, field range and support at a candidate level.",
    ),
    "resume": (
        4,
        "Continue a committed workspace with the same inputs. Use a new run after a change to the model.",
    ),
    "prepared resume": (
        4,
        "Continue the prepared session from its committed cursor. Preserve the input digests.",
    ),
    "wfrows": (
        4,
        "Select the standalone row solver for an assembled WFROWS1 problem. Put solver options before the action.",
    ),
    "scroll run": (
        4,
        "Start with a volume recipe for a disk-backed workflow. Reuse the same destination only for a compatible continuation.",
    ),
    "scroll solve": (
        4,
        "Continue global sweeps from a prepared solve recipe. Examine the global residual before you extract a surface.",
    ),
    "scroll tiles": (
        4,
        "Use a tile recipe for separate local fields. Check interfaces before you accept the merged field.",
    ),
    "scroll merge": (
        4,
        "Join completed overlapping tile fields with a merge recipe. Retain the tile masks.",
    ),
    "scroll whole-solve": (
        4,
        "Pack compact SPZOBS1 slabs and solve the whole scroll with the optional CUDA 2-level Schwarz solver.",
    ),
    "scroll whole-extract": (
        5,
        "Extract multiple sheet levels from a Phase A whole-scroll receipt and run optional numerical audits.",
    ),
    "recover-field": (
        4,
        "Recover a field from the documented checkpoint format when a normal resume cannot supply the product.",
    ),
    "solve-arrival": (
        4,
        "Compute arrival times from seeds when the task requires propagation costs instead of a winding level.",
    ),
    "calibrate-spiral": (
        4,
        "Estimate turn calibration from a field and an axis. Examine the proposed step and phase before you apply them.",
    ),
    "correct-field": (
        4,
        "Use a separate correction product for a measured field discrepancy. Compare the original and corrected fields.",
    ),
    "field-topology": (
        4,
        "If a level splits or joins unexpectedly, examine its topology. Inspect low-support regions first.",
    ),
    "build-ranges": (4, "Index supported chunk extrema for repeated field queries."),
    "query-ranges": (
        4,
        "Read an existing index for a crop. A range that contains the level does not guarantee a connected sheet.",
    ),
    "mesh": (
        5,
        "Inspect connectivity at one level before you choose a chart or sample the scan.",
    ),
    "prepared mesh": (
        5,
        "Extract geometry on the prepared route. Examine the field units before you select a level.",
    ),
    "extract-sheet": (
        5,
        "Use a dedicated sheet recipe for sheet locking or fibre alignment. Check geometric coverage and layer masks separately.",
    ),
    "sheets": (
        5,
        "Use one shared field for several levels. Examine the spacing and order before you stitch turns.",
    ),
    "export-sheets": (
        5,
        "Run to render with CT or to flatten without CT. For multiple levels in a shared field, use sheets.",
    ),
    "prepared surfaces": (
        5,
        "Stop at flatten without CT or at render with CT. Choose prepared mesh for geometry alone.",
    ),
    "mesh-store": (
        5,
        "Join keyed tiles for repeated triangle access. Verify the published store before export.",
    ),
    "stream-triangles": (
        5,
        "To limit memory use, read ordered batches of triangles.",
    ),
    "extract-range": (
        5,
        "For part of a spiral, sample a bounded W interval.",
    ),
    "join-ranges": (
        5,
        "Combine compatible W intervals. Check continuity at each join.",
    ),
    "cut-range": (
        5,
        "Divide an existing range into smaller overlapping products for local work.",
    ),
    "export-spiral-crossings": (
        5,
        "Inspect crossings of spiral levels before you select a surface chart.",
    ),
    "cut-handles": (
        5,
        "Remove handles that prevent a disk chart. Examine the collar and retained surface before you flatten the mesh.",
    ),
    "decimate-obj": (
        5,
        "Reduce an untextured mesh for inspection. Compare boundaries with the full mesh before reuse.",
    ),
    "flatten": (
        6,
        "Create a flat grid that retains the physical map. Check orientation before you render.",
    ),
    "prepare-chart": (
        6,
        "Prepare a disk when the original component cannot support one open chart.",
    ),
    "split-charts": (
        6,
        "Partition a surface when one chart produces overlap or excessive stretch.",
    ),
    "recover-chart": (
        6,
        "Recover a saved chart checkpoint before you repeat a long parameterization.",
    ),
    "assemble-patches": (
        6,
        "Register adjacent charts with seam evidence. Inspect mismatches before you accept the welded coordinates.",
    ),
    "save-cuts": (
        6,
        "If you know the owner of each face, save the cuts. Retain the matching mesh revision.",
    ),
    "splice-turns": (
        6,
        "Join adjacent turns after you verify their shared boundary and orientation.",
    ),
    "export-uvw": (6, "Store the coordinate mapping for subsequent UVW queries."),
    "query-uvw": (
        6,
        "Find coordinates in an existing UVW product. Reject queries outside valid support.",
    ),
    "render": (
        7,
        "Sample registered CT at the requested normal offsets. Check depth order and each validity mask.",
    ),
    "prepared render": (
        7,
        "Render a prepared surface with registered CT. Keep the chart and scan in the same physical frame.",
    ),
    "recover-tiles": (
        7,
        "Continue a compatible tile export when published tiles remain available.",
    ),
    "build-pyramid": (
        7,
        "Build lower resolutions of a rendered component for interactive inspection.",
    ),
    "orient-grid": (
        7,
        "Change display orientation with its column ranges. Keep the original physical reference.",
    ),
    "export-lasagna": (
        7,
        "Choose the Lasagna interchange format for a compatible downstream reader.",
    ),
    "export-afv": (
        7,
        "If the other tool expects AFV, choose AFV interchange.",
    ),
    "verify": (
        8,
        "Check saved workflow evidence before reuse. A paused verification needs a continuation decision.",
    ),
    "prepared verify": (
        8,
        "Examine the prepared workspace before you export a field. Inspect any incomplete cursor.",
    ),
    "scroll verify": (
        8,
        "With a solve recipe, check global sweeps. Without it, check the merged product against tolerance.",
    ),
    "verify-tifxyz": (
        8,
        "Check exported TIFXYZ files before transfer. File integrity cannot establish physical sheet identity.",
    ),
    "audit-surface": (
        8,
        "Measure the distance from the requested field level. Review support and distortion independently.",
    ),
    "spiral-quality": (
        8,
        "Check winding quality across a spiral before you compare turns. Investigate discontinuities against CT.",
    ),
    "consensus": (
        8,
        "Evaluate sparse residuals and energy at a supplied field. Use a solver to update the field.",
    ),
    "classify-predicates": (
        8,
        "Check geometric predicates on the CPU. Retain unresolved cases for review.",
    ),
    "split-fibres": (
        8,
        "Separate fibre evidence for evaluation. Keep evaluation data out of the fit.",
    ),
    "split-geometry": (
        8,
        "Separate geometry for evaluation to keep the reference out of the fit.",
    ),
    "status": (
        8,
        "Read the current workflow state before you choose resume or verify.",
    ),
    "monitor": (8, "Watch a running job. Select one snapshot for a polling client."),
    "report": (
        8,
        "Read a summary after a run or pause. Use logs for individual events.",
    ),
    "logs": (
        8,
        "Isolate an attempt, stage or component to diagnose a stalled job.",
    ),
    "choose-human-seed": (
        9,
        "Select an interior seed for review. Retain its exclusion mask with the selection.",
    ),
    "scroll site": (
        9,
        "Prepare rendered levels for local visual review. Keep scan products private.",
    ),
    "worker": (
        1,
        "Choose a single assignment for a controlled job or a private queue for repeated dispatch.",
    ),
    "remote list": (
        1,
        "Discover tools and argument schemas available to the configured Studio identity.",
    ),
    "remote call": (
        1,
        "Use a tool returned by remote list. Check permissions and the effect of the request before submission.",
    ),
}
