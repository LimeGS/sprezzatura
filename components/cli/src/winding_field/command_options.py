"""Argparse surface for the root command registry."""

import argparse
from . import __version__
from .flattening.selection import EXPORT_METHODS, SCOPES, SOLVERS
from .run_options import add_run_options
from .spiral_workflow import EXTRACTION_WORKERS, FIBRE_FAMILY, SpiralScan


def parse_command(argv, tools):
    parser = argparse.ArgumentParser(prog="winding-field")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "prepared", help="build/resume prepared fields, mesh and render (prepared --help)"
    )
    for command, (_, help_text) in tools.items():
        sub.add_parser(command, help=help_text)
    info = sub.add_parser("inspect", help="inspect exact original CT geometry")
    info.add_argument("source", help="CT Zarr path or URL")
    info.add_argument(
        "--voxel-um",
        type=float,
        help="micrometre scale for CT geometry lacking units; not field/output spacing",
    )
    info.add_argument(
        "--level",
        type=int,
        default=0,
        help="CT Zarr pyramid level (default: 0); not a winding W value",
    )
    for command in ("run", "plan"):
        p = sub.add_parser(
            command,
            help="run the whole pipeline"
            if command == "run"
            else "inspect source and space estimates",
            description="Start a new CT run and build the selected field/surface products. Use a fresh output directory; continue existing work with resume."
            if command == "run"
            else "Estimate source geometry and disk use without creating the output or running model inference. Use the same options with run after checking the plan.",
        )
        add_run_options(p)
    for command in (
        "resume",
        "status",
        "prepare",
        "fibres",
        "field",
        "mesh",
        "flatten",
        "assemble",
        "render",
    ):
        p = sub.add_parser(
            command,
            help="continue or inspect an existing run",
            description="Resume an existing run with its saved inputs, settings and runtime. Remove RUN/STOP first; published levels are unchanged."
            if command == "resume"
            else None,
        )
        p.add_argument("run", help="existing run directory containing RUN.json")
        if command != "status":
            p.add_argument(
                "--offline",
                action="store_true",
                help="disable network for this continuation without changing saved identities",
            )
        if command == "resume":
            p.add_argument(
                "--device",
                help="PyTorch device for the stages still to run, such as cuda:0; only before "
                "the field starts (a run prepared on a CPU host, solved on a GPU host)",
            )
            p.add_argument(
                "--set",
                action="append",
                default=[],
                metavar="KEY=VALUE",
                help="change an execution setting (memory, caches, CPU workers, disk reserve) "
                "for the rest of the run; recorded in RUN.json execution_changes. Settings "
                "that define the numerical problem are refused (see winding_field/execution.py)",
            )
            p.add_argument(
                "--field-sweeps",
                type=int,
                help="absolute total sweep budget: continue a field (also a finished ordinary one) from its checkpoint; retries do not add sweeps",
            )
            p.add_argument(
                "--extra-surface-seconds",
                type=float,
                default=0.0,
                help="explicit extra native budget; original elapsed/target retained",
            )
    p = sub.add_parser(
        "tifxyz",
        help="experimental direct export of an existing field; Linux runtime",
        description="Export XYZ directly from a saved field in an admitted Linux worker. This experimental route does not sample CT; it is separate from mesh-derived TIFFs. Supply typed request flags or optional --config.",
    )
    p.add_argument("field_run", help="existing run directory containing the field")
    p.add_argument("--output", required=True, help="direct-field TIFXYZ export directory")
    p.add_argument(
        "--config",
        help="optional direct-field export request JSON; explicit request flags override",
    )
    p.add_argument(
        "--resume", action="store_true", help="continue the saved export request in --output"
    )
    from .export_settings import tifxyz_arguments

    tifxyz_arguments(p)
    p = sub.add_parser(
        "verify-tifxyz",
        help="read-only verification in an admitted Linux worker",
        description="Verify a direct-field READY or PARTIAL publication in an admitted Linux worker. Rechecks geometry, coverage and file integrity; does not modify the export or establish physical sheet correctness.",
    )
    p.add_argument(
        "output", help="direct-field export directory, not a native/original/UVW TIFF directory"
    )
    p = sub.add_parser("extract-range", help="extract a calibrated continuous W range")
    p.add_argument("--config", help="optional immutable field/geometry/umbilicus recipe JSON")
    from .cli_settings import correction_arguments, field_arguments
    from .export_settings import flattening_arguments, auto_float, auto_or_float

    field_arguments(p)
    group = p.add_argument_group("range overrides", argument_default=argparse.SUPPRESS)
    group.add_argument(
        "--umbilicus-point", nargs=3, type=float, action="append", help="WORLD XYZ in increasing Z"
    )
    group.add_argument("--handedness", type=int, choices=(-1, 1))
    group.add_argument("--w-ref", type=float)
    group.add_argument("--theta-ref", type=float)
    group.add_argument("--samples-per-w", type=int)
    group.add_argument("--max-edge-world", type=auto_float)
    group.add_argument(
        "--ray-support",
        choices=("all", "root"),
        help="all (default): any unsupported cell on the ray rejects the node; "
        "root: unsupported cells are skipped, for a scroll mask",
    )
    group.add_argument(
        "--calibrated-sheet-step",
        type=float,
        help="recipe key sheet_step: raw field units per sheet used for the range target "
        "when the source embeds an uncalibrated value; geometry (--sheet-step) must still "
        "equal the embedded one. Part of the range identity",
    )
    p.add_argument(
        "--cache-bytes",
        type=int,
        help="source-plane cache in bytes, 0..1073741824 (default: one plane, "
        "ny*nx*9+512, or 32 MiB if that is larger; 32 MiB when one plane exceeds the "
        "limit). Never changes results",
    )
    p.add_argument(
        "--w-range",
        nargs=2,
        required=True,
        metavar=("A", "B"),
        help="exact decimal bounds on the global W lattice",
    )
    p.add_argument("--output", required=True)
    p.add_argument("--resume", action="store_true")
    correction_arguments(p)
    p = sub.add_parser(
        "export-spiral-crossings",
        help="relative-winding ray crossings for villa's spiral fit (winding_model mode)",
        description="Write a winding_inference_crossings v1 store from a saved field: straight "
        "rays along the field gradient, one crossing where W = value / sheet_step passes each "
        "integer, cut where support ends, W retreats or the crossing gap departs from the "
        "ray's median. fit_spiral.py reads it as the input manifest's winding_inference. "
        "Coordinates are spiral fit-volume voxels, ZYX. See docs/SPIRAL-CROSSINGS.md.",
    )
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--run", help="completed field run (reads FIELD.json and its checkpoint)")
    inputs.add_argument("--field-config", help="field path/hash and geometry JSON")
    field_arguments(p)
    p.add_argument(
        "--fit-voxel-um",
        type=float,
        required=True,
        help="voxel size of the spiral fit volume in micrometres (PHercParis4: 9.6)",
    )
    p.add_argument(
        "--fit-origin-um",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="micrometre XYZ of fit voxel (0, 0, 0); default 0 0 0",
    )
    p.add_argument("--seed-spacing", type=float, help="seed lattice in fit voxels (default 60)")
    p.add_argument("--max-ray-um", type=float, help="full ray length in micrometres (4000)")
    p.add_argument("--max-crossings", type=int, help="crossings kept per ray (32)")
    p.add_argument("--min-crossings", type=int, help="drop shorter rays (3)")
    p.add_argument("--edge-trim", type=int, help="crossings dropped at each ray end (2)")
    p.add_argument("--gap-tolerance", type=float, help="allowed |gap / median gap - 1| (0.25)")
    p.add_argument("--retreat-tolerance", type=float, help="allowed W decrease along a ray (0.05)")
    p.add_argument(
        "--step-um",
        type=float,
        help="ray sample step in micrometres (default half a field node; finer for coarse fields)",
    )
    p.add_argument(
        "--subnode-seeds",
        action="store_true",
        default=None,
        help="seed lattice at fractional nodes, so --seed-spacing can be finer than the field",
    )
    p.add_argument(
        "--min-gap-um",
        type=float,
        help="drop rays whose median crossing gap is below this, micrometres (off)",
    )
    p.add_argument(
        "--edge-margin", type=int, help="seed must be this many nodes inside support (2)"
    )
    p.add_argument("--block-nodes", type=int, help="seed block edge in field nodes (48)")
    p.add_argument(
        "--support-mask",
        metavar="FILE.npy",
        help="ZYX scroll mask in the fit frame, nonzero = papyrus; rays end where they leave it",
    )
    p.add_argument(
        "--support-mask-voxels",
        type=float,
        metavar="S",
        help="edge of one --support-mask voxel in fit voxels (1); mask origin is fit voxel 0",
    )
    p.add_argument(
        "--z-range", type=float, nargs=2, metavar=("Z0", "Z1"), help="half-open, fit voxels"
    )
    p.add_argument(
        "--w-range",
        type=float,
        nargs=2,
        action="append",
        metavar=("W0", "W1"),
        help="normalized W band kept, inclusive; repeat for several bands",
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--device",
        default=None,
        help="torch device for sampling the field along rays (cpu, cuda, cuda:1); "
        "the store is the same as without it",
    )
    p.add_argument("--output", required=True)
    p = sub.add_parser(
        "extract-spiral",
        help="extract whole spiral turns as one tifxyz per turn (isosurface, theta x z grid)",
        description="Extract the level sets s = W/sheet_step - h*theta/2pi = k + phase for turns "
        "K0..K1, theta about the umbilicus. Each turn is written as tifxyz on a cylindrical grid "
        "(columns = theta, rows = field Z nodes); it is an unwrap, not a flattening. This "
        "imposes an angular hypothesis and does not establish that a turn follows one sheet.",
    )
    p.add_argument("--config", help="field/geometry/umbilicus recipe JSON (extract-range format)")
    field_arguments(p)
    group = p.add_argument_group("spiral settings", argument_default=argparse.SUPPRESS)
    group.add_argument(
        "--umbilicus-point", nargs=3, type=float, action="append", help="WORLD XYZ in increasing Z"
    )
    group.add_argument("--handedness", type=int, choices=(-1, 1))
    group.add_argument(
        "--calibrated-sheet-step",
        type=float,
        help="raw field units per turn of the spiral (default: geometry sheet_step)",
    )
    group.add_argument(
        "--phase",
        type=auto_or_float,
        help="level offset in [0,1): s = k + phase (0.5), or 'auto' from CT (--source/--scroll)",
    )
    group.add_argument("--nth", type=int, help="theta columns per turn (6400)")
    group.add_argument(
        "--min-area-mm2", type=float, help="drop isosurface components smaller than this (1.0)"
    )
    group.add_argument("--slab", type=int, help="field Z nodes per job (128)")
    group.add_argument("--turns-per-job", type=int, help="turns extracted together (12)")
    group.add_argument(
        "--output-voxel-um",
        type=float,
        help="voxel size of the written XYZ in micrometres, e.g. the CT voxel "
        "(default: geometry voxel_um, i.e. world units)",
    )
    group.add_argument(
        "--output-origin-xyz-um",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="origin in micrometres subtracted before dividing by --output-voxel-um (0 0 0)",
    )
    group.add_argument(
        "--splice-erosion-cells",
        type=int,
        help="boundary cells eroded from verified splice patches (1)",
    )
    group.add_argument(
        "--splice-max-distance-um",
        type=float,
        help="maximum 3D distance in um between a patch quad and a turn (150)",
    )
    group.add_argument(
        "--splice-min-quad-fraction",
        type=float,
        help="minimum satisfied quad share for a patch component to splice (0.90)",
    )
    group.add_argument(
        "--splice-blend-cells",
        type=int,
        help="grid cells of cosine feathering collar outside spliced patches (16)",
    )
    group.add_argument(
        "--turns-per-sheet",
        type=int,
        help="consecutive turns combined into each sheet across theta=0 seams (1)",
    )
    group.add_argument(
        "--grid-layout",
        choices=("spiral", "catalog"),
        help="tifxyz axis convention: spiral (increasing theta, Z) or catalog "
        "(row 0 = scroll top, col 0 = outermost)",
    )
    group.add_argument(
        "--z-direction-is-top-to-bottom",
        action=argparse.BooleanOptionalAction,
        help="catalog orientation: whether field Z increases from scroll top to bottom",
    )
    group.add_argument(
        "--left-handed-coordinates",
        action=argparse.BooleanOptionalAction,
        help="catalog orientation: whether the scroll volume uses left-handed coordinates",
    )
    group.add_argument(
        "--spiral-outward-sense",
        choices=("CW", "ACW"),
        help="outward spiral sense viewed from scroll top (CW or ACW)",
    )
    group.add_argument(
        "--surface-side",
        choices=("mid", "recto", "verso"),
        help="target physical surface: mid (default), recto (-0.5*hv_offset_sheets), or verso (+0.5*hv_offset_sheets)",
    )
    group.add_argument(
        "--hv-offset-sheets",
        type=float,
        help="signed H-to-V sheet offset in sheets for --surface-side recto/verso",
    )
    p.add_argument(
        "--splice-patches",
        nargs="+",
        metavar="DIR",
        help="verified tifxyz patch directory (or parent of patches) written onto turns_spliced/",
    )
    p.add_argument(
        "--splice-patches-voxel-um",
        type=float,
        help="voxel size in um of --splice-patches XYZ (default: patch meta or geometry)",
    )
    p.add_argument(
        "--splice-patches-origin-xyz-um",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="origin in um added before scaling --splice-patches (default: patch meta or 0 0 0)",
    )
    p.add_argument("--source", help="CT Zarr path or URL for --phase auto")
    p.add_argument("--level", type=int, default=SpiralScan.level, help="CT pyramid level")
    p.add_argument("--voxel-um", type=float, help="CT voxel size when the Zarr has no units")
    p.add_argument("--scroll", help="public catalog scroll identifier")
    p.add_argument("--scan", help="public catalog scan identifier")
    p.add_argument("--offline", action="store_true", help="disable network catalog access")
    p.add_argument("--cache", help="catalog or CT cache directory")
    p.add_argument("--turns", nargs=2, type=int, required=True, metavar=("K0", "K1"))
    p.add_argument(
        "--workers", type=int, default=EXTRACTION_WORKERS, help="parallel jobs (processes)"
    )
    p.add_argument(
        "--turn-workers",
        type=int,
        default=None,
        help="parallel workers for full-turn weld/rasterise/stitch stages (defaults to --workers)",
    )
    p.add_argument(
        "--no-validate-all-hashes",
        action="store_true",
        help="skip upfront SHA-256 scan of all chunks before extraction (manifest and every read chunk are still verified)",
    )
    p.add_argument("--keep-pieces", action="store_true", help="keep per-slab pieces")
    p.add_argument("--output", required=True)
    p.add_argument("--resume", action="store_true")
    correction_arguments(p)
    p = sub.add_parser(
        "correct-field",
        help="fit and score a slow drift correction of the field from AFV fibres",
        description="Fit c(x) in sheets so that S + c stays constant along fibres "
        "(S = W/sheet_step - h*theta/2pi): train on even fibre ids, score on odd ids (median "
        "|dS| at arclength lags, bootstrap over fibres), optionally anchored with "
        "--verified-patches. Writes OUTPUT/CORRECTION.json (+ c.npy, support.npy) with status "
        "GAIN or NO_GAIN and OUTPUT/SATISFACTION.json. Bound to the field, geometry, umbilicus, "
        "handedness and sheet_step; pass it to extract-spiral or extract-range with --correction.",
    )
    p.add_argument("--config", help="field/geometry/umbilicus recipe JSON (extract-spiral format)")
    field_arguments(p)
    group = p.add_argument_group("spiral settings", argument_default=argparse.SUPPRESS)
    group.add_argument(
        "--umbilicus-point", nargs=3, type=float, action="append", help="WORLD XYZ in increasing Z"
    )
    group.add_argument("--handedness", type=int, choices=(-1, 1))
    group.add_argument(
        "--calibrated-sheet-step",
        type=float,
        help="raw field units per sheet; must equal the one extraction will use",
    )
    p.add_argument("--fibres-afv", help="AFV fibres (one chain per fibre id)")
    p.add_argument(
        "--fibres-afv-geometry",
        help="JSON with origin_xyz_um and spacing_xyz_um of the AFV points (default: its frame)",
    )
    p.add_argument(
        "--fibre-family",
        default=FIBRE_FAMILY,
        help="AFV family to use (H: along the sheet; HV: H and V together; 'all' for every fibre)",
    )
    p.add_argument(
        "--verified-patches",
        nargs="+",
        metavar="DIR",
        help="verified tifxyz patch directory (or parent of patches) anchoring c(x)",
    )
    p.add_argument(
        "--verified-patches-voxel-um",
        type=float,
        help="voxel size in um of --verified-patches XYZ (default: patch meta or geometry)",
    )
    p.add_argument(
        "--verified-patches-origin-xyz-um",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="origin in um added before scaling --verified-patches (default: patch meta or 0 0 0)",
    )
    fit = p.add_argument_group("correction settings", argument_default=argparse.SUPPRESS)
    fit.add_argument("--model", choices=("affine", "lattice"), help="c(x) model (lattice)")
    for name, kind, text in (
        ("lattice_spacing_um", float, "lattice node spacing (2000)"),
        ("smoothness", float, "lattice neighbour-difference weight (1.0)"),
        ("support_weight", float, "lattice: trilinear sample weight a node needs (18)"),
        ("gradient_cap", float, "refuse |grad c| above this share of the sheet density (0.2)"),
        ("delta", float, "Huber threshold in sheets (0.3)"),
        ("fibre_step_um", float, "fibre resampling step (100)"),
        ("fibre_r_min_um", float, "drop fibre samples closer to the umbilicus (1000)"),
        ("max_fibres", int, "fibres sampled from the AFV (60000)"),
        ("seed", int, "fibre selection and bootstrap seed (0)"),
        ("decision_lag_um", float, "arclength lag of the GAIN decision (2000)"),
        ("max_lattice_nodes", int, "refuse a larger lattice (20000)"),
        ("bootstrap", int, "bootstrap replicates (1000)"),
        ("patch_step_um", float, "verified-patch subsampling spacing (200)"),
        ("patch_erosion_cells", int, "boundary cells eroded from verified patches (2)"),
        ("patch_weight", float, "IRLS prior weight per verified-patch sample (4.0)"),
        ("hv_pair_radius_um", float, "search radius in um for pairing H and V fibres (200)"),
        ("min_hv_pairs", int, "minimum H/V pairs for --hv-offset-um auto (12)"),
    ):
        fit.add_argument("--" + name.replace("_", "-"), type=kind, help=text)
    fit.add_argument(
        "--hv-offset-um",
        type=auto_or_float,
        help="physical H-to-V sheet offset in um, or 'auto' from training fibres",
    )
    fit.add_argument(
        "--lags-um", nargs="+", type=float, help="arclength lags scored (1000 2000 4000)"
    )
    p.add_argument("--output", required=True, help="new directory for the sidecar")
    p = sub.add_parser(
        "calibrate-spiral",
        help="measure the umbilicus; estimate handedness and field units per sheet for extract-spiral",
        description="Measure what extract-spiral needs: the umbilicus from the field (core "
        "centroid per plane, smoothed in Z), the handedness and field units per turn from "
        "fibres (optional), and field units per sheet, phase and H/V offset from CT and "
        "fibres (optional). Writes OUTPUT/recipe.json (an extract-spiral --config) and "
        "OUTPUT/SPIRAL-CALIBRATION.json.",
    )
    p.add_argument("--config", help="field/geometry JSON (extract-spiral --config format)")
    field_arguments(p)
    given = p.add_argument_group("known values", argument_default=argparse.SUPPRESS)
    given.add_argument(
        "--umbilicus-point",
        nargs=3,
        type=float,
        action="append",
        help="WORLD XYZ in increasing Z; a measured axis is used instead of the field estimate",
    )
    given.add_argument(
        "--handedness",
        type=int,
        choices=(-1, 1),
        help="explicit spiral handedness (-1 or +1) written to recipe.json",
    )
    given.add_argument(
        "--calibrated-sheet-step", type=float, help="field units per sheet for the recipe"
    )
    given.add_argument(
        "--z-direction-is-top-to-bottom",
        action=argparse.BooleanOptionalAction,
        help="catalog orientation: whether field Z increases from scroll top to bottom",
    )
    given.add_argument(
        "--left-handed-coordinates",
        action=argparse.BooleanOptionalAction,
        help="catalog orientation: whether the scroll volume uses left-handed coordinates",
    )
    given.add_argument(
        "--spiral-outward-sense",
        choices=("CW", "ACW"),
        help="outward spiral sense viewed from scroll top (CW or ACW)",
    )
    p.add_argument(
        "--apply-estimates",
        action="store_true",
        help="write usable CT/fibre estimates of sheet_step, handedness, phase and hv_offset_sheets into recipe.json",
    )
    p.add_argument("--fibres-afv", help="AFV fibres: handedness and field units per turn")
    p.add_argument(
        "--fibres-afv-geometry",
        help="JSON with origin_xyz_um and spacing_xyz_um of the AFV points (default: its frame)",
    )
    p.add_argument(
        "--fibre-family",
        default=FIBRE_FAMILY,
        help="AFV family to use (H: along the sheet; HV: H and V together; 'all' for every fibre)",
    )
    p.add_argument("--source", help="CT Zarr: field units per sheet from the CT sheet pitch")
    p.add_argument("--scroll", help="public catalog scroll identifier for CT and orientation")
    p.add_argument("--scan", help="public catalog scan identifier")
    p.add_argument("--offline", action="store_true", help="disable network catalog/CT access")
    p.add_argument(
        "--no-ct",
        action="store_true",
        help="skip CT measurement (use --scroll only for catalog orientation)",
    )
    p.add_argument("--level", type=int, default=SpiralScan.level, help="CT pyramid level")
    p.add_argument("--voxel-um", type=float, help="CT voxel size when the Zarr has no units")
    p.add_argument("--cache", help="CT cache directory")
    calibration = p.add_argument_group("calibration settings", argument_default=argparse.SUPPRESS)
    for name, kind, text in (
        ("slab_um", float, "one field plane every this many um (2000)"),
        ("smooth_um", float, "Gaussian FWHM along Z of the umbilicus (10000)"),
        ("inner_w", float, "core: nodes within this W of the plane's extreme (3 sheet_step)"),
        ("plane_stride", int, "XY node stride of the planes (2)"),
        ("max_fibres", int, "fibres sampled from the AFV (60000)"),
        ("min_turn", float, "fibre pieces must go this fraction of a turn around (0.25)"),
        ("ct_planes", int, "Z planes of CT rays (8)"),
        ("ct_window_um", float, "ray window for one pitch and slope (2000)"),
        ("min_pitch_um", float, "smallest sheet pitch searched (60)"),
        ("max_pitch_um", float, "largest sheet pitch searched (400)"),
        ("hv_pair_radius_um", float, "search radius in um for pairing H and V fibres (200)"),
        ("min_hv_pairs", int, "minimum H/V fibre pairs for automatic offset (12)"),
    ):
        calibration.add_argument("--" + name.replace("_", "-"), type=kind, help=text)
    p.add_argument("--output", required=True, help="directory for recipe.json and the report")
    correction_arguments(p)
    p = sub.add_parser("join-ranges", help="join compatible contiguous continuous ranges exactly")
    p.add_argument("inputs", nargs="+")
    p.add_argument("--output", required=True)
    p = sub.add_parser(
        "cut-range",
        help="cut a complete continuous range into flattenable piece bundles",
        description="Cut a complete RANGE wrapper into lattice windows (W ticks x Z samples), "
        "each a single-level mesh bundle the default export-sheets route takes, and write "
        "PIECES.json. Every accepted face is owned by exactly one piece; vertices and faces "
        "are the range's own. Three turns is the only piece size measured on the default "
        "flattening route.",
    )
    p.add_argument("range", help="complete RANGE wrapper (extract-range or join-ranges output)")
    p.add_argument("--output", required=True, help="new directory for PIECES.json and piece-NNNN")
    p.add_argument(
        "--max-turns",
        type=str,
        default="3",
        help="largest W extent of a piece, overlap included, in turns (default: 3, the "
        "measured size); must be a whole number of lattice ticks",
    )
    p.add_argument(
        "--z-samples",
        type=int,
        help="largest Z extent of a piece in field Z samples (default: the full height)",
    )
    p.add_argument(
        "--overlap-ticks",
        type=int,
        default=0,
        help="cells of the neighbouring pieces each piece also carries on both W sides, "
        "in lattice ticks (default: 0); they are not owned by it",
    )
    p.add_argument(
        "--columns",
        help="JSON file: list of [w_min, w_max] decimal W intervals inside the range, in "
        "increasing order; pieces then follow these intervals instead of the whole range",
    )
    p.add_argument("--resume", action="store_true", help="continue an interrupted identical cut")
    p = sub.add_parser(
        "export-sheets",
        help="flatten and render sheets (default: the scroll render-ct sheet route); "
        "experimental matrix and historical lanes by flag",
        description="Export flattened CT and TIFXYZ from a field, a mesh or a saved run. "
        "Default (Linux x86_64): every level goes through the scroll render-ct sheet route "
        "(handles set aside, holes kept, wrap ends seamed, LSCM or unrolled seed, CUDA SLIM, "
        "stretch gate, chart fallback), one level-NNNN render-ct output per level. "
        "Experimental lanes, selected explicitly: --flattening-solver/--scope (matrix: "
        "cut_component with its own seed; LSCM is the platform default outside Linux x86_64) and "
        "--flattening-method original|patches (historical recipes). Outputs remain diagnostic.",
    )
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument(
        "--run",
        help="completed field run; infer saved inputs without manual JSON (render-ct sheet "
        "route, or --flattening-method original)",
    )
    inputs.add_argument(
        "--field-config",
        help="field path/hash and geometry JSON; requires --levels; not supported by historical patches",
    )
    inputs.add_argument(
        "--mesh-bundle",
        help="immutable mesh bundle, verified RANGE wrapper, or extract-spiral output (or one "
        "of its turns/turn_<k> folders); original mapping rejects continuous ranges",
    )
    field_arguments(p)
    flattening_arguments(p)
    p.add_argument(
        "--levels",
        nargs="+",
        type=float,
        help="raw field isovalues (W * sheet_step); required with --field-config, forbidden with --mesh-bundle",
    )
    p.add_argument("--source", help="original CT Zarr; required except with --run")
    p.add_argument(
        "--level",
        type=int,
        help="CT Zarr pyramid level (default: 0, or saved run level); not a winding W value",
    )
    p.add_argument(
        "--voxel-um",
        type=float,
        help="micrometre scale for CT geometry lacking units; not field/output spacing",
    )
    p.add_argument("--output", required=True, help="sheet export directory")
    p.add_argument(
        "--flattening-config",
        help="optional JSON: output_frame and render settings; explicit flags override",
    )
    p.add_argument(
        "--flattening-method",
        choices=list(EXPORT_METHODS),
        help="experimental historical recipe; cannot combine with --flattening-solver/--scope "
        "(default without it: the render-ct sheet route)",
    )
    p.add_argument(
        "--flattening-solver",
        choices=list(SOLVERS),
        help="experimental matrix lane: lscm-slim (global LSCM seed, then Flatboi SLIM), "
        "lscm, or slim (Flatboi from a mean-value seed); without it and --scope the "
        "native CUDA sheet route runs on Linux x86_64. Matrix SLIM requires an explicit historical runtime",
    )
    p.add_argument(
        "--scope",
        choices=list(SCOPES),
        help="experimental matrix lane: independent patches or whole connected sheets "
        "(sheet when only --flattening-solver is given)",
    )
    p.add_argument(
        "--turn-pipeline",
        action="store_true",
        help="overlap qslim, sheet flattening and CT across independent spiral turns",
    )
    p.add_argument(
        "--turn-prep-workers",
        type=int,
        help="concurrent turn preparations (default: calibrate for 1 or 2)",
    )
    p.add_argument(
        "--turn-timings",
        action="store_true",
        help="write per-turn stage wall times for a native spiral export",
    )
    p.add_argument(
        "--spiral-decimate",
        type=int,
        help="extract-spiral input only: collapse each turn's grid triangles to 1/N before "
        "import (default 9, ~2.5 um p99 on PHerc0175A; 1 keeps the grid)",
    )
    p.add_argument(
        "--spiral-all-pieces",
        action="store_true",
        help="extract-spiral input only: flatten every piece of a turn (default: only the "
        "largest; the others are left unflattened and counted in LEVEL.json)",
    )
    p.add_argument(
        "--fill-holes-max-nodes",
        type=int,
        help="extract-spiral input only: also write <tifxyz>-filled, a copy with enclosed "
        "holes of at most N nodes filled (default 10; 0: no copy)",
    )
    # 2.0: mesh-derived float32 XYZ TIFFs and mask are always written alongside CT renders.
    p.set_defaults(export_tifxyz=True)
    p.add_argument(
        "--surface-time-limit",
        type=float,
        help="default route only: render-ct's cumulative active seconds per level (default: "
        "render-ct's, 12 h); part of the export identity",
    )
    p.add_argument(
        "--extra-surface-seconds",
        type=float,
        help="default route only: with --resume, add this many seconds to each level that "
        "paused at TIME_LIMIT and continue it (render-ct --extra-surface-seconds)",
    )
    p.add_argument(
        "--stages",
        choices=("all", "uv", "ct"),
        default="all",
        help="all: solve and render; uv: publish validated UV without opening the CT; ct: render a published UV without solving",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="repeat identical inputs/settings; unavailable for historical patches",
    )
    p = sub.add_parser(
        "export-uvw", help="aligned diagnostic W band from one original global UV map"
    )
    p.add_argument("--field-config", help="optional SHA-bound field descriptor JSON")
    field_arguments(p)
    p.add_argument(
        "--reference-sheet",
        required=True,
        help="original/level-NNNN with independent publication ledger",
    )
    p.add_argument(
        "--levels",
        nargs="+",
        type=float,
        required=True,
        help="finite W targets; band must contain reference W",
    )
    p.add_argument("--source", required=True, help="same physical CT source as reference")
    p.add_argument("--voxel-um", type=float, help="CT units when metadata lacks them")
    p.add_argument("--level", type=int, default=0, help="CT pyramid level, not winding W")
    p.add_argument(
        "--canvas-samples",
        type=int,
        default=512,
        help="shared square UV grid edge, 2..1024 (default: 512)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="read-only geometry processes, 1..8; CT/publication stay in coordinator",
    )
    p.add_argument(
        "--cache-mib",
        type=int,
        default=256,
        help="total decoded CT + field-region RAM cache budget, 0..8192 MiB (default: 256)",
    )
    p.add_argument("--output", required=True)
    p.add_argument(
        "--resume",
        action="store_true",
        help="resume identical source/settings; remove output/STOP to continue",
    )
    p = sub.add_parser("demo", help="offline synthetic original-CT demonstration")
    p.add_argument("--output", required=True, help="synthetic demo run directory")
    p.add_argument(
        "--prediction",
        choices=["classical", "sd2"],
        default="classical",
        help="demo observation predictor (default: classical)",
    )
    p.add_argument("--model-path", help="local SD2 checkpoint path")
    p.add_argument("--device", help="PyTorch device (default: CUDA when available, otherwise CPU)")
    p = sub.add_parser("doctor", help="report CLI runtime; selected inference checks are read-only")
    p.add_argument(
        "--prediction",
        choices=["classical", "sd2", "qual-v2", "winding-surface"],
        help="check dependencies for this predictor without downloads/inference",
    )
    p.add_argument(
        "--surface-model",
        choices=["lasagna", "winding-surface"],
        default=argparse.SUPPRESS,
        help="override surface model backend to check",
    )
    p.add_argument(
        "--winding-model-path",
        default=argparse.SUPPRESS,
        help="local pinned winding-surface checkpoint to verify",
    )
    p.add_argument(
        "--winding-tiles",
        default=argparse.SUPPRESS,
        help="imported winding-surface tile manifest; no model checkpoint required",
    )
    p.add_argument(
        "--lasagna-python",
        help="explicit isolated Lasagna Python; preserve the venv executable path",
    )
    p.add_argument("--lasagna-model-path", help="local pinned Lasagna checkpoint to verify")
    p.add_argument("--model-path", help="local pinned fibre checkpoint to verify")
    p.add_argument(
        "--lasagna-input",
        help="imported surfaces; no Lasagna inference runtime/checkpoint required",
    )
    p.add_argument("--fibres", help="imported AFV; no fibre inference checkpoint required")
    p = sub.add_parser("models", help="download and verify a pinned checkpoint")
    p.add_argument("--path", help="checkpoint destination; default: model cache")
    p.add_argument(
        "--prediction",
        choices=["qual-v2", "sd2", "lasagna", "winding-surface"],
        default="qual-v2",
        help="checkpoint to download (default: qual-v2)",
    )
    from .cli_settings import parse_options

    return parse_options(
        parser,
        argv,
        paths=(
            "source",
            "output",
            "run",
            "local",
            "cache",
            "model_path",
            "fibres",
            "fibres_geometry",
            "fibres_afv",
            "fibres_afv_geometry",
            "correction",
            "verified_patches",
            "splice_patches",
            "support_mask",
            "lasagna_model_path",
            "lasagna_geometry",
            "lasagna_input",
            "lasagna_python",
            "winding_model_path",
            "winding_tiles",
            "path",
            "field_config",
            "flattening_config",
            "tifxyz_config",
            "reference_sheet",
            "mesh_bundle",
            "config",
            "field_run",
            "inputs",
            "fibres_source",
            "lasagna_source",
            "lasagna_ct_source",
            ("lasagna_channel", 2),
            ("lasagna_metadata_pin", 0),
        ),
        lexical_paths=("lasagna_python",),
    )
