"""Single declaration of run and plan options for CLI and SDK clients."""

import argparse
from .flattening.selection import RUN_METHODS


def local_devices(value):
    """Accept the same list via a JSON request or comma-delimited shell argument."""
    if isinstance(value, str):
        return [d.strip() for d in value.split(",") if d.strip()]
    if isinstance(value, list) and all(
        isinstance(device, str) and device.strip() and "," not in device for device in value
    ):
        return [device.strip() for device in value]
    raise ValueError("field_local_devices requires a list of device names")


def add_run_options(p):
    p.add_argument("--source", help="CT Zarr path or URL; alternatively select --scroll/--scan")
    p.add_argument("--scroll", help="public catalog scroll identifier")
    p.add_argument("--scan", help="public catalog scan identifier")
    p.add_argument(
        "--output",
        required=True,
        help="run directory for configuration, checkpoints and products",
    )
    p.add_argument(
        "--reuse-from",
        help="completed imported preparation/fibres from a prior run; new output required",
    )
    p.add_argument(
        "--reuse-from-sha256",
        help="SHA256 of the selected reuse source RUN.json; required with --reuse-from",
    )
    p.add_argument("--local", help="local mirror of source CT chunks")
    p.add_argument("--cache", help="CT chunk cache directory")
    p.add_argument(
        "--cache-gib",
        type=float,
        default=2.0,
        help="CT chunk cache budget in GiB (default: 2); not total RAM",
    )
    p.add_argument(
        "--reserve-gib",
        type=float,
        default=1.0,
        help="free disk reserve in GiB (default: 1); not RAM",
    )
    p.add_argument(
        "--disk-estimate-fraction",
        type=float,
        default=argparse.SUPPRESS,
        metavar="F",
        help="share of the uncompressed product estimate that the disk check before the run "
        "requires free, in (0, 1] (default: 1). Products are stored compressed, so measured "
        "runs use far less than the estimate; set it only from a measured ratio. The reserve "
        "(--reserve-gib) and the checks made while writing stay in force",
    )
    p.add_argument(
        "--ct-mode",
        choices=["auto", "download", "stream"],
        default="auto",
        help="CT access: auto chooses by disk estimate, download prefetches, stream reads on demand",
    )
    p.add_argument(
        "--offline",
        action="store_true",
        help="disable CT network access; provision model weights and runtime separately",
    )
    p.add_argument(
        "--voxel-um",
        type=float,
        help="micrometre scale for CT geometry lacking units; not field/output spacing",
    )
    p.add_argument(
        "--level",
        type=int,
        default=0,
        help="CT Zarr pyramid level (default: 0); not a winding W value",
    )
    p.add_argument(
        "--roi",
        nargs=6,
        type=int,
        metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
        help="half-open CT voxel bounds at the selected pyramid level; default: whole volume",
    )
    p.add_argument(
        "--stride",
        type=int,
        default=1,
        help="CT observation sampling step: 1..8; 16 or 32 require both --fibres and --lasagna-input; keep 1 for fine inference",
    )
    p.add_argument(
        "--field-spacing-um",
        type=float,
        help="solve-grid pitch in micrometres: exact normally, maximum in bounded preparation; default: observation pitch",
    )
    p.add_argument(
        "--bounded-preparation",
        action="store_true",
        help="recompute Lasagna/Qual windows; requires Qual V2, stride 1, --field-spacing-um and no imported inputs",
    )
    p.add_argument(
        "--bounded-gib",
        type=float,
        default=12.0,
        help="bounded producer retained/scratch allowance, excluding CT cache and disk reserve (default: 12 GiB)",
    )
    p.add_argument(
        "--fibre-downsample",
        type=int,
        choices=[2, 4],
        default=2,
        help="post-prediction fibre grid reduction per axis (default: 2); 4 requires bounded preparation; model input and CT resolution unchanged",
    )
    p.add_argument(
        "--chunk",
        type=int,
        default=64,
        help="observation tile edge in sampled voxels (default: 64)",
    )
    p.add_argument(
        "--prediction",
        choices=["classical", "sd2", "qual-v2", "winding-surface"],
        default="qual-v2",
        help="fibre/surface predictor (default: qual-v2); winding-surface predicts sheet surfaces, normals, phase and embeddings directly; learned fibre predictors use Lasagna surfaces, classical uses CT intensity",
    )
    p.add_argument("--model-path", help="local checkpoint for the selected fibre predictor")
    p.add_argument(
        "--device",
        default="auto",
        help="PyTorch prediction/field device: auto (default) selects usable CUDA, then MPS, then CPU; or an explicit device such as cuda:0 or cpu",
    )
    p.add_argument("--fibres", help="external AFV; replaces fibre inference/tracing")
    p.add_argument("--fibres-geometry", help="explicit AFV XYZ-to-world geometry JSON")
    p.add_argument(
        "--import-workers",
        type=int,
        default=1,
        help="local AFV/Lasagna compute workers: 1 serial (default), 0 resource-admitted auto; parent writes in order",
    )
    p.add_argument(
        "--afv-clip-backend",
        choices=["auto", "native", "numpy", "reference"],
        default=argparse.SUPPRESS,
        help="AFV support clipping: auto (native when buildable, default), native (required), "
        "numpy, or reference (per-tile cache, no snapshot); all keep exact fragments",
    )
    p.add_argument("--lasagna-python", help="isolated official Python 3.14 runtime")
    p.add_argument("--lasagna-model-path", help="local pinned Lasagna surface checkpoint")
    from .config import LASAGNA_DOWNSAMPLE

    for name, default in LASAGNA_DOWNSAMPLE.items():
        p.add_argument(
            "--lasagna-" + name.replace("_", "-") + "-downsample",
            type=int,
            choices=[1, 2, 4, 8],
            default=argparse.SUPPRESS,
            help=f"{name} prediction output reduction per axis (default: {default}); nx/ny must match; model input and CT unchanged",
        )
    p.add_argument(
        "--lasagna-input",
        help="local/HTTP/S3 Lasagna v2 manifest; skips surface inference; explicit physical geometry uses calibrated interpolation, otherwise binds to the selected CT base grid",
    )
    p.add_argument(
        "--lasagna-geometry", help="explicit Lasagna base-grid XYZ-to-world geometry JSON"
    )
    p.add_argument(
        "--surface-model",
        choices=["lasagna", "winding-surface"],
        default=argparse.SUPPRESS,
        help="override surface model backend (lasagna or winding-surface)",
    )
    p.add_argument(
        "--winding-model-path",
        default=argparse.SUPPRESS,
        help="local pinned winding-surface checkpoint",
    )
    p.add_argument(
        "--winding-tiles",
        default=argparse.SUPPRESS,
        help="external precomputed winding-surface tile manifest JSON; skips model inference",
    )
    p.add_argument(
        "--winding-tile-size",
        type=int,
        default=argparse.SUPPRESS,
        help="winding-surface inference cube size in voxels, 16..512 (default: 192)",
    )
    p.add_argument(
        "--winding-tile-stride",
        type=int,
        default=argparse.SUPPRESS,
        help="winding-surface inference stride in voxels, 8..tile-size-1 (default: 128)",
    )
    p.add_argument(
        "--phase-pair-weight",
        type=float,
        default=argparse.SUPPRESS,
        help="weight on short-range Δφ phase constraints in the field solve (default: 1.0)",
    )
    p.add_argument(
        "--max-phase-span-turns",
        type=float,
        default=argparse.SUPPRESS,
        help="maximum reliable phase span in turns, in (0, 6] (default: 5.5)",
    )
    p.add_argument(
        "--embedding-pair-weight",
        type=float,
        default=argparse.SUPPRESS,
        help="weight on intra-sheet embedding similarity constraints (default: 0.5)",
    )
    p.add_argument(
        "--embedding-min-cosine",
        type=float,
        default=argparse.SUPPRESS,
        help="minimum embedding cosine similarity for intra-sheet pairs, in [-1, 1] (default: 0.85)",
    )
    p.add_argument(
        "--afv-cut-phase-turns",
        type=float,
        default=argparse.SUPPRESS,
        help="cut AFV polylines where Δφ jump exceeds this many turns (default: 0.45)",
    )
    p.add_argument(
        "--afv-cut-min-cosine",
        type=float,
        default=argparse.SUPPRESS,
        help="cut AFV polylines where embedding cosine falls below this threshold (default: 0.25)",
    )
    from .input_settings import import_arguments

    import_arguments(p)
    p.add_argument(
        "--threshold",
        type=float,
        help="classical predictor CT intensity threshold; default: calibrated Otsu; unused by learned predictors",
    )
    p.add_argument(
        "--invalid-value",
        type=float,
        help="acquisition fill value to exclude; zero remains valid unless declared",
    )
    p.add_argument(
        "--field-chunk",
        type=int,
        default=argparse.SUPPRESS,
        help="field solver block edge in field-grid samples (default: 64, or 128 with "
        "--field-coarse-factor); at least the largest grid dimension solves the whole "
        "field as one block",
    )
    p.add_argument(
        "--sweeps",
        type=int,
        default=4,
        help="field solver sweep budget (default: 4); not global convergence",
    )
    p.add_argument(
        "--field-advice",
        action="store_true",
        default=argparse.SUPPRESS,
        help="opt-in consultative diagnostics only; requires observer-capable development core",
    )
    p.add_argument(
        "--prepared-cache-bytes",
        type=int,
        default=0,
        help="retained field CPU/device workspaces; 0 disables (not a peak-memory cap)",
    )
    p.add_argument(
        "--constraint-cache-bytes",
        type=int,
        default=0,
        help="retained static fibre restrictions; 0 disables; retained bytes are not a total RSS cap",
    )
    p.add_argument(
        "--observation-cache-bytes",
        type=int,
        default=argparse.SUPPRESS,
        help="retained static per-block field observations across sweeps (default: 0, disabled); not a total RSS cap",
    )
    p.add_argument(
        "--field-cache-bytes",
        type=int,
        default=argparse.SUPPRESS,
        help="decoded field-checkpoint chunk cache for block solves (default: 64 MiB); not a total RSS cap",
    )
    p.add_argument(
        "--field-pair-scope",
        choices=("block", "global"),
        default=argparse.SUPPRESS,
        help="experimental, ordinary fields with several blocks: block samples fibre pairs "
        "inside each block crop; global samples them once over the whole grid and restricts "
        "them per crop with exterior terms, so the blocks solve the global problem "
        "(default: global with --field-coarse-factor, else block)",
    )
    p.add_argument(
        "--field-memory",
        choices=("auto", "disk", "field", "all"),
        default=argparse.SUPPRESS,
        help="host RAM use of the field solve (default auto: measured at start). disk: read and "
        "write every block on disk; field: keep the whole field in RAM and checkpoint once per "
        "sweep in the background, spending what is left on observations; all: field and every "
        "block's observations in RAM. Explicit --field-cache-bytes/--observation-cache-bytes win",
    )
    p.add_argument(
        "--field-observation-disk",
        choices=("auto", "off"),
        default=argparse.SUPPRESS,
        help="keep the field's observations on disk too (default auto): RAM first, then RAM "
        "and disk, then disk, while the disk keeps two field copies and the reserve free; a "
        "resume or a later sweep reads them instead of sampling again. off: RAM only",
    )
    p.add_argument(
        "--field-cpu-workers",
        type=int,
        default=0,
        help="ordinary-field CPU preparation processes; solves/writes stay ordered and serial. "
        "0 (default) builds the first sweep's observations on one thread, which takes hours "
        "on a scroll-size field: set it on large hosts (needs --field-cpu-buffer-bytes)",
    )
    p.add_argument(
        "--field-cpu-buffer-bytes",
        type=int,
        default=0,
        help="explicit CPU preparation/IPC buffer budget; requires --field-cpu-workers; not a total RAM or RSS cap",
    )
    p.add_argument(
        "--maxiter",
        type=int,
        default=2000,
        help="iteration limit per local field solve (default: 2000)",
    )
    p.add_argument(
        "--rtol",
        type=float,
        default=1e-6,
        help="relative tolerance of local field solves (default: 1e-6)",
    )
    p.add_argument(
        "--preconditioner",
        choices=["jacobi", "spectral", "amg"],
        default=argparse.SUPPRESS,
        help=(
            "default: jacobi; amg (algebraic multigrid) needs far fewer iterations on large "
            "blocks; spectral is rejected for block workflows"
        ),
    )
    p.add_argument(
        "--field-dtype",
        choices=("float64", "float32"),
        default=argparse.SUPPRESS,
        help="local arithmetic for native fields (default: float64). float32 requires Jacobi.",
    )
    p.add_argument(
        "--field-kernel",
        choices=["eager", "fused", "native"],
        default=argparse.SUPPRESS,
        help=(
            "default: eager (fused with --field-coarse-factor); fused runs the Jacobi/AMG field iterations with Triton GPU "
            "kernels (CUDA only, ~2x faster Jacobi solves on a GTX 1660, same system and stopping "
            "rules; falls back to eager elsewhere and records the kernel in the receipt). "
            "native requires the matching C++ host engine. "
            "Use CPU Jacobi or FP64 AMG, or CUDA Jacobi with the device library. No fallback."
        ),
    )
    p.add_argument(
        "--nonconvergence-policy",
        choices=("fail", "continue"),
        default="fail",
        help="fail at the first nonconverged block or continue the full field budget; numerical breakdowns always fail",
    )
    p.add_argument(
        "--seed-stride",
        type=int,
        default=8,
        help="fibre seed grid spacing in observation samples (default: 8)",
    )
    p.add_argument(
        "--fibre-weight",
        type=float,
        default=1.0,
        help="field solver fibre constraint weight (default: 1)",
    )
    p.add_argument(
        "--fibre-long-lags-um",
        nargs="+",
        type=float,
        default=argparse.SUPPRESS,
        help="experimental: arclength lags in micrometres (e.g. 2000 5000) of extra pairs "
        "between two points of the same fitted fibre, started every half lag; needs "
        "--field-pair-scope global (the default with --field-coarse-factor); changes the "
        "field (default: none)",
    )
    p.add_argument(
        "--fibre-long-weight",
        type=float,
        default=argparse.SUPPRESS,
        help="experimental: weight of the --fibre-long-lags-um pairs (default: --fibre-weight)",
    )
    p.add_argument(
        "--levels",
        nargs="+",
        type=float,
        help="raw field isovalues (W * sheet_step), e.g. --levels -31; not CT pyramid levels",
    )
    p.add_argument(
        "--mesh-tile",
        type=int,
        default=64,
        help="mesh extraction tile edge in field-grid cells (default: 64)",
    )
    p.add_argument(
        "--chart-faces",
        type=int,
        default=1024,
        help="native/atlas local chart face budget (default: 1024); not original global flattening",
    )
    p.add_argument(
        "--field-prior",
        default=argparse.SUPPRESS,
        help="completed field run whose W seeds and gauges this field (e.g. a coarse run "
        "for a fine --roi tile); same frame required",
    )
    p.add_argument(
        "--field-halo",
        type=int,
        default=argparse.SUPPRESS,
        help="field nodes each solver block shares with its neighbours (default: 2, or 8 "
        "with --field-coarse-factor); a wider overlap reaches the global solution in "
        "fewer sweeps",
    )
    p.add_argument(
        "--field-coarse-factor",
        type=int,
        default=argparse.SUPPRESS,
        help="experimental, 0 (default) or >= 2: open every field sweep with a global coarse correction on "
        "every F-th node (two-level Schwarz); large-scale structure then crosses all blocks "
        "in each sweep instead of one overlap per sweep. Sets the measured production "
        "defaults for what is not given: --field-chunk 128, --field-halo 8, --field-kernel "
        "fused (Jacobi stays the preconditioner)",
    )
    p.add_argument(
        "--field-colours",
        type=int,
        choices=(0, 8),
        default=argparse.SUPPRESS,
        help="experimental, with --field-coarse-factor: 8 solves the blocks of a sweep in eight "
        "colour batches (2 x 2 x 2 by chunk parity); the blocks of one batch read the field as "
        "it was before the batch, so they can be solved at once (--field-local-workers). May "
        "need more sweeps than the default sequential order (0). Needs the whole field in RAM "
        "(sweep checkpoints)",
    )
    p.add_argument(
        "--field-local-workers",
        type=int,
        default=argparse.SUPPRESS,
        help="with --field-colours 8: local block solves running at once (default: 1), each on "
        "its own CUDA stream; the field is the same for any count",
    )
    p.add_argument(
        "--field-local-devices",
        type=local_devices,
        default=argparse.SUPPRESS,
        metavar="DEV[,DEV...]",
        help="with --field-colours 8: comma-separated devices the local solve workers use in "
        "turn, e.g. cuda:0,cuda:1 (default: --device)",
    )
    p.add_argument(
        "--field-prior-calibration",
        choices=["own", "inherit"],
        default=argparse.SUPPRESS,
        help="sheet orientation and spacing calibration with --field-prior: own (default) "
        "estimates it from this run's ROI; inherit uses the prior's, so a tile orients "
        "normals from the scroll centre like its coarse",
    )
    p.add_argument(
        "--field-orientation",
        choices=["radial", "prior-gradient", "tile-sync"],
        default=argparse.SUPPRESS,
        help="how sheet normals are signed outward: radial (default for Lasagna/classical) "
        "from the calibration centre; tile-sync (default for winding-surface) keeps "
        "synchronized tile normal signs; prior-gradient from --field-prior's gradient "
        "where supported (radial elsewhere)",
    )
    p.add_argument(
        "--field-orientation-max-disagreement",
        type=float,
        default=argparse.SUPPRESS,
        metavar="SHARE",
        help="(experimental) with --field-orientation prior-gradient: also drop a node whose "
        "sign the prior gradient contradicts at more than this share of its usable probes "
        "along its own sheet (8 directions in its tangent plane at 3 and 6 nodes); "
        "default 1, which leaves the check off",
    )
    p.add_argument(
        "--field-orientation-min-probes",
        type=int,
        default=argparse.SUPPRESS,
        metavar="N",
        help="with --field-orientation-max-disagreement below 1: drop a node by that check "
        "only when at least N of its 16 probes are usable (default: 0)",
    )
    p.add_argument(
        "--field-scope",
        choices=["all", "supported"],
        default=argparse.SUPPRESS,
        help="field chunks to solve and store: all (default) or supported, which skips "
        "chunks without observations and holds them at --field-prior",
    )
    p.add_argument(
        "--level-workers",
        type=int,
        default=argparse.SUPPRESS,
        help="native: compute this many W levels in parallel processes (default: 1); "
        "each needs its own memory; outputs equal a serial run",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=4,
        help="PyTorch CPU thread count (default: 4); not a global worker limit",
    )
    p.add_argument(
        "--previews",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="legacy atlas chart previews; final CT renders are retained",
    )
    p.add_argument(
        "--surface-output",
        choices=["native", "atlas", "tifxyz"],
        default="native",
        help="pipeline branch: native surfaces (default), legacy atlas, or experimental direct-field tifxyz; not an output file format",
    )
    p.add_argument(
        "--flattening-method",
        choices=list(RUN_METHODS),
        help="slim: resident FP64 CUDA SLIM (default for new native runs on Linux x86_64), default: tangent projection/LSCM charts, original: global LSCM; independent of field resolution",
    )
    p.add_argument(
        "--flattening-scope",
        choices=["charts", "sheet"],
        help="native only: sheet = one global LSCM+SLIM map per connected piece (default "
        "with SLIM); charts = welded ~1,000-face charts (default otherwise)",
    )
    p.add_argument(
        "--flattening-config",
        help="original-mapping JSON: output_frame, optional pitch and memory_gib; requires --flattening-method original",
    )
    p.add_argument(
        "--coverage-target",
        type=float,
        default=1.0,
        help="native mapped mesh-area fraction in (0,1] (default: 1); not observed CT coverage",
    )
    p.add_argument(
        "--surface-time-limit",
        dest="surface_time_limit_s",
        type=float,
        default=1800.0,
        help="cumulative active seconds per native W (default: 1800)",
    )
    # 2.0: mesh-derived TIFXYZ is always written; --export-tifxyz/--no-export-tifxyz
    # were removed. The config key stays so 1.x run identities and resumes are unchanged.
    p.set_defaults(export_tifxyz=True)
    p.add_argument(
        "--no-ct-texture",
        dest="ct_texture",
        action="store_false",
        default=argparse.SUPPRESS,
        help="native only: flatten and write mesh-derived TIFXYZ without sampling CT for the "
        "flattened texture",
    )
    p.add_argument(
        "--tifxyz-config",
        help="Linux-only direct-export JSON; requires --surface-output tifxyz; frozen by content",
    )
    from .export_settings import tifxyz_arguments, auto_float

    tifxyz_arguments(p, prefix="tifxyz-", include_levels=False)
    p.add_argument(
        "--pitch",
        type=auto_float,
        default=argparse.SUPPRESS,
        help="original mapping WORLD pitch, or auto",
    )
    p.add_argument("--original-memory-gib", type=float, default=argparse.SUPPRESS)
    p.add_argument(
        "--until",
        choices=[
            "prepare",
            "fibres",
            "field",
            "mesh",
            "flatten",
            "assemble",
            "render",
            "tifxyz",
            "original",
        ],
        help="default: terminal stage of the selected branch",
    )
