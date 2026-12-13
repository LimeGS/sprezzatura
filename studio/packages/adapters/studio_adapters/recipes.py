"""Curated, compatible recipes over frozen CLI operations.

Recipes are not a free DAG.  Each one names a real operation and the variants
the checkout admits; compatibility rules mirror ``winding_field.config`` and the
CLI documentation.  A recipe never changes predictor, scope, solver or format
to make an invalid request pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .base import Capabilities, Issue, PreflightResult
from .registry import get_adapter
from .stages import RUN_REFERENCES, SPIRAL_OPERATIONS


@dataclass(frozen=True)
class Recipe:
    id: str
    title: str
    operation_id: str
    category: str
    description: str
    defaults: dict[str, Any] = field(default_factory=dict)
    required: tuple[str, ...] = ()
    compatibility: tuple[str, ...] = ()
    runtime_requirements: dict[str, Any] = field(default_factory=dict)
    terminal: str = "operation"
    notes: tuple[str, ...] = ()


CT_RUN = {
    "prediction": "qual-v2",
    "surface_output": "native",
    "flattening_method": "slim",
    "ct_mode": "auto",
    "device": "auto",
    "until": "render",
}
CT_RUN_RUNTIME = {
    "runtime_profile": "cpu",
    "cuda": False,
    "requires": ["winding-field-cli", "winding-field-experiments", "torch", "scipy", "scikit-image"],
    "models": ["lasagna", "qual-v2"],
    "isolated_python": "3.14 for Lasagna inference",
}

RESEARCH_NOTE = "Research/validation output; do not present it as a physical sheet identity proof."

RECIPES: dict[str, Recipe] = {}


def _recipe(*args, **kwargs) -> Recipe:
    recipe = Recipe(*args, **kwargs)
    RECIPES[recipe.id] = recipe
    return recipe


# -- CT ------------------------------------------------------------------
for source, title, extra in (
    ("ct-only", "CT only", {}),
    ("afv", "CT + external AFV", {"fibres": "$required"}),
    ("lasagna", "CT + imported Lasagna", {"lasagna_input": "$required"}),
    ("afv-lasagna", "CT + AFV + imported Lasagna", {"fibres": "$required", "lasagna_input": "$required"}),
):
    for predictor in ("qual-v2", "sd2", "classical"):
        if source != "ct-only" and predictor == "classical":
            continue
        _recipe(
            f"ct.run.{source}.{predictor}.native",
            f"CT run · {title} · {predictor} · native",
            "wf.run",
            "ct",
            "Full resumable CT run ending in native surfaces.",
            defaults={**CT_RUN, **extra, "prediction": predictor},
            compatibility=("ct_source", "prediction_inputs"),
            runtime_requirements={
                **CT_RUN_RUNTIME,
                "runtime_profile": "cuda",
                "cuda": True,
                "slim_backend": "cuda-resident-fp64-v1",
            },
            terminal="native surfaces",
        )

_recipe(
    "ct.run.qual-v2.bounded.native",
    "CT run · bounded preparation · Qual V2 · native",
    "wf.run",
    "ct",
    "Bounded native preparation with endpoint-aligned coarse observations.",
    defaults={**CT_RUN, "bounded_preparation": True, "stride": 1},
    compatibility=("ct_source", "bounded_preparation"),
    runtime_requirements={
        **CT_RUN_RUNTIME,
        "runtime_profile": "cuda",
        "cuda": True,
        "slim_backend": "cuda-resident-fp64-v1",
    },
    terminal="native surfaces",
    notes=("ROI origin must be a multiple of 4 to preserve global seed parity.",),
)
_recipe(
    "ct.run.qual-v2.atlas",
    "CT run · Qual V2 · legacy atlas branch",
    "wf.run",
    "ct",
    "Legacy atlas charts and gallery; independent of native surfaces.",
    defaults={**CT_RUN, "surface_output": "atlas", "flattening_method": "default"},
    compatibility=("ct_source",),
    runtime_requirements=CT_RUN_RUNTIME,
    terminal="atlas",
)
_recipe(
    "ct.run.qual-v2.original",
    "CT run · Qual V2 · original global flattening",
    "wf.run",
    "ct",
    "Original global LSCM branch with explicit output frame.",
    defaults={**CT_RUN, "flattening_method": "original"},
    compatibility=("ct_source", "original_flattening"),
    runtime_requirements=CT_RUN_RUNTIME,
    terminal="original mapping",
)
_recipe(
    "ct.run.qual-v2.tifxyz",
    "CT run · experimental direct-field TIFXYZ",
    "wf.run",
    "ct",
    "Direct field-to-TIFXYZ branch on a Linux worker; experimental, comparison UNMEASURED.",
    defaults={**CT_RUN, "surface_output": "tifxyz", "flattening_method": "default"},
    compatibility=("ct_source", "direct_tifxyz"),
    runtime_requirements={**CT_RUN_RUNTIME, "platform": "linux", "requires_extra": ["libigl==2.6.3", "tifffile"]},
    terminal="direct TIFXYZ",
)
for predictor in ("classical", "sd2"):
    _recipe(
        f"ct.demo.{predictor}",
        f"Offline synthetic demo · {predictor}",
        "wf.demo",
        "ct",
        "Self-contained synthetic CT demo; analytic layers, not an ancient scroll.",
        defaults={"prediction": predictor, "device": "auto"},
        runtime_requirements={"runtime_profile": "cpu", "requires": ["torch"]},
        terminal="demo gallery",
        notes=(RESEARCH_NOTE,),
    )

_recipe(
    "ct.plan",
    "CT run · plan only (geometry and disk estimate)",
    "wf.plan",
    "ct",
    "Same options as a CT run; estimates source geometry and disk use without inference or field work.",
    defaults={key: value for key, value in CT_RUN.items() if key != "until"},
    compatibility=("ct_source",),
    runtime_requirements={"runtime_profile": "cpu"},
    terminal="plan",
)
_recipe(
    "ct.inspect",
    "CT source · inspect geometry",
    "wf.inspect",
    "ct",
    "Read-only exact geometry of a CT Zarr source (shape, spacing, levels).",
    required=("source",),
    runtime_requirements={"runtime_profile": "cpu"},
    terminal="inspection",
)

# -- whole scroll ----------------------------------------------------------
# `scroll tiles` is a stage action of a scroll-plan run (it writes into the plan);
# the other steps read earlier runs through run references (run:<id>).
SCROLL_RUNTIME = {"runtime_profile": "cpu", "requires": ["winding-field-cli"]}
_recipe(
    "scroll.counted_density",
    "Whole scroll · 0. sheet density counted on Lasagna cos",
    "wf.scroll_counted_density",
    "scroll",
    "Count sheets on the Lasagna cos mask and write a Lasagna manifest that later scroll steps read.",
    required=("lasagna_input",),
    runtime_requirements=SCROLL_RUNTIME,
    terminal="counted Lasagna",
    notes=(
        "Later runs take its manifest as lasagna_input: run:<id>/counted.lasagna.json.",
        "part K N splits the tiles between runs (one per GPU); the last part writes the manifest.",
    ),
)
_recipe(
    "scroll.plan",
    "Whole scroll · 1. plan tiles",
    "wf.scroll_plan",
    "scroll",
    "Split a scroll into overlapping field tiles on one global grid, from a completed coarse CT run.",
    required=("source", "fibres"),
    runtime_requirements=SCROLL_RUNTIME,
    terminal="tile plan",
    notes=(
        "coarse: a completed CT run of the same scroll at the same CT level (run:<id>).",
        "Run the tiles with the plan run's 'stage' action (scroll tiles).",
    ),
)
_recipe(
    "scroll.merge",
    "Whole scroll · 3. merge tiles",
    "wf.scroll_merge",
    "scroll",
    "Blend the solved tiles of a scroll plan into one chunk-checkpoint field with seam statistics.",
    required=("plan",),
    runtime_requirements=SCROLL_RUNTIME,
    terminal="merged field",
    notes=("plan: a completed scroll-plan run whose tiles finished (run:<id>).",),
)
_recipe(
    "scroll.render_ct",
    "Whole scroll · 5. render CT at full pitch",
    "wf.scroll_render_ct",
    "scroll",
    "Flatten and render one mesh level against the original CT at its own pitch.",
    required=("mesh", "source"),
    runtime_requirements={
        **SCROLL_RUNTIME,
        "runtime_profile": "cuda",
        "cuda": True,
        "slim_backend": "cuda-resident-fp64-v1",
    },
    terminal="CT render",
    notes=("mesh: one level of a completed prepared-mesh run (run:<id>/level-0000).",),
)
_recipe(
    "scroll.site",
    "Whole scroll · 6. viewer site",
    "wf.scroll_site",
    "scroll",
    "Deep-zoom pyramids and one viewer page for a rendered level.",
    required=("renders",),
    runtime_requirements=SCROLL_RUNTIME,
    terminal="site",
    notes=("renders: a completed scroll render-ct run (run:<id>).",),
)

# -- field convergence -----------------------------------------------------
_recipe(
    "field.converge",
    "Field · globally verified convergence (opt-in)",
    "wf.field_converge",
    "field",
    "Field-only solves of a prepared run into a fresh generation; no meshes or flattening.",
    required=("source", "max_sweeps"),
    runtime_requirements={"runtime_profile": "cpu", "requires": ["winding-field-cli"]},
    terminal="converged field",
    notes=(
        "source: a completed CT run prepared up to its field (run:<id>); it is never modified.",
        "Read-only progress of any run: the run's 'stage' action field-advice.",
    ),
)

# -- prepared ------------------------------------------------------------
for name, title, note in (
    ("npy", "Prepared build · NPY sources", "SHA-bound NPY/NPZ inputs and explicit geometry."),
    ("blocks", "Prepared build · block checkpoints", "Chunk checkpoint sources with raw-field calibration."),
):
    _recipe(
        f"prepared.build.{name}",
        title,
        "wf.prepared_build",
        "prepared",
        note,
        required=("config", "output"),
        runtime_requirements={"runtime_profile": "cpu", "requires": ["numpy", "scipy"]},
        terminal="prepared field",
    )
_recipe(
    "prepared.resume",
    "Prepared field · resume",
    "wf.prepared_resume",
    "prepared",
    "Continue a frozen prepared-field construction.",
    required=("config", "output"),
    runtime_requirements={"runtime_profile": "cpu"},
)
_recipe(
    "prepared.verify",
    "Prepared field · verify",
    "wf.prepared_verify",
    "prepared",
    "Read-only numerical verification.",
    required=("config", "output"),
    runtime_requirements={"runtime_profile": "cpu"},
)
for action, title in (
    ("mesh", "Prepared mesh"),
    ("surfaces", "Prepared surfaces"),
    ("render", "Prepared render"),
):
    _recipe(
        f"prepared.{action}",
        title,
        f"wf.prepared_{action}",
        "prepared",
        "Geometry extraction from a prepared or imported mesh; geometric render is not CT intensity.",
        required=("output",),
        runtime_requirements={"runtime_profile": "cpu"},
        terminal=action,
    )
_recipe(
    "prepared.ranges",
    "Prepared ranges (per-chunk field value ranges)",
    "wf.prepared_ranges",
    "prepared",
    "Reads every chunk of a surface config's field once and writes its value ranges; a later "
    "prepared mesh or surfaces run with tile_ranges = this run skips tiles that cannot hold a level.",
    required=("output",),
    runtime_requirements={"runtime_profile": "cpu"},
    terminal="ranges",
    notes=("Same field as the mesh run that reads it: the CLI checks the field identity.",),
)
_recipe(
    "prepared.field.surfaces",
    "Existing field · surfaces",
    "wf.prepared_surfaces",
    "prepared",
    "Extract meshes and rendered sheets from an imported NPY winding field; skips prediction and the field solve.",
    defaults={"levels": [-1.0, 0.0, 1.0], "origin_xyz": [0.0, 0.0, 0.0]},
    required=("output",),
    compatibility=("prepared_field",),
    runtime_requirements={"runtime_profile": "cpu", "requires": ["numpy"]},
    terminal="surfaces",
    notes=(
        "Simple view supplies the .npy field, origin, spacing and levels; Studio writes the frozen surface-run config.",
        "Expert may instead select a surface-run config revision.",
    ),
)

# -- flattening exports --------------------------------------------------
_recipe(
    "prepared.field.mesh",
    "Existing field · mesh extraction",
    "wf.prepared_mesh",
    "prepared",
    "Read-only mesh-only extraction from a pinned NPY, Zarr v2 stream or stable native checkpoint.",
    required=("output",),
    runtime_requirements={"runtime_profile": "cpu"},
    terminal="mesh",
    notes=(RESEARCH_NOTE,),
)

_recipe(
    "export.sheets.native",
    "Export sheets · default sheet route",
    "wf.export_sheets",
    "export",
    "The CLI's default: every level through scroll render-ct (handles set aside, holes kept, "
    "wrap ends seamed, LSCM or unrolled seed, native FP64 CUDA SLIM, stretch gate, chart fallback).",
    defaults={"level": 0},
    required=("source", "output"),
    compatibility=("export_flattening",),
    runtime_requirements={"runtime_profile": "cuda", "requires": ["cuda-resident-fp64-v1", "cuDSS"]},
    terminal="native-sheet",
)
for solver in ("lscm", "slim"):
    for scope in ("patches", "sheet"):
        _recipe(
            f"export.sheets.{solver}.{scope}",
            f"Export sheets · experimental {solver.upper()} × {scope}",
            "wf.export_sheets",
            "export",
            "Experimental flattening matrix recipe. No algorithm/domain fallback on failure.",
            defaults={"flattening_solver": solver, "scope": scope, "level": 0},
            required=("source", "output", "flattening_config"),
            compatibility=("export_flattening",),
            runtime_requirements={
                "runtime_profile": "cpu",
                "historical_flatboi_only": solver == "slim",
                "requires": ["ct"] if scope == "patches" else [],
            },
            terminal=f"{solver}/{scope}",
        )
_recipe(
    "export.sheets.run",
    "Export sheets · from a Studio field run",
    "wf.export_sheets",
    "export",
    "export-sheets --run: reads a completed Studio field run (FIELD.json, its checkpoint, "
    "saved CT and geometry) and flattens the raw field isovalues in levels through the default "
    "render-ct sheet route. No source, level, voxel size or solver/scope: the run fixes them.",
    required=("run", "output", "levels"),
    compatibility=("export_flattening",),
    runtime_requirements={"runtime_profile": "cuda", "requires": ["cuda-resident-fp64-v1", "cuDSS"]},
    terminal="native-sheet",
    notes=("run: a completed wf.run of this project (run:<id>); levels are raw field isovalues.",),
)
_recipe(
    "export.sheets.original",
    "Export sheets · historical original global recipe",
    "wf.export_sheets",
    "export",
    "Historical global LSCM recipe; independent of field resolution.",
    defaults={"flattening_method": "original", "level": 0},
    required=("source", "output", "flattening_config"),
    compatibility=("export_flattening",),
    runtime_requirements={"runtime_profile": "cpu"},
    terminal="original",
)
_recipe(
    "export.sheets.patches.historical",
    "Export sheets · historical patches recipe",
    "wf.export_sheets",
    "export",
    "Historical patch export with its own resume and CT sampler semantics.",
    defaults={"flattening_method": "patches", "level": 0},
    required=("source", "output", "flattening_config"),
    compatibility=("export_flattening",),
    runtime_requirements={"runtime_profile": "cpu", "requires": ["ct"]},
    terminal="patches",
)

for recipe_id, title, operation, description, required in (
    (
        "spiral.calibrate",
        "Calibrate spiral",
        "wf.calibrate_spiral",
        "Estimate the umbilicus, handedness and sheet step for a field.",
        (),
    ),
    (
        "field.correct",
        "Fit field correction",
        "wf.correct_field",
        "Fit a correction from AFV fibres or verified surface patches.",
        (),
    ),
    (
        "spiral.extract",
        "Extract spiral turns",
        "wf.extract_spiral",
        "Extract an inclusive pair of turn bounds from a calibrated field.",
        ("turns",),
    ),
    (
        "range.cut",
        "Cut range into pieces",
        "wf.cut_range",
        "Partition a completed range into lattice windows with optional overlap.",
        ("range",),
    ),
):
    if operation in SPIRAL_OPERATIONS:
        _recipe(
            recipe_id,
            title,
            operation,
            "range",
            description,
            required=required,
            terminal="operation",
            notes=(RESEARCH_NOTE,),
        )

# -- ranges --------------------------------------------------------------
_recipe(
    "range.extract",
    "Range extraction · calibrated continuous W",
    "wf.extract_range",
    "range",
    "Extract a calibrated continuous W interval; decimal bounds stay strings.",
    required=("config", "w_range", "output"),
    compatibility=("range_bounds",),
    runtime_requirements={"runtime_profile": "cpu"},
    terminal="range",
)
_recipe(
    "range.join",
    "Range joining · exact compatible intervals",
    "wf.join_ranges",
    "range",
    "Join contiguous ranges and verify seams; gaps/overlaps reject.",
    required=("inputs", "output"),
    runtime_requirements={"runtime_profile": "cpu"},
    terminal="joined range",
)

# -- constant W ----------------------------------------------------------
for operation, title in (
    ("prepare", "Constant-W · prepare"),
    ("flatten", "Constant-W · flatten (Flatboi)"),
    ("import-native", "Constant-W · import native"),
    ("validate", "Constant-W · validate"),
    ("render", "Constant-W · render CT sheet"),
    ("status", "Constant-W · status"),
):
    _recipe(
        f"constant_sheet.{operation.replace('-', '_')}",
        title,
        "wf.constant_sheet_" + operation.replace("-", "_"),
        "constant_sheet",
        "Source-preserving constant-W sheet stage with its own artifacts and runtime.",
        required=tuple(
            name
            for name in {
                "prepare": ("mesh", "w", "centerline", "output"),
                "flatten": ("prepared", "output", "app_run"),
                "import-native": ("prepared", "output", "app_run", "native", "runner_sha256"),
                "validate": ("prepared", "native", "output", "reference_z"),
                "render": ("validated", "output", "config"),
                "status": ("native",),
            }[operation]
        ),
        runtime_requirements={"runtime_profile": "cpu", "requires_app_run": operation == "flatten"},
        terminal=operation,
    )

# -- atlas ---------------------------------------------------------------
_recipe(
    "sheet_atlas.build",
    "Constant-W sheet atlas · build",
    "wf.sheet_atlas_build",
    "atlas",
    "Package verified constant-W sheets; does not merge ConstantW with Legacy/Research atlas formats.",
    required=("sheets", "output"),
    runtime_requirements={"runtime_profile": "cpu"},
)
_recipe(
    "sheet_atlas.query",
    "Constant-W sheet atlas · query",
    "wf.sheet_atlas_query",
    "atlas",
    "Point lookup in one constant-W sheet atlas.",
    required=("atlas", "x", "y"),
)
_recipe(
    "sheet_atlas.verify",
    "Constant-W sheet atlas · verify",
    "wf.sheet_atlas_verify",
    "atlas",
    "Read-only atlas verification.",
    required=("atlas",),
)

# -- UVW -----------------------------------------------------------------
_recipe(
    "export.uvw",
    "Aligned UVW band · original reference",
    "wf.export_uvw",
    "uvw",
    "Diagnostic aligned W band from one original global UV map with full reference coverage.",
    required=("field_config", "reference_sheet", "levels", "source", "output"),
    compatibility=("uvw",),
    runtime_requirements={"runtime_profile": "cpu"},
    terminal="UVW/TIFXYZ band",
    notes=("Empty diagnostic coverage is not useful coverage.",),
)

# -- spiral fit ----------------------------------------------------------
_recipe(
    "export.spiral_crossings",
    "Spiral-fit crossings · from a field",
    "wf.export_spiral_crossings",
    "export",
    "Writes a winding_inference_crossings v1 store from a saved field: straight rays along the "
    "field gradient, one crossing per integer W. fit_spiral.py reads it as the manifest's "
    "winding_inference. Coordinates are spiral fit-volume voxels (ZYX).",
    required=("fit_voxel_um", "output"),
    runtime_requirements={"runtime_profile": "cpu"},
    terminal="crossings",
    notes=(
        "run: a completed field run (run:<id>), or a field_config / field descriptor instead.",
        "fit_voxel_um is the spiral fit volume's voxel size (PHercParis4: 9.6).",
        "w_range: flat list of W0 W1 pairs, one band per pair.",
    ),
)

# -- TIFXYZ --------------------------------------------------------------
_recipe(
    "tifxyz.direct",
    "Direct-field TIFXYZ · export",
    "wf.tifxyz",
    "tifxyz",
    "Experimental direct-field TIFXYZ export; Linux-only decoder/validator.",
    required=("field_run", "output"),
    compatibility=("direct_tifxyz",),
    runtime_requirements={"runtime_profile": "linux", "platform": "linux", "requires": ["libigl==2.6.3", "tifffile"]},
    terminal="TIFXYZ",
)
_recipe(
    "tifxyz.verify",
    "Direct-field TIFXYZ · verify",
    "wf.verify_tifxyz",
    "tifxyz",
    "Specific direct-field validator, not a universal TIFXYZ validator.",
    required=("output",),
    runtime_requirements={"runtime_profile": "linux", "platform": "linux", "requires": ["libigl==2.6.3", "tifffile"]},
)

# -- research / validation ----------------------------------------------
for operation_id, recipe_id, title, required in (
    (
        "wf.surface_export",
        "surface.export",
        "Surface export · level set + CT",
        ("field", "metadata", "level", "output", "pitch"),
    ),
    (
        "wf.surface_probe",
        "surface.probe",
        "Surface probe · frozen prior seed",
        ("field", "metadata", "work", "output", "app_run"),
    ),
    ("wf.surface_atlas", "surface.atlas", "Research surface atlas", ("output",)),
    (
        "wf.surface_geometry_check",
        "surface.geometry_check",
        "Surface geometry gate",
        ("output", "gate_sha256", "policy_sha256"),
    ),
    ("wf.ct_visuals", "ct.visuals", "CT visuals · frozen planes and contours", ("output",)),
    (
        "wf.patch_visuals",
        "patch.visuals",
        "Human patch residuals",
        ("field", "metadata", "patch", "patch_frame", "output"),
    ),
    (
        "wf.patch_continue",
        "patch.continue",
        "Patch continuation · disjoint output",
        ("source_export", "mesh_bundle", "source_identity_sha256", "output", "config"),
    ),
    ("wf.run_watch", "run.watch", "Internal run supervisor", ("output",)),
):
    _recipe(
        recipe_id,
        title,
        operation_id,
        "research",
        RESEARCH_NOTE,
        required=required,
        runtime_requirements={
            "runtime_profile": "cpu",
            "platform": "linux" if operation_id == "wf.surface_geometry_check" else None,
        },
    )

# -- administration ------------------------------------------------------
_recipe("admin.doctor", "Runtime doctor", "wf.doctor", "admin", "Read installed runtime and CUDA availability.")
_recipe(
    "admin.models",
    "Pinned checkpoint download",
    "wf.models",
    "admin",
    "Download and verify a pinned checkpoint into the managed model cache.",
)
_recipe(
    "admin.tifxyz_build",
    "Native predicates build",
    "wf.tifxyz_build",
    "admin",
    "Compile pinned native sources; never accepts user compilers without an admin runtime.",
    required=("backend", "output"),
    runtime_requirements={"runtime_profile": "build", "native_tools": ["c++"]},
)


def get_recipe(recipe_id: str) -> Recipe:
    try:
        return RECIPES[recipe_id]
    except KeyError as error:
        raise KeyError(f"unknown recipe: {recipe_id}") from error


def _ct_metadata_issues(parameters: dict, inputs: dict | None) -> list[Issue]:
    issues: list[Issue] = []
    metadata = (inputs or {}).get("ct") or {}
    prediction = parameters.get("prediction")
    if metadata:
        dtype = metadata.get("dtype")
        spacing = metadata.get("spacing_xyz_um")
        shape = metadata.get("shape_zyx")
        if dtype and prediction in {"qual-v2"} and dtype not in {"uint8", "|u1"}:
            issues.append(Issue("PREDICTOR_DTYPE", "Qual V2 requires uint8 CT", "prediction"))
        if (
            dtype
            and (parameters.get("fibres") or prediction in {"qual-v2", "sd2", "lasagna"})
            and dtype
            not in {
                "uint8",
                "uint16",
                "|u1",
                "<u2",
                ">u2",
            }
        ):
            issues.append(Issue("LASAGNA_DTYPE", "Lasagna requires uint8 or uint16 CT", "prediction"))
        if spacing and prediction == "qual-v2" and not parameters.get("fibres"):
            lo, hi = min(spacing), max(spacing)
            if abs(hi - lo) > 1e-6 or lo < 8.64 - 1e-6 or hi > 9.6 + 1e-6:
                issues.append(
                    Issue(
                        "QUAL_SPACING",
                        "Qual V2 requires isotropic 8.64–9.6 µm observations",
                        "stride",
                        {"spacing_xyz_um": spacing},
                    )
                )
        if shape and prediction == "qual-v2" and min(shape) < 8:
            issues.append(Issue("QUAL_SHAPE", "Qual V2 needs at least 8 samples per axis", "roi"))
    return issues


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def resolve_recipe_parameters(recipe: Recipe, parameters: dict, capabilities: Capabilities) -> dict:
    merged = {
        **{key: value for key, value in recipe.defaults.items() if value != "$required"},
        **{key: value for key, value in parameters.items() if value is not None},
    }
    if recipe.operation_id.startswith("wf.prepared_") and merged.get("engine") == "native":
        return merged  # CPU device and precision belong to the hashed recipe.
    if "device" in get_adapter(recipe.operation_id).contract["parameters"] and merged.get("device", "auto") == "auto":
        merged["device"] = "cuda" if capabilities.cuda_available else "mps" if capabilities.mps_available else "cpu"
    return merged


def validate_recipe(
    recipe: Recipe, parameters: dict, capabilities: Capabilities, inputs: dict | None = None
) -> PreflightResult:
    adapter = get_adapter(recipe.operation_id)
    merged = resolve_recipe_parameters(recipe, parameters, capabilities)
    checks = set(recipe.compatibility)
    # Recipe-only inputs never reach argv; strip them before contract validation.
    request = (
        {key: value for key, value in merged.items() if key in adapter.contract["parameters"]}
        if "prepared_field" in checks
        else merged
    )
    result = adapter.preflight(request, capabilities)
    result.effective_defaults.update(
        {key: value for key, value in request.items() if key in adapter.contract["parameters"]}
    )

    if "prepared_field" in checks:
        if not merged.get("field"):
            if not merged.get("config"):
                result.errors.append(Issue("FIELD_REQUIRED", "select an imported .npy field", "field"))
        else:
            field = (inputs or {}).get("field") or {}
            shape = field.get("shape_zyx") or []
            if field.get("kind") != "field_array":
                result.errors.append(Issue("FIELD_KIND", "only single-array .npy fields are supported", "field"))
            if len(shape) != 3 or min(shape) < 2:
                result.errors.append(
                    Issue("FIELD_SHAPE", "the field must be a 3-D ZYX array with at least two nodes per axis", "field")
                )
            if not field.get("sha256") or field.get("verification_scope") == "METADATA_ONLY":
                result.errors.append(
                    Issue("FIELD_HASH", "re-import the field with copy or upload so Studio can hash it", "field")
                )
            spacing = merged.get("spacing_xyz")
            if not (
                isinstance(spacing, list)
                and len(spacing) == 3
                and all(_finite_number(value) and value > 0 for value in spacing)
            ):
                result.errors.append(
                    Issue("FIELD_SPACING", "enter positive X, Y and Z node spacing in micrometres", "spacing_xyz")
                )
            origin = merged.get("origin_xyz")
            if not (isinstance(origin, list) and len(origin) == 3 and all(_finite_number(value) for value in origin)):
                result.errors.append(
                    Issue("FIELD_ORIGIN", "enter finite X, Y and Z origin coordinates in micrometres", "origin_xyz")
                )
            levels = merged.get("levels")
            if not (
                isinstance(levels, list)
                and 0 < len(levels) <= 4096
                and len(set(levels)) == len(levels)
                and all(_finite_number(value) for value in levels)
            ):
                result.errors.append(Issue("FIELD_LEVELS", "enter 1-4096 finite, distinct raw phi levels", "levels"))

    if "ct_source" in checks:
        source = merged.get("source")
        if not source and not (merged.get("scroll") and merged.get("scan")):
            result.errors.append(Issue("SOURCE_REQUIRED", "provide --source or --scroll/--scan", "source"))
        if merged.get("local") and not source:
            result.errors.append(Issue("LOCAL_WITHOUT_SOURCE", "--local requires --source", "local"))
    if "prediction_inputs" in checks:
        if merged.get("fibres") and merged.get("model_path"):
            result.errors.append(
                Issue("AFV_MODEL_CONFLICT", "external AFV conflicts with a fibre model path", "fibres")
            )
        if merged.get("fibres_geometry") and not merged.get("fibres"):
            result.errors.append(
                Issue("GEOMETRY_WITHOUT_AFV", "--fibres-geometry requires --fibres", "fibres_geometry")
            )
        if merged.get("lasagna_input") and (merged.get("lasagna_model_path") or merged.get("lasagna_python")):
            result.errors.append(
                Issue(
                    "LASAGNA_IMPORT_CONFLICT",
                    "imported Lasagna conflicts with inference runtime/checkpoint",
                    "lasagna_input",
                )
            )
        result.errors.extend(_ct_metadata_issues(merged, inputs))
    if "bounded_preparation" in checks:
        if not merged.get("bounded_preparation"):
            result.errors.append(
                Issue("BOUNDED_REQUIRED", "bounded recipe requires bounded_preparation", "bounded_preparation")
            )
        else:
            if merged.get("prediction") != "qual-v2":
                result.errors.append(Issue("BOUNDED_PREDICTOR", "bounded preparation requires Qual V2", "prediction"))
            if int(merged.get("stride", 1)) != 1:
                result.errors.append(Issue("BOUNDED_STRIDE", "bounded preparation requires stride 1", "stride"))
            if merged.get("fibres"):
                result.errors.append(
                    Issue("BOUNDED_FIBRES", "bounded preparation does not accept external AFV", "fibres")
                )
            if merged.get("field_spacing_um") is None:
                result.errors.append(
                    Issue("BOUNDED_SPACING", "bounded preparation requires --field-spacing-um", "field_spacing_um")
                )
            roi = merged.get("roi_lo") or merged.get("roi")
            if isinstance(roi, list) and len(roi) >= 3 and any(int(value) % 4 for value in roi[:3]):
                result.errors.append(Issue("BOUNDED_ALIGNMENT", "bounded ROI origin must be a multiple of 4", "roi"))
    if "original_flattening" in checks:
        if merged.get("surface_output") == "tifxyz":
            result.errors.append(
                Issue(
                    "ORIGINAL_TIFXYZ_CONFLICT",
                    "original flattening cannot combine with direct TIFXYZ",
                    "surface_output",
                )
            )
        if not merged.get("flattening_config"):
            result.errors.append(
                Issue("FLATTENING_CONFIG_REQUIRED", "original flattening requires a config", "flattening_config")
            )
    if "direct_tifxyz" in checks:
        if (
            capabilities.runtime_profiles.get("linux", {}).get("platform") != "linux"
            and capabilities.runtime_profiles.get("linux") is not None
        ):
            result.errors.append(Issue("RUNTIME_PLATFORM", "direct TIFXYZ requires a Linux worker", "output"))
    if "export_flattening" in checks:
        solver, scope, method = merged.get("flattening_solver"), merged.get("scope"), merged.get("flattening_method")
        if method:
            if solver or scope:
                result.errors.append(
                    Issue("FLATTENING_MIX", "historical method cannot combine with solver/scope", "flattening_method")
                )
        # Neither a method nor solver/scope: the CLI's default sheet route.
        if merged.get("field_config") and not merged.get("levels"):
            result.errors.append(Issue("LEVELS_REQUIRED", "field-config export requires levels", "levels"))
        if merged.get("mesh_bundle") and merged.get("levels"):
            result.errors.append(Issue("LEVELS_FORBIDDEN", "mesh-bundle export forbids levels", "levels"))
        if merged.get("field_config") and merged.get("mesh_bundle"):
            result.errors.append(Issue("INPUT_CONFLICT", "field-config and mesh-bundle are exclusive", "field_config"))
        if solver == "slim" or method == "original":
            if not merged.get("flattening_config"):
                result.errors.append(
                    Issue("FLATTENING_CONFIG_REQUIRED", "recipe requires a flattening config", "flattening_config")
                )
    if "range_bounds" in checks:
        bounds = merged.get("w_range")
        if isinstance(bounds, list) and len(bounds) == 2:
            try:
                left, right = (str(bounds[0]), str(bounds[1]))
                if not (
                    left.replace("-", "").replace(".", "").isdigit()
                    and right.replace("-", "").replace(".", "").isdigit()
                ):
                    raise ValueError
                if float(left) >= float(right):
                    result.errors.append(Issue("RANGE_ORDER", "w-range must have A < B", "w_range"))
            except ValueError:
                result.errors.append(Issue("RANGE_DECIMAL", "w-range bounds must be decimal strings", "w_range"))
        else:
            result.errors.append(Issue("RANGE_BOUNDS", "w-range requires exactly two bounds", "w_range"))
    if "uvw" in checks:
        levels = merged.get("levels") or []
        if not levels:
            result.errors.append(Issue("UVW_LEVELS", "UVW requires finite W targets", "levels"))
        canvas = merged.get("canvas_samples", 512)
        if not 2 <= int(canvas) <= 1024:
            result.errors.append(Issue("UVW_CANVAS", "canvas_samples must be in 2..1024", "canvas_samples"))
        workers = merged.get("workers", 1)
        if not 1 <= int(workers) <= 8:
            result.errors.append(Issue("UVW_WORKERS", "workers must be in 1..8", "workers"))
    if recipe.id == "constant_sheet.flatten" and not merged.get("app_run"):
        result.errors.append(Issue("APPRUN_REQUIRED", "Flatboi flatten requires a pinned AppRun", "app_run"))
    if recipe.id == "admin.tifxyz_build" and merged.get("backend") == "cuda" and not capabilities.cuda_available:
        result.errors.append(Issue("CUDA_UNAVAILABLE", "CUDA build requested on a host without CUDA", "backend"))
    return result


def recipe_payload(recipe: Recipe) -> dict:
    adapter = get_adapter(recipe.operation_id)
    parameters = adapter.parameter_schema()
    properties = parameters.get("properties", {})
    if recipe.operation_id == "wf.tifxyz_build":
        for name in ("compiler", "host_compiler"):
            properties[name]["readOnly"] = True
    if recipe.operation_id == "wf.patch_continue":
        properties["source_identity_sha256"]["pattern"] = "^[0-9a-f]{64}$"
    if recipe.operation_id in SPIRAL_OPERATIONS:
        # Cache and resumption are managed by the worker rather than new-run inputs.
        for name in ("cache", "resume"):
            if name in properties:
                properties[name]["readOnly"] = True
    for name, value in recipe.defaults.items():
        if value != "$required" and name in properties:
            properties[name]["default"] = value
    if "then_flatten" in properties:
        # The CLI takes a directory; Studio assigns it next to the run output.
        properties["then_flatten"] = {
            "title": "then_flatten",
            "type": "boolean",
            "description": "mesh only: after MESH_READY, run export-sheets on the bundle as a separate second "
            "step into a Studio-assigned directory next to the run output (CHAIN.json records both); "
            "flatten_cli_config, if any, is an uploaded export-sheets config",
        }
    required = set(parameters.get("required", [])) | set(recipe.required)
    return {
        "id": recipe.id,
        "title": recipe.title,
        "operation_id": recipe.operation_id,
        "category": recipe.category,
        "description": recipe.description,
        "terminal": recipe.terminal,
        "parameters": {**parameters, "required": sorted(required)},
        "defaults": {key: value for key, value in recipe.defaults.items() if value != "$required"},
        "runtime_requirements": recipe.runtime_requirements,
        "compatibility_rules": list(recipe.compatibility),
        "notes": list(recipe.notes),
        # Inputs read from an earlier completed run: input_revisions[name] = "run:<id>[/sub]".
        "run_references": {
            name: list(producers) for name, producers in RUN_REFERENCES.get(recipe.operation_id, {}).items()
        },
        "contract_version": adapter.contract.get("contract_version") or "frozen-parser",
    }
