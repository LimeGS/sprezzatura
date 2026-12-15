"""How each frozen operation is reached from Studio (recipe, run action or stage).

Shared by the API (which enforces it) and the coverage matrix (which reports it).
"""

from __future__ import annotations

from studio_contracts.snapshot import contract_path, load_contract

SPIRAL_OPERATIONS = {"wf.calibrate_spiral", "wf.correct_field", "wf.extract_spiral", "wf.cut_range"}
if contract_path().is_file():
    SPIRAL_OPERATIONS.intersection_update(load_contract().operations)

# host operation -> stage operation -> positional that receives the host run's output
STAGE_OPERATIONS: dict[str, dict[str, str]] = {
    "wf.run": {
        "wf.prepare": "run",
        "wf.fibres": "run",
        "wf.field": "run",
        "wf.mesh": "run",
        "wf.flatten": "run",
        "wf.assemble": "run",
        "wf.render": "run",
        "wf.status": "run",
        "wf.field_advice": "source",
    },
    "wf.prepared_build": {"wf.field_advice": "source"},
    "wf.scroll_plan": {"wf.scroll_tiles": "plan"},
}

# The frozen Studio B contract predates whole-scroll inference.
if contract_path().is_file() and "wf.scroll_surface" in load_contract().operations:
    STAGE_OPERATIONS["wf.scroll_plan"]["wf.scroll_surface"] = "plan"

# consumer operation -> parameter -> operations whose completed output it may read
# A reference names the producing run's output directory, or one file inside it
# (run:<id>/counted.lasagna.json) where the parameter takes a file.
RUN_REFERENCES: dict[str, dict[str, tuple[str, ...]]] = {
    # --field-prior names a completed field run (it seeds W and, with
    # --field-orientation prior-gradient, signs the sheet normals).
    "wf.run": {"lasagna_input": ("wf.scroll_counted_density",), "field_prior": ("wf.run",)},
    "wf.plan": {"field_prior": ("wf.run",)},
    # --tile-ranges: the file a completed `prepared ranges` run wrote (its output is a file).
    "wf.prepared_mesh": {"tile_ranges": ("wf.prepared_ranges",)},
    "wf.prepared_surfaces": {"tile_ranges": ("wf.prepared_ranges",)},
    "wf.field_converge": {"source": ("wf.run",)},
    # --run: a completed field run (FIELD.json and its checkpoint).
    "wf.export_spiral_crossings": {"run": ("wf.run",)},
    # --run: a completed field run whose saved inputs export-sheets infers (render-ct
    # sheet route, or --flattening-method original).
    "wf.export_sheets": {"run": ("wf.run",)},
    # FIELD_RUN: an existing run directory containing the field (its field checkpoint).
    "wf.tifxyz": {"field_run": ("wf.run",)},
    "wf.scroll_plan": {"coarse": ("wf.run",), "lasagna_input": ("wf.scroll_counted_density",)},
    "wf.scroll_merge": {"plan": ("wf.scroll_plan",)},
    "wf.scroll_render_ct": {"mesh": ("wf.prepared_mesh",)},
    "wf.scroll_site": {"renders": ("wf.scroll_render_ct",)},
}

if "wf.cut_range" in SPIRAL_OPERATIONS:
    RUN_REFERENCES["wf.cut_range"] = {"range": ("wf.extract_range", "wf.join_ranges")}
if "wf.correct_field" in SPIRAL_OPERATIONS:
    for consumer in ("wf.extract_spiral", "wf.calibrate_spiral", "wf.extract_range"):
        RUN_REFERENCES[consumer] = {"correction": ("wf.correct_field",)}

# References that read the producing run's solved field: the run must have FIELD.json.
FIELD_REFERENCES: dict[str, set[str]] = {
    "wf.run": {"field_prior"},
    "wf.plan": {"field_prior"},
    "wf.export_sheets": {"run"},
    "wf.tifxyz": {"field_run"},
    "wf.export_spiral_crossings": {"run"},
}

# Producers whose --output is one file, not a directory. Studio still assigns the run its
# output directory (the launcher binds it) and passes <directory>/<name> as --output; a
# reference to such a run names that file.
# export-spiral-crossings writes a store directory that must not exist yet (it builds
# <output>.partial next to it), so it is a named entry inside the run's directory too.
FILE_OUTPUT_OPERATIONS = {"wf.prepared_ranges": "ranges.json", "wf.export_spiral_crossings": "crossings"}

# Operations launched by a lifecycle action of an existing run.
ACTION_OPERATIONS = {"wf.resume": "resume"}

# Console tools whose own parser the frozen contract does not capture yet; Studio
# cannot build their argv until the contract is re-frozen with the parser.
PENDING_CONTRACT: dict[str, str] = {}

# Never accepted from a client: they name files or programs the CLI would load.
FORBIDDEN_PARAMETERS = {"_cli_config", "executable"}

# Per operation, never accepted from a client either. `field-converge --resume`
# continues SOURCE in place, which is another run's workspace.
OPERATION_FORBIDDEN_PARAMETERS: dict[str, set[str]] = {"wf.field_converge": {"resume"}}
for operation in SPIRAL_OPERATIONS:
    OPERATION_FORBIDDEN_PARAMETERS[operation] = {"cache", "resume"}


def stage_host(operation_id: str) -> str | None:
    hosts = stage_hosts(operation_id)
    return hosts[0] if hosts else None


def stage_hosts(operation_id: str) -> list[str]:
    return [host for host, stages in STAGE_OPERATIONS.items() if operation_id in stages]
