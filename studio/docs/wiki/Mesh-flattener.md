# Mesh flattener

Sidebar → **Mesh flattener** (`/mesh-flattener`). Flattens the meshes of a finished [[Mesh extractor]] run and
exports flattened sheets (**TIFXYZ**) with the CT render. It runs as its own job; the source meshes are never
modified.

## Steps

1. **Mesh extraction**: pick a finished (Completed or Partial) Mesh extractor run. Every level's OBJ is flattened.
2. **Flattening**:

| Flattening algorithm | Variable sent | Domain | Recipe used |
|---|---|---|---|
| Default sheet route · SLIM (render-ct) | `solver=native` | Whole sheet | `export.sheets.native` |
| Experimental · SLIM matrix | `solver=slim` | `scope` = Whole sheet (`sheet`) or Patches (`patches`) | `export.sheets.slim.sheet` with `flattening_solver`, `scope` |
| Experimental · LSCM matrix | `solver=lscm` | same | same |

3. **Launch**. Studio fills `source` (the field run's original CT), `voxel_um` and `mesh_bundle`. The page
then shows the flattening job and its outputs.

Use the default route unless you are comparing lanes. The experimental lanes have no fallback when they fail.

API: `POST /v1/projects/{project_id}/mesh-flatten` with `{"run_id": "<extraction run>", "solver": "native",
"scope": "sheet"}` (MCP `flatten_mesh`).

Errors: `MESH_NOT_READY` (the extraction has not finished or has no receipt), `FLATTEN_CT_UNAVAILABLE` (the original
CT of the field run is not available), `FLATTEN_RUNTIME_UNAVAILABLE` (SLIM needs the Flatboi runtime in the CLI
image), `FLATTEN_OPTIONS_INVALID`.

Every `export-sheets` variable: [Export](Recipes-Export).
