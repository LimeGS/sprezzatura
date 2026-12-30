# Mesh flattener

Sidebar → **Mesh flattener** (`/mesh-flattener`). Flattens an `.obj` mesh directly through the native C++
`sprezzatura` engine (`operation: "run"`), without invoking the `winding-field` Python CLI. It runs as its own
engine job; the source mesh is never modified.

## Steps

1. **Source mesh**: pick either:
   - a succeeded or paused native C++ engine run and one of its `.obj` products (`engine:<run_id>/<product>`), or
   - a registered `.obj` `mesh` asset revision from [[Assets]].
2. **Optional CT texture volume**: pick a registered CT revision to sample `offsets_um` (in µm) onto the flattened
   sheet.
3. **Flattening options**:

| Mode | Description |
|---|---|
| `slim` | CPU SLIM flattening in `sprezzatura` |
| `lscm` | CPU LSCM flattening in `sprezzatura` |
| `fibre-slim` | Fibre-aligned SLIM (pins `surface_cuda` when configured on the worker) |
| `cuda-slim` | CUDA SLIM (requires `cudss` or `surface_cuda` configured on the C++ worker) |

Set `pitch_um` (default `19.2`) and `frame` (default `native/mesh`).

4. **Launch**. Studio submits `POST /v1/projects/{project_id}/mesh-flatten` (MCP `flatten_mesh`), which queues a
   native C++ engine run and opens the live `NativeRunMonitor` view.

API body (`POST /v1/projects/{project_id}/mesh-flatten`):

```json
{"run_id": "<32-hex engine run id>", "product": "mesh.obj", "flattening": "slim", "pitch_um": 19.2, "frame": "native/mesh"}
```

or pass `"mesh_revision_id": "<asset revision id>"` instead of `run_id` / `product`.

Errors: `FLATTEN_SOURCE_INVALID` (must supply exactly one of `run_id` or `mesh_revision_id`), `ENGINE_NOT_FOUND`,
`MESH_NOT_READY` (engine run not succeeded/paused or has no matching `.obj` product), `FLATTEN_RUNTIME_UNAVAILABLE`
(`cuda-slim` requested without `cudss`/`surface_cuda` configured), `FLATTEN_OPTIONS_INVALID`.
