# Mesh extractor

Sidebar → **Mesh extractor** (`/mesh-extractor`). Extracts OBJ meshes (and optionally flattened sheets) for chosen
winding levels directly through the native C++ `sprezzatura` engine (`run`, `sheets`, or `extract-sheet`), without
running any `winding-field` Python CLI command.

## Field source

Pick one source (**Refresh sources** reloads the list; the search covers every page):

- a field product from a completed or paused native C++ engine run (`engine:<run_id>/field.npy` or `*~field.npy`);
- a registered field revision (`field_array` or `field_zarr`) from [[Assets]];
- a public stream descriptor: **Public stream URL** plus an optional **Stream name**.

Legacy `run:<id>` winding-field Python sources are refused with `422 MESH_SOURCE_UNSUPPORTED`.

## Geometry

Filled from the source when it declares it; check or complete it.

| Field | Meaning |
|---|---|
| Coordinate frame | frame of the field coordinates |
| Micrometres per world unit | scale of world units |
| Origin XYZ, Spacing XYZ | field grid origin and node spacing |
| Sheet step | raw phi per winding; W × sheet step = raw phi |

## Which layers?

| Layer sampling | Fields | Rule |
|---|---|---|
| Winding levels (W) | W start, W end, W step | integers, start ≤ end, step ≥ 1 (1 = every layer). Studio shows the detected W range for `.npy` assets and engine products |
| Exact raw phi list | Raw phi levels | comma or space separated, 1 to 4096 distinct finite values |
| Exact raw phi range | Range start, end, step | finite, end ≥ start, step > 0 |

You can also tick levels one by one in the W list (search with **Search W**).

## Native C++ operation and flattening

Choose optional **CT volume** (registered asset), meshing mode (`surface-nets` or `tetra`), and optional flattening
(`slim`, `lscm`, `fibre-slim`, or `cuda-slim`). Submitting dispatches directly to `POST /v1/projects/{project_id}/engine/runs`:

- `run` (single level; `until: "mesh"` when flattening is off, or full pipeline with `slim`, `lscm`, `fibre-slim`, or authorized `cuda-slim` when flattening is on)
- `sheets` (multiple levels sorted ascending; requires CT volume and flattening enabled)
- `extract-sheet` (single level using `fibre-slim`; required for streamed Zarr sources and sheet-locked extraction)

## Launch and monitoring

Launch submits the native C++ job directly (no Python `wf.prepared_mesh` job). The page embeds the native engine
monitor (`NativeRunMonitor`), showing status, plugin SHA-256 digests, live progress and ETA, stage states, warnings,
stop control, result JSON, and downloadable engine products.
