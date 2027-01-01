# Local workflow tools over MCP

Use a trusted client and a private directory. Read the [trust boundary](#trust-boundary)
before starting the native stdio server. The example makes a synthetic
recipe, a CT file and a completed workflow in a new directory.

```sh
sprezzatura demo --output local-demo
sprezzatura mcp --root local-demo
```

Set the MCP client's executable to `sprezzatura` and arguments to
`["mcp", "--root", "/absolute/path/to/local-demo"]`. The client communicates
over standard input and output. Use one UTF-8 JSON-RPC 2.0 message per
line. Limit each input line to 1 MiB. For other limits, see
[JSON input](../tutorials/native-workflow.md#json-input).

## Start a session

1. Send `initialize` with a string `protocolVersion`. Use a string or
   signed 64-bit integer request ID.
2. Examine the returned version. The server recognizes `2024-11-05`,
   `2025-03-26`, `2025-06-18` and `2025-11-25`. For another version,
   the server replies with `2025-11-25`.
3. If the client supports the returned version, send
   `notifications/initialized` without an ID.
4. Send `tools/list` to examine argument schemas. Use `tools/call` with
   `name` and an optional `arguments` object. Omitted arguments default
   to an empty object.

The server handles one request at a time. It accepts `ping` before and
after initialization. Notifications cannot execute tools. End the input
stream to close the server. The server does not support batches, progress
events or asynchronous cancellation.

## Tools

<!-- BEGIN GENERATED MCP TOOLS -->
The native stdio server exposes 70 local CPU tools across 6 families.
Regenerate these tables with `python3 python/sprezzatura/docs_tools/generate_mcp_docs.py` after a change to `apps/native/mcp.cpp` or `apps/native/catalogue.json`.

### Core workflow tools (6)

| Tool | CLI command | Required arguments | Optional arguments | Purpose |
| --- | --- | --- | --- | --- |
| `doctor` | [`doctor`](diagnostics.md) | None | None | Report native runtime identity. |
| `plan` | [`plan`](../tutorials/native-workflow.md) | `config` | None | Read a local recipe and list workflow stages. |
| `run` | [`run`](../tutorials/native-workflow.md) | `config`, `output` | `until`, `iterations` | Run a local recipe into a new directory. |
| `resume` | [`resume`](../tutorials/native-workflow.md) | `output` | `until`, `iterations` | Continue an existing workflow. Session iteration limits are absolute. |
| `verify` | [`verify`](../tutorials/native-workflow.md) | `output` | `chunk` | Check the workflow and numerical results. |
| `status` | [`status`](../tutorials/native-workflow.md) | `output` | None | Read the stage history. |

### Diagnostics, host inspection and observability (8)

| Tool | CLI command | Required arguments | Optional arguments | Purpose |
| --- | --- | --- | --- | --- |
| `resources-inspect` | [`resources inspect`](../guides/operations/native-events.md) | None | None | Inspect local CPU, memory, and device resources. |
| `logs` | [`logs`](../guides/operations/native-events.md) | None | `output`, `log`, `level`, `attempt`, `stage`, `component`, `json`, `heartbeats` | Read filtered timestamped log records from a local event log. |
| `monitor` | [`monitor`](../guides/operations/native-events.md) | None | `output`, `log` | Read one status snapshot from a local event log. |
| `report` | [`report`](../guides/operations/native-events.md) | None | `output`, `log` | Summarise a local event log. |
| `hash` | [`hash`](../tutorials/native-workflow.md) | `source` | None | Compute SHA-256 of a local file or directory. |
| `inspect` | [`inspect`](../tutorials/native-workflow.md) | `source` | None | Report the shape of a local array. |
| `verify-tifxyz` | [`verify-tifxyz`](../tutorials/native-volume.md) | `source` | None | Verify a local TIFXYZ directory. |
| `demo` | [`demo`](../tutorials/native-volume.md) | `output` | None | Run the synthetic planar self-test into a new directory. |

### Scroll, prepared, sheets, reconstruct and benchmark workflows (13)

| Tool | CLI command | Required arguments | Optional arguments | Purpose |
| --- | --- | --- | --- | --- |
| `scroll-plan` | [`scroll plan`](../guides/field/native-scroll.md) | `config` | None | Plan a whole-scroll sweep grid without running. |
| `scroll-prepare` | [`scroll prepare`](../guides/field/native-prepare-grid.md) | `config`, `output` | None | Prepare a whole-scroll grid. |
| `scroll-solve` | [`scroll solve`](../guides/field/native-prepare-grid.md) | `config`, `output` | `sweeps`, `keep_sweeps` | Run whole-scroll Schwarz sweeps. |
| `scroll-run` | [`scroll run`](../tutorials/native-volume.md) | `config`, `output` | `sweeps`, `keep_sweeps` | Prepare, solve and project a whole scroll. |
| `scroll-tiles` | [`scroll tiles`](../guides/field/native-scroll.md) | `config`, `output` | `iterations` | Run tiled scroll solves. |
| `scroll-verify` | [`scroll verify`](../guides/field/native-stream-verify.md) | `output` | `config`, `chunk` | Verify a scroll merge or sweep run. |
| `scroll-merge` | [`scroll merge`](../guides/field/native-scroll.md) | `config`, `output` | None | Merge solved tiles into a single field. |
| `sheets` | [`sheets`](../guides/surfaces/native-sheets.md) | `config`, `output` | `iterations` | Extract multiple surface sheets from one recipe. |
| `prepared-build` | [`prepared build`](native.md) | `config`, `output` | `iterations` | Build a prepared CPU session from observations. |
| `prepared-resume` | [`prepared resume`](native.md) | `output` | `until`, `iterations` | Resume a prepared CPU session. |
| `prepared-verify` | [`prepared verify`](native.md) | `output` | `chunk` | Verify a prepared CPU session. |
| `reconstruct` | [`reconstruct`](../guides/field/native-reconstruct.md) | `ct`, `voxel_um`, `output` | `guards`, `flatten`, `sheet_lock`, `spiral`, `audit`, `level`, `pitch_um`, `tiff_compression_level`, `write_npy`, `until` | Run a CPU flag-driven reconstruction pipeline. |
| `benchmark` | [`benchmark`](../guides/operations/benchmark.md) | `output` | `mode`, `ct`, `seconds`, `mesh_nodes`, `sheet_lock`, `keep` | Run a local CPU multi-stage performance benchmark. |

### Standalone mesh, pyramid and field utilities (5)

| Tool | CLI command | Required arguments | Optional arguments | Purpose |
| --- | --- | --- | --- | --- |
| `consensus` | [`consensus`](consensus.md) | `config`, `output` | None | Evaluate consensus residual against constraints. |
| `decimate-obj` | [`decimate-obj`](../guides/surfaces/native-pyramid.md) | `input`, `factor`, `output` | None | Decimate an OBJ mesh. |
| `cut-handles` | [`cut-handles`](../guides/surfaces/native-handles.md) | `input`, `output` | `collar` | Cut mesh handles. |
| `build-pyramid` | [`build-pyramid`](../guides/surfaces/native-pyramid.md) | `component`, `output` | None | Build a Deep Zoom image pyramid. |
| `recover-field` | [`recover-field`](../guides/field/native-recovery.md) | `config`, `output` | None | Recover a field from checkpoints. |

### Geometry operations (13)

| Tool | CLI command | Required arguments | Optional arguments | Purpose |
| --- | --- | --- | --- | --- |
| `orient-grid` | [`orient-grid`](native-orientation.md) | `config`, `output` | None | Reorder a surface grid and column ranges. |
| `classify-predicates` | [`classify-predicates`](native-predicates.md) | `config`, `output` | None | Classify CPU geometry predicates. |
| `assemble-patches` | [`assemble-patches`](../guides/surfaces/native-patches.md) | `config`, `output` | None | Assemble flattened mesh charts. |
| `scroll-site` | [`scroll site`](native-orientation.md) | `config`, `output` | None | Build a static scroll viewer site. |
| `micrometre-mesh` | [`micrometre-mesh`](native-orientation.md) | `config`, `output` | None | Scale mesh positions to micrometres. |
| `mesh-ct-chunks` | [`mesh-ct-chunks`](native-orientation.md) | `config`, `output` | None | List CT chunks intersecting mesh triangles. |
| `choose-human-seed` | [`choose-human-seed`](native-orientation.md) | `config`, `output` | None | Select an interior human seed. |
| `save-cuts` | [`save-cuts`](native-orientation.md) | `config`, `output` | None | Record chart cuts from face ownership. |
| `materialize-predictions` | [`materialize-predictions`](native-orientation.md) | `config`, `output` | None | Assemble supported probability tiles. |
| `mesh-store` | [`mesh-store`](native-orientation.md) | `config`, `output` | None | Join keyed mesh tiles into a verified store. |
| `stream-triangles` | [`stream-triangles`](native-orientation.md) | `config`, `output` | None | Export ordered XYZ batches from a mesh store. |
| `build-ranges` | [`build-ranges`](native-orientation.md) | `config`, `output` | None | Index supported extrema of field chunks. |
| `query-ranges` | [`query-ranges`](native-orientation.md) | `config`, `output` | None | Query indexed chunk bounds for a crop. |

### Local scientific config-driven operations (25)

| Tool | CLI command | Required arguments | Optional arguments | Purpose |
| --- | --- | --- | --- | --- |
| `extract-sheet` | [`extract-sheet`](../guides/surfaces/native-sheet-extract.md) | `config`, `output` | None | Extract a sheet-locked, fibre-aligned surface mesh and CT raster. |
| `multi-turn` | [`multi-turn`](../guides/surfaces/native-sheet-extract.md) | `config`, `output` | None | Run joint multi-turn maps, CT/HV tracking, CT surfaces, or hybrid fusion. |
| `calibrate-spiral` | [`calibrate-spiral`](../guides/surfaces/native-calibration.md) | `config`, `output` | None | Calibrate spiral umbilicus, handedness and phase. |
| `correct-field` | [`correct-field`](../guides/field/native-correction.md) | `config`, `output` | None | Apply spiral field correction. |
| `export-spiral-crossings` | [`export-spiral-crossings`](../guides/surfaces/native-crossings.md) | `config`, `output` | None | Export spiral ray crossings. |
| `export-uvw` | [`export-uvw`](../guides/surfaces/native-uvw.md) | `config`, `output` | None | Export UVW reference maps. |
| `spiral-quality` | [`spiral-quality`](../guides/surfaces/native-spiral-quality.md) | `config`, `output` | None | Evaluate spiral turn quality metrics. |
| `audit-surface` | [`audit-surface`](../guides/surfaces/native-surface-audit.md) | `config`, `output` | None | Audit an extracted TIFXYZ surface against field and CT. |
| `extract-range` | [`extract-range`](../guides/surfaces/native-range.md) | `config`, `output` | None | Extract an isosurface over a field level range. |
| `join-ranges` | [`join-ranges`](../guides/surfaces/native-range.md) | `config`, `output` | None | Join extracted level range meshes. |
| `cut-range` | [`cut-range`](../guides/surfaces/native-range.md) | `config`, `output` | None | Cut a level range mesh into pieces. |
| `prepare-chart` | [`prepare-chart`](../guides/surfaces/native-disk.md) | `config`, `output` | None | Prepare a mesh chart for flattening. |
| `export-lasagna` | [`export-lasagna`](../guides/surfaces/native-product-export.md) | `config`, `output` | None | Export lasagna OME-Zarr layers. |
| `tifxyz-guide` | [`tifxyz-guide`](../guides/surfaces/native-guide.md) | `config`, `output` | None | Project a TIFXYZ guide surface. |
| `field-topology` | [`field-topology`](../guides/surfaces/native-topology.md) | `config`, `output` | None | Compute field topology charts. |
| `split-charts` | [`split-charts`](../guides/surfaces/native-surface-charts.md) | `config`, `output` | None | Split a mesh into connected charts. |
| `recover-chart` | [`recover-chart`](../guides/surfaces/native-chart-recovery.md) | `config`, `output` | None | Recover a flattened chart checkpoint. |
| `recover-tiles` | [`recover-tiles`](../guides/surfaces/native-chart-recovery.md) | `config`, `output` | None | Recover tiled render exports. |
| `solve-arrival` | [`solve-arrival`](../guides/models/native-arrival.md) | `config`, `output` | None | Solve arrival times on a sheet domain. |
| `query-uvw` | [`query-uvw`](../guides/surfaces/native-uvw-query.md) | `config`, `output` | None | Query UVW coordinates against a reference mesh. |
| `split-afv` | [`split-afv`](../guides/field/native-split-afv.md) | `config`, `output` | None | Split an AFV fibre archive. |
| `export-afv` | [`export-afv`](../guides/surfaces/native-product-export.md) | `config`, `output` | None | Export an AFV fibre archive. |
| `split-fibres` | [`split-fibres`](../guides/models/native-evaluation.md) | `config`, `output` | None | Split fibre traces into partitions. |
| `split-geometry` | [`split-geometry`](../guides/models/native-evaluation.md) | `config`, `output` | None | Split geometry definitions. |
| `splice-turns` | [`splice-turns`](../guides/surfaces/native-splice.md) | `config`, `output` | None | Splice consecutive spiral turns. |

<!-- END GENERATED MCP TOOLS -->

For `verify` an optional integer `chunk` from 1 to 65536 requests
[windowed residual evaluation](../guides/field/native-stream-verify.md). The server accepts
frozen predictions. It exposes no provider invocation or command selection.

Both `run` and `resume` accept an optional `until` stage from the plan.
For CPU solver sessions, `iterations` sets an absolute budget from 0 to
1,000,000. The first text block of a successful call contains the native
JSON result. Parse that text to distinguish `PAUSED` from `COMPLETE`.
A pause is a successful tool call.

| Failure | Response |
| --- | --- |
| Invalid JSON, duplicate key or oversized line | JSON-RPC error −32700. The server discards the line. |
| Invalid request or tool request before initialization | JSON-RPC error −32600 |
| Unknown method after initialization | JSON-RPC error −32601 |
| Unknown tool or invalid parameter structure with a valid ID | JSON-RPC error −32602 |
| Known tool rejects an argument, path or workflow | A tool result with `isError` true and a text diagnostic |

If a tool fails during a write, examine the workspace before retrying.
Use `status` to examine committed history and `verify` to recheck results.

## Example exchange

A minimal client exchange with the example directory follows. Send each
line after the preceding request has completed. Notifications receive no
reply.

```jsonl
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"local","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"plan","arguments":{"config":"recipe.json"}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"run","arguments":{"config":"recipe.json","output":"second","until":"prepare"}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"resume","arguments":{"output":"second"}}}
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"verify","arguments":{"output":"second"}}}
```

## Trust boundary

A client can consume CPU time and disk space, examine local artifacts,
make new workflows and advance existing ones.
Use a dedicated, private root with no secrets. Keep its contents, parent
directories and mount points under your exclusive control while the server
is running. The adapter checks application paths. It cannot isolate the
server from writers that can replace directories or make hard links.

Configuration and output names resolve from the root. Recipe inputs
resolve from the recipe's directory. Absolute paths must stay inside
the root. Use regular local files and directories. Avoid hard links.

The adapter rejects parent traversal, symlinks and special input tree
entries. It only accepts CPU recipes and offers no remote input service.
Before recovery, the adapter rechecks the saved run base, recipe
sources and existing output tree. Keep local inputs available. The server offers no command execution, network staging
or arbitrary file retrieval tools.

On each tool call, the server sets `WF_CONFINED_PLUGINS=1` and
`WF_REQUIRE_EXPLICIT_PLUGINS=1` for the duration of the call. This
confines plugin paths and requires explicit plugin declarations.

Run `bash tests/scripts/native-mcp.sh /path/to/sprezzatura` to exercise the
native workflow and the protocol and path rejection cases offline.
