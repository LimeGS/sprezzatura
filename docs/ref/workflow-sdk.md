# In-process workflow SDK (C, C++ and Python)

For a local integration, start with [Build and install](#build-and-install).
Use the [C and C++ calls](#c-and-c) or [Python wrappers](#python).
See [Commands and configuration](#commands-and-configuration) for cancellation and compatibility.
Use [isolated jobs](#isolated-python-jobs) for a worker queue.

## Remote Studio projects

Build the CLI and shared library with `WF_WORKFLOW=ON` and `WF_CURL=ON`.
The default offline build lists the two commands. It rejects requests before it connects. These commands are clients of Studio's stateless MCP endpoint.
They do not add worker operations or start the local stdio server.

Set `SPREZZATURA_STUDIO_URL` to a trusted HTTPS origin such as
`https://studio.example.org` and supply `SPREZZATURA_STUDIO_TOKEN` through
the process environment. Use the raw bearer token without the `Bearer` prefix.
For a private certificate authority, set `SPREZZATURA_STUDIO_CA_BUNDLE`
in the client environment to the trusted PEM bundle path. The client
still verifies the server certificate and hostname.

For a development server on `http://127.0.0.1:PORT` or `http://[::1]:PORT`,
set `SPREZZATURA_STUDIO_USER` instead of the token. HTTP loopback accepts
only a development user. Bearer tokens require HTTPS. The client rejects
incompatible identities before opening a connection.

The client accepts an optional `/mcp` suffix. The client verifies TLS, bypasses
proxies and refuses redirects. Keep the process environment stable during calls.
Use separate processes for concurrent identities. Protect request and output files.

1. Run `sprezzatura remote list` to obtain `tools` with their `inputSchema`.
   Studio determines the available operations and enforces access at call time.
2. Save the arguments in a private JSON file, for example
   `{"path":{"project_id":"PROJECT_ID"}}`. Run
   `sprezzatura remote call --tool get_project --file request.json --correlation request-123`.
   `--arguments` accepts an inline JSON object visible in the process list.
   Omit the two options for `{}`. Use files for large uploads.
3. Supply `path`, `query`, `headers`, `body` and `body_base64` as specified by
   the tool. Keep revision IDs, confirmations and idempotency keys.
   For `append_chunk`, send up to 1 MiB of decoded bytes and `X-Upload-Offset`.
4. Follow the pagination cursors. Use `Range` and `If-Range` for binary reads.
   Set correlation with `--correlation`. Identity overrides are refused.

Calls return Studio's `structuredContent` with `status`, `headers` and
`body` or `body_base64`. Binary responses, including status 206, require a
canonical Base64 string with standard alphabet, padding and zero unused bits.
For a single range with status 206, the decoded byte count must match the inclusive interval in `content-range`.
The interval must fit the reported total.

For multiple ranges, the client checks the total `content-length` and
returns the complete multipart body. Parse each part using the boundary
in `content-type`.
Exit 1 includes Studio refusals. Read the result
even on failure.

A transport HTTP error returns `status` and `body` (null
for non-JSON). A JSON-RPC error keeps its envelope. A tool error without
structured content keeps the MCP result. Transport or parsing failures can
leave the result empty.

The MCP request limit is 4 MiB. The client accepts
up to 16 MiB of response JSON, including the duplicate MCP text content.
Connection and total timeouts are 15 and 120 seconds. There is no automatic
retry.

SIGINT, `sz_cancel_v1` and Python `workflow.cancel()` interrupt the
transfer at the next curl progress callback and return 130. This does not
cancel work already accepted by Studio. If a mutation stops unexpectedly, examine the project state before you try again.

| Interface | Discovery | One request |
| --- | --- | --- |
| C | `sz_run_v1` with `{"remote","list"}` | Pass `{"remote","call","--tool",name,"--arguments",json}` and count 6. Free the two output slots with `sz_free_v1`. |
| C++ | `sprezzatura::remote_list()` | `sprezzatura::remote_call(name, json, correlation)` returns `Result`. |
| Python | `commands.remote_list().data` | `commands.remote_call(tool=name, arguments=mapping, correlation=cid, check=False)` returns `Result`. Examine `code` and `data`. |

For named methods, save the authenticated list as `tools.json`. From the
repository root run `python3 python/sprezzatura/generate_commands.py --studio tools.json NEW_DIRECTORY`.
This writes `studio_client.h`, `studio_client.hpp` and `studio_client.py` in
a new directory. For `get_project` the entry points are `sz_studio_get_project`,
`sprezzatura::studio::call_get_project` and `call_get_project`. C and C++ use an argument structure for each tool with JSON and correlation.

For no correlation, use NULL or an empty value in C. In C++, use an empty value. Tools with hyphens use `encoded_` followed
by the lowercase hexadecimal bytes of the initial name in generated identifiers.

The generator also escapes names with that prefix and names that could conflict
with generated types or reserved identifiers. Requests keep the initial name.
Python uses a `TypedDict` for the tool's argument groups.
Nested values follow the deployed schema. Regenerate after a server upgrade.

### Acceptance checks

Before you rebuild the two targets, run `python3 python/sprezzatura/generate_commands.py`. Examine the offline refusal with `WF_CURL=OFF`. With curl enabled,
set `SPREZZATURA_LIBRARY` and `SPREZZATURA_CLI` to the matching build and run
`python3 python/sprezzatura/tests/remote_sdk.py` with the SDK on `PYTHONPATH`.
The loopback fixture checks transport only.

For deployment acceptance compare each listed schema to Studio `tools/list`
and the user routes in OpenAPI. Exclude `/v1/workers`. Use isolated project
fixtures for each mutation and repeat with administrator, editor, viewer and
outsider identities. Compare direct HTTP, MCP and all four local clients for
status, error code, correlation, body, revision and project effects. Exercise
stale confirmations, repeated idempotency keys, upload offsets, page boundaries
and reconstructed download bytes. Verify that denied calls leave state unchanged.

## Isolated Python jobs

Studio Web and authenticated MCP share the project API. Studio authorizes and stages
revision files. `sprezzatura.worker.WorkerQueue` checks the consumer identity,
builds the assignment, publishes it and verifies completion and product hashes.
The C++ worker performs scientific validation and runs outside the HTTP process.

Use `capabilities()` for the supported subset. The binding generator reads `queue`
and `queue_excluded_options` from the native catalog. Rebuild the worker after changes.

For `hash`, `inspect` and `verify-tifxyz`, use a recipe with a single
`source` name. Bind that name to a project revision. `plan` accepts CPU
recipes and bindings for `run`. For isolated worker jobs with
`workspace_only: true`, CUDA field solves (`cuda_sha256`) are authorized on
`run`, `verify`, `resume`, `reconstruct` and `benchmark` with explicit
`mode: "resident"`, `device: "cuda:0"` and FP64 PCG using either `jacobi` or
`geometric` preconditioners. GPU surface (`surface_cuda_sha256`) and cuDSS
(`cudss_sha256`) plugins are authorized on `run`, `verify`, `resume`,
`sheets`, `extract-sheet`, `reconstruct` and `benchmark`; see
[Native scientific worker](native-worker.md#optional-cuda-field-solver).

`scroll plan` computes the layout from
the recipe and accepts an empty binding object. These queries and the
[consensus evaluation](consensus.md) produce one terminal result. Before you submit a continuation, look for `resume` and `verify` in `capabilities()`.

### Geometry operations

Use the command words below with `sz_run_v1` in C or `sprezzatura::run`
in C++. Supply `--config` and `--output`. Python uses `commands` with
`config` and `output`. Studio HTTP and MCP use the command name as the
operation and the configuration as the recipe.

| Static C++ call | Command | Python | Result |
| --- | --- | --- | --- |
| `GridLayout::catalog`, `apply`, `column_ranges`, `orientation_metadata` | [orient-grid](native-orientation.md) | `orient_grid` | Grid, ranges and reversal flags |
| `assemble_patches` | [assemble-patches](../guides/surfaces/native-patches.md) | `assemble_patches` | Welded OBJ charts, seam links, poses and translations |
| `classify_predicates` | [classify-predicates](native-predicates.md) | `classify_predicates` | Signed codes in row order |
| `scroll_site` | [scroll site](native-orientation.md) | `scroll_site` | Viewer, level index and image pyramids |

For a resident batch, `sz_classify_predicates_v1` and Python
`workflow.classify_predicates` call the CPU filter. `wf_cpu_filter` is the
kernel linkage symbol. Use the versioned entry point for ABI status codes.

Bind each distinct revision root once. For example, `batch/left.obj` and
`batch/right.obj` share the `batch` binding. This also applies to the source
queries and consensus inputs. Empty path components, `.` and `..` are invalid.
`scroll plan` takes no input revisions.

#### Static C++ coverage (SDK-8)

At `b16108f`, `estaticas-cpu.json` and `estaticas-curl.json` each record
`PASS` for the same three sources linked against the installed
`Sprezzatura::workflow` target. The SHA-256 of each source matches across
the two inventories. These results cover static C++ calls only. The command
routes above come from the [geometry dispatcher](../../apps/native/geometry.cpp).

| Source | Calls covered by a command | What to compare |
| --- | --- | --- |
| [orientation.cpp](../../engine/tests/orientation.cpp) | `orient-grid`, `scroll site` and the nine operations below | Compare sample order, half-open ranges and reversal flags. For the viewer, compare levels, DZI tiles and escaped title under `site/`. |
| [patches.cpp](../../engine/tests/patches.cpp) | `assemble-patches` | Compare edge counts, links, component fits, translations and welded UV coordinates. |
| [predicates.cpp](../../engine/tests/predicates.cpp) | `classify-predicates` | Compare each signed code for `coverage`, `orientation` and `contact` in input order. |

The following calls serve individual steps. The command controls the
intermediate state. Use the static API to exercise each step independently.

| C++ call | Command scope |
| --- | --- |
| `GridLayout::spiral()` | Use `orient-grid` with `ACW` and omit the scan direction for the same sample order. |
| `GridLayout::from_metadata(meta)` | The C++ reader handles legacy defaults and explicit reversal flags. `orient-grid` derives flags from sense and scan direction and cannot validate an existing metadata document. |
| `seam_links(charts)` | `assemble-patches` derives links from source IDs and emits them in `assembly.json`. A failed fit prevents publication. |
| `fit_poses(charts, links, component)` | Assembly chooses connected components and records their fits. Only the static call accepts a caller-selected component and links. |
| `seam_targets(charts, links, fit)` | Assembly computes targets from its own fit. The target map stays in memory. |
| `weld_chart(mesh, pose, targets)` | Assembly publishes the packed charts. Only the static call accepts arbitrary fixed targets for a single chart. |

The following [orientation calls](../../engine/include/wf/orientation.hpp)
share the [versioned geometry recipes](native-orientation.md#command-recipes).
Use the command name with hyphens replaced by underscores in Python.
In Studio, `data~` precedes the product path and `~` replaces each `/`.
For example, download `data~store~MESH.json` and the other `store` files
into one directory before binding it to `stream-triangles`.

| Static C++ call | Command and comparison |
| --- | --- |
| `micrometre_mesh` | `micrometre-mesh`: compare scaled vertices, origin, spacing and umbilicus. |
| `mesh_ct_chunks` | `mesh-ct-chunks`: compare sorted ZYX indices for the requested margin. |
| `choose_human_seed` | `choose-human-seed`: compare the selected sample, center and exclusion mask. |
| `save_cuts` | `save-cuts`: compare global edges, chart pairs and labels. |
| `materialize_predictions` | `materialize-predictions`: compare V,H order, support and tile coverage. |
| `MeshStore::add`, `MeshStore::finish` | `mesh-store`: add tiles in order, check shared keys and compare the receipt, OBJ and triangle blocks. |
| `stream_triangles` | `stream-triangles`: compare one numbered array per callback. A failed final verification prevents publication of each batch. |
| `build_ranges` | `build-ranges`: compare the index, source hashes and receipt digest. |
| `load_ranges`, `FieldRanges::tile_bounds`, `FieldRanges::validate_region` | `query-ranges`: verify the index, compute the union of intersecting chunk extrema and recheck source hashes and crop bounds. Empty support returns `null`. |

The [SDK tests](../../python/sprezzatura/tests/workflow_sdk.py) exercise
these recipes. The [worker tests](../../tests/scripts/native-worker.sh)
compare the mesh store and exported batches with direct CPU files.

The fixture uses `parse_json`, `read_json`, `load_array`, `save_array`
and `read_obj` to prepare inputs or examine products. These checks do
not establish standalone file conversion coverage.

### Project operations

Use `inputs` to bind local names to verified project revisions. A path
inside a directory revision starts with its local name. The worker owns
the output directory. Terminal operations return a result and list only
the files approved for that operation. Download a file by its listed name.

Studio limits incoming HTTP JSON and MCP messages to 4 MiB on the wire.
Studio measures the supplied request body as compact UTF-8 JSON, including
the input bindings and controls. The limit is 1,048,576 bytes. HTTP and MCP
omit spaces between keys and values for this measurement. If the envelope
would exceed the limit, set `recipe` or `source` to
`{"schema":"sprezzatura-revision-v1","revision_id":"ID"}`.
Studio checks the project, file size and SHA-256 before decoding the file.

Each file and its compact document must fit the same 1 MiB limit.
The status records `document_revisions` and the digest of the compact
document consumed by the worker. For an `export-afv` recipe revision,
the worker consumes the initial verified bytes. Their SHA-256 fixes
`config_sha256`, `uuid` and `export_identity`. Nested revision references are invalid.

For grid recipes, bind standalone JSON files by the names in
`winding_manifest`, `prediction_receipt`, `fibres.winding_manifest` or
`fibres.geometry`. A descriptor uses its `path`. For a paged manifest,
bind the directory containing the manifest and its pages. A matching
frame name does not declare an input.

The worker keeps restart files, configurations and internal manifests private.
When `recover-field` makes a restart, Studio also publishes a portable
`data~restart.json` for `scroll solve`. Bind the recovered `field.npy`,
`observed.npy`, `target.npy` and `weights.npy` under those names. If the
recipe includes `fixed.npy` or `constraints.npz`, bind the initial
revisions under those names too.

The recipe keeps all input SHA-256
values. The private `solve.json` uses the worker's absolute paths.
`list_products` checks file sizes and digests against the publication.

The product `name` keeps the sheet, tile or volume path. `stage` identifies
the producing stage, such as `mesh`, `render`, `solve` or `stitch`. A
terminal operation without a stage uses the operation name.

Use its `next_cursor` for the next page. A change of attempt requires a new
listing. A partial listing can include data from committed stages before
the pause. The final sweep requires a sealed solution. A sealed stitched
sheet includes `complete~stitched~mesh.obj` and the TIFXYZ directory.
Replace `~` with `/` to reconstruct nested paths, including `meta.json`
and `VERIFIED.json` for `verify-tifxyz`.

- `doctor` takes an empty recipe and empty bindings.
- `wfrows` takes `schema: "wfrows-v1"`, `input` and an `action` from the
  [prepared protocol](native.md). Use `session` for an existing session,
  `generation` for `restart` and `seed` for `seed`. For `solve`, `resume`
  and `resume-to`, supply `iterations` and optionally `events`. The latter
  two actions advance a private copy. `resume-to` uses an absolute target.
- For `wfrows`, use `amg`, `spill_rows`, `block_size`, `workers` and `coarse_factor`
  as applicable. `canonical` publishes `data~canonical.wfrows`.
- In Studio, select a successful `wfrows` action from the same project. Use `solve`, `resume`, `resume-to`, `seed` or `restart`.
  In `inputs`, bind the session name to `wfrows:<run_id>`. For example, use `"session":"prior"` in the
  recipe and `"prior":"wfrows:<run_id>"` alongside the input revision.
  Studio checks the copy against `session_sha256` before admission.
  Snapshot and verification leave the source session unchanged.
- For `wfrows` arrays of up to 65,536 elements, the result includes `field` or
  `batch_ends`. For larger arrays, `field_product` or `batch_ends_product`
  names a JSON array for download by byte range. A failed convergence
  check on `verify` returns `AUDIT_FAILED`. Its field is diagnostic data.
- `infer` and `infer-tiles` take `config`, `checkpoint`, `model` and an
  optional `device` (default `cpu`). Use `sd2` or `winding-surface`.
  `infer-tiles` also accepts `fibre-maps`. For `fibres` and `winding`,
  omit `model` and optionally bind `precision_profile`. For `winding`
  also bind `plan` to the plan file or a directory with `PLAN.json`
  and its pages. The [queue policy](native-worker.md#optional-project-operations)
  selects the provider and approves checkpoint digests.
- `fetch-zarr` takes a `config` object and either a `cache` directory
  revision with `FETCH.json` or an explicit `online: true` request.

### Inline CT options

For `run` and `plan`, `recipe` can contain the inline CLI options.
Use the option names without `--`. `inline_options` in the catalog lists
the accepted names and types. Supply `source`, `voxel-um`, `sheet-step`,
`frame` and `calibration`. Bind `source`, `fibres` and `fibres-geometry`
to project revisions when present.

Keep `iterations` and `until` outside
the recipe. The worker owns the output directory.

For a single-block Schwarz solve with zero halo, use an expanded recipe
with `grid.shape_zyx`. The queue cannot establish that the inline CT fits
one block during admission. See the [integration review](../migration/STATUS.md#integration-review-and-paris4-preparation)
for this limitation and the open inference and fetch response schema issues.

```json
{
  "schema": "sprezzatura-inline-v1", "source": "ct.npy",
  "voxel-um": 1, "sheet-step": 1, "frame": "test",
  "calibration": "synthetic", "mode": "session"
}
```

The CLI and SDK accept this document as `--config`. The native reader
derives the ZYX shape from the selected CT and uses the same translation
as `--source`. The run stores the expanded `sprezzatura-native-v1` recipe.
Before `Reconstruction` and `PreparedRun` resume or verify a job with a source recipe, they check the effective recipe digest.
The native plan supplies this digest.

Before advancing an unfinished session, they read the verified cursor
and reject a lower absolute target without changing the log or staging.
The file and direct options use the same source spelling relative to the
recipe base. A path such as `batch/ct.npy` uses the `batch` revision.
`plan` lists the available stages. To run a single stage in Studio, select
`run` and set `until` to that stage. For `export-sheets` and `prepared
surfaces`, use `render` with sampling CT or `flatten` without CT.

```python
from sprezzatura.worker import Controls, WorkerQueue

# root and folder are absolute private paths. Stage the CT under folder/work first.
client = WorkerQueue(root, binary_sha256)
client.check_runtime()
controls = Controls(until="field")
metadata = client.prepare(folder, "run", recipe, None, controls)
attempt = client.submit(folder, metadata)
state = client.status(folder)
```

`prepare` records the initial controls in the metadata. `submit` uses them
when omitted and rejects conflicting controls before publication. Each
continuation has its own controls. `keep_sweeps` selects the number of
latest sweep fields to keep for `scroll solve` or `scroll run`.

Use a
positive integer up to 2⁵³−1 in the queue. Omission keeps all remaining
fields. Pruning cannot recover earlier fields.

For a paused session, `session_cursor` records the committed `iterations`
and the `default_iterations` target. A request to advance the field must
reach at least the committed cursor. Verification and a continuation to
`prepare` keep the cursor. For `scroll solve` and `scroll run`, an
explicit target must reach `sweep_cursor`, the verified `sweeps` or
`solve_sweeps` count. A refused verification keeps that cursor after
validation of the previous receipt. The failed attempt has no result.

Serialize submissions per folder. For a completed attempt use `client.submit(folder,
state, action="verify")` or `action="resume"` when supported. A queued attempt
can outlive the API. A queued receipt does not establish worker liveness.
See the [worker protocol](native-worker.md) for recovery limits.

`libsprezzatura` runs the catalogued commands of the native `sprezzatura` executable
inside the calling process. It takes the same options and configuration files,
and returns command output and exit codes. Compare the scientific values
under identical controls. Producer hashes, paths, timings, telemetry and
digests that include them can be different.

A continuation checks the initial
producer identity. The library also
exports the whole host C ABI of the engine (`wf_*_v1`, see the
[API reference](../api.md)). Only the CUDA library `libwf_cuda` exports
`wf_field_solve_cells_v1`, `wf_field_solve_cells_fp32_v1` and
`wf_cuda_get_identity_v1`.

### Comparison rules for the b16108f audit

`cat4-producers-v2` keeps the `cat4-exceptions-v1` rules below and checks
the producers of stable digests. Each exception is keyed by case, operation, response or
relative product name, and JSON path. The frozen inventory identifies the
permitted locations. Compare complete file inventories and JSON values.
Reject undeclared differences, missing keys, changed types, reordered arrays
and duplicate keys. No numerical tolerance applies to scientific values.

| Location | Check |
|---|---|
| Declared output paths | Resolve under each output root and compare relative paths. |
| `binary_sha256`, `executable_sha256`, `identity.binary_sha256`, `process_identity.binary_sha256` | Hash the CLI executable or the loaded SDK library. |
| `winding` response `timing` | Only `inference_seconds`, `model_load_seconds`, `read_seconds`, `sync_seconds` and `write_seconds` can vary. |
| `fibres` response and `fibres.json` | Only `model_load_seconds`, `peak_resident_bytes`, `windows.per_second`, `timing.read_seconds`, `timing.trace_thread_seconds`, `timing.wall_seconds` and `timing.worker_seconds` are variable metrics. |
| `solve-arrival` response and `receipt.json` | `elapsed_s` is variable. |
| Worker events | Check `run_id` throughout the stream, timestamps with zone, `elapsed_s` and `seconds`. Compare the initial `pid`, `binary_sha256` and `output` with the producer values. Bind the event filename to the assignment digest. |
| `COMMITTED` | Compare the JSON string containing the adjacent receipt digest and its final newline. |
| `split.json` | Recompute `manifest_sha256` over compact sorted JSON without the signature. For fibre splits also exclude the independently bound `afv_sha256`. |
| AFV SQLite header | Only bytes 96–99 can encode writer 3045001 instead of 3046001. Compare the other bytes and verify derived parent and product digests independently. |
| `recover-field` response and `RECOVERY.json` | Bind `checkpoint_sha256` and `run_sha256` to the source checkpoint and run documents. Detached tiles omit the run digest. |
| `winding_receipt.json` | Compare `identity.runtime` with the pinned provider's identity response, including `implementation_sha256` and `devices.cpu.profile_sha256`. |
| Original UVW export | Check `config.reference.map_sha256`, `inputs.map`, `reference.map_sha256` and each TIFXYZ `reference` against `map.npz`, `LEVEL.json` and `ORIGINAL.json`. |
| Pruned `sweep-0/receipt.json` | Reproduce `field_sha256` with two retained sweeps. Require identical receipts and final field. |

Metrics are finite and nonnegative. Byte counts are integers. A derived
digest can be different only when its verified input changes under a declared
rule. A matching frozen file proves byte equality. It does not independently
verify a signature. Compare diagnostic class and message after removing
the CLI prefix `sprezzatura: ` and one final newline.

## Build and install

```sh
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CT=ON
cmake --build build/cpp --target sprezzatura_sdk --parallel 4
cmake --install build/cpp --prefix "$PREFIX" --component cpp-sdk
```

The `cpp-sdk` component installs `lib/libsprezzatura.so`, the static engine
libraries, each header under `include/wf` and `include/sprezzatura`,
`share/sprezzatura/catalogue.json` and the CMake package `Sprezzatura`.

| Target | Contents |
| --- | --- |
| `Sprezzatura::sdk` | `libsprezzatura`: the workflow ABI `sz_*_v1` and the host C ABI `wf_*_v1` |
| `Sprezzatura::workflow` | Static C++ engine: each function declared in `include/wf/*.hpp` |
| `Sprezzatura::cpu` | Static CPU solver core |

## Commands and configuration

`sz_catalogue_v1` returns the [catalogue](commands.md) from `apps/native/catalogue.json`.
Each entry identifies the command, declared options, available defaults and configuration reader.
Examine the [coverage limits](commands.md#coverage-limits) before you use a parser option.
The configuration reader determines which keys it accepts. Some readers keep extensions.
Use the executable for the `mcp` stdio server.

Historical `execution.chunk`, `execution.halo` and `execution.sweeps`
are compatibility checks. Chunk size and sweep count must be positive.
Zero halo requires a single chunk covering the grid. The resident solver
uses PCG. To configure native Schwarz, use `solver.method`, `solver.chunk`
and `solver.halo` in the native recipe.

In a winding plan, `batch` and `compile` supply defaults. Explicit `batch`
and `engine` in the winding configuration take precedence. Additional
top-level plan properties and provider identity extensions are metadata.
They do not select a device or precision. The worker checks the selected
precision profile digest against the provider response.

The precision profile is a separate document. Unknown properties at its
root and inside a known layer are extensions. They do not configure the
calculation. Unknown layer names are rejected. The digest covers the
full file, so changing even an extension invalidates reuse.

One command runs at a time in a process. A concurrent call returns `SZ_BUSY`.
The library installs no signal handler.
Call `sz_cancel_v1` to request a stop at the next supported checkpoint.
If the command honors the request, the call returns 130. Receipts record the SHA-256 of the
library (`sz_identity_v1`), so a run resumes only with the code that started it.

The SDK leaves fatal signal handlers under host control throughout a command.
This includes event logging for direct worker assignments and queued jobs.
The [dispatcher](../../apps/native/workflow.cpp) and [worker](../../apps/native/worker.cpp)
use the same [event limits](../../apps/native/event_limits.hpp).
The [queue](../../apps/native/worker_queue.cpp) uses the worker for each assignment.

### Prepared solver

`PreparedRun.execute("build")` accepts a resident recipe without an
iteration budget. For a session, `iterations` is an absolute target.
`until` applies to `resume` only. `chunk` applies to `verify` only.
`GlobalField.solve` and `GlobalField.resume` accept `keep_sweeps`.

For `solve_with_relations`, `outer_iterations` counts outer updates.
`inner_iterations` and the compatibility key `iterations` count iterations
of the last inner solve. The C report uses `iterations` for outer updates
and `inner.iterations` for the last inner solve. For `current_residual`,
pass `device="cpu"` even when checking a field from a CUDA session. This
function returns a host FP64 array and rejects other execution devices.

Use the same [WFROWS1 commands](native.md) after `wfrows`. Supply separate
result and error slots. The library writes the result to a private stream.
It keeps the host's standard output and its SIGINT, SIGTERM and SIGPIPE
handlers. With `--events`, the library writes progress to standard error
after each commit. If delivery fails, read the durable cursor with `snapshot`.

The `wfrows` catalogue entry lists each subcommand's ordered arguments
and the options that precede the action. Python generates one function
per action. `commands.wfrows_resume(path, directory, iterations=10)` adds
up to ten iterations. `commands.wfrows_resume_to(path, directory, target=10)`
sets an absolute target.

With `block_size`, the two budgets count Schwarz
sweeps. The cumulative limit is 1,000,000. The variadic `commands.wfrows`
continues to accept an explicit argument list.

A failed call returns code 1 and a diagnostic with its class. An unconverged
`wfrows verify` returns code 2 with the checkpoint report. After cancellation,
use the returned cursor or read a snapshot before resuming. Python waits for
the native result before reading or releasing either slot after Ctrl-C.

## C and C++

Supply NUL-terminated words to the C interface. The two C++ overloads reject
embedded NUL bytes with `SZ_INVALID` before dispatch. Spaces and UTF-8
are valid in a word.

For the numerical SDK, `wf_coarse_restrict_v1` returns the residual and
reference L2 norms on free nodes. A missing reference gives zero.
`wf_coarse_reduce_v1` combines each pair of norms with `hypot`.

```c
#include <sprezzatura/sprezzatura.h>
const char* args[] = {"scroll", "solve", "--config", "scroll.json", "--output", "run", "--sweeps", "10"};
char *result, *error;
int code = sz_run_v1(args, 8, &result, &error);
/* use result (JSON) and error ("<class> error: <text>" or NULL) */
sz_free_v1(result);
sz_free_v1(error);
```

`sz_abi_version_v1` returns `SZ_ABI_VERSION`.
For persistent Zarr sessions, `sz_zarr_open_v1` opens an opaque `sz_zarr_session_t` handle for a local directory or an HTTPS Vesuvius S3 or HuggingFace URL.
Pass `cache_dir` for remote URLs, `format` (`"auto"`, `"v2"` or `"v3"`), `online` (nonzero for libcurl streaming, `0` for offline) and optional `metadata_sha256`.
When `online` is nonzero without `WF_CURL`, `sz_zarr_open_v1` returns `SZ_UNSUPPORTED` (`-7`).

- `sz_zarr_info_v1` returns JSON with provenance, geometry, cache counts and touched `chunks_sha256` pins.
- `sz_zarr_crop_f64_v1` decodes a half-open ZYX crop into a C-order `double` buffer. It pins remote chunks once by SHA-256 and decodes sparse HTTP 404 chunks as the fill value.
- `sz_zarr_verify_v1` checks metadata and all touched chunk SHA-256 pins again.
- `sz_zarr_close_v1` closes the session handle and ignores `NULL`.

`sz_zarr_info_v1`, `sz_zarr_crop_f64_v1` and `sz_zarr_verify_v1` are thread-safe on the same open session.
These functions also return `SZ_NOT_FOUND` (`-5`) for missing Zarr objects or chunks, `SZ_TAMPERED` (`-6`) for SHA-256 mismatches and `SZ_UNSUPPORTED` (`-7`) when `online` lacks `WF_CURL`.
Release every returned `out_json` and `out_error` string with `sz_free_v1`.

The map overload accepts `"true"` for these 13 valueless flags: `online`, `once`, `spiral`, `stitch`, `spill-rows`, `audit`, `sheet-lock`, `keep`, `json`, `heartbeats`, `no-write-npy`, `pixel-lock` and `turn-metric-strict`.
For any other valueless flag, supply a vector of command words without a value after the flag.

```cpp
#include <sprezzatura/sdk.hpp>
auto r = sprezzatura::run({"scroll", "solve"},
                          {{"config", "scroll.json"}, {"output", "run"}, {"sweeps", "10"}});
if (!r.ok()) throw std::runtime_error(r.error);
```

```cmake
find_package(Sprezzatura REQUIRED)
target_link_libraries(app PRIVATE Sprezzatura::sdk)      # commands in process
target_link_libraries(tool PRIVATE Sprezzatura::workflow) # C++ engine functions
```

## Python

Set `SPREZZATURA_LIBRARY` to `libsprezzatura` from the same revision.
`sprezzatura.commands` holds one typed function for each catalogue command.
`python/sprezzatura/generate_commands.py` generates it from the catalogue.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sprezzatura import commands

with TemporaryDirectory() as directory:
    root = Path(directory)
    commands.demo(output=root / "demo")
    recipe = json.loads((root / "demo/recipe.json").read_text())
    recipe["ct"] = "demo/ct.npy"
    result = commands.run(
        config=recipe, config_dir=root, output=root / "out", until="field"
    )
    print(result.code, result.data)
```

Options are keyword arguments: `keep_sweeps=2` becomes `--keep-sweeps 2`,
`once=True` becomes `--once` and a list becomes a comma-separated value. A
configuration given as a mapping is written to
`sprezzatura-<command>-<sha256 prefix>.json` in `config_dir`, which defaults
to the current directory. Relative input paths in the mapping therefore
resolve from that directory. Exit code 1 raises `workflow.WorkflowError` unless
`check=False`. Other codes return in `Result.code`. Ctrl-C asks the command
to pause, and `workflow.cancel()` does the same from another thread.

Use the same library and recipe for [sweep verification](../guides/field/native-sweeps.md#verify-a-sweep-workspace).
If `scroll_solve` used a mapping, pass that mapping and the same `config_dir`
to `scroll_verify`. Verification reuses the existing `scroll-solve` configuration
path. It fails if the file is missing.

The package also has these bindings for the host C functions.

- `relations.robust_weights` evaluates `wf_robust_weights_v1`.
- `field.cuda_identity` calls `wf_cuda_get_identity_v1`.
- `field.solve_field(..., cells=FieldCells(...))` solves with `wf_field_solve_cells_v1` or its FP32 variant on CUDA.
- `field.error_text` expands a 256-byte error buffer with `wf_last_error_v1`.

The `sprezzatura.surface_cuda` module wraps the optional CUDA surface C ABI in [surface_cuda.h](../../engine/include/wf/surface_cuda.h).
Set `WF_SURFACE_CUDA_LIBRARY` or pass `library=` to load `libwf_surface_cuda.so`.
`SurfacePrecision` selects `"auto"`, `"fp64"` or `"mixed"` precision.

- `surface_cuda.surface_cuda_library_path` resolves `libwf_surface_cuda.so` from `library=` or `WF_SURFACE_CUDA_LIBRARY`.
- `surface_cuda.surface_cuda_info` queries device capabilities, cuDSS availability and recommended precision via `wf_surface_cuda_info`.
- `surface_cuda.surface_nets_cuda` extracts an isosurface with `wf_cuda_surface_nets_v1` and releases host buffers with `wf_surface_cuda_free`.
- `surface_cuda.sheet_lock_cuda` runs GPU CT and probability sheet locking with `wf_cuda_sheet_lock_v1`.
- `surface_cuda.rasterize_cuda` rasterizes a UV mesh onto a regular grid with `wf_cuda_rasterize_v1`.
- `surface_cuda.overlap_check_cuda` checks UV triangles for overlap with `wf_cuda_overlap_check_v1`.
- `surface_cuda.lscm_cuda` runs pinned LSCM parameterization with `wf_cuda_lscm_v1`.
- `surface_cuda.fibre_slim_cuda` runs fibre-aligned SLIM refinement with `wf_cuda_fibre_slim_v1`.
- `surface_cuda.slim_v2_cuda` runs symmetric Dirichlet SLIM v2 refinement with `wf_cuda_slim_v2`.
