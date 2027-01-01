# Sprezzatura Studio

The web application and Streamable HTTP MCP use the same authenticated project API. The API and scheduler are Python services. A local C++ worker executes the scientific workflow in a private workspace. The deployment does not mount a Docker socket or fetch a separate CLI repository.

## Local deployment

Run these commands from the monorepo root on Linux. Compose needs a private data directory writable by UID 10001. Use a new, empty directory. Keep the development server on loopback.

```sh
export STUDIO_HOST_DATA_ROOT="$PWD/studio/studio-data"
sudo install -d -m 0700 -o 10001 -g 10001 "$STUDIO_HOST_DATA_ROOT"
docker compose -f studio/docker-compose.yml up --build -d
```

Open [Studio](http://127.0.0.1:8080/). Use the C++ engine screen to bind a local filename to each registered revision, paste a recipe and queue it. For the synthetic example, first run `sprezzatura demo --output /tmp/sprezzatura-example` with the CMake-built executable. Import its `ct.npy` and select that revision before loading the example.

The API uses the [Python SDK](https://limegs.github.io/sprezzatura/ref/workflow-sdk/) to check the assignment, executable, arguments, event, result and product hashes. Run the worker once to initialize its queue. The SDK checks the executable and catalog digests in `pending/runtime.json` before publication. Readiness additionally requires a live consumer lease. Expand the mesh viewer to open the completed OBJ, or download an individual product. Keep the worker and API on the same build. A different executable cannot resume an existing workspace. Use one worker per queue on a filesystem with working advisory locks and atomic renames.

## Native installation and development

With CMake, a C++20 compiler, the [engine dependencies](https://limegs.github.io/sprezzatura/tutorials/quick-start/), uv, Python 3.12 and Node installed, run these commands from `studio/`.

```sh
make install
make verify
npx --prefix apps/web --no-install playwright install chromium
make smoke
```

`make smoke` runs MCP and Chromium against a temporary database, private queue and local worker. Ports 8000, 8010 and 5173 must be free. Override `STUDIO_ENGINE_BIN` with the absolute path of an existing CMake build if needed. The full compatibility browser suite runs with `make e2e`. Its saved UI examples exercise historical behavior separately from native execution.

The optional Ubuntu installer at `tools/install.sh` builds the native C++ worker from the parent checkout via CMake without using `sudo` or invoking a separate CLI installer. Before building, `tools/install.sh` enforces these preflight checks:

- Ubuntu 24.04 on `x86_64` Linux (`/etc/os-release` with `ID=ubuntu` and `VERSION_ID=24.04`).
- Required tools on `PATH`: `git`, `cmake`, `uv`, `node`, and `npm`.
- Node.js `v22.*` (the installer does not modify your system Node installation).
- Git `origin` URL matching `https://github.com/LimeGS/sprezzatura.git` or `git@github.com:LimeGS/sprezzatura.git`, inside a complete parent checkout containing `CMakeLists.txt`, `apps/native`, and `engine`.

It writes private `.studio-runtime.sh` (including `STUDIO_WEB_ROOT` pointing to `apps/web/dist`) and leaves services stopped. Start the host services with `tools/local_stack.sh start` and stop them with `tools/local_stack.sh stop`. The Web and API default to native mode. The historical test server explicitly selects the old reference screens and control-plane routes. Keep those settings out of deployments.

## Upload and backup recovery

Use chunks of at most 8 MiB. `STUDIO_MAX_UPLOAD_BYTES` limits the whole
upload (8 GiB by default). After a connection fails, read the upload offset
before you retry a chunk. In the same browser tab, select the same file
and retry. The browser matches the project, filename and incremental SHA-256.
Studio serializes writes and completion. A retry replaces only bytes beyond
the committed offset. An import retains the upload until the revision commits.
An accepted import changes `COMPLETE` to `IMPORTING`. A failed import releases
the claim. A successful import verifies the copy and marks the upload `CONSUMED`.
Before upgrading, finish pending imports and resubmit older uploads that have
no recorded digest. Native submissions check free space less held reservations
under the storage admission lock before copying inputs.

Stop writers before running `tools/backup.py`. Only the top-level `cache/`
and `dev/` directories are excluded by name. Select a new output path outside
the data root on a filesystem that supports hard links. Keep installation
backups private. Use `tools/restore_test.py` to check the files and SQLite integrity.
Use the separate Docker recovery procedure for Compose deployments.

Project administrators can register a private regular file under
`published/<project-id>/` in the data root. Move older project archives there
and register them again. Never place an installation backup in a project.
The restore job checks the `winding-field-studio-backup/1` gzip archive in
scratch storage. It verifies the database dump and all payload sizes and
SHA-256 digests against `manifest.json`. It does not import the database.
The limits are 200,000 regular files, 64 MiB for the manifest, and the smaller
of `STUDIO_MAX_IMPORT_BYTES` and available disk space for expanded files.

## Direct API and MCP

`GET /openapi.json` publishes each operation's result contract under `responses`.
The operation and the corresponding MCP `outputSchema` carry `x-studio-result-version` (`1.0.0`).
Resolve HTTP schema references against the OpenAPI document. Each MCP schema contains its own definitions.
The schemas describe the serialized responses; Studio does not filter results through these schemas.

For delegated calls, validate `structuredContent` as an object containing `status`, `headers` and exactly one
of `body` or `body_base64`. JSON results and Studio errors use `body`. A text range error uses a string;
an empty response uses `null`. A nonempty download uses `body_base64`, including OBJ text and partial responses.
HTTP 204 has no content. MCP requests finite JSON events; HTTP also supports `text/event-stream`.
An MCP transport rejection before HTTP dispatch can return a text error without `structuredContent`.

The run history response schema accepts records from both historical and native deployments.
In native mode `allowed_actions` and `stage_operations` are empty arrays, and `stage_parameters`
and `resume_parameters` are empty objects. Clients must use the values returned by the active
deployment to enable controls. The shared history schema preserves the types of older records;
it does not grant permission to invoke an action.

Discover supported operations at `GET /v1/operations`. In native mode `/mcp` exposes all non-archived, non-worker API routes (90 `/v1` operations plus `/healthz` and `/readyz`) and the `studio://public-scans` resource, including these native engine tools:

| Tool | Use |
| --- | --- |
| `start_engine_run` | Submit a recipe and project revision IDs. Supply an `Idempotency-Key` to retry a submission safely. Use `until`, `iterations` or `keep_sweeps` only when the operation supports them. |
| `list_engine_runs` | Read pages of project jobs with a cursor. |
| `get_engine_run` | Read state, digests and the verified result. |
| `list_engine_attempts` | List the attempts for a run. |
| `engine_attempt_events` | Read public progress for one attempt. Follow `next_cursor` for more events. |
| `engine_attempt_logs` | Read filtered structured logs for one attempt, excluding private host paths. |
| `engine_attempt_report` | Summarize an attempt's event log into stage progression, severities, warnings and errors. |
| `continue_engine_run` | Resume a checkpoint, verify a workflow or request a stop. Use `chunk` for streamed verification when supported. For `action="stop"`, supply the active `expected_attempt_id`. |
| `list_engine_products` | List the products available for download. |
| `download_engine_product` | Read a named product. MCP defaults to a 1 MiB range and returns base64 bytes. |

Compose uses the CPU worker. A dedicated host can enable the [pinned CUDA field solver](https://limegs.github.io/sprezzatura/ref/native-worker/#optional-cuda-field-solver).
The Web form offers the `run` example when `cuda_probe_matches` is true and the worker is `ONLINE`.
For MCP, use `run` with explicit `mode: "resident"` and `device: "cuda:0"` and select FP64 Jacobi PCG.
Studio rejects this CUDA recipe for `plan`. Check the GPU receipt before accepting hardware results.
The [release checklist](https://limegs.github.io/sprezzatura/migration/native-studio/) tracks deployment with real OIDC, data recovery, full scientific compatibility and hardware qualification.
Older CLI contract captures are retained as comparison data.

## Security and support

Open a [GitHub issue](https://github.com/LimeGS/sprezzatura/issues) for reproducible, non-sensitive bugs. Include versions and sanitized logs. Never attach credentials or restricted datasets. Follow the [Code of Conduct](../CODE_OF_CONDUCT.md) and read [SECURITY.md](SECURITY.md) before you report a security problem.

## License

The [MIT License](LICENSE) covers Sprezzatura Studio, matching the root [LICENSE](../LICENSE). Bundled third-party assets keep their own licenses, including the [font license](apps/web/public/fonts/OFL.txt).
