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

The API uses the [Python SDK](../docs/ref/workflow-sdk.md) to check the assignment, executable, arguments, event, result and product hashes. Run the worker once to initialize its queue. The SDK checks the executable and catalog digests in `pending/runtime.json` before publication. Readiness additionally requires a live consumer lease. Expand the mesh viewer to open the completed OBJ, or download an individual product. Keep the worker and API on the same build. A different executable cannot resume an existing workspace. Use one worker per queue on a filesystem with working advisory locks and atomic renames.

## Native installation and development

With CMake, a C++20 compiler, the [engine dependencies](../docs/tutorials/quick-start.md), uv, Python 3.12 and Node installed, run these commands from `studio/`.

```sh
make install
make verify
npx --prefix apps/web --no-install playwright install chromium
make smoke
```

`make smoke` runs MCP and Chromium against a temporary database, private queue and local worker. Ports 8000, 8010 and 5173 must be free. Override `STUDIO_ENGINE_BIN` with the absolute path of an existing CMake build if needed. The full compatibility browser suite runs with `make e2e`. Its saved UI examples exercise historical behavior separately from native execution.

The optional Ubuntu installer at `tools/install.sh` builds the worker from the parent checkout. Start the host services with `tools/local_stack.sh start` and stop them with `tools/local_stack.sh stop`. The Web and API default to native mode. The historical test server explicitly selects the old reference screens and control-plane routes. Keep those settings out of deployments.

## Direct API and MCP

Discover supported operations at `GET /v1/operations`. In native mode the service exposes these tools at `/mcp`.

| Tool | Use |
| --- | --- |
| `start_engine_run` | Submit a recipe and project revision IDs. Supply an `Idempotency-Key` to retry a submission safely. |
| `list_engine_runs` | Read pages of project jobs with a cursor. |
| `get_engine_run` | Read state, digests and the verified result. |
| `continue_engine_run` | Resume a checkpoint or verify a workflow. Set `chunk` for a streamed convergence audit when supported. |
| `download_engine_product` | Read a named product. MCP defaults to a 1 MiB range and returns base64 bytes. |

Compose uses the CPU worker. A dedicated host can enable the [pinned CUDA field solver](../docs/ref/native-worker.md#optional-cuda-field-solver) for the `run` operation. In that case the Web form offers a CUDA example and MCP can submit the same resident solver settings. This configuration indicates authorization only. Check the GPU receipt before accepting hardware results. Deployment with real OIDC, data recovery, full scientific compatibility and hardware qualification are tracked on the [release checklist](../docs/migration/native-studio.md). Older CLI contract captures are retained as comparison data.

## Security and support

Authorized collaborators can use the issue tracker for reproducible, non-sensitive
bugs; include versions and sanitized logs, never credentials or datasets. Read
[SECURITY.md](SECURITY.md) before reporting a security problem.

## License

**No project license has been specified.** Repository access does not grant
redistribution rights. Bundled third-party assets keep their own licenses, including
the [font license](apps/web/public/fonts/OFL.txt).
