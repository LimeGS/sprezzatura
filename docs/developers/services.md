# Connect to a worker or Studio

Select the process that owns the files. These interfaces expose different operations and access controls.

```text
Local client ── stdio MCP ──► native process ──► private CPU workspace

Web UI ────────┐
HTTP client ───┼──► authenticated Studio API ──► project revisions
Studio MCP ────┘              │
                              ▼
                   Python queue adapter ──► native worker ──► products
```

## Run a local MCP session

Use a trusted client and a dedicated private directory. Make the demo in that directory. Then configure the native executable with
`["mcp", "--root", "/absolute/path/to/private-demo"]`.
The local server uses newline-delimited JSON-RPC on standard input and output.
Start it as a separate process. The in-process command library refuses this server.

1. Send `initialize`. Examine the negotiated protocol version.
2. Send `notifications/initialized` without an ID.
3. Request `tools/list`. Use only the advertised argument schemas.
4. Call `plan` with `{"config":"recipe.json"}`.
5. Call `verify` with `{"output":"run"}` for the demo workspace.
6. Look for a protocol error. Then examine `isError`. Parse the first text block for the workflow status.

A successful tool call can return a paused workflow.
The server supports CPU recipes and frozen inputs. It cannot execute providers.
Before you enable writes, read the [complete exchange and path restrictions](../ref/native-mcp.md).

## Integrate the Studio HTTP API

Use an isolated evaluation deployment. Obtain the approved project identity and a project revision of the synthetic `ct.npy`.
Read [Studio architecture](../guides/studio/architecture.md) for the native deployment boundary.

1. Fetch `GET /openapi.json`. Resolve schema references against that document.
2. Query `GET /v1/operations` and `GET /v1/capabilities` with the selected identity.
3. Make sure that the worker is ready for the requested operation. If the deployment excludes controls, keep them disabled.
4. Set the project base to `/v1/projects/{project_id}`. Bind the recipe filename to the immutable input revision.
5. Submit `POST {base}/engine/runs` with a unique `Idempotency-Key`. Reuse the key only for the same submission.
6. Save `run_id` and `attempt_id` from the accepted response. A 202 response means the server accepted the request.

For the demo, assemble the request body from the initial recipe.
This function builds a payload only. It assumes an imported CT revision and an authorized `run` operation.

```python
import json
from pathlib import Path

def demo_body(scan: Path, revision_id: str) -> dict:
    recipe = json.loads((scan / "recipe.json").read_text())
    if recipe["ct"] != "ct.npy":
        raise ValueError("Use the synthetic demo recipe")
    return {"inputs": {"ct.npy": revision_id}, "recipe": recipe, "iterations": 0}
```

The demo session pauses at zero iterations. Let `{run}` stand for `{base}/engine/runs/{run_id}`.

| Task | HTTP request | Studio MCP tool |
| --- | --- | --- |
| Read current state | `GET {run}` | `get_engine_run` |
| Examine earlier attempts | `GET {run}/attempts` | `list_engine_attempts` |
| Read a page of events | `GET {run}/attempts/{attempt_id}/events` | `engine_attempt_events` |
| Continue a paused demo | `POST {run}` with `{"action":"resume"}` | `continue_engine_run` |
| Request a stop | `POST {run}` with `action` set to `stop` and the active `expected_attempt_id` | `continue_engine_run` |
| Download a listed product | `GET {run}/products/{name}` | `download_engine_product` |

Track each attempt independently. Follow `next_cursor` until the current page sequence ends.
Examine the result and available products after completion. Compare the download digest with the expected product digest.

For a 409 response, read the diagnostic. Before you try again, reload the state.
An earlier attempt can still own a published product after a later failure.
The [integration fixture](../../studio/tests/integration/native_queue.py) exercises these transitions with disposable data.

## Use Studio MCP

The Streamable HTTP endpoint is `/mcp`. Discover `tools/list` under the active identity.
Wrap request parts in the advertised `path`, `query`, `headers` and body fields.
Use `start_engine_run` for a submission. For a read, the arguments for `get_engine_run` have this shape.

```json
{"path":{"project_id":"PROJECT_ID","run_id":"RUN_ID"}}
```

For the native remote client, build with `WF_WORKFLOW=ON` and `WF_CURL=ON`.
Set `SPREZZATURA_STUDIO_URL` to the trusted HTTPS origin.
Supply `SPREZZATURA_STUDIO_TOKEN` through the private process environment.
Keep credentials out of arguments, recipes and logs.
Save the example as `request.json` with the actual identifiers in a private directory.

```sh
sprezzatura remote list
sprezzatura remote call --tool get_engine_run --file request.json
```

Read `structuredContent` in a direct MCP response. The native remote client returns the structured content itself.
Examine `status`, `headers` and the returned `body` or `body_base64`.
Transport failures can occur before a response exists. Reconcile project state after an interrupted write.
See [remote calls and generated clients](../ref/workflow-sdk.md#remote-studio-projects) and [Studio response rules](../../studio/README.md#direct-api-and-mcp).

## Use a private queue

Use `WorkerQueue` only in a trusted service that owns the worker root.
Configure the [private queue](../ref/native-worker.md#private-local-queue) as `pending`.
Initialize it with the matching worker. Use canonical absolute paths.
Make a private run directory below the root and outside `pending`. Stage the demo CT in its `work` directory.

```python
from pathlib import Path
from sprezzatura.worker import Controls, WorkerQueue

def submit_demo(root: Path, folder: Path, binary_sha256: str, recipe: dict) -> dict:
    queue = WorkerQueue(root, binary_sha256)
    queue.check_runtime()
    metadata = queue.prepare(folder, "run", recipe, None, Controls(until="prepare"))
    queue.submit(folder, metadata)
    return queue.status(folder)
```

Supply the reviewed executable digest. A runtime record can outlive a worker.
Examine the consumer lease independently. Serialize submissions per folder.

After a pause, reload `queue.status(folder)` and use that state for `queue.submit(folder, state, action="resume")`.
On `QueueError`, examine `code` and `field_path`. Keep the staged files until recovery is complete.
A direct assignment and a queued request have [different limits](../ref/native-worker.md#optional-project-operations) on inference and network access.
