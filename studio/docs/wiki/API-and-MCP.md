# API and MCP

> **Legacy note (`wf` / `winding-field-cli`).** The `wf.*` recipe examples below document the historical
> compatibility API. For the current native C++20 `sprezzatura` REST API and MCP tools (`start_engine_run`,
> `list_engine_runs`, `get_engine_run`, etc.), see [studio/README.md](../../README.md#direct-api-and-mcp).

Everything in the web UI goes through the REST API under `/v1`, and the same API is served as MCP tools at
`/mcp` (Streamable HTTP). Same authentication, roles, audit, idempotency and checks as the UI.
Interactive API docs: `/docs` on the Studio server (not in production mode). Details of the MCP transport: `docs/MCP.md` in the repository.

MCP tool names are the API handler names below.

## Common tasks

| Task | MCP tool | HTTP |
|---|---|---|
| List recipes / one recipe with all variables | `recipes`, `recipe_detail` | `GET /v1/recipes`, `GET /v1/recipes/{recipe_id}` |
| List assets | `list_resources` | `GET /v1/projects/{project_id}/resources` |
| Plan a task (preflight) | `create_plan` | `POST /v1/projects/{project_id}/plans` |
| Start a run from a READY plan | `create_run` | `POST /v1/projects/{project_id}/runs` |
| List runs / one run | `list_runs`, `get_run` | `GET …/runs`, `GET …/runs/{run_id}` |
| Progress, events, logs | `run_monitoring`, `run_events`, `run_logs` | `GET …/runs/{run_id}/monitoring`, `/events`, `/logs` |
| Stop, resume, retry, cancel, clone, CLI stage | `run_action` | `POST …/runs/{run_id}/actions` |
| Outputs and downloads | `run_outputs`, `run_output_file`, `list_artifacts`, `download_artifact` | `GET …/runs/{run_id}/outputs`, `GET …/artifacts` |
| Mesh extractor sources | `list_mesh_sources`, `mesh_field_range`, `register_mesh_stream` | `GET …/mesh-sources`, `GET …/mesh-field-range`, `POST …/mesh-streams` |
| Flatten a mesh (native C++) | `flatten_mesh` | `POST …/mesh-flatten` |
| Mesh viewer data | `list_mesh_models`, `get_mesh_model`, `mesh_model_component` | `GET …/runs/{run_id}/mesh-models…` |
| Import / upload assets | `create_import`, `begin_upload`, `append_chunk`, `complete_upload` | `POST …/imports`, `POST …/uploads…` |
| Check input coverage (ROI limits) | `input_coverage` | `POST …/input-coverage` |
| Experiments | `create_experiment`, `launch_experiment`, `comparison` | `…/experiments…` |

## Plan body

```json
{
  "recipe_id": "ct.run.ct-only.qual-v2.native",
  "parameters": {"until": "field", "rtol": 1e-6, "sweeps": 4, "roi": [0, 512, 0, 1024, 0, 1024]},
  "input_revisions": {"source": "<CT revision id>"}
}
```

- `parameters`: the variables of the recipe ([[Recipes]]), by name.
- `input_revisions`: asset revisions for path inputs, or `"run:<id>"` (optionally `run:<id>/<subpath>`) for inputs
  read from an earlier run.
- Never send `output`, `run`, `field_run` or `_cli_config` in `parameters`; Studio refuses them
  (`SERVER_OWNED_PATH`).

The plan response has `state` (`READY` or not), `preflight.errors` and `preflight.warnings` (each with a `code`),
and `preview.argv` (the exact `wf` command). Then:

```json
POST /v1/projects/{project_id}/runs
{"name": "My run", "plan_id": "<plan id>", "recipe_id": "<same recipe>",
 "parameters": {<same>}, "input_revisions": {<same>}}
```

The run body repeats the plan's recipe, variables and inputs; Studio checks they match the READY plan (`PLAN_MISMATCH` otherwise). Without `plan_id`, Studio plans and starts in one call, and refuses if preflight is not READY.

Send an `Idempotency-Key` header on mutations; never blindly retry a mutation that timed out.

## Actions body

```json
{"action": "stage", "expected_revision": 7, "payload": {"operation_id": "wf.mesh", "parameters": {}}}
{"action": "resume", "expected_revision": 7, "payload": {"parameters": {"set": ["field_memory=disk"]}}}
```

`expected_revision` is the run's current `revision` (from `get_run`); a stale value is refused.
