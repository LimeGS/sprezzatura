# Architecture

> **Archived (historical CLI-image deployment):** This document describes the retired CLI-image and Docker-socket architecture and is retained only for historical traceability. For the active native Studio architecture and deployment guides, use [docs/guides/studio/architecture.md](https://limegs.github.io/sprezzatura/guides/studio/architecture/), [docs/guides/studio/runbook.md](https://limegs.github.io/sprezzatura/guides/studio/runbook/), and [studio/README.md](../README.md).

## Shape

```
Browser (React) / MCP agents
        │  /v1 JSON + SSE, authenticated
        ▼
Studio API (FastAPI) ──────────────► PostgreSQL / SQLite
        │  compiled argv, claim API           ▲
        │                                     │ scheduler ticks
        ▼                                     │
Worker agent ──► restricted launcher ──► docker run <pinned CLI image>
        │                                     │
        └──── receipts, logs, artifacts ──────┘

API ──HTTP──► Science service (CLI image) ──► managed Zarr/output paths
```

Studio is a control plane. Scientific state comes from the CLI's receipts; the
API never recomputes numerical results and never claims physical validity.

## Trust boundaries

- **CLI image** is read-only input, pinned by digest in `deploy/cli-image.env`.
  The contract freeze executes the real parser inside that image and records
  commit, core revision, parser structure and digests. Adapting to a new parser
  surface requires an explicit re-freeze and review; `make contract-check` fails
  on drift.
- **API** imports `studio_contracts` and `studio_adapters`, but never
  `studio_science`, `winding_field`, torch or zarr. It has no container socket,
  spawns no processes and decodes no scientific data.
- **Worker** is the only process creator. It holds a per-worker token, claims
  one attempt, and runs the pre-compiled CLI argv as `docker run <pinned CLI
  image>`; non-CLI argv and host execution are refused. Requests are argv
  arrays; there is no shell string.
- **Science service** (`studio_preview` + `studio_science`, Studio image `FROM`
  the CLI image) is reached over HTTP with its own token. It serves bounded
  tiles and an allowlisted `/science/{name}` endpoint for geometry, coverage,
  field ranges, mesh display, stream inspection and CLI runtime probes.
- **Inputs** are resolved through import roots. Client-supplied `output`,
  `run`, `field_run` and workspace paths are rejected; the server owns paths
  and substitutes `$OUTPUT` at dispatch.

## Contract and adapters

`studio_contracts.introspect` captures every root command and sub-action from
the CLI's `argparse`, including positionals, options, defaults, choices and
mutual exclusions. The current snapshot (CLI 2.0.3) records 35 root commands and
55 public operations; `workflow-inventory.json` reconciles them with the reference
inventory.

Every operation has an adapter implementing `preflight`, `compile` and `observe`.

Parameters are validated against the frozen schema by type, enum, arity and
requiredness. Unknown or mistyped parameters fail preflight. Compilation
produces an argv vector, environment allowlist, expected modules, output path
and parameter digest. Receipt discovery classifies known receipts, parses
required keys, and marks unknown/invalid receipts honestly rather than
inventing a publication. 61 curated recipes add defaults, compatibility rules
and notes on top of the generic adapters. Every operation is reachable as a
recipe, as a stage action on an existing run or as the `resume` action
(`tests/contract/test_cli_parity.py`; see [run options](RUNS.md#every-cli-command-from-studio)).

## Data model

The durable model (see `services/api/studio_api/models.py`) covers:

- projects, users, memberships (viewer/operator/admin)
- resources, immutable revisions, locations, lineage, verification
- upload sessions, import jobs, storage reservations, pins
- recipes, plans, runs, attempts, action requests, artifacts, events
- workers, runtime profiles, audit events, idempotency records
- experiments, trials, evaluations, bookmarks, archives, restore jobs,
  model tools

Plans are durable and revalidated at dispatch with an expiry. Run creation is
idempotent by header. Each attempt stores compiled argv, supervisor state,
process identity, fencing token and logs.

## Execution and recovery

1. `POST /v1/projects/{id}/plans` preflights a recipe and returns a ready
   plan, warnings, effective defaults and a preview of the compiled argv.
2. `POST /v1/projects/{id}/runs` reserves storage, creates a queued run and
   optionally binds a plan.
3. A worker claims the attempt. The API marks it dispatched and returns the
   compiled command; the worker launches it through the restricted launcher.
4. Heartbeats refresh the attempt and worker. Idle claim polling also keeps a
   worker online.
5. On completion the API re-reads the workspace, verifies publications, stores
   artifacts, emits events and publishes a run bundle resource.
6. Staleness is measured from `coalesce(heartbeat_at, created_at)`. A lost
   attempt becomes `RECONCILIATION_REQUIRED`; it is never silently re-run.
   Stop is cooperative first, then force-killed after the grace period.
7. The scheduler processes imports/restores, expires reservations and applies
   retention previews.

Run state distinguishes `state`, `execution_state`, `requested_goal`,
`numerical_state`, `publication_state` and `physical_review`. A completed run
can therefore be numerically `RECORDED`, publication `PUBLISHED` and still
physically `UNVALIDATED`.

## Geometry and preview semantics

Portable Zarr v2 arrays are treated as ZYX. For a plane at an index:

| Plane | Rows | Columns |
| --- | --- | --- |
| `xy` at Z | Y | X |
| `xz` at Y | Z | X |
| `yz` at X | Z | Y |

The same semantics are implemented in `studio_contracts.zarr2` for the preview
pool and API. Tiles are PNGs; missing chunks render red and stay marked rather
than being filled. Optional `vmin`/`vmax` are accepted. Explorer sources are a
run artifact or a managed revision; a registered non-managed input returns
`PREVIEW_REQUIRES_COPY`.

## API

All product routes are versioned under `/v1` (105 operations: 5 worker-only and 100 non-worker in full mode, or 92 in native-only mode; `/mcp` exposes all non-worker `/v1` operations plus `/healthz` and `/readyz`, for 102 tools in full mode or 94 in native-only mode):

- projects, capabilities, operations, recipes, memberships
- imports, resumable uploads, resources, revisions, lineage, verification
- plan validation, plans, runs, actions, events/SSE, logs
- artifacts, metadata, downloads, array info, tiles/render
- experiments, trials, comparison, freeze, run links
- storage roots, reservations, pins, retention preview/apply
- bookmarks, worker register/claim/heartbeat/complete, admin runtimes, workers,
  model tools, audit, archives and restores
- `/healthz` and `/readyz` outside the versioned surface

Errors, including request validation (`422 INVALID_REQUEST`) and unexpected
failures (`500 INTERNAL_ERROR`), are structured with `code`, `message`,
`field_path`, `operation_id`, `reason_details`, `allowed_actions` and a
correlation id. Internal exception text is logged, never returned.

The TypeScript client is generated from the live OpenAPI document. Request
schemas and the endpoint map are generated; response bodies remain `unknown`
at the transport boundary and are narrowed by hand-written view types.

## Storage and retention

Managed roots default to `managed-data`, `workspaces`, `published`, `cache`,
`scratch` and `runtime-registry` under `STUDIO_DATA_ROOT`. Imports support
`register` (must be inside an import root), `copy`, `remote` (disabled unless
an allowlist is configured) and `upload`. Payload verification distinguishes
full-file/tree SHA-256 from metadata-only digests. Corrupt bundles are
quarantined, not published.

Retention is dry-run by default; `POST /v1/projects/{id}/storage/retention/preview`
is non-destructive, while `POST /v1/projects/{id}/storage/retention/apply`
requires an explicit `dry_run: false` request and a project admin role
(`AdminProject`). The optional `include_cache` flag is restricted to
deployment-wide Studio admins (`principal.is_admin`): `retention/preview` omits
global cache candidates for non-deployment admins, and `retention/apply` with
`include_cache: true` returns `403 FORBIDDEN` for project admins who lack
deployment-wide Studio admin rights. Pins protect resources from expiry.

Across archive, import, resource, and storage responses, Studio redacts host
filesystem paths for `viewer` and `operator` roles and includes them only for
`admin` roles (`include_paths(role)`).

## Deployment

`docker-compose.yml` defines PostgreSQL, API, scheduler, preview, worker and
the nginx-served web build. API and scheduler share the slim control image.
Only preview builds `FROM` the pinned CUDA CLI image. Only the worker has
the Docker client and socket. It starts CLI jobs as sibling containers of
the CLI image, with data bind-mounted at the
same absolute path (`STUDIO_HOST_DATA_ROOT`). Production settings refuse dev
auth, missing HTTPS and weak or development worker/preview tokens. Host paths,
extra mounts, memory limits and trusted MCP hosts are configuration, never
defaults (see the [runbook](RUNBOOK.md#configuration)).
