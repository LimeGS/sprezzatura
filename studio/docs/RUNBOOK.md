# Runbook

## Native installation and development

```bash
bash tools/local_stack.sh start
bash tools/local_stack.sh status
bash tools/local_stack.sh logs
bash tools/local_stack.sh stop
```

Use the [host-services installer](../README.md) (README → 1. Install → Host services) first.
It runs the official CLI installer before Studio setup, builds the frontend and
creates private `.studio-runtime.sh`. It does not start services. Existing config,
`.env`, data and source edits are preserved; reruns do not pull updates. Stop the
stack before reinstalling. Partial installation may leave completed dependencies
in place; fix the reported failure and rerun rather than deleting environments/data.

The host launcher reads the generated runtime fragment and runs only orchestration
on the host (API, scheduler, worker from Studio's `.venv`). All science runs in
containers and `start` refuses without both images:

- `WINDING_FIELD_CLI_IMAGE` (or `STUDIO_WORKER_CONTAINER_IMAGE`): the pinned CLI
  image; the worker runs every CLI job as `docker run <image> <cli args>`.
- `STUDIO_SCIENCE_IMAGE`: the Studio image built `FROM` that CLI image
  (`deploy/Dockerfile`); the `preview` process is this science service, started
  with `docker run --network host` and a read-only, same-path view of
  `STUDIO_DATA_ROOT`, `STUDIO_IMPORT_ROOTS` and `STUDIO_SCIENCE_MOUNTS`. Set
  `STUDIO_SCIENCE_GPUS` (default `all`) so its torch/CUDA probe sees the GPUs. Open http://127.0.0.1:8000 after
startup; when `STUDIO_WEB_ROOT` is set, the API also serves the built UI and its
client-side routes. Missing frontend builds fail clearly. Preview remains internal.

Host processes write logs and owned process-group records to `<STUDIO_DATA_ROOT>/dev/`
(default `studio-data/dev/`):

| Process | Port | Log |
| --- | --- | --- |
| API | 8000 | `studio-data/dev/api.log` |
| preview | 8010 | `studio-data/dev/preview.log` |
| scheduler | — | `studio-data/dev/scheduler.log` |
| worker | — | `studio-data/dev/worker.log` |
| Vite (optional) | 5173 | `npm run dev` in `apps/web` |

Repeated starts reuse verified owned services. Stop refuses to signal a live PID
whose ownership cannot be established; inspect it manually rather than deleting
records and starting a duplicate. Startup failure cleans up only services started
by that invocation. Worker shutdown allows cleanup of its scientific child process.
`make dev-up`/`make dev-down` remain developer convenience commands that can select
Compose; they are not the native installer lifecycle. Use them knowingly for E2E.

## Configuration

All backend settings use the `STUDIO_` prefix. Defaults are safe for a
single-user local stack only.

| Variable | Default | Meaning |
| --- | --- | --- |
| `STUDIO_ENV` | `dev` | `production` enables strict configuration checks |
| `STUDIO_DATA_ROOT` | `./studio-data` | managed roots, workspaces, published, cache, scratch |
| `STUDIO_WEB_ROOT` | unset | serve a built frontend directory; native installer sets `apps/web/dist` |
| `STUDIO_CONTRACT_PATH` | source-layout path | frozen snapshot; installer/image sets an explicit absolute path |
| `STUDIO_DATABASE_URL` | `sqlite:///./studio-data/studio.db` | SQLAlchemy URL; PostgreSQL in deployment |
| `STUDIO_AUTH_MODE` | `dev` | `dev` header auth or `oidc` bearer/JWKS |
| `STUDIO_DEV_USER` | `dev` | identity used by dev header auth |
| `STUDIO_DEV_ADMIN` | `1` | dev identity is a deployment admin |
| `STUDIO_OIDC_ISSUER` / `_AUDIENCE` / `_JWKS_URL` | — | required for OIDC |
| `STUDIO_OIDC_ADMIN_GROUP` | — | group that grants deployment admin |
| `STUDIO_REQUIRE_HTTPS` | `0` | required in production |
| `STUDIO_WORKER_TOKEN` | dev value | bootstrap token for worker registration |
| `STUDIO_PREVIEW_TOKEN` | dev value | API-to-preview token |
| `STUDIO_PREVIEW_URL` | `http://127.0.0.1:8010` | preview service base URL |
| `STUDIO_IMPORT_ROOTS` | `managed-data,incoming` | where `register` imports may point |
| `STUDIO_IMPORT_AUTHORIZATION_ROOT` | unset (off) | dataset disk inside which operators may authorize read-only folders |
| `STUDIO_MCP_ALLOWED_HOSTS` / `_ORIGINS` | loopback / none | MCP transport trust lists ([MCP access](MCP.md)) |
| `STUDIO_ALLOW_REMOTE_IMPORTS` | `0` | enable remote import |
| `STUDIO_REMOTE_IMPORT_ALLOWLIST` | empty | host allowlist for remote imports |
| `STUDIO_RUN_HEARTBEAT_SECONDS` | `5` | worker heartbeat cadence |
| `STUDIO_RUN_STALE_SECONDS` | `60` | attempt staleness cutoff |
| `STUDIO_STOP_GRACE_SECONDS` | `120` | cooperative stop window |
| `STUDIO_KILL_AFTER_SECONDS` | `30` | grace before force kill |
| `STUDIO_PLAN_TTL_SECONDS` | `900` | plan validity before dispatch |
| `STUDIO_RETENTION_GRACE_DAYS` | `30` | default retention grace |
| `STUDIO_MAX_UPLOAD_BYTES` / `_MAX_IMPORT_BYTES` | 8/64 GiB | ingest limits |

### Science boundary

Nothing scientific runs on the API host. CLI jobs run in the CLI image; every
Studio scientific function (CT/Lasagna/AFV geometry and coverage, OME/Zarr
geometry, field ranges, mesh publication reads, tiles, streamed-field
inspection, CLI runtime probes) runs in the science service (`studio_science`,
served by `studio-preview` in the Studio image). The API calls it over HTTP with
`STUDIO_PREVIEW_URL`/`STUDIO_PREVIEW_TOKEN`; `tests/unit/test_science_boundary.py`
fails if the API imports scientific code again. An unreachable service is a
`503 SCIENCE_SERVICE_UNAVAILABLE`, never a host fallback.

Worker container settings:

| Variable | Default | Meaning |
| --- | --- | --- |
| `STUDIO_WORKER_CONTAINER_IMAGE` | — (required) | pinned CLI image; production requires `@sha256:` |
| `STUDIO_WORKER_CONTAINER_MOUNTS` | none | extra same-path binds `path[:ro\|rw]` |
| `STUDIO_WORKER_CONTAINER_GPUS` | `all` (compose, `local_stack.sh`) | value for `--gpus`; Studio always runs CUDA |
| `STUDIO_WORKER_CONTAINER_USER` | `1000:1000` | uid:gid of job containers |
| `STUDIO_WORKER_CONTAINER_MEMORY` / `_MEMORY_SWAP` | no limit | Docker `--memory` / `--memory-swap` for each job, e.g. `21g` / `64g` |
| `STUDIO_WORKER_CONTAINER_NETWORK` | `host` | job network |

Each attempt also mounts its workspace and output read-write, and
`STUDIO_DATA_ROOT`, `WINDING_CT_ROOTS` and absolute argument paths read-only.
STOP/force-stop use `docker kill` on `studio-attempt-<id>`; a restarted worker
kills containers labelled with its name. Flatboi (SLIM) is the
`/opt/vc3d/AppRun` probed inside the image (`STUDIO_FLATBOI_APP_RUN`).

`WINDING_FIELD_CLI_ROOT` and `WINDING_FIELD_CORE_ROOT` locate the checkouts whose
git state the contract freeze records; the parsers themselves are introspected in
the image (`--image`, default `WINDING_FIELD_CLI_IMAGE`).

## Contract drift

```bash
make contract-check     # compare parser surface and provenance to the snapshot
make client-check       # generated TypeScript client matches OpenAPI
```

When the CLI checkout moves, review the parser diff, re-run
`make contract-check`, then re-freeze explicitly with
`.venv/bin/studio-freeze-contract --image <cli-image@sha256:...>`. Commit the refreshed snapshot, inventory,
capabilities and coverage matrix together. Never edit the snapshot by hand.

## Workers and runtime profiles

The worker registers with the bootstrap token, receives a per-worker token and
polls `/v1/workers/claim`. Re-registering the same name rotates the token.
Idle claim polling refreshes liveness.

Admin can register a runtime profile (`POST /v1/admin/runtimes` or the Admin
screen) with `kind`, `platform`, `python_executable`, `cli_executable`, `cuda`
and capability metadata. The CLI interpreter, console and accelerators are those probed in the CLI image
by the science service; registered profiles are listed but never select a host
interpreter.
A runtime that cannot satisfy a recipe's `runtime_requirements` fails
preflight; it does not silently fall back.

## Docker local installation

```bash
# Follow README's initial build and private secret-generation steps first.
docker compose up -d
docker compose ps
curl -fsS http://127.0.0.1:8080/readyz
docker compose logs --tail=100 api worker scheduler preview web
docker compose down        # preserves named database/data volumes
```

Docker uses PostgreSQL (`studio_db`) and managed artifacts (`studio_data`), not
the native SQLite database. The frontend listens on `127.0.0.1:8080` and API on
`127.0.0.1:8000`. Do not use `down -v` unless intentionally deleting the entire
installation's data. No scientific host environment or Docker socket is mounted.
If an old stack uses generated secrets, keep them; changing `POSTGRES_PASSWORD`
in `.env` does not change an existing database's password.

The backend inherits the official CLI base by digest. Override it only with a
qualified published successor and rebuild while stopped, after backup:

```bash
# In .env: WINDING_FIELD_CLI_IMAGE=ghcr.io/limegs/winding-field-cli@sha256:<qualified-digest>
docker compose build
```

`deploy/cli-image.env` names the CLI release (now 2.0.3, `ghcr.io/limegs/winding-field-cli:2.0.3`,
pinned by digest). `tools/dev_up.sh` runs
`tools/cli_image.sh`, which pulls the published CUDA image and pins it by registry
digest; if ghcr.io does not have it yet (or the registry is unreachable) it
builds the image on this host from the release commit as `winding-field-cli:2.0.3-cuda-local`
with the CLI's CUDA build arguments (slow the first time; later starts reuse it). An explicit
`WINDING_FIELD_CLI_IMAGE` (environment or `.env`) always wins. Plain
`docker compose up` without the script uses the release tag.

The base includes Flatboi SLIM; protected-streaming compatibility still
needs qualification in the actual runtime. Native
install likewise depends on the actual CLI capabilities; neither package setup
nor `/readyz` proves all scientific workflows are available. Studio always uses
the CUDA image and requests the host GPUs; this needs Docker GPU access (NVIDIA
Container Toolkit) and a CUDA 12.8-compatible driver, never a requirement override
or automatic driver installation.

## Production deployment

Quick-start setup is not a production deployment recipe. Preserve backups,
configure OIDC and an authenticated HTTPS reverse proxy, review managed filesystem
bindings, and qualify the selected scientific runtime before exposing services.
Published Compose ports stay on loopback; use a reviewed proxy instead of weakening
local authentication or binding insecure development services to a network.

Production settings refuse to start unless `STUDIO_ENV=production`,
`STUDIO_AUTH_MODE=oidc`, issuer/audience, `STUDIO_REQUIRE_HTTPS=1` and a worker
token of at least 24 characters are set. The web container serves the built
SPA through nginx and proxies `/v1` to the API.

The API runs `alembic upgrade head` before starting in Compose. A migration must
not be used as a substitute for backup/restore testing. Current runtime blockers
remain documented in README; do not promote installation success to production
or GPU qualification.

## Backup and restore

For a configured **native** environment:

```bash
make backup          # writes backups/studio-<utc>.tar.gz
make restore-test    # extracts the newest archive and verifies every digest
```

Load your native runtime configuration first (`source .studio-runtime.sh`) so
these commands use the same data/database paths as your services. Keep the runtime
file private. These host tools require Studio's Python environment and are not a
Docker-host prerequisite.

For **Docker**, use PostgreSQL and volume backups while application writers are
stopped. From the configured Compose checkout, choose a new private backup folder:

```bash
umask 077
backup="backups/docker-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$backup"
docker compose stop worker scheduler preview api
docker compose exec -T db sh -c 'pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB"' > "$backup/database.sql"
docker compose run --rm --no-deps -T --entrypoint tar api -czf - -C /data . > "$backup/data.tar.gz"
# Verify the archive/dump and restore them in a separate test project before relying on them.
tar -tzf "$backup/data.tar.gz" > /dev/null
docker compose start api preview scheduler worker
```

Keep deployment credentials in a separate private secret backup. Restore the dump
and artifacts into a disposable, matching-version Compose project and validate
the application before replacing any live volumes. The native helper's hashed
archive format below is distinct from this PostgreSQL/volume backup.

A backup contains `manifest.json`, a consistent database snapshot
(`database/studio.sqlite` or `studio.sql`), and hashed payload files. The live
SQLite database and its `-wal`/`-shm` sidecars are excluded because they mutate
during the archive; the snapshot is the authoritative database copy.
`restore-test` checks every payload size and SHA-256, the database digest and
SQLite `PRAGMA integrity_check`, and required tables. It does not replace a
live deployment.

Manual restore:

1. Stop API, scheduler, worker and preview.
2. Move the current data root and database aside.
3. Extract the archive; copy `payload/*` into the data root.
4. Restore `database/studio.sqlite` as the configured `STUDIO_DATABASE_URL`
   target (or replay `studio.sql` with `psql` for PostgreSQL).
5. Start services and run `curl -fsS …/readyz`, then inspect a recent run.

The manifest has no absolute-path dependency during restore; `restore-test`
only verifies contents.

## Stop, failure and recovery

- `POST /v1/projects/{id}/runs/{run_id}/actions` with `stop` is cooperative and
  uses the adapter's stop contract; `cancel` and `resume` are also available.
  A recipe without a verified stop contract does not advertise `stop`.
- If a worker stops heartbeating, the attempt and run become
  `RECONCILIATION_REQUIRED`. Inspect artifacts on disk before choosing an
  action; `mark_terminated` closes the run without pretending it completed.
- Stale attempts are never silently reclaimed, because a second writer could
  corrupt the workspace.
- Failed runs without receipts are reported as failed and unverified, not as
  successful publications.

## Retention

`POST /v1/projects/{id}/storage/retention/preview` is non-destructive.
Applying retention requires an explicit non-dry-run request and admin role;
pins protect resources. Review the preview before applying.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| API 503 at `/readyz` | database reachability and `STUDIO_DATA_ROOT` existence |
| plan not `READY` | preflight errors, runtime profile capabilities, input revisions |
| run queued forever | worker online in Admin, claim token, allowed executables |
| `RECONCILIATION_REQUIRED` | worker log, heartbeat age, workspace contents |
| preview `PREVIEW_UNAVAILABLE` | preview process, token, path inside managed roots |
| `IMPORT_OUTSIDE_ROOTS` | `STUDIO_IMPORT_ROOTS`; use `copy`/`upload` or add the root |
| contract check fails | CLI checkout moved or is dirty; review the diff, then re-freeze |
| worker cannot execute CLI | allowlist env, executable existence, Python module path |
| clone/download returns404 | private repository access; verify Git credentials, never embed a token in a URL |
| quick installer rejects host | use Ubuntu24.04 x86_64 with Node22/npm, or the documented Docker path |
| build/frontend unavailable | inspect npm output, build `apps/web`, check `STUDIO_WEB_ROOT` |
| installer refuses existing directory/environment | inspect ownership and original error; do not reset edits or delete data to bypass it |
| native launcher refuses PID ownership | inspect the referenced process; old/unrelated services are not automatically killed |

Logs are structured in the API and plain in worker/preview. Every API error
carries a correlation id; use it to join audit events and service logs.
