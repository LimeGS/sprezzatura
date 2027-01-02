# Runbook

> **Archived (historical CLI-image deployment):** This runbook documents the retired CLI-image and Docker-socket deployment and is retained only for historical traceability. For active native Studio setup, local host development, and production deployment, use [docs/guides/studio/runbook.md](https://limegs.github.io/sprezzatura/guides/studio/runbook/), [docs/guides/studio/architecture.md](https://limegs.github.io/sprezzatura/guides/studio/architecture/), and [studio/README.md](../README.md).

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
- `studio-preview`: the science service that inspects geometry, coverage, tiles,
  and runtime probes with read-only access to `STUDIO_DATA_ROOT` and any extra
  comma-separated paths in `STUDIO_PREVIEW_ROOTS`. Open http://127.0.0.1:8000 after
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

All Studio backend settings use the `STUDIO_` prefix. Defaults are safe for a
single-user local stack only. See [ENVIRONMENT.md](ENVIRONMENT.md) for the
complete, CI-verified reference of every API, scheduler, worker, preview, and
adapter variable with its exact type and default.

Key groups:

- **API and storage:** `STUDIO_ENV`, `STUDIO_BIND_HOST`, `STUDIO_API_PORT`,
  `STUDIO_DATABASE_URL`, `STUDIO_DATA_ROOT`, `STUDIO_MANAGED_ROOTS`,
  `STUDIO_IMPORT_ROOTS`, `STUDIO_IMPORT_AUTHORIZATION_ROOT`, `STUDIO_WEB_ROOT`,
  `STUDIO_CORS_ORIGINS`, `STUDIO_LOG_LEVEL`, and `STUDIO_OFFLINE`.
- **Native mode and readiness:** `STUDIO_NATIVE_ONLY` (default `True`, required
  in production) and `STUDIO_ENGINE_SHA256` (required for native `/readyz` to
  return `200`), plus optional plugin digests (`STUDIO_ENGINE_CUDA_SHA256`,
  `STUDIO_ENGINE_SURFACE_CUDA_SHA256`, `STUDIO_ENGINE_CUDSS_SHA256`,
  `STUDIO_ENGINE_PROVIDER_SHA256`).
- **Authentication and transport:** `STUDIO_AUTH_MODE`, `STUDIO_OIDC_*`,
  `STUDIO_REQUIRE_HTTPS`, `STUDIO_TRUSTED_PROXY_IPS`, `STUDIO_WORKER_TOKEN`,
  `STUDIO_PREVIEW_TOKEN`, `STUDIO_MCP_ALLOWED_HOSTS`, and
  `STUDIO_MCP_ALLOWED_ORIGINS` ([MCP access](MCP.md)).
- **Preview (science) service:** `STUDIO_PREVIEW_URL`, `STUDIO_PREVIEW_HOST`,
  `STUDIO_PREVIEW_PORT`, `STUDIO_PREVIEW_ROOTS` (extra read-only mounts), and
  `STUDIO_CLI_IMAGE`.

### Science boundary

Nothing scientific runs on the API host. CLI jobs run in the CLI image; every
Studio scientific function (CT/Lasagna/AFV geometry and coverage, OME/Zarr
geometry, field ranges, mesh publication reads, tiles, streamed-field
inspection, CLI runtime probes) runs in the science service (`studio_science`,
served by `studio-preview` in the Studio image). The API calls it over HTTP with
`STUDIO_PREVIEW_URL`/`STUDIO_PREVIEW_TOKEN`; `tests/unit/test_science_boundary.py`
fails if the API imports scientific code again. An unreachable service is a
`503 SCIENCE_SERVICE_UNAVAILABLE`, never a host fallback.

Worker container settings (see [ENVIRONMENT.md](ENVIRONMENT.md#worker-service-studio-worker)
for all defaults and worker polling options):

- `STUDIO_WORKER_CONTAINER_IMAGE`: pinned CLI image. `STUDIO_ENV=production`
  requires an `@sha256:` digest.
- `STUDIO_WORKER_CONTAINER_NETWORK`: native jobs always force `--network none`.
  Non-native jobs also default to `--network none` when unset, and allow an override when explicitly set.
- `STUDIO_WORKER_CONTAINER_GPUS`: unset by default. The launcher passes `--gpus`
  to Docker on non-native jobs only when this variable has a value.
- `STUDIO_WORKER_CONTAINER_USER` (default `1000:1000`),
  `STUDIO_WORKER_CONTAINER_MOUNTS`, `STUDIO_WORKER_CONTAINER_MEMORY`, and
  `STUDIO_WORKER_CONTAINER_MEMORY_SWAP`.

Each attempt also mounts its workspace and output read-write, and
`WINDING_CT_ROOTS` and absolute argument paths read-only.
STOP/force-stop use `docker kill` on `studio-attempt-<id>`; a restarted worker
kills containers labelled with its name. Native SLIM requires the candidate CLI, a working FP64 CUDA device, CuPy and cuDSS. The
science service runs a small solve. Before launching the CLI, the worker checks the
solver source hash and CUDA identity inside the selected job image.

The integrated capture reads the CLI and core Git trees from the monorepo, compares them with the installed wheel manifests and introspects the parser inside the selected Docker image by immutable local ID. The registry digest is recorded separately when present. The historical snapshot in the Studio root is reserved for compatibility tests.

## Contract drift

```bash
make contract-check     # compare parser surface and provenance to the snapshot
make client-check       # generated TypeScript client matches OpenAPI
```

Use an isolated Studio Python with the installed candidate adapters and contracts. Set `PY` to that interpreter and `PACKAGES` to the distribution directory. For a fresh capture, archive the previous `deploy/candidate` directory and run `make freeze-contract`. This creates the snapshot, lock, coverage matrix, inventory and runtime candidates together. Keep them together when rebuilding the services. Run `make runtime-check` with the original wheel directory. Never edit the snapshot by hand.

Run `make test-candidate-api CLI_PYTHON=/absolute/path/to/cli/python` with the installed CPU candidate. The test captures its parser, checks Studio's 59 route mappings, and exercises typed recipes, MCP permissions, rejected requests and receipt discovery.

For each operation the test compiles required arguments and checks the Docker command without starting a container. The console routes use the image's default entrypoint. Only `wf.patch_continue` and `wf.tifxyz_build` use dedicated modules. The worker checks each module against the assignment's operation ID and starts it with the image's isolated Python interpreter. The host test checks both installed modules with `--help`. This verifies command routing only. Actual job execution and image identity require the deployment checks.

For `patch.continue`, supply `source_export`, `mesh_bundle` and `config` as project input revisions. Pass `source_identity_sha256` as a lowercase hexadecimal digest in parameters. For `admin.tifxyz_build`, select only the backend. Studio selects `c++` for CPU and `nvcc` with `g++` for CUDA from the image. Revalidate older plans and queued jobs if their input or compiler bindings differ.

The installed CPU check also builds the TIFXYZ library in a temporary workspace. Studio verifies the v1 `accelerator.json` manifest, pinned source hashes and `predicates.so` size and digest without loading the library. Review the pins in `studio_adapters/module_receipts.py` when updating the three CLI predicate sources. Patch continuation requires the final root `PATCHES.json`, matching source identity, tile counts and the SHA-256 of the CT ledger. The receipt check does not re-render tiles or confer physical acceptance. A generic `RUN.json` cannot complete either module job.

The classical demo creates a plan over MCP, queues the run through REST and claims the assignment as a test worker. An isolated host subprocess runs the installed CLI with the validated arguments in a temporary workspace. The test requires a nonempty gallery and a complete run, verifies the field and checkpoint digests and checks that REST and MCP report the same field artifact. Look for the `studio-host-cpu-demo` JSON record. A successful export does not establish convergence or physical acceptance. The worker registration and transport are local test fixtures. A deployed worker, Docker identity, OIDC, UI and GPU execution require separate qualification.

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

Compose uses a PostgreSQL named volume (`studio_db`) and a same-path host
bind for managed data. Set `STUDIO_HOST_DATA_ROOT` to an absolute path
(default `/srv/winding-field-studio/data`). The API, scheduler, preview and
worker all see this path as `STUDIO_DATA_ROOT`. Preview reads it read-only.
Only the worker mounts `/var/run/docker.sock` to start sibling CLI jobs.
Treat its access as host administration and isolate the daemon and host.
The frontend listens on `127.0.0.1:8080` and API on `127.0.0.1:8000`.
Avoid `down -v` because it deletes the named database volume.
If an old stack uses generated secrets, keep them; changing `POSTGRES_PASSWORD`
in `.env` does not change an existing database's password.

The current worker uses the [native deployment](https://limegs.github.io/sprezzatura/guides/studio/runbook/).
The following CLI capture procedure applies only to the historical integrated
CUDA image. Use its original checkout and matching packages for replay.

```bash
export WINDING_FIELD_CLI_IMAGE="sprezzatura-cli:cuda-$(git rev-parse HEAD)"
make freeze-contract PY=python3
make contract-check runtime-check PY=python3
docker compose build
docker compose up -d
```

The historical release listed in `deploy/cli-image.env` predates native CUDA SLIM.
The Studio build checks the selected CLI's default recipe. The science service then exercises the solver on the device.
Production requires a qualified registry digest in `WINDING_FIELD_CLI_IMAGE`; local image tags are for development.
GPU execution requires NVIDIA Container Toolkit and a CUDA 12.8-compatible driver.

### Native image capture

To check a separate CPU SDK image, use its local image ID or immutable
registry digest. From `studio/`, supply the distribution used for
[SDK staging](https://limegs.github.io/sprezzatura/migration/image/#verify-a-separate-sdk-image)
and the passing SDK profile for the same revision:

```bash
python -m studio_contracts.candidate --sdk-only --image "$SDK_IMAGE" \
  --packages "$PACKAGES" --sdk-profile "$SDK_PROFILE"
```

This command runs `build_image.sh --stage-only`, compares `science.json` and
`science.txt`, measures `verify_native.sh`, `verify_runtime.py` and the
executable in the inspected image, then runs the isolated SDK check.
It prints a separate identity. It cannot freeze a CLI parser or authorize
a prepared CLI launch. The C++ worker image contains no SDK.

For a historical image built with `--native-profile`, use its exact
`sprezzatura-cli:cuda-<revision>-native` tag or registry digest. Set
`SDK_PROFILE` to the passing SDK profile, including `summary.json` and the
wheel in `dist/`. By default Studio checks `profiles/` beside the directory
specified by `PACKAGES`. Use the same profile for capture and verification.
Studio checks the source revisions and SDK wheel, measures the verifier
and engine in the pinned image, then runs an offline CPU solve and restart
inside it. The lock binds those receipts to the image ID. Prepared native launch is opt-in for `prepared.build.npy` with this profile.
Select `engine=native`, an absolute `native_iterations` budget, and registered
input revisions for `config`, `target`, `weights`, `observed` plus any declared
`fixed` and `constraints`. The API maps the recipe to isolated read-only mounts
and preserves its declared hashes. The worker rechecks the native verifier,
installed runtime and config in the pinned image with networking disabled.
The CPU SDK checks scientific inputs. Resume the original job to increase
`native_iterations` while retaining the partition and source identities.
Only a converged attempt with a matching generation, residual verification,
field and mask is published. Physical review is separate. Real image and
resume qualification remain pending.

### Locked service builds

Run the contract commands with uv 0.13.13 on PATH. Capture exports the role
requirements from the frozen lock, including package hashes, to the same
private candidate directory as the CLI identity. Rebuild all images after
changing the contract or Studio sources. The Docker build rejects stale
source and requirement hashes. Keep the prior locks, images and data
together for rollback. The API and scheduler share the control target and
retain NumPy, Pillow and numcodecs for bounded metadata and artifact readers.
The worker image has HTTPX, a verified Docker client and only the launcher
and contract reader. Only preview derives from the candidate CUDA image.
Use `docker compose build` with BuildKit and qualify images on Linux amd64.
Run `make runtime-check` to check the resolved Compose targets, CLI image
overrides and Docker socket mounts. This checks intended service configuration.
Record actual image IDs and verify live probes before promotion.

## Production deployment

Quick-start setup is not a production deployment recipe. Preserve backups,
configure OIDC and an authenticated HTTPS reverse proxy, review managed filesystem
bindings, and qualify the selected scientific runtime before exposing services.
Published Compose ports stay on loopback; use a reviewed proxy instead of weakening
local authentication or binding insecure development services to a network.

Production settings refuse to start unless `STUDIO_ENV=production`,
`STUDIO_NATIVE_ONLY=1` (enabled), `STUDIO_AUTH_MODE=oidc`, issuer/audience,
`STUDIO_REQUIRE_HTTPS=1` and separate worker and preview tokens of at least
24 characters are set. In native mode, `/readyz` returns `200` only when
`STUDIO_ENGINE_SHA256` matches the running native engine and the native worker
reports `ONLINE` (see [ENVIRONMENT.md](ENVIRONMENT.md#production-and-native-readiness-rules)).
Before upgrading a deployment that reused one token, provision distinct values
for the API and their matching services while writers are stopped. The API
rejects a shared value at startup.

Use a trusted HTTPS gateway for OIDC. Route `/v1/` and `/mcp` to the API on
loopback and `/` to the web service. Preserve the original Host with port,
forward a single `X-Forwarded-Proto: https` header, and stream SSE without
buffering. Set `STUDIO_TRUSTED_PROXY_IPS` (default `127.0.0.1,::1`) to the
comma-separated IP addresses or CIDRs of proxies allowed to assert
`X-Forwarded-Proto: https` (including the Docker bridge subnet when routing
through the bundled nginx `web` container). `studio/deploy/nginx.conf` preserves
an incoming `X-Forwarded-Proto` header (falling back to `$scheme`) only because
Compose binds the `web` port to `127.0.0.1`, preventing untrusted clients from
spoofing it directly. When `STUDIO_REQUIRE_HTTPS=1`, requests without direct
HTTPS or a single `X-Forwarded-Proto: https` header from a trusted proxy fail
with HTTP `426 HTTPS_REQUIRED`; plain HTTP `/healthz` and `/readyz` probes are
exempted only from loopback peers (`127.0.0.1`, `::1`). Responses always include
`X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`, and
effective HTTPS responses also set
`Strict-Transport-Security: max-age=31536000; includeSubDomains`. Enforce the
MCP host and origin allowlists. For same-origin browser sessions, authenticate
at the gateway, strip `X-Studio-User` and overwrite `Authorization` with a
bearer access token for the Studio audience. Protect cookies with Secure,
HttpOnly and SameSite and validate Origin and CSRF on state changes. Keep
tokens out of browser storage. Use a short-lived credential injected through
`STUDIO_SMOKE_BEARER_TOKEN` for `python tools/smoke.py --base-url https://studio.example.org`.
Use the disposable deployment's origin and omit the development user header.
The smoke test creates a project and runs a demo.

For a read-only browser check, set `STUDIO_WEB_BASE_URL` to the HTTPS origin
and `STUDIO_OIDC_STORAGE_STATE` to a private Playwright session file outside
the checkout. Use an account with project access. In `apps/web`, run
`npx --no-install playwright test --config=playwright.oidc.config.ts`.
It verifies desktop and mobile access through REST and MCP, and rejection
of an unauthenticated development identity. Qualify worker execution separately.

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

### Compose snapshot and isolated rehearsal

For the synthetic Linux check, run `python -I tools/check_docker_backup.py`
from Studio on a disposable Docker runner. It generates a unique Compose
project with a private PostgreSQL 16 instance and four stopped containers
sharing a test bind. It checks for a known SQL row and receipt, removes
the source project and restores the archive without published ports.
For a schema upgrade and rollback rehearsal, run the following command from
Studio with its locked Python environment on a disposable Linux Docker host.

```bash
.venv/bin/python -I tools/check_docker_backup.py --upgrade
```

This check runs Studio's Alembic migrations over a private PostgreSQL Unix
socket. It backs up the initial schema with a project, completed run and
managed receipt. After removing the source stack it verifies the dump and
files, restores them in a fresh database, upgrades to head and checks the
schema, run states and publication digest. It changes the upgraded copy,
discards it and restores the original pair again. The final check requires
the original revision and receipt. These checks cover disposable data.
Rehearse application startup and production data recovery separately.

Run from the configured Studio checkout on a trusted Linux Docker host with
Python 3.12. Drain jobs and stop all writers, including any external workers.
Keep the existing containers and the database service. Use a new private
backup directory outside both the checkout and managed data. Allow space for
the SQL dump, gzip archive, temporary extraction and a disposable database.

```bash
umask 077
backup="$HOME/studio-backups/docker-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$HOME/studio-backups"
docker compose stop worker scheduler preview api
python3 tools/docker_backup.py create "$backup"
python3 tools/docker_backup.py restore-test "$backup"
```

The helper checks that the API points to the bundled Compose database
and verifies that every backend process mounts the API's effective data
root at the same absolute path. It reads
the original API mounts read-only and captures a per-file SHA-256 inventory,
`data.tar.gz` and a plain PostgreSQL `database.sql` dump. Empty inventories
and dumps fail. Keep the reported manifest hash in an independent trusted
record. Check it against `sha256sum "$backup/manifest.json"` before each
later rehearsal. Keep credentials, CLI and service image digests, and
`deploy/candidate` together in private recovery storage.

Only rehearse trusted archives. The test verifies both hashes and extracts
regular files and directories into temporary storage. It rejects links,
missing files, unexpected files and altered content. It runs PostgreSQL from
the recorded local image ID in a fresh container without network or host
mounts. SQL errors fail the rehearsal. It requires an Alembic revision and
compares the resulting dump to the source, ignoring only generated psql
restriction keys. The comparison is strict about row order. Investigate any
difference before proceeding. A failed snapshot or rehearsal leaves writers
stopped. Preserve errors and use a fresh destination for any new attempt.

For a full upgrade rehearsal, use a separate disposable host with the same
absolute data path, matching service images and a fresh Compose project.
Include a known managed artifact in the test fixture before the snapshot.
Restore the verified archive and load the dump into the empty database
with `psql -X -v ON_ERROR_STOP=1` as the Studio user. Check file ownership,
row data, Alembic revision, receipts and the known artifact. Launch the
original version, repeat those checks after migration, then restore the
original pair again on a clean copy. The helper alone cannot confirm
application-level recovery. Resume the original stack only after review
with `docker compose start api preview scheduler worker`.

### Native archive format and restore

Run `.venv/bin/python -m pytest -q tests/integration/test_sqlite_recovery.py`
from Studio to rehearse a SQLite upgrade and rollback. The test uses a temporary
database at the initial Alembic revision, committed WAL data and a synthetic
run receipt. It checks the migrated rows and the receipt through Studio,
sets aside the upgraded copy, then restores the original schema, rows and
managed file from the verified snapshot.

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

`POST /v1/projects/{id}/storage/retention/preview` is non-destructive and
available to project `viewer`, `operator`, and `admin` roles. Setting
`include_cache: true` includes global cache candidates only for deployment-wide
Studio admins (`principal.is_admin`); for non-deployment admins (including
project-only admins), `retention/preview` omits global cache candidates.

Applying retention via `POST /v1/projects/{id}/storage/retention/apply` requires
an explicit `dry_run: false` request and at least a project admin role
(`AdminProject`) for project-scoped cleanup. Setting `include_cache: true` on
`retention/apply` additionally requires a deployment-wide Studio admin
(`principal.is_admin`); project admins without deployment-wide Studio admin
rights receive `403 FORBIDDEN`. Pins protect resources. Review the preview
before applying.

### Role-gated host path redaction

Studio omits host filesystem paths for `viewer` and `operator` roles across
archive, import, resource, and storage responses, and includes them only for
`admin` roles (`include_paths(role)`).

## Troubleshooting

| Symptom | Check |
| --- | --- |
| API 503 at `/readyz` | database reachability, `STUDIO_DATA_ROOT` existence, `STUDIO_ENGINE_SHA256`, and native worker status |
| `426 HTTPS_REQUIRED` | `STUDIO_TRUSTED_PROXY_IPS` includes the proxy/Docker bridge CIDR, proxy sends a single `X-Forwarded-Proto: https` header, and non-loopback `/healthz` or `/readyz` probes use HTTPS |
| plan not `READY` | preflight errors, runtime profile capabilities, input revisions |
| run queued forever | worker online in Admin, claim token, allowed executables |
| `RECONCILIATION_REQUIRED` | worker log, heartbeat age, workspace contents |
| preview `PREVIEW_UNAVAILABLE` | preview process, token, path inside managed roots |
| `IMPORT_OUTSIDE_ROOTS` | `STUDIO_IMPORT_ROOTS`; use `copy`/`upload` or add the root |
| contract check fails | CLI checkout moved or is dirty; review the diff, then re-freeze |
| worker cannot execute CLI | allowlist env, executable existence, Python module path |
| clone/download returns404 | repository URL, network access or Git credentials; never embed a token in a URL |
| quick installer rejects host | use Ubuntu24.04 x86_64 with Node22/npm, or the documented Docker path |
| build/frontend unavailable | inspect npm output, build `apps/web`, check `STUDIO_WEB_ROOT` |
| installer refuses existing directory/environment | inspect ownership and original error; do not reset edits or delete data to bypass it |
| native launcher refuses PID ownership | inspect the referenced process; old/unrelated services are not automatically killed |

Logs are structured in the API and plain in worker/preview. Every API error
carries a correlation id; use it to join audit events and service logs.
