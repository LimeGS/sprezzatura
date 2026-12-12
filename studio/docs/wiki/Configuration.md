# Configuration

Server-side settings, read from the environment (or `.env`) with the `STUDIO_` prefix. They are set by whoever
runs the Studio server, not in the UI. Full operating guide: `docs/RUNBOOK.md` in the repository.

## Server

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
| `STUDIO_MCP_ALLOWED_HOSTS` / `_ORIGINS` | loopback / none | MCP transport trust lists ([[API and MCP]]) |
| `STUDIO_ALLOW_REMOTE_IMPORTS` | `0` | enable remote import |
| `STUDIO_REMOTE_IMPORT_ALLOWLIST` | empty | host allowlist for remote imports |
| `STUDIO_RUN_HEARTBEAT_SECONDS` | `5` | worker heartbeat cadence |
| `STUDIO_RUN_STALE_SECONDS` | `60` | attempt staleness cutoff |
| `STUDIO_STOP_GRACE_SECONDS` | `120` | cooperative stop window |
| `STUDIO_KILL_AFTER_SECONDS` | `30` | grace before force kill |
| `STUDIO_PLAN_TTL_SECONDS` | `900` | plan validity before dispatch |
| `STUDIO_RETENTION_GRACE_DAYS` | `30` | default retention grace |
| `STUDIO_MAX_UPLOAD_BYTES` / `_MAX_IMPORT_BYTES` | 8/64 GiB | ingest limits |

## Worker and job containers

Every CLI job runs in the pinned CLI image (`deploy/cli-image.env`: repository, tag and `@sha256` digest).

| Variable | Default | Meaning |
| --- | --- | --- |
| `STUDIO_WORKER_CONTAINER_IMAGE` | — (required) | pinned CLI image; production requires `@sha256:` |
| `STUDIO_WORKER_CONTAINER_MOUNTS` | none | extra same-path binds `path[:ro\|rw]` |
| `STUDIO_WORKER_CONTAINER_GPUS` | `all` (compose, `local_stack.sh`) | value for `--gpus`; Studio always runs CUDA |
| `STUDIO_WORKER_CONTAINER_USER` | `1000:1000` | uid:gid of job containers |
| `STUDIO_WORKER_CONTAINER_MEMORY` / `_MEMORY_SWAP` | no limit | Docker `--memory` / `--memory-swap` for each job, e.g. `21g` / `64g` |
| `STUDIO_WORKER_CONTAINER_NETWORK` | `host` | job network |

Other worker variables: `STUDIO_API_URL`, `STUDIO_WORKER_NAME`, `STUDIO_WORKER_POLL_SECONDS`,
`STUDIO_WORKER_HEARTBEAT_SECONDS`, `STUDIO_WORKER_DOCKER`, `STUDIO_WORKER_CLAIM_TIMEOUT`.

## Science (preview) service

| Variable | Meaning |
| --- | --- |
| `STUDIO_SCIENCE_IMAGE` | Studio image built `FROM` the CLI image; runs coverage, geometry, tiles and runtime probes |
| `STUDIO_SCIENCE_GPUS` | GPUs visible to its torch/CUDA probe (default `all`) |
| `STUDIO_SCIENCE_MOUNTS` | extra read-only binds for the science container |
| `STUDIO_PREVIEW_HOST` / `STUDIO_PREVIEW_PORT` | where it listens |
| `STUDIO_FLATBOI_APP_RUN` | Flatboi (SLIM) runtime inside the image (default `/opt/vc3d/AppRun`) |

## Local stack (`tools/local_stack.sh`)

`STUDIO_API_PORT`, `STUDIO_PREVIEW_PORT`, `STUDIO_WEB_PORT`, `STUDIO_BIND_HOST`, `STUDIO_SCHEDULER_INTERVAL`.

## MCP

`STUDIO_MCP_ALLOWED_HOSTS` and `STUDIO_MCP_ALLOWED_ORIGINS` list the hosts and browser origins allowed to use
`/mcp` (default: loopback only, no origins). Example: `STUDIO_MCP_ALLOWED_HOSTS=localhost:*,127.0.0.1:*,studio.example:8800`,
`STUDIO_MCP_ALLOWED_ORIGINS=https://studio.example:8800`. Never use `*` origins.
