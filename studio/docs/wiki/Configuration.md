# Configuration

Server-side settings use the `STUDIO_` prefix and come from the environment (or `.env`).
Operators configure them on the Studio host rather than in the UI.
See [ENVIRONMENT.md](../ENVIRONMENT.md) for the canonical, CI-verified reference of every variable, type, and default, and `docs/RUNBOOK.md` for the operating guide.

## API and server

`studio-api` reads `STUDIO_ENV`, `STUDIO_BIND_HOST`, `STUDIO_API_PORT`, `STUDIO_DATABASE_URL`, `STUDIO_DATA_ROOT`, `STUDIO_MANAGED_ROOTS`, `STUDIO_IMPORT_ROOTS`, `STUDIO_IMPORT_AUTHORIZATION_ROOT`, `STUDIO_WEB_ROOT`, `STUDIO_CORS_ORIGINS`, `STUDIO_LOG_LEVEL`, and `STUDIO_OFFLINE`.

Production (`STUDIO_ENV=production`) requires `STUDIO_NATIVE_ONLY=1`, `STUDIO_AUTH_MODE=oidc`, `STUDIO_OIDC_ISSUER`, `STUDIO_OIDC_AUDIENCE`, `STUDIO_REQUIRE_HTTPS=1`, and distinct `STUDIO_WORKER_TOKEN` and `STUDIO_PREVIEW_TOKEN` values of at least 24 characters.
In native mode, `/readyz` also requires `STUDIO_ENGINE_SHA256` and an `ONLINE` native worker.
See [API service](../ENVIRONMENT.md#api-service-studio-api) for the full table.

## Worker and job containers

Every CLI job uses the pinned image in `STUDIO_WORKER_CONTAINER_IMAGE` (production requires an `@sha256:` digest).

- `STUDIO_WORKER_CONTAINER_NETWORK`: native jobs always force `--network none`, and non-native jobs also default to `--network none` when unset (only non-native jobs allow an override).
- `STUDIO_WORKER_CONTAINER_GPUS`: unset by default. The launcher passes `--gpus` on non-native jobs only when this variable has a value.
- `STUDIO_WORKER_CONTAINER_USER` (default `1000:1000`), `STUDIO_WORKER_CONTAINER_MOUNTS`, `STUDIO_WORKER_CONTAINER_MEMORY`, and `STUDIO_WORKER_CONTAINER_MEMORY_SWAP`.
- Worker agent settings: `STUDIO_API_URL`, `STUDIO_WORKER_NAME`, `STUDIO_WORKER_BOOTSTRAP_TOKEN`, `STUDIO_WORKER_POLL_SECONDS`, `STUDIO_WORKER_HEARTBEAT_SECONDS`, `STUDIO_WORKER_CLAIM_TIMEOUT`, `STUDIO_WORKER_API_LOSS_SECONDS`, `STUDIO_CUDA_AVAILABLE`, and `STUDIO_WORKER_DOCKER`.

See [Worker service](../ENVIRONMENT.md#worker-service-studio-worker) for all defaults.

## Preview (science) service

`studio-preview` reads `STUDIO_PREVIEW_HOST` (default `127.0.0.1`), `STUDIO_PREVIEW_PORT` (default `8010`), `STUDIO_PREVIEW_TOKEN`, `STUDIO_DATA_ROOT`, `STUDIO_PREVIEW_ROOTS` (comma-separated extra read-only mounts), `STUDIO_LOG_LEVEL`, `STUDIO_ENGINE_SHA256`, and `STUDIO_CLI_IMAGE`.
See [Preview service](../ENVIRONMENT.md#preview-service-studio-preview) for details.

## Scheduler and adapters

- Scheduler: `STUDIO_SCHEDULER_INTERVAL` (default `2.0`).
- Adapters and contracts: `STUDIO_MESH_ENGINE` (default `/usr/local/bin/sprezzatura-mesh`) and `STUDIO_CONTRACT_PATH`.

## MCP

`STUDIO_MCP_ALLOWED_HOSTS` and `STUDIO_MCP_ALLOWED_ORIGINS` list the hosts and browser origins allowed to use `/mcp` (default: loopback only, no origins).
Example: `STUDIO_MCP_ALLOWED_HOSTS=localhost:*,127.0.0.1:*,studio.example:8800`, `STUDIO_MCP_ALLOWED_ORIGINS=https://studio.example:8800`. Never use `*` origins ([[API and MCP]]).
