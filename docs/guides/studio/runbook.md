# Run Studio with a native worker

**Private local evaluation only.** Read the [architecture](architecture.md) and
[Studio environment variables](../../../studio/docs/ENVIRONMENT.md).
Use a disposable workspace. Keep services on loopback. Select one startup
method per workspace. Do not share a queue between two consumers.

## Linux Compose

From the repository root, select an unused private data directory.

```sh
export STUDIO_HOST_DATA_ROOT="$PWD/studio/studio-data"
sudo install -d -m 0700 -o 10001 -g 10001 "$STUDIO_HOST_DATA_ROOT"
docker compose -f studio/docker-compose.yml up --build -d
docker compose -f studio/docker-compose.yml ps
```

Open `http://127.0.0.1:8080/`. Generate a synthetic scan with the
[CPU tutorial](../../tutorials/quick-start.md). Import `scan/ct.npy`. Select its revision on the engine screen.

Load the example. Submit it. Examine the events. Do the verification checks on the mesh.

When you compare builds, record the
[installed contract](../../migration/image.md#capture-the-studio-contract).

```sh
docker compose -f studio/docker-compose.yml logs api worker
docker compose -f studio/docker-compose.yml down
```

Keep logs private. When you stop services, keep the data and volume backups.

## Host development

Follow the [host prerequisites](../../../studio/README.md#native-installation-and-development)
and build `sprezzatura` and `sprezzatura-mesh` together. From `studio/`,
use `make install`, `make verify` and `make smoke` before you start the stack.
The smoke test needs free ports 8000, 8010 and 5173.
Set `STUDIO_ENGINE_BIN` to the absolute C++ executable path. The launcher
defaults to the sibling `sprezzatura-mesh` for display.

`studio/tools/local_stack.sh` launches `$STUDIO_ENGINE_BIN worker`, `studio-preview`,
`studio-api`, and `studio-scheduler` directly on the host without Docker.

```sh
bash ./tools/local_stack.sh start
bash ./tools/local_stack.sh status
bash ./tools/local_stack.sh logs
bash ./tools/local_stack.sh stop
```

To serve the built Web UI on `http://127.0.0.1:8000/`, build the frontend
(`npm --prefix apps/web run build`, also run by `make verify`) and set
`STUDIO_WEB_ROOT` to the built directory before starting the stack:

```sh
export STUDIO_WEB_ROOT="$PWD/apps/web/dist"
bash ./tools/local_stack.sh start
```

(`studio/tools/install.sh` records `STUDIO_WEB_ROOT` in `.studio-runtime.sh`
automatically; when `STUDIO_WEB_ROOT` is unset, port 8000 serves the API only.)
For frontend live reload during development, run `npm run dev` in `studio/apps/web`
and open `http://127.0.0.1:5173/`.

## Production deployment

Quick-start and local evaluation setups are not production deployments. Before
exposing Studio to remote or multi-user access, configure:

- **OIDC authentication:** set `STUDIO_ENV=production`, `STUDIO_AUTH_MODE=oidc`,
  `STUDIO_OIDC_ISSUER`, and `STUDIO_OIDC_AUDIENCE` with HTTPS OIDC endpoints
  (and `STUDIO_OIDC_JWKS_URL` / `STUDIO_OIDC_ADMIN_GROUP` as required).
- **HTTPS reverse proxy and trusted proxy CIDRs:** set `STUDIO_REQUIRE_HTTPS=1`
  and terminate TLS at a reviewed reverse proxy or gateway that forwards a
  single `X-Forwarded-Proto: https` header and streams SSE without buffering.
  Configure `STUDIO_TRUSTED_PROXY_IPS` (default `127.0.0.1,::1`) with the
  comma-separated IP addresses or CIDRs of proxies allowed to assert
  `X-Forwarded-Proto: https` (for example, the Docker Compose bridge subnet
  when routing through the bundled nginx `web` container). Requests that arrive
  without direct HTTPS or a single `X-Forwarded-Proto: https` header from a
  trusted proxy receive HTTP `426 HTTPS_REQUIRED`.
- **Health probe exemptions and security headers:** when `STUDIO_REQUIRE_HTTPS=1`,
  plain HTTP `/healthz` and `/readyz` probes are exempted only from loopback
  peers (`127.0.0.1`, `::1`); non-loopback health checks must use HTTPS or pass
  through a trusted proxy sending `X-Forwarded-Proto: https`. Responses always
  include `X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`,
  and effective HTTPS responses also include
  `Strict-Transport-Security: max-age=31536000; includeSubDomains`.
- **Loopback-only Compose ports:** keep published Compose ports bound to
  `127.0.0.1` (`studio/docker-compose.yml`) and route external traffic only
  through the reviewed proxy. `studio/deploy/nginx.conf` preserves an upstream
  `X-Forwarded-Proto` header (falling back to `$scheme`) only because Compose
  binds the `web` port to `127.0.0.1`, preventing untrusted clients from
  spoofing the header directly.
- **Distinct service tokens:** provision separate `STUDIO_WORKER_TOKEN` and
  `STUDIO_PREVIEW_TOKEN` values of at least 24 characters without a `dev-`
  prefix; `STUDIO_ENV=production` rejects shared or default tokens at startup.

Installation or local smoke checks do not establish OIDC, GPU, or production
qualification. Track remaining production release gates in the
[native Studio release checklist](../../migration/native-studio.md).

## Troubleshooting

- **`426 HTTPS_REQUIRED` behind a reverse proxy or load balancer:** verify that
  the peer IP seen by the API (such as the TLS gateway or the Compose `web`
  container bridge IP) is included in `STUDIO_TRUSTED_PROXY_IPS`, that the
  proxy sends a single `X-Forwarded-Proto: https` header (multiple or
  comma-joined values are rejected), and that non-loopback `/healthz` or
  `/readyz` probes use HTTPS or a trusted proxy.
- **API healthy, queue unavailable:** examine the worker log and make sure that
  both services see `pending/runtime.json` and the consumer lease. Check
  ownership and filesystem locks. Do not fabricate a readiness record.
- **Identity mismatch:** compare executable and catalogue digests. Restore
  the matching build or start a new workspace. Keep the original receipts.
- **Rejected input:** examine the rejection reason, correct the request
  and use a new attempt identifier. Keep the earlier result intact.
- **GPU unavailable:** Compose uses CPU by default. Follow the
  [worker profile](../../ref/native-worker.md) for host CUDA. Record missing
  hardware evidence separately.
