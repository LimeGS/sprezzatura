# CLI in a container: inventory and plan

Date: 2026-11-18
Status: proposed (no code changes yet)

## Goal

Make the scientific CLI (field, mesh, flatten) run in a pinned container so its
dependencies stop leaking into the host, while Studio (API, worker, scheduler,
web) stays where it is until the container path is proven.

Non-goals for phase 1: moving Studio to Postgres, replacing Caddy/basic auth,
migrating production data, or containerising the media/scheduler stack.

## What already exists

- `deploy/Dockerfile` (Studio backend, `FROM ${CLI_IMAGE}`, uv venv, non-root
  user 10001) and `deploy/Dockerfile.web` + `deploy/nginx.conf`.
- `docker-compose.yml`: api, scheduler, worker, preview, web, Postgres, using
  the pinned CLI image
  `limegs/winding-field-cli@sha256:82daf9a2bbfad719531d3f10051e8b077c80ec5dfd475f024dbcc0a10a5e2a22`.
- That digest is present on self-hosted Linux runner as `limegs/winding-field-cli:v1.5.2`
  (13.5 GB). Other local images: `winding-field-studio:*`, `hyper-fibre:*`,
  `local/wf-stream-*`.
- Docker is active; `overlay2`; data-root `<docker-data-root>`; **nvidia runtime
  registered** (`Runtimes: nvidia`), `libnvidia-container` installed; 2×
  GTX 1660; 23 GB RAM.
- The pinned Flatboi pair is available:
  - launcher `AppRun` sha `c1e0ca2e…`
  - binary `usr/bin/flatboi` sha `2f89bfc9…` (recipe `installed-2f89bfc9`)
  - extracted VC3D tree works only with its bundled loader/libs (glibc 2.43,
    libscotch, OpenCV, absl): 167 libs, 242 MB.
- The deployed CLI source lives at `<cli-source-dir>` (editable in the GPU
  runtime), with `patch_pipeline.py` / `flattening_matrix.py` patched to resolve
  the vendored Flatboi (`_native/vc3d`) by default.

## What is missing / broken

1. **Docker socket access**: user 1000 is in `sudo` but **not** in `docker`;
   `/var/run/docker.sock` is `root:docker 0660`. The worker cannot start
   containers as-is.
2. **Disk headroom**: `/ssd` (docker root) has **5.8 GB free**, `/` 15 GB,
   `<bulk-storage>` 7.6 GB. Docker reports 53 GB images (28.5 GB reclaimable) and
   29 GB build cache. A new image needs headroom first.
3. **No CLI Dockerfile**: no Dockerfile in the CLI repo or deployment; the
   13.5 GB image came from the CLI project's CI. A derivative image is the
   cheapest path.
4. **Flatboi is not in any image**; only the two files are vendored, which is
   not enough (bundled glibc/libs required).
5. **Compose does not model production**: Postgres instead of the production
   SQLite DB, no `<bulk-storage>` or `<fast-storage>` mounts, no `--gpus`, no Caddy/basic
   auth/MCP, ports 8000/8080 instead of 8800.
6. **Worker launcher is host-only**: `studio_worker.launcher` executes argv on
   the host with an allowlist; there is no container mode.
7. **Contract identity**: the production `cli-contract.snapshot.json` has macOS
   paths and no console candidate, so generic CLI ops (export-sheets) cannot run
   outside an image that defines its own runtime.

## Phase 1 — CLI job container (recommended first)

### 1. Unblock operations

- Add user 1000 to the `docker` group (or run the worker as a dedicated user in
  that group). Re-login/restart the worker so the group applies.
- Reclaim docker space after confirming which images are disposable:
  `docker builder prune` first (29 GB cache), then remove stale tags
  (`winding-field-studio:onboarding-qa-*`, `hyper-fibre:*`,
  `local/wf-*`) with explicit user approval.
- Acceptance: `docker run --rm hello-world` as the worker user; `/ssd` free
  ≥ 20 GB.

### 2. Build a derivative CLI image

`deploy/cli.Dockerfile`:

```dockerfile
FROM limegs/winding-field-cli:v1.5.2
# Overlay the deployed CLI sources (same version family) and the pinned Flatboi.
COPY src/cli /opt/winding-field/src/cli
COPY native/vc3d /opt/winding-field/native/vc3d
ENV PYTHONPATH=/opt/winding-field/src/cli/src
RUN /opt/winding-field/bin/python -c "import winding_field, igl"
```

- Flatboi: ship the extracted VC3D tree (`AppRun`, `usr/bin/flatboi`,
  `usr/lib` closure) at `/opt/winding-field/native/vc3d`.
- Acceptance:
  - `docker run --rm wf-cli:20261118 flatboi --help` (through AppRun) works.
  - `docker run --rm wf-cli:20261118 python -c "from winding_field.patch_pipeline import check_flatboi; print(check_flatboi())"`
    returns recipe `installed-2f89bfc9`.
  - Image size delta ≤ 1 GB over base.

### 3. Worker container mode

- `services/worker/studio_worker/launcher.py`: new mode selected by
  `STUDIO_WORKER_CONTAINER_IMAGE`.
  - argv: `docker run --rm --name studio-attempt-<id>
    --memory 21g --memory-swap 64g --cpus <n>
    [--gpus all | --runtime nvidia]
    -v <workspace>:<workspace> -v <data-dir>:<data-dir>:ro? -v <fast-storage>:<fast-storage>:ro
    -e STUDIO_PROGRESS_PATH -e STUDIO_ATTEMPT_ID -e STUDIO_OPERATION_ID
    -e CUDA_VISIBLE_DEVICES -w <workspace> <image> <argv...>`
  - Stop: `docker stop -t <grace>` for cooperative stop; force: `docker kill`.
  - Cancellation/heartbeat: keep host-side process identity from `docker inspect`
    (container id + start time) instead of pid/start-token.
  - Logs: attach stdout/stderr to the same `logs/attempt-N` files.
- Acceptance: a tiny `winding-field status` container run; then a 1-level mesh
  extraction; then a 1-level flatten with Flatboi (memory limit enforced).
- Rollback: unset `STUDIO_WORKER_CONTAINER_IMAGE` → host launcher unchanged.

### 4. Studio wiring

- `STUDIO_FLATBOI_APP` is no longer needed; `flattening.config()` omits
  `app_run` and the CLI resolves the vendored Flatboi.
- Preflight `FLATTEN_RUNTIME_UNAVAILABLE` becomes: image configured and
  Flatboi check passes inside the image (probe at API start or first plan).
- Contract: either regenerate inside the image or add a dedicated
  `export-sheets` adapter that calls the image directly (no generic contract).

### 5. Verify the flattening follow-up end to end

- Create a mesh run with `followups: {flatten: true, solver: slim, scope: sheet,
  tifxyz: true}` on a small level set.
- Expect: mesh COMPLETED, export run QUEUED, container runs Flatboi under
  `--memory 21g`, result sheets + TIFXYZ in the export workspace, assets
  published.

## Phase 2 — full Studio compose (optional)

Only after phase 1 is stable:

- Decide DB: keep SQLite on a mounted `/data` (simplest) or migrate to the
  compose Postgres (requires a one-time dump/restore and a rollback plan).
- Compose parity: mount `<bulk-storage>` and `<fast-storage>`, add `gpus`/`runtime:
  nvidia` to the worker, expose Caddy on 8800 with basic auth and `/mcp`,
  replace nginx web, pin the CLI image digest.
- Cut over behind Caddy with the host stack kept as rollback (blue/green ports).

## Risks

- **Disk** is the hard blocker: docker root and data both ~99% full. No build or
  long run should start before reclaiming space.
- **GPU**: `--gpus` requires the nvidia runtime (registered) and working
  `nvidia-container-cli`; verify with `docker run --rm --gpus all nvidia-smi`.
- **Socket security**: docker group is root-equivalent; a dedicated worker
  container/host user is safer than adding the interactive user.
- **Mount paths**: containers must see the same absolute workspace paths as the
  API/DB, otherwise frozen outputs/pointers break.
- **UID mapping**: host user 1000 vs image 10001 (`/data` chown); mounted
  workspaces must be writable by the container user.
- **Network**: S3/HF streaming from the container; proxy/DNS must be available.
- **Image provenance**: derivative image must pin the base digest and the
  Flatboi hashes; record both in the release manifest.

## Acceptance for phase 1

- A mesh run and its flatten follow-up complete with the CLI only inside the
  container; the host has no Flatboi and no CLI runtime dependency.
- Monitor shows the export run with container-backed progress and logs.
- Rollback to the host launcher is a single env var and has been exercised.
