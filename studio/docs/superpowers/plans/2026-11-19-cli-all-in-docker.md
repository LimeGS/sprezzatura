# Every CLI call in the CLI image

Date: 2026-11-19
Status: implemented (see "Implementation" below); deployment on self-hosted Linux runner pending
Supersedes: phase 1 §3–§4 of `2026-11-18-cli-container.md`

## Goal

Every scientific call Studio makes runs inside the pinned CLI image. The host
keeps only orchestration: API, scheduler, worker, DB, preview/viewer, and the
`docker run` wrapper. No host CLI venv, no host Flatboi, no host `winding_field`
import.

## Current state

| Path | Where it runs today |
|---|---|
| `wf.export_sheets` (flatten follow-up) | image, via `containerize()` gated by `STUDIO_WORKER_CONTAINER_OPERATIONS` |
| every other worker op (`run`, `resume`, `field`, `fibres`, `prepared mesh`, field continuation, ...) | host CLI (`WINDING_FIELD_CLI_PYTHON -m winding_field` / `WINDING_FIELD_CLI_BIN`) |
| runtime probes: `capabilities._lasagna_runtime_error`, `vc_reader_ready`, `_torch_state` | host CLI python, from the API |
| `field_continue.probe` (`--check`, imports `winding_field.workflow`) | host CLI python, from the API |
| contract freeze (`studio_contracts.introspect`, imports `winding_field`) | host |
| `settings.flatboi_app` (non-container SLIM) | host Flatboi |

Revised: API-side scientific computation (tiles, mesh display reads/packing,
CT/Lasagna/AFV geometry and coverage, OME/Zarr geometry, `field_range`,
streamed-field inspection, runtime probes) is science and moves into the CLI
image too. Only inventory headers (`.npy` shape/dtype, image size) and PNG
re-encoding of finished artifacts stay on the host.

## Known defect in the current container mode

`RunningProcess.signal_group()` signals the `docker` client process group.
SIGKILL on the client does not stop the container; the job keeps running
detached from Studio. Fix in step 2 before widening the gate.

## Steps

### 1. Fail-closed launcher (no native path)

- `containerize()`: containerize **every** argv whose target is the CLI
  (`-m winding_field`, `winding-field`, `winding-field-cli`). Drop
  `STUDIO_WORKER_CONTAINER_OPERATIONS`.
- If `STUDIO_WORKER_CONTAINER_IMAGE` is unset, refuse to launch CLI argv
  (`RUNTIME_IMAGE_REQUIRED`), no host fallback.
- Allowlist: only `docker` (resolved path) + the worker's own python for
  non-CLI helpers. Remove `WINDING_FIELD_CLI_PYTHON` / `WINDING_FIELD_CLI_BIN`
  from `default_policy()` and `SAFE_ENV`.
- Compilers (`generic._executable`, `mesh_extraction.compile_mesh`,
  `field_continue.compile_continuation`) emit a logical argv
  `["winding-field", ...]`; host paths never appear in frozen argv.
- Pin by digest: `image@sha256:...`; record the digest in attempt identity.
- Acceptance: unit tests for every op family's argv → `docker run ... <image>
  <tail>`; launch with image unset fails closed.

### 2. Container lifecycle owned by the worker

- Stop: `docker stop -t <grace> studio-attempt-<id>`; force: `docker kill`.
  Replace `signal_group()` for container attempts.
- Identity: container id + `State.StartedAt` from `docker inspect` instead of
  pid/start-token.
- Restart reconciliation: on worker start, `docker ps --filter
  name=studio-attempt-` → re-attach (logs/wait) or mark orphaned and kill.
- Labels: `--label studio.attempt=<id> --label studio.operation=<op>`.
- Acceptance: STOP and force-stop on a running export leave no container;
  worker restart mid-run is reconciled.

### 3. Mounts, env and GPU per attempt

- Mounts derived from the compiled command, not hardcoded:
  workspace (`cwd`/`output_path`, rw), `compiled.writes` (rw), resolved input
  revisions + `WINDING_CT_ROOTS` + prepared-reuse donors (ro), flattening
  config dir (ro). Same absolute paths inside and outside.
- Keep `<bulk-storage>`, `<fast-storage>:ro` only if an input resolves there.
- Env: pass `WINDING_CT_ROOTS`, `CUDA_VISIBLE_DEVICES`, progress vars.
- GPU: `--gpus device=<CUDA_VISIBLE_DEVICES>` when the compiled op requests
  CUDA (field, fibres, run, resume, continuation); none otherwise.
- Acceptance: field-only run on `cuda` sees the GPU; CPU ops start without
  `--gpus`; a path outside the mounts fails as a CLI input error, not a
  silent host read.

### 4. Probes move into the image, run by the worker

The API never opens the docker socket (`routers/workers.py`), so:

- Worker runs a probe container at register and on image change:
  `docker run --rm <image> python -m winding_field doctor --json` (or a small
  probe module baked into the derivative image) covering torch/CUDA,
  Lasagna runtime identity, `vc_reader`, Flatboi `check_flatboi()`, and
  field-continuation API.
- Result goes in worker `capabilities` (keyed by image digest); API
  `build_capabilities` / preflight read it instead of spawning host python.
- `field_continue.probe`: per-run check becomes a short probe attempt in the
  image, or is folded into the continuation attempt itself (fail fast with
  exit 2).
- Acceptance: API host without any CLI python reports correct capabilities.

### 5. Contract and Flatboi from the image

- Freeze: `docker run --rm -v <repo>/packages/contracts:/studio:ro <image>
  python -m studio_contracts.introspect`; snapshot stores the image digest.
  Launcher refuses if configured digest ≠ snapshot digest.
- Delete `settings.flatboi_app`; SLIM always uses
  `worker_container_app_run` (`/opt/vc3d/AppRun`) inside the image.
- `studio_adapters.mesh_extract` / `zarr_field` import `winding_field`:
  confirm whether `prepared mesh` loads them; if so, bake them into the
  derivative image (`deploy/cli.Dockerfile`) and hash them in the binding.

### 6. Rollout by op family (one at a time, real run each)

1. read-only: `status`, `inspect`, `doctor`, `verify_tifxyz`
2. `prepared mesh` (CPU)
3. `export_sheets` / `export_uvw` / `tifxyz` (already partly done)
4. `prepare`, `fibres`, `field` (GPU)
5. `resume` + field continuation
6. full `run` / `demo`

Rollback: previous worker build. No native-CLI flag in the new code.

### 7. Remove the host runtime

- Uninstall host CLI venv and host Flatboi on self-hosted Linux runner.
- `tests/unit/test_docker_deployment.py`: assert no host CLI path in
  settings, allowlist or compiled argv.

## Acceptance

- `grep` of all attempt argv in a full mesh + flatten + field run: only
  `docker run ... <image@digest>`.
- Host has no `winding_field` importable; Studio still plans, runs, stops,
  resumes and reports capabilities.

## Risks

- Disk on `/ssd` (docker root) — see 2026-11-18 plan; reclaim first.
- Docker group = root-equivalent; dedicated worker user.
- UID mapping for rw mounts (`--user 1000:1000` vs image 10001).
- Probe latency on API start: cache by image digest.


## Implementation

| Step | Where |
|---|---|
| Fail-closed container launcher, derived mounts, digest pin in production | `services/worker/studio_worker/launcher.py` |
| `docker kill` STOP/force, orphan reaping, container cgroup telemetry, namespaced progress pid | `launcher.py`, `main.py`, `telemetry.py`, `runtime_progress.py` |
| Logical CLI argv (no host interpreter frozen) | `studio_adapters/generic.py`, `mesh_extraction.compile_mesh` |
| Science package + service endpoint `/science/{name}` | `packages/science/studio_science`, `services/preview/studio_preview/main.py` |
| API client and rewired call sites | `services/api/studio_api/services/science.py` (+ capabilities, coverage, lasagna, mesh, storage) |
| Flatboi path probed in the image | `studio_science.probes._flatboi`, `capabilities.flatboi_app_run` |
| Contract introspection and `doctor` in the image | `studio_contracts/freeze.py --image` |
| Host stack starts the science service with `docker run` | `tools/local_stack.sh` |
| Compose: socket-mounted worker, same-path data, read-only science service, GPU override | `docker-compose.yml`, `docker-compose.gpu.yml`, `deploy/Dockerfile` |
| Boundary test | `tests/unit/test_science_boundary.py` |

Not done yet:

- `tools/install.sh` still installs a native CLI checkout (no longer used at
  runtime); rewrite it to pull the CLI image and build the Studio image.
- No end-to-end run against a real image and GPU from this environment
  (no Docker daemon); acceptance on self-hosted Linux runner per step 6 is still required.
- Compose data moved from the `studio_data` named volume to a same-path bind
  (`STUDIO_HOST_DATA_ROOT`); existing compose data must be copied once.
