# Native Studio release checklist

**Decision: hold production.** This candidate removes the bundled Python CLI. The scientific workflow is executed by the C++ worker. Python remains in the Studio control plane, scheduler, preview and data adapters, and in Core and SDK reference checks.

## Verified locally on Linux CPU

- [x] Build the native workflow with CT and strict compiler checks. Run the 107 CTest cases, including queue recovery, workflow packaging and mesh processing.
- [x] Compare synthetic CT observations and field bytes from Studio with direct C++ output. Exercise all eight entry operations through the project API. Check mesh display, streamed convergence, idempotent submission, cross-workspace rejection and corrupt product rejection.
- [x] Check the authenticated MCP tools without the retired Python module. Read a partial product with a byte range. Verify a paused run and resume it before checking convergence.
- [x] Exercise the default Web entry point and native form at four viewport sizes. Reject an unauthorized CUDA ordinal, changed library, library inside the queue and a failed load. Verify that the worker never retries those requests on CPU. The CPU worker and direct resident solver agree on all 1,536 demo values.
- [x] Inspect C++ SLIM topology through the host test harness. Run 14 CPU checks against dense and sparse references.
- [x] Exercise the [scientific handles](../ref/sdk.md#native-scientific-workflows) through libsprezzatura without a CLI or installed science modules. Check CT, prepared observations, global sweeps, recipe mismatch and field corruption. Compare Zarr and NPY samples against a scalar reference, including a local HTTP server, offline replay and cache tampering.
- [x] Check the Core and Studio wheels in separate environments. Run the installed SDK field, grid, AMG and Zarr checks.
- [x] Test the public rectified PHerc0139 crop on CPU with the pinned archive. The solver converged with a relative residual of 9.22e-11. The fixture produced 42,774 triangles and zero maximum XYZ deviation. Physical review is unassessed.
- [x] Build the control, preview and CPU worker images. With networking disabled, check their executable digests, run the worker demo, load the Studio API as UID 10001 and confirm readiness fails when the worker is absent.

## P0 checks after PR 81

- The SDK can [archive and restore a stopped generation](../guides/field/checkpoint-migration.md#preserve-a-stopped-generation).
  Keep external digests for both metadata files. Native conversion remains
  blocked by the missing independent observation operator.
- If publication stops after `current.json` is saved, the SDK reports
  [reconciliation required](../ref/native-worker.md#recover-an-interrupted-queue)
  when no assignment or outcome is visible. Studio commits a publication
  record with the audit and request response before the SDK exposes the job.
- From the repository root, run `make -f tools/qualification/native_routes.mk test`
  with a C++20 compiler and nlohmann/json. Run `build/routes/native_routes`
  to inspect the candidate path, queue access, continuations and independent
  check for each historical operation. Seven rows point to queue starts.
  The report leaves all execution and science verdicts unchanged.
- `python3.12 -I studio/tools/check_docker_backup.py` restored synthetic
  PostgreSQL and bind data in isolated Compose services. The private
  deployment still needs its own restore rehearsal.
- The native GPU harness passed in `--cpu-only` mode. Local hardware
  jobs require [explicit authorization](qualification.md) for the reviewed
  revision and physical device indices.

## Private Linux CPU pilot

Use a clean x86-64 checkout, Bash, jq, a Release build with CT and workflow enabled
and CUDA disabled, the locked Studio environment, Chromium and Docker Compose.
Reserve loopback ports 8000 and 8010. Run on a dedicated acceptance host.
Keep real deployment configuration outside the checkout and test directories.

```sh
bash tools/qualification/private_pilot.sh /absolute/new/private-directory build/release
```

`result.json` identifies the candidate, binaries, images and check logs.
Keep the directory private. It includes CT data. The local checks compare
the selected `.npy`, `.obj`, `.bin`, `.tif` and `.rows` inventories and
hashes across CLI, SDK, HTTP, MCP and Chromium for eight starts. The
`prepared build` and `scroll run` comparisons cover paused products.
The separate CPU crop check uses the pinned PHerc0139 archive. Set
`WF_CT_FIXTURE` to its local path to avoid a download.

For deployment checks, use the trusted Docker context for the target
Compose project. Stop the writers, create a backup with
`studio/tools/docker_backup.py create`, then restart the same containers.
Recreating a container requires a fresh backup. Supply `PILOT_BACKUP` and
the independently retained `PILOT_MANIFEST_SHA256`. Set `PILOT_ORIGIN` to
the trusted HTTPS origin without a trailing slash and `PILOT_PROJECT` to
a private test project ID. Inject `STUDIO_SMOKE_BEARER_TOKEN` for a member
and `PILOT_OTHER_TOKEN` for an authenticated nonmember using a secret store.

The [driver](../../tools/qualification/private_pilot.sh) runs the local checks
and passes the two tokens only to the [Studio deployment check](../../studio/tools/private_pilot.py).
To test the driver and Studio checks offline, run
`python3.12 -m unittest discover -s studio/tests/standalone -p test_private_pilot.py`.

`BLOCKED` (2 from the Bash command) means local checks passed and private
inputs are missing. `NO-GO` (1) indicates a failed check. `GO` (0) covers
only this private CPU scope: authorized users, new projects and approved
inputs. The remote checks read the project, worker readiness, catalog and
MCP capabilities. They do not submit a job or establish physical sheet
identity. Production approval remains separate.

## Still required before production

- [ ] Resolve the [historical operation review](../../records/native-operations.csv). The 60-row comparison contains 31 matching paths and 29 renamed, changed or absent paths. A matching name only establishes route coverage. Check products for every retained operation. Old Atlas entries are historical, not requests to reintroduce Atlas.
- [ ] Review SDK compatibility. Native scientific handles take C++ recipes. Old CT flags, surface and scroll classes, and saved formats differ. Resuming the historical trajectory still requires the old scientific environment. The snapshot-based control-plane tests do not prove migration of old workspaces.
- [ ] Complete the release evidence for the actual deployment. Include OIDC and HTTPS, project isolation, a private restore rehearsal, real-scroll review and any supported platform checks. The old 60-row release matrix cannot certify the shorter native catalog.
- [ ] Run the private Paris4 OBJ acceptance test with its original authorized input if that acceptance target remains in scope. The synthetic mesh viewer and public crop checks use different inputs.
- [ ] Qualify GPU workflows on the reviewed clean commit. Record real device identities, numerical results, telemetry, restart and multi-GPU checks. Exercise the opt-in resident solver from Web and MCP on the reserved GPU. Only the isolated host worker supports this route. Compose remains CPU-only.
- [ ] Confirm visual references on macOS. The 20 archived screenshots have Darwin baselines only. A Linux run reported missing baselines. No candidate snapshots were accepted. The historical Chromium suite passed 179 cases across runs including a retry after disk exhaustion. The private OBJ case was skipped.

## Reproduction

Use a fresh build directory and the repository's [build prerequisites](../tutorials/quick-start.md). Run from the repository root. Keep project data, secrets and raw scientific products outside version control.

```sh
cmake -S . -B build/studio -DWF_WORKFLOW=ON -DWF_CT=ON -DWF_FUZZ=ON -DWF_WERROR=ON -DWF_STRICT_CONVERSIONS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/studio --parallel 3
ctest --test-dir build/studio --no-tests=error --output-on-failure
make verify-pilot BINARY="$PWD/build/studio/sprezzatura-native"
make -C studio verify
make -C studio smoke
make -C studio e2e
bash tests/scripts/native-real-crop.sh "$PWD/build/studio" /tmp/sprezzatura-crop 0
make qualify PLAN=1
python tools/qualification/qualification.py check-matrix
```

Install the locked [Studio test dependencies](../../studio/README.md) first. Use a fresh crop directory. The final command returns a nonzero status while release evidence is missing. The plan does not execute hardware tests.

For the joint hardware session use the manual GPU workflow on the reviewed revision and select `extended`. On a separately provisioned Linux runner, with an existing private scratch directory in `RUNNER_TEMP`, the same entry point is available as follows. The last argument selects two physical devices. Replace it with `false` for a single-device run and leave multi-GPU qualification open.

```sh
export GPU_PROFILE=extended
export OUT="$RUNNER_TEMP/gpu-$(git rev-parse --short HEAD)"
bash tools/ci/ci_gpu.sh "$(git rev-parse HEAD)" true
```

Use a fresh output path each time. Check the individual accelerator results as well as the process exit code. Do not release from a partial receipt.
