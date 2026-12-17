# Native Studio release checklist

**Decision: hold production.** This candidate removes the bundled Python CLI. The scientific workflow is executed by the C++ worker. Python remains in the Studio control plane, scheduler, preview and data adapters, and in Core and SDK reference checks.

## Fibre checks · 17 December 2026

`15ab3f0` adds two CPU regression checks. See the
[fixture results](../../records/evidence/native-fibre-cpu.json).
The original contact fixture had 100 displaced horizontal nodes. Smoothing
across a zero flank shifted the estimated centre. The worker now checks
the supported side of the original profile. The test checks all nodes,
including the 100 boundary positions, and repeats with Z reversed.
The 0.2-sample limit is unchanged.

For the adapter comparison use a full checkout and a separate Python 3.12
science environment with CPU PyTorch, NumPy and the pinned
`dynamic-network-architectures==0.4.4` from `tools/ci/locks/cli-cpu.txt`.
The oracle reads four files from the immutable Git tree at
`d8d9c6e:components/cli/src/winding_field` into a temporary directory.
It uses the historical smoke test's reduced network with seeded synthetic
weights. The production worker accepts only the explicit `fibre_unet`
group. The retired CLI and published weights remain excluded.

```sh
python3.12 -IS tests/integration/native_inference_chain.py build/studio/sprezzatura-nn --qualify-ridge
"$SCIENCE_PYTHON" -I tests/integration/pinned_fibre_oracle.py build/studio/sprezzatura-nn
```

The 47-step plan includes both checks. Oblique and noisy real profiles,
production weights, physical review and CUDA remain unqualified.
The historical matrix still reports 249 outstanding checks.

## Earlier CPU review · 17 December 2026

The implementation under review is `44ad4a5` on `codex/native-studio-cpu`.
See the [artifact and log digests](../../records/evidence/native-studio-cpu.json).
The clean checkout supplied the distributions and campaign plan. The local
Release build and Studio tests used the same engine, SDK and Studio sources.
The development checkout also contained an unrelated tooling change.

- The pilot, documentation checks, isolated Core, SDK and Studio wheels and
  installed SDK profile passed. The affected CTest selection passed 11/11.
  Six native Chromium tests passed. HTTP and MCP share eight queue starts
  from the 66-command catalogue. The SDK serializes publication and reads.
  A crash between database commit and filesystem publication still needs
  reconciliation. Do not resubmit an unknown attempt blindly.
- The synthetic offline chain passed under Linux seccomp. The scalar check
  distinguishes both families, both pooling levels and all three windows.
  SDK-072 still needs an independent pinned-adapter comparison. Native
  diagnostics differ from the Python exceptions in SDK-054 and SDK-055.
- **SDK-082 failed.** The strict test includes the discontinuity excluded
  from the package smoke test. At X=59.9433, Y=20, Z=56.2887 the expected
  layer is 56. Keep the 0.2-sample limit. Review the measured profile at
  the truncated layer before changing the estimator.
- The 46-step plan includes `ridge-contact`. `check-matrix` exits 2 with
  240 operation checks and nine global checks open. Of 60 historical paths,
  31 match by name, 17 have proposed alternatives and 12 have no proposed
  mapping (including four retired operations). Only seven historical rows
  map directly to queue starts. None of these counts proves product parity.
- Historical `winding-block-solve-v1` conversion refuses before writing.
  Rollback needs archived bytes, the matching Core codec and pinned identity.
  Use an unused destination. SDK-020 and SDK-021 remain open.

## Earlier Linux CPU checks

These observations span revisions. Repeat them on the release candidate.
The complete CTest run before the last inference changes passed 106/106.
Core passed 1,720 CPU tests. The historical browser suite passed 173 cases,
failed six and skipped one. All six failures passed in a separate replay
that also selected one additional case. Run browser stacks sequentially:
they share ports and the Playwright output directory.

At `7cabc57`, a single synthetic FP64 coarse CPU run measured 4,818,795
node iterations/s (48³ nodes, 50 iterations, 1.148 s solve). This is a
stage measurement on a shared host. The public crop below used that revision.
The three offline image checks used `c238217`. Rebuild for deployment.

- [x] Build the native workflow with CT and strict compiler checks. Exercise queue recovery, workflow packaging and mesh processing.
- [x] Compare synthetic CT observations and field bytes from Studio with direct C++ output. Exercise all eight entry operations through the project API. Check mesh display, streamed convergence, idempotent submission, cross-workspace rejection and corrupt product rejection.
- [x] Check the authenticated MCP tools without the retired Python module. Read a partial product with a byte range. Verify a paused run and resume it before checking convergence.
- [x] Exercise the default Web entry point and native form at four viewport sizes. Reject an unauthorized CUDA ordinal, changed library, library inside the queue and a failed load. Verify that the worker never retries those requests on CPU. The CPU worker and direct resident solver agree on all 1,536 demo values.
- [x] Inspect C++ SLIM topology through the host test harness. Run 14 CPU checks against dense and sparse references.
- [x] Exercise the [scientific handles](../ref/sdk.md#native-scientific-workflows) through libsprezzatura without a CLI or installed science modules. Check CT, prepared observations, global sweeps, recipe mismatch and field corruption. Compare Zarr and NPY samples against a scalar reference, including a local HTTP server, offline replay and cache tampering.
- [x] Check the Core and Studio wheels in separate environments. Run the installed SDK field, grid, AMG and Zarr checks.
- [x] Test the public rectified PHerc0139 crop on CPU with the pinned archive. The solver converged with a relative residual of 9.22e-11. The fixture produced 42,774 triangles and zero maximum XYZ deviation. Physical review is unassessed.
- [x] Build the control, preview and CPU worker images. With networking disabled, check their executable digests, run the worker demo, load the Studio API as UID 10001 and confirm readiness fails when the worker is absent.

## Still required before production

- [ ] Resolve the [historical operation review](../../records/native-operations.csv). The 60-row comparison contains 31 matching paths and 29 renamed, changed or absent paths. A matching name only establishes route coverage. Check products for every retained operation. Old Atlas entries are historical, not requests to reintroduce Atlas.
- [ ] Review SDK compatibility. Native scientific handles take C++ recipes. Old CT flags, surface and scroll classes, and saved formats differ. Historical checkpoint migration and rollback still require the old scientific environment. The snapshot-based control-plane tests do not prove migration of old workspaces.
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
make -C studio verify STUDIO_ENGINE_BIN="$PWD/build/studio/sprezzatura"
make -C studio smoke STUDIO_ENGINE_BIN="$PWD/build/studio/sprezzatura"
make -C studio e2e STUDIO_ENGINE_BIN="$PWD/build/studio/sprezzatura"
bash tests/scripts/native-real-crop.sh "$PWD/build/studio" /tmp/sprezzatura-crop 0
make qualify PLAN=1
python3.12 tools/qualification/qualification.py check-matrix
python3.12 -IS tests/integration/native_inference_chain.py build/studio/sprezzatura-nn --qualify-ridge
```

Install the locked [Studio test dependencies](../../studio/README.md) first. Use a fresh crop directory. Run the last two commands separately because the historical matrix exits 2. The plan does not execute hardware tests.

For the joint hardware session use the manual GPU workflow on the reviewed revision and select `extended`. On a separately provisioned Linux runner, with an existing private scratch directory in `RUNNER_TEMP`, the same entry point is available as follows. The last argument selects two physical devices. Replace it with `false` for a single-device run and leave multi-GPU qualification open.

```sh
export GPU_PROFILE=extended
export OUT="$RUNNER_TEMP/gpu-$(git rev-parse --short HEAD)"
bash tools/ci/ci_gpu.sh "$(git rev-parse HEAD)" true
```

Use a fresh output path each time. Check the individual accelerator results as well as the process exit code. Do not release from a partial receipt.
