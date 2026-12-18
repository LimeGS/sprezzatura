# Operational qualification and recovery

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be interpreted as described in BCP 14, RFC 2119 and RFC 8174, when they appear in uppercase.

Start with the [campaign guide](../migration/qualification.md). A test of a receipt parser or a simulated launcher verifies that check only. Hardware evidence requires execution on the stated devices.

## C-OPS-001 Campaign planning and execution

**Scope** The qualification launcher runs the selected checks for operators. See the [campaign procedure](../migration/qualification.md) for target boundaries.

**Inputs** Supply a Make target, [interpreter paths](../migration/qualification.md#environments) and an optional new output path. `PLAN=1` requests inspection only.

**Preconditions** Use a clean checkout on an isolated runner. Reserve a private directory outside the checkout for each execution.

**Postconditions** The plan lists jobs and prerequisites. Completed executions produce job records, `result.json` and the SHA-256 of that result.

**Invariants** A successful command does not override a failed dependency or a skipped pytest case. Scope each verdict to the selected jobs.

**Failures** Missing prerequisites block dependents. The launcher continues independent checks. Inspect [status precedence](../migration/qualification.md#inspect-a-result) before repeating in a new directory.

**Effects** Execution starts subprocesses and can build, install or start services. Keep logs private. A plan leaves the selected output untouched.

**Implementation** `Makefile`, `tools/qualification/qualification.sh`, `tools/qualification/qualification.cpp`, `tools/qualification/qualification_main.cpp`, `tools/qualification/installed_proof.sh`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-001 | `docs/migration/qualification.md` | WHEN the operator requests a plan, the launcher MUST report `NOT_RUN`. | Request a release plan and check the returned status even when plan generation exits zero. | TEST | `tests/unit/qualification_test.sh` |
| OPS-002 | `docs/migration/qualification.md` | WHEN the operator requests a plan, the launcher MUST preserve the selected output path. | Request a dry plan with an unused path and confirm that the directory remains absent. | TEST | `tests/unit/qualification_probes.sh` |
| OPS-003 | `docs/migration/qualification.md` | IF a required input is missing, THEN the launcher MUST block the dependent job. | Remove a required input and confirm a `BLOCKED` job record without child execution. | TEST | `tests/unit/qualification_test.cpp` |
| OPS-004 | `docs/migration/qualification.md` | IF a pytest suite skips a case, THEN the launcher MUST NOT report campaign success. | Submit valid JUnit with two skipped cases. Verify an inconclusive job and both skip reasons in its record. | TEST | `tests/unit/qualification_test.cpp` |
| OPS-005 | `docs/migration/qualification.md` | IF JUnit counts contradict recorded cases, THEN the launcher MUST reject the suite. | Declare two tests for one case and check that `junit_status` returns `FAIL`. | TEST | `tests/unit/qualification_test.cpp` |
| OPS-006 | `docs/migration/qualification.md` | IF the source revision changes during execution, THEN the launcher MUST NOT report campaign success. | Change HEAD across otherwise successful checks and verify the inconclusive verdict and unverified tree flag. | TEST | `tests/unit/qualification_test.cpp` |

## C-OPS-002 Release evidence

**Scope** The release checker evaluates a submitted [campaign inventory](../migration/qualification.md#release-evidence) for the operator. Independent reviewers establish producer identity.

**Inputs** Supply `state.json`, `compatibility.csv`, gate artifacts and the selected Studio contract with its adjacent runtime lock. Use the reviewed commit as candidate.

**Preconditions** Capture the contract from the identified CUDA image. Keep previous attempts separate. Provide the component trees and source locks for this revision.

**Postconditions** The matrix command reports outstanding items. An empty result covers only submitted evidence consistency.

**Invariants** Each operation has one ID and four acceptance columns. The release inventory and deployed contract cover the same operations.

**Failures** Inconsistent, missing or malformed evidence cannot qualify the campaign. Correct the source of the discrepancy before submitting a new campaign.

**Effects** The checker reads Git, local records and artifacts. It does not repeat hardware experiments or authorize deployment.

**Implementation** `tools/qualification/matrix.cpp`, `tools/qualification/check_matrix.sh`, `tools/qualification/verify_cli_import.sh`, `tools/qualification/cli_import.jq`, `studio/packages/contracts/studio_contracts/candidate.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-007 | `docs/migration/qualification.md` | The release checker MUST reject gate receipts for a different revision. | Replace the reviewed commit in one gate receipt and update its digest. Confirm that the gate remains outstanding. | TEST | `tests/unit/matrix_test.cpp` |
| OPS-008 | `docs/migration/qualification.md` | The release checker MUST reject an incomplete Studio operation inventory. | Give the deployed contract a second copy of one operation and check the inventory gap. | TEST | `tests/unit/matrix_test.cpp` |
| OPS-009 | `docs/migration/qualification.md` | The release checker MUST reject a deployed runtime that differs from its lock. | Change only the image ID in the adjacent lock. Confirm the candidate runtime gap. | TEST | `tests/unit/matrix_test.cpp` |
| OPS-010 | `docs/migration/qualification.md` | The release checker MUST reject gate artifacts with mismatched SHA-256 digests. | Declare 64 zeros as the digest of the existing multi-GPU receipt. Verify that the gate remains outstanding. | TEST | `tests/unit/matrix_test.cpp` |
| OPS-011 | `docs/migration/qualification.md` | The release checker MUST reject duplicate keys in submitted JSON receipts. | Repeat a receipt key and recompute its file digest. Confirm that the gate remains outstanding. | TEST | `tests/unit/matrix_test.cpp` |
| OPS-012 | `docs/migration/qualification.md` | The CLI product gate MUST require passing CPU and CUDA comparisons. | Submit a passing CPU verdict without CUDA evidence. Confirm that the full product gate remains inconclusive. | TEST | `tests/unit/matrix_test.cpp` |
| OPS-097 | `docs/migration/operation-replay.md` | The operation product gate MUST reject host observations as evidence of delivery. | Submit renamed observations and intermediate checkpoints with correct hashes. Require rejection. | TEST | `tests/unit/matrix_test.cpp` |
| OPS-098 | `docs/migration/operation-replay.md` | The operation product gate MUST reject incomplete current results. | Nest skipped, diagnostic and paused results under a passing status. Require rejection. Accept a completed restart with a pause confined to its history. | TEST | `tests/unit/matrix_test.cpp` |

## C-OPS-003 Installed distributions

**Scope** The packaging tools supply SDK and Studio wheels to [isolated installations](../migration/isolated-products.md). Explicit scientific comparisons add the archived Core wheel.

**Inputs** Use a committed tree, versioned wheel files and `packages.json`. The full build supplies separate science and control lists.

**Preconditions** Build in the documented Python 3.12 environment. Use separate temporary environments for each isolated installation.

**Postconditions** The isolated verifier reports each selected product on success. Scientific tests additionally depend on import resolution and payload identity for their own interpreter.

**Invariants** A matching distribution version cannot establish byte identity. Offline installation of local wheels omits dependency resolution.

**Failures** A stale tree, missing product or changed payload prevents acceptance. Rebuild from the reviewed sources and use a fresh environment.

**Effects** The build exports tracked products and writes package receipts. The isolated verifier removes temporary environments after use.

**Implementation** `tools/packaging/packages.sh`, `tools/qualification/release_inputs.sh`, `tools/qualification/installed_identity.sh`, `tools/qualification/isolated_products.sh`, `python/sprezzatura/tests/installed_identity.py`, `python/sprezzatura/tests/sdk_profile.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-013 | `docs/migration/isolated-products.md` | The package verifier MUST reject a wheel that differs from its recorded digest. | Substitute the Core wheel after indexing. Confirm a digest error before publication of `science.txt`. | TEST | `tests/unit/package_test.sh` |
| OPS-014 | `docs/migration/qualification.md` | The installed identity check MUST reject changed package bytes. | Modify one tracked module after installation. Check for a payload mismatch. | TEST | `python/sprezzatura/tests/installed_identity_test.py` |
| OPS-015 | `docs/migration/qualification.md` | The installed identity check MUST reject shadowed modules. | Make the import resolver report a stale module path. Confirm a shadowing error. | TEST | `python/sprezzatura/tests/installed_identity_test.py` |
| OPS-016 | `docs/migration/qualification.md` | The minimal SDK verifier MUST require identical wheel bytes from both builds. | Change one wheel in the rebuild fixture. Confirm rejection before accepting a profile receipt. | TEST | `python/sprezzatura/tests/sdk_profile_test.py` |
| OPS-017 | `docs/migration/isolated-products.md` | The isolated installer MUST keep each product in a separate environment. | Inspect the full build invocation and the verifier loop for one fresh environment per product with no dependency installations. | INSPECTION | `tools/qualification/isolated_products.sh` |
| OPS-099 | `docs/migration/isolated-products.md` | The default package build MUST omit the historical Core distribution. | Run test-packages and check the output for absent core directory and reference list. Verify both default wheels in isolated environments. | TEST | `.github/workflows/migration.yml` |

## C-OPS-004 Standalone CPU delivery

**Scope** The C++ packager supplies private [source and binary archives](../guides/operations/native-package.md). The [isolated build](../guides/operations/native-isolation.md) exercises the installed scientific CLI.

**Inputs** Use staged files in the Git index, a new destination and an optional trusted CMake build of the same snapshot.

**Preconditions** Stage only reviewed inputs. For isolation, provide the documented Debian x86-64 toolchain and unprivileged Bubblewrap.

**Postconditions** Source and optional binary packages include checksums and notices. The completed isolation run records its transcript and installed executable digest.

**Invariants** Unstaged files stay outside the snapshot. Standalone CPU build and execution exclude Python. The network override forfeits network isolation.

**Failures** An existing destination or inconsistent installed header stops packaging. A configuration-only run supplies no installation verdict.

**Effects** The packager uses temporary storage. Full isolation builds, tests and installs inside a separate filesystem with HTTP disabled.

**Implementation** `tools/packaging/package-cpp.sh`, `tools/ci/test-cpp-isolated.sh`, `tests/scripts/native-isolation.sh`, `apps/native/Dockerfile`, `tools/qualification/native_profiles.sh`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-018 | `docs/guides/operations/native-package.md` | The source packager MUST exclude unstaged edits. | Inspect the file selection and extraction commands. Confirm both use the index even when the worktree differs. | INSPECTION | `tools/packaging/package-cpp.sh` |
| OPS-019 | `docs/guides/operations/native-package.md` | The binary packager MUST reject headers that differ from the snapshot. | Trace the public header comparison and confirm that a difference stops release assembly. | INSPECTION | `tools/packaging/package-cpp.sh` |
| OPS-020 | `docs/guides/operations/native-isolation.md` | The isolated build MUST reject Python artifacts in the toolchain before configuration. | Inspect the executable and file scans. Confirm that a matched Python artifact stops the run before CMake configuration. | INSPECTION | `tools/ci/test-cpp-isolated.sh` |
| OPS-021 | `docs/guides/operations/native-isolation.md` | The standalone CPU replay MUST NOT invoke a Python interpreter. | Run the installed executable through the command traps. Confirm the self-test trips and the workflow leaves the trap log absent. | TEST | `tests/scripts/native-isolation.sh` |
| OPS-093 | `docs/guides/operations/native-package.md` | The SDK archive MUST supply a relocatable CMake package for the standalone engine. | Extract in a fresh directory. Link an external C and C++ consumer against all three targets. Expect the extracted library digest and catalogue. | TEST | `tests/scripts/check-cpp-package.sh` |
| OPS-094 | `docs/guides/operations/native-package.md` | The packager MUST provide a separate archive for each CPU executable. | Run both extracted executables with an empty command search path. Expect a verified field and a verified reconstruction. Require no SDK or model worker in either archive. | TEST | `tests/scripts/check-cpp-package.sh` |
| OPS-095 | `docs/guides/operations/native-package.md` | The CPU probe MUST reject an initialized Python runtime. | Add a libpython initialization event after program startup. Expect rejection for both types of probe. | TEST | `tests/unit/native_profiles_test.sh` |

## C-OPS-005 Integrated worker images

**Scope** The image builder stages the [Studio CPU worker](../migration/image.md) from native sources. It checks SDK provenance and validates historical pins only when the comparison distribution is supplied. The separate SDK image check exercises the installed solver.

**Inputs** Use the complete distribution directory, variant and optional matching native SDK profile. For staging alone, use a new destination.

**Preconditions** Verify the active source trees. For an image build, provide Buildx and access to the pinned external inputs.

**Postconditions** The build returns a tag and local image ID after checking installed payloads. A stage-only result reports `NOT_RUN`.

**Invariants** Offline project wheel installation uses local hashes. The SDK check validates the executable, libraries, installed files and import origins before importing the package. The registry manifest and the hardware verdict require independent evidence.

**Failures** A mismatched tree, wheel or runtime identity prevents acceptance. Preserve the previous image and receipts for rollback.

**Effects** Staging writes files. A full build can fetch dependencies and load a local image. Payload verification uses a network-disabled container.

**Implementation** `tools/packaging/build_image.sh`, `tools/packaging/wheel_record.sh`, `deploy/native/build.Dockerfile`, `deploy/native/verify_native.sh`, `python/sprezzatura/verify_runtime.py`, `tools/qualification/installed_identity.sh`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-022 | `docs/migration/image.md` | The image builder MUST reject stale Core source trees and retired CLI artifacts. | Substitute a different Core tree or insert a retired CLI wheel in the package index. Verify staging fails with a stale tree diagnostic. | TEST | `tests/unit/image_test.sh` |
| OPS-023 | `docs/migration/image.md` | The image builder MUST reject changed dependency pins. | Replace the local wheel list with a nested requirement. Confirm rejection before the image build. | TEST | `tests/unit/image_test.sh` |
| OPS-024 | `docs/migration/image.md` | WHERE staging alone is selected, the image builder MUST report `NOT_RUN`. | Inspect the stage-only branch for a `NOT_RUN` build result without Docker invocation. | INSPECTION | `tools/packaging/build_image.sh` |
| OPS-025 | `docs/migration/image.md` | The image builder MUST verify the installed payload by local image ID. | Inspect the simulated Docker invocation and confirm verification selects the inspected ID. | TEST | `tests/unit/image_test.sh` |

## C-OPS-006 CPU reference replay

**Scope** The golden comparison checks numerical compatibility for the candidate CLI. The [mode table](../migration/golden-cpu.md) defines the three different claims.

**Inputs** Supply locked science dependencies, the reviewed probe and the A, A1 and candidate trees. Portable mode also consumes the frozen UV fixture.

**Preconditions** Use a clean full checkout and readable memory controller. Inspect the [recorded dispatch profile](../migration/golden-cpu.md#cpu-dispatch-and-reproducibility) for exact replay.

**Postconditions** The receipt states the scope, product comparisons and dependency graph digest. A CI replay also checks the installed CLI case count.

**Invariants** Exact replay requires nine matching SHA-256 values. The [portable allowance](../migration/golden-cpu.md#portable-numerical-comparison) applies only to specified UV coordinates.

**Failures** Resource denial, missing products or changed topology fail the comparison. An early failure can leave no receipt.

**Effects** The tool exports isolated sources and starts fresh processes. Keep the receipt and dependency graph together outside the checkout.

**Implementation** `tools/qualification/golden_cpu.sh`, `tools/qualification/golden_cpu.jq`, `tools/qualification/cli_archive.sh`, `tools/qualification/verify_cli_import.sh`, `tools/qualification/cli_import.jq`, `.github/workflows/migration.yml`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-026 | `docs/migration/golden-cpu.md` | The recorded replay MUST reject shared drift from the pinned products. | Change the same product hash in all three results. Confirm a failed verdict with recorded differences. | TEST | `tests/unit/golden_cpu_test.sh` |
| OPS-027 | `docs/migration/golden-cpu.md` | IF memory admission fails, THEN the CPU comparison MUST fail. | Supply a resource denial alongside comparison products. Confirm rejection even when available digests agree. | TEST | `tests/unit/golden_cpu_test.sh` |
| OPS-028 | `docs/migration/golden-cpu.md` | The portable comparison MUST reject fixture UV errors above `1e-8` per coordinate. | Compare the fixture at the absolute tolerance and just beyond it. Confirm acceptance at the limit and rejection above it. | TEST | `tools/qualification/golden_cpu.sh` |
| OPS-029 | `docs/migration/golden-cpu.md` | The portable comparison MUST reject changed face correspondence. | Reverse the reference correspondence while keeping UV error within tolerance. Confirm the portable verdict fails. | TEST | `tools/qualification/golden_cpu.sh` |
| OPS-030 | `docs/migration/qualification.md` | The installed Linux CLI replay MUST require all 242 cases without skips. | Inspect the replay step for both the exact case count and the JUnit acceptance check before proceeding. | INSPECTION | `.github/workflows/migration.yml` |

## C-OPS-007 Paired CPU timing

**Scope** The [paired harness](../migration/benchmarks.md) screens one POSIX CPU case. The independent verifier owns scientific acceptance.

**Inputs** Use a frozen JSON protocol, distinct implementations, a nonnegative seed and even pair counts. Times include both adapter and verifier in nanoseconds.

**Preconditions** Run trusted adapters with pinned dependencies and separate roles. Keep the protocol and verifier outside candidate control.

**Postconditions** The report gives the median time ratio Q, reciprocal speed ratio S and paired 95% intervals. The [timing criteria](../migration/benchmarks.md#interpretation) apply together.

**Invariants** Only complete validated pairs contribute to the timing screen. Single-case timing cannot establish production performance.

**Failures** A failed sample invalidates the screen. Insufficient valid timing evidence is inconclusive. Preserve failed runs before starting a new campaign.

**Effects** The harness starts processes directly without a sandbox. It writes raw samples, logs, host metadata and a report.

**Implementation** `benchmarks/paired.cpp`, `benchmarks/paired.hpp`, `benchmarks/bench.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-031 | `docs/migration/benchmarks.md` | IF the frozen input changes, THEN the harness MUST reject the run. | Change the input bytes after freezing. Verify rejection before creation of the campaign directory. | TEST | `tests/unit/bench_paired_test.cpp` |
| OPS-032 | `docs/migration/benchmarks.md` | The paired timing screen MUST require the documented sample counts and ratio bounds. | Inspect the paired gate. Require at least two warmup pairs and ten measured pairs. Confirm median Q ≤ 0.95, lower S > 1 and upper Q ≤ 1.05. | INSPECTION | `benchmarks/paired.hpp` |
| OPS-033 | `docs/migration/benchmarks.md` | The report verifier MUST reject altered sample times. | Change a recorded elapsed time. Verify that recomputing the report raises a sample drift error. | TEST | `tests/unit/bench_paired_test.cpp` |

## C-OPS-008 Private GPU qualification

**Scope** The [private launcher](../migration/gpu-runner.md) drives installed CUDA and multi-GPU fixture campaigns for reviewers. Local operation and trusted manual dispatch use the same launcher.

**Inputs** Supply the reviewed 40-digit SHA, matching science interpreter and a new private output path. Default execution needs two physical GPUs.

**Preconditions** Use a trusted Linux x86-64 host, the documented CUDA stack, a readable memory controller and a clean matching checkout.

**Postconditions** The launcher verifies the result digest for each completed campaign and retains selected private evidence. Single-device mode covers only CUDA.

**Invariants** The [multi-GPU comparison](../migration/qualification.md#reproduce-the-multi-gpu-check) requires four execution segments and three equal final FP64 fields.

**Failures** A failed campaign, missing receipt or checkout drift precludes success. Partial evidence can remain. Skipped workflow jobs supply no hardware verdict.

**Effects** The launcher starts real GPU workloads. Keep raw logs private. The wrapper does not install packages or change device visibility.

**Implementation** `tools/ci/prepare_gpu.sh`, `tools/ci/qualify_gpu.sh`, `tools/ci/gpu_environment.sh`, `tools/qualification/qualification.cpp`, `python/sprezzatura/tests/compare_gpus.py`, `.github/workflows/gpu-qualification.yml`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-034 | `docs/migration/gpu-runner.md` | The default GPU launcher MUST require both hardware campaigns. | Fail one campaign in the launcher fixture. Confirm both target names and a nonzero launcher exit. | TEST | `tests/unit/gpu_launcher_test.sh` |
| OPS-035 | `docs/migration/gpu-runner.md` | WHERE single-device mode is selected, the launcher MUST run only `test-cuda`. | Pass `--single` in the launcher fixture. Confirm one campaign and no multi-GPU receipt. | TEST | `tests/unit/gpu_launcher_test.sh` |
| OPS-036 | `docs/migration/gpu-runner.md` | IF the reviewed checkout changes during qualification, THEN the launcher MUST reject the run. | Modify the fixture checkout before the final comparison. Verify nonzero exit and the checkout diagnostic. | TEST | `tests/unit/gpu_launcher_test.sh` |
| OPS-037 | `docs/migration/qualification.md` | The multi-GPU comparison MUST require two distinct physical GPUs. | Map both visible ordinals to one board in the inventory fixture and confirm rejection. | TEST | `tests/unit/qualification_probes.sh` |
| OPS-038 | `docs/migration/qualification.md` | The multi-GPU checker MUST reject a broken checkpoint handoff. | Change the restart segment's starting digest alone. Verify that the measurement fails validation. | TEST | `tests/unit/qualification_test.cpp` |
| OPS-039 | `docs/migration/qualification.md` | The multi-GPU checker MUST reject differing final fields. | Mutate the resumed field digest in the synthetic receipt. Check for a rejected measurement. | TEST | `tests/unit/qualification_test.cpp` |
| OPS-040 | `docs/migration/gpu-runner.md` | The private GPU workflow MUST restrict execution to reviewed revisions on `main`. | Inspect the job predicate for manual dispatch, private repository identity, main ref and exact input SHA equality. | INSPECTION | `.github/workflows/gpu-qualification.yml` |

## C-OPS-009 Standalone GPU smoke test

**Scope** The [native harness](../tutorials/native-gpu.md) compares resident field solves on one allocated device. It is independent of integrated Python fixture qualification.

**Inputs** Use a matching build and an unused output directory. The optional CT template uses half-open ZYX bounds and calibrated XYZ geometry.

**Preconditions** Provide the matching C++ static libraries and compiler. GPU mode needs the CUDA field plugin. Optional SLIM testing needs the cuDSS plugin.

**Postconditions** The summary identifies `CPU_ONLY` or `GPU_SMOKE_PASS`. The separate `cudss_tested` flag identifies optional SLIM coverage.

**Invariants** Both solvers use resident FP64 Jacobi PCG, relative tolerance `1e-10` and a 4,000-iteration limit. Physical accuracy remains unassessed.

**Failures** Missing requested support, mismatched inputs or an out-of-bound sample fail the command. Keep partial outputs for diagnosis.

**Effects** The script compiles a temporary probe and writes private fields, receipts and tool digests. Each retry uses a fresh directory.

**Implementation** `tests/scripts/native-gpu.sh`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-041 | `docs/tutorials/native-gpu.md` | IF a requested GPU backend fails, THEN the native smoke test MUST NOT retry on CPU. | Inspect the error path from CUDA library lookup and solver execution. Confirm that failure stops publication of a successful summary. | INSPECTION | `tests/scripts/native-gpu.sh` |
| OPS-042 | `docs/tutorials/native-gpu.md` | The smoke test MUST require identical preparation arrays across devices. | Inspect the byte comparisons for target, weights and observation masks before field acceptance. | INSPECTION | `tests/scripts/native-gpu.sh` |
| OPS-043 | `docs/tutorials/native-gpu.md` | The smoke test MUST reject scaled field differences above `1e-6`. | Inspect the field loop for finite differences scaled by `max(1, abs(cpu))` and the inclusive maximum bound. | INSPECTION | `tests/scripts/native-gpu.sh` |

## C-OPS-010 SLIM crop and export comparisons

**Scope** The [crop verifier](../migration/slim.md) checks the installed CUDA backend against frozen historical products. The [direct C++ comparison](../migration/slim-direct.md) has a different reference.

**Inputs** Supply a pinned OBJ seed and one FP64 UV pair per vertex. Use an approved finite nonnegative bound in micrometres. Export replay uses stopped workspaces.

**Preconditions** Use the original case, correspondence, input hashes and iteration policy. UNRESOLVED The repository lacks the campaign-specific approved bound and private reference arrays.

**Postconditions** The crop result reports decoded energy, UV discrepancies and repeatability. Export replay compares committed payloads. CPU preflight leaves hardware `NOT_RUN`.

**Invariants** An exhausted 200-step budget remains unconverged. Timings and sampled memory do not qualify throughput or peak usage.

**Failures** Changed seed bytes, inverted triangles or contradictory stopping decisions invalidate comparison. A mismatch cannot authorize a reference update.

**Effects** Hardware checks allocate device memory. Export verification reads both journals and committed products after their writers stop.

**Implementation** `tools/ci/check_slim_cuda.cpp`, `tools/ci/check_cudss_direct.cpp`, `tools/ci/direct_slim.cpp`, `tools/ci/replay_slim.sh`, `tools/qualification/compare_sheet_exports.cpp`, `tools/qualification/sheet_replay.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-044 | `docs/migration/slim.md` | The crop verifier MUST reject seed bytes that differ from their pinned digest. | Append one byte after pinning the OBJ digest. Verify a changed-input error before the solver runs. | TEST | `tests/unit/slim_cuda_check_test.cpp` |
| OPS-045 | `docs/migration/slim.md` | The crop verifier MUST reject inverted triangles. | Reverse the fixture UV order. Confirm a decoded geometry error. | TEST | `tests/unit/slim_cuda_check_test.cpp` |
| OPS-046 | `docs/migration/slim.md` | The crop verifier MUST reject a convergence claim that contradicts the frozen stop reason. | Mark the recorded unconverged 200-step case as converged. Confirm rejection with unchanged coordinates. | TEST | `tests/unit/slim_cuda_check_test.cpp` |
| OPS-047 | `docs/migration/slim.md` | The sheet replay checker MUST reject fallback faces. | Rehash a complete export that sets faces aside. Verify the checker still rejects the product. | TEST | `tests/unit/sheet_exports_test.cpp` |
| OPS-048 | `docs/migration/slim-direct.md` | The direct comparison MUST require repeatable UV bytes. | Inspect the comparison of repeated C++ solves. Verify that differing UV bytes stop acceptance. | INSPECTION | `tools/ci/direct_slim.cpp` |

## C-OPS-011 Private CPU pilot recovery

**Scope** The [pilot packager](../migration/private-cpu.md) assembles a prepared-row fixture for internal Linux testing. It rehearses recovery from a stopped copy.

**Inputs** Supply a trusted native build, CT digest and matching SDK profile with the bare runtime comparison. Use a new private destination.

**Preconditions** Check the reviewed revision, executable, shared libraries and wheel. Use one writer per workspace and retain the original generations.

**Postconditions** The rehearsal compares a resumed run with a continuous solve at the same budget. The receipt includes archive and report digests.

**Invariants** The original stopped session stays intact. This result applies only to the coupled fixture on a compatible host.

**Failures** A stale profile or invalid generation prevents acceptance. An archive alone cannot establish recovery. Preserve the known-good binary and original data.

**Effects** The packager creates a tar, unpacks it in temporary storage and installs the bundled wheel offline. Successful recovery produces `recovery.json`.

**Implementation** `tools/packaging/package_cpu.sh`, `python/sprezzatura/tests/sdk_profile.py`, `python/sprezzatura/tests/runtime_parity.py`, `tools/qualification/bare_runtime.sh`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-049 | `docs/migration/private-cpu.md` | The pilot packager MUST reject a profile from another revision. | Use a stale candidate in the fixture profile and check that assembly fails before output creation. | TEST | `tests/unit/cpu_package_test.sh` |
| OPS-050 | `docs/migration/private-cpu.md` | The recovery checker MUST reject damaged generation data. | Alter a generation while retaining its original `CURRENT` pointer. Verify a checksum mismatch. | TEST | `tests/unit/cpu_package_test.sh` |
| OPS-051 | `docs/migration/private-cpu.md` | The recovery rehearsal MUST preserve the original paused generation. | Inspect the copy, resume and final checks. Confirm the stopped session retains its original generation after resuming the copy. | INSPECTION | `tools/packaging/package_cpu.sh` |
| OPS-052 | `docs/migration/private-cpu.md` | The recovery rehearsal MUST require identical resumed and uninterrupted reports. | Trace the final report byte comparison for width four at budget 128. Confirm that a mismatch prevents acceptance. | INSPECTION | `tools/packaging/package_cpu.sh` |

## C-OPS-012 Private remote CPU checks

**Scope** The [SSH client](../guides/operations/remote-cpu.md) probes a private host or copies the legacy delivery ZIP for pilot or historical checks.

**Inputs** Supply an SSH alias and optional mode. The golden mode also takes remote absolute interpreter and CLI checkout paths.

**Preconditions** Verify the host key and archive origin independently. Use a host authorized for the entire private repository and its history.

**Postconditions** The probe reports tool and controller visibility. The pilot propagates the remote check exit. The golden route prints available JSON records.

**Invariants** A probe cannot establish effective headroom or product correctness. Transfer digests cover transport integrity only.

**Failures** Invalid arguments stop transfer. Interrupted cleanup can leave private data. Inspect the remote temporary directory after interruption.

**Effects** The default probe sends a shell script. Other modes send the complete ZIP and run code in a temporary directory on the remote host.

**Implementation** `tools/ci/remote_cpu.sh`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-053 | `docs/guides/operations/remote-cpu.md` | The remote CPU client MUST require strict SSH host key checking. | Run the transport fixture and check the exact strict host key option before dispatch. | TEST | `tests/unit/remote_cpu_test.sh` |
| OPS-054 | `docs/guides/operations/remote-cpu.md` | The remote CPU client MUST disable SSH agent forwarding. | Check the transport fixture for the `-a` argument during the pilot transfer. | TEST | `tests/unit/remote_cpu_test.sh` |
| OPS-055 | `docs/guides/operations/remote-cpu.md` | AFTER normal pilot completion, the remote runner MUST remove its temporary directory. | Simulate pilot exits zero and seven. Verify the temporary parent is empty in both cases. | TEST | `tests/unit/remote_cpu_test.sh` |

## C-OPS-013 Coordinated database recovery

**Scope** The operator uses the Studio [backup and restore procedure](../migration/rollback.md#disposable-database-recovery) for an isolated deployment.

**Inputs** Supply a managed data root, database URL and trusted backup archive. SQLite and PostgreSQL use distinct verification paths.

**Preconditions** Stop writers. Keep credentials out of command arguments and logs. Supply PostgreSQL client tools for PostgreSQL rehearsal.

**Postconditions** Archive verification checks the database digest and managed files. SQLite also checks integrity and required tables.

**Invariants** A successful PostgreSQL archive check leaves the database restore outstanding. Compare the restored schema, data, migration head and managed files before switching clients.

**Failures** Empty dumps, missing files or corrupt content block acceptance. Retain the original deployment and keep lost attempts stopped.

**Effects** Backup writes an archive. Verification extracts into temporary storage. A separate PostgreSQL restore writes to a fresh isolated database.

**Implementation** `studio/tools/backup.py`, `studio/tools/restore_test.py`, `studio/Makefile`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-056 | `docs/migration/rollback.md` | The backup command MUST exclude the PostgreSQL password from `pg_dump` arguments. | Supply an encoded test password. Verify the captured `pg_dump` URL contains no password. | TEST | `studio/tests/standalone/test_postgres_backup.py` |
| OPS-057 | `docs/migration/rollback.md` | The backup command MUST reject an empty PostgreSQL dump. | Simulate a successful `pg_dump` exit with zero output bytes. Verify the backup command reports an empty dump. | TEST | `studio/tests/standalone/test_postgres_backup.py` |
| OPS-058 | `docs/migration/rollback.md` | The restore checker MUST reject corrupt managed files. | Inspect the file loop and exit path. Confirm a digest mismatch increments the corruption count and yields a nonzero exit. | INSPECTION | `studio/tools/restore_test.py` |

## C-OPS-014 Studio candidate capture

**Scope** The Studio operator freezes the parser and deployment resources from the [identified image](../migration/image.md#capture-the-studio-contract) for API and worker consumers.

**Inputs** Supply the verified CUDA image, matching distribution directory and Studio Python environment. Native variants additionally require the SDK profile.

**Preconditions** Keep the historical B resources separate. Archive the previous candidate directory before generating another snapshot.

**Postconditions** A fresh capture supplies the contract, runtime lock, coverage matrix, inventory and runtime resources together. Verification compares regenerated bytes.

**Invariants** The parser and selected runtime share one identity. A host parser comparison cannot qualify a deployed image.

**Failures** An incompatible image, stale input or contract mismatch stops acceptance. Preserve the previous complete set for rollback.

**Effects** Capture runs Docker and stages generated files in a temporary directory. A successful freeze renames the directory into place.

**Implementation** `studio/tools/studio_matrix.py`, `studio/Makefile`, `studio/packages/contracts/studio_contracts/candidate.py`, `studio/packages/contracts/studio_contracts/snapshot.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-059 | `docs/adr/0002-pilot.md` | BEFORE candidate dispatch, the operator MUST regenerate the contract resources from the identified image. | Examine the frozen snapshot and runtime lock against the reviewed image. Confirm the runtime check regenerates matching candidate resources. | DEMONSTRATION | `studio/docs/RUNBOOK.md` |
| OPS-060 | `docs/migration/image.md` | The Studio capture MUST reject a CPU image. | Use the CPU variant with the historical capture and verify that snapshot creation reports the CUDA requirement. | TEST | `studio/tests/unit/test_candidate_identity.py` |
| OPS-061 | `studio/docs/RUNBOOK.md` | The Studio capture MUST reject unversioned image references. | Request capture from `cli:latest` and verify an image selection error before Docker access. | TEST | `studio/tests/unit/test_candidate_identity.py` |
| OPS-062 | `studio/docs/RUNBOOK.md` | The Studio contract loader MUST reject a conflicting runtime lock. | Supply a valid contract digest and a different adjacent runtime identity. Check that loading raises a lock error. | TEST | `studio/tests/unit/test_candidate_identity.py` |

## C-OPS-015 Local event log and watchdog

**Scope** The standalone command records each working invocation for an operator on the same host. See the [event log guide](../guides/operations/native-events.md) for records, limits and exclusions.

**Inputs** Supply `--output` to a command that can change it. Nine [environment variables](../guides/operations/native-events.md#find-the-log) select the file, the policy and the limits.

**Preconditions** The parent of the output path accepts a new private file. Read-only commands and `mcp` are outside this contract.

**Postconditions** The sibling log holds one complete JSON object per line. Each attempt starts with `run.start`. A normal exit ends with `run.end`.

**Invariants** The log stays outside the workflow directory. Its presence changes no receipt, hash or verification result. A record never changes after publication.

**Failures** An invalid limit stops the command before work starts. A log that cannot open or accept a record is reported on standard error. The work continues.

**Effects** The command appends to one local file and starts one watchdog thread. It opens no network connection. Under the `stop` policy, a warning requests a cooperative pause.

**Implementation** `engine/include/wf/events.hpp`, `engine/src/workflow/events.cpp`, `apps/native/workflow.cpp`, `apps/native/worker.cpp`, `schemas/events.json`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-063 | `docs/guides/operations/native-events.md` | WHEN a working command starts, the command MUST append a `run.start` record to the sibling event log. | Run the demo in a new directory. Check the schema name and command in the first line of `scan.events.jsonl`. | TEST | `tests/scripts/native-events.sh` |
| OPS-064 | `docs/guides/operations/native-events.md` | WHEN a pipeline stage ends, the engine MUST append a `stage.end` record with the final status. | Run the demo. Count one `stage.start` and one `stage.end` with status `ok` for each of five stages. | TEST | `tests/scripts/native-events.sh` |
| OPS-065 | `docs/guides/operations/native-events.md` | IF a command fails, THEN the command MUST record the complete error message before `run.end`. | Repeat the demo on its existing directory. Check the `error` record and the `run.end` record with exit code 1. | TEST | `tests/scripts/native-events.sh` |
| OPS-066 | `docs/guides/operations/native-events.md` | The event writer MUST preserve an error message of 5000 bytes without truncation. | Record a 5000-byte message. Compare the parsed `message` member with the original text. | TEST | `engine/tests/events.cpp` |
| OPS-067 | `docs/guides/operations/native-events.md` | IF the process receives SIGKILL, THEN the event log MUST contain only complete JSON lines. | Kill a child that writes progress and heartbeats. Parse every line and confirm the absence of `run.end`. | TEST | `engine/tests/events.cpp` |
| OPS-068 | `docs/guides/operations/native-events.md` | IF no progress occurs within the stall limit, THEN the watchdog MUST record one `stall` warning. | Set a 0.1 s limit and wait without progress. Report progress and wait again. Count two warnings for two episodes. | TEST | `engine/tests/events.cpp` |
| OPS-069 | `docs/guides/operations/native-events.md` | WHILE the policy is `stop`, the watchdog MUST request a pause for each warning. | Select the stop policy and exceed the stall limit. Check that `stop_requested` changes from false to true. | TEST | `engine/tests/events.cpp` |
| OPS-070 | `docs/guides/operations/native-events.md` | IF a reported residual is not finite, THEN the event writer MUST record a `residual_nonfinite` warning. | Report a NaN residual. Check one warning and a `null` residual in the progress record. | TEST | `engine/tests/events.cpp` |
| OPS-071 | `docs/guides/operations/native-events.md` | The `verify` and `status` commands MUST NOT create an event log. | Run `verify` and `status` on a completed demo. Confirm that no log exists beside the workflow directory. | TEST | `tests/scripts/native-events.sh` |
| OPS-072 | `docs/guides/operations/native-events.md` | WHEN an attempt resumes a workflow, the command MUST append to the existing log with the next attempt number. | Pause a run at the field stage and resume it. Check attempt 2 in the last record and five stage starts in total. | TEST | `tests/scripts/native-events.sh` |
| OPS-073 | `docs/guides/operations/native-events.md` | IF a fatal signal arrives, THEN the engine MUST append a `crash` record with the signal number. | Raise SIGSEGV in a child with an open log. Check one `crash` record with signal 11. | TEST | `engine/tests/events.cpp` |
| OPS-074 | `docs/guides/operations/native-events.md` | WHEN the condition of a stall warning ends, the watchdog MUST append a `recovered` record. | Exceed the stall limit and then report progress. Count one `recovered` record. | TEST | `engine/tests/events.cpp` |
| OPS-075 | `docs/guides/operations/native-events.md` | WHERE the NVIDIA management library is present, the watchdog MUST add one `gpus` entry for each visible GPU to the heartbeat. | Load a stand-in library with two devices. Check two `gpus` entries with their counters in each heartbeat. | TEST | `engine/tests/events.cpp` |
| OPS-076 | `docs/guides/operations/native-events.md` | The watchdog MUST NOT request a pause for a `gpu_idle` warning. | Select the stop policy with two idle devices. Check one warning with action `none` and no stop request. | TEST | `engine/tests/events.cpp` |
| OPS-077 | `docs/guides/operations/native-events.md` | WHEN a worker attempt starts work, the worker MUST append its records to the log beside the job output. | Run one paused worker job. Check one `run.start` with a `worker` command and a `run.end` with exit code 3. | TEST | `tests/scripts/native-worker.sh` |

## C-OPS-016 Local run monitoring

**Scope** The `monitor` and `report` commands read one [local event log](../guides/operations/native-events.md#monitor-a-run) for an operator. They use no other source.

**Inputs** Supply `--output DIR` or `--log FILE`. `monitor` also accepts `--once` and `--interval`.

**Preconditions** The log holds at least one complete record. The reader can open it.

**Postconditions** `monitor --once` prints one `sprezzatura-monitor-v1` object. `report` prints one `sprezzatura-report-v1` object. The exit code follows the state table.

**Invariants** A reader never changes the log or the workflow. A damaged line changes only `skipped_lines`.

**Failures** A missing or empty log fails with exit code 1. Two log selectors fail before any read.

**Effects** The commands read one file and query one local process identifier. They open no network connection.

**Implementation** `engine/include/wf/events.hpp`, `engine/src/workflow/events_read.cpp`, `apps/native/workflow.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-078 | `docs/guides/operations/native-events.md` | The readers MUST NOT modify the event log. | Hash the log of a finished demo. Run `monitor` and `report`. Compare the hash. | TEST | `tests/scripts/native-events.sh` |
| OPS-079 | `docs/guides/operations/native-events.md` | IF the latest attempt ended with an error, THEN the `monitor` command MUST exit with code 6. | Repeat the demo on its existing directory. Check exit code 6 and the error text in the snapshot. | TEST | `tests/scripts/native-events.sh` |
| OPS-080 | `docs/guides/operations/native-events.md` | IF the latest attempt ended paused, THEN the `monitor` command MUST exit with code 3. | Stop a run at the field stage. Check exit code 3 from `monitor --once`. | TEST | `tests/scripts/native-events.sh` |
| OPS-081 | `docs/guides/operations/native-events.md` | WHILE a warning is active on an open attempt, the snapshot MUST report exit code 5. | Exceed the stall limit in a live process. Check the `warning` state and code 5. | TEST | `engine/tests/events.cpp` |
| OPS-082 | `docs/guides/operations/native-events.md` | IF the recorded process no longer exists without an end record, THEN the snapshot MUST report the state `lost`. | Record a start for a live process and kill it. Check the `lost` state and exit code 6. | TEST | `tests/scripts/native-events.sh` |
| OPS-083 | `docs/guides/operations/native-events.md` | IF a log line is not a complete JSON object, THEN the readers MUST count it in `skipped_lines`. | Append three damaged lines. Check `skipped_lines` 3 and unchanged attempts in the report. | TEST | `engine/tests/events.cpp` |
| OPS-084 | `docs/guides/operations/native-events.md` | WHEN `monitor` follows an open attempt, the command MUST return after the attempt ends. | Follow a live run with a 0.05 s interval. Check that the last line reports the `ok` state. | TEST | `tests/scripts/native-events.sh` |

## C-OPS-017 Complete solver error text

**Scope** The C entry points of the field library report failures to C++ and C callers. See the [error text section](../guides/operations/native-events.md#complete-error-text).

**Inputs** A caller supplies an optional 256-byte buffer to a `wf_*` entry point.

**Preconditions** The caller reads the text on the thread that received the failure.

**Postconditions** The buffer holds at most the first 255 bytes. `wf_last_error_v1` returns the complete text.

**Invariants** The existing entry points keep their signatures and buffer contents. Each thread has its own text.

**Failures** A text that cannot be stored leaves an empty complete text. The buffer still holds its prefix.

**Effects** The library keeps one string per thread until the next failure on that thread.

**Implementation** `engine/include/wf/error.h`, `engine/src/solvers/error.cpp`, `engine/src/solvers/error_text.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-085 | `docs/guides/operations/native-events.md` | WHEN a `wf_*` entry point fails, the library MUST keep the complete error text for the calling thread. | Report a 5013-byte message. Compare `wf_last_error_v1` with the message and the buffer with its first 255 bytes. | TEST | `engine/tests/error_text.cpp` |
| OPS-086 | `docs/guides/operations/native-events.md` | The library MUST keep a separate error text for each thread. | Record a failure on one thread. Check an empty text on a new thread. | TEST | `engine/tests/error_text.cpp` |

## C-OPS-018 Failure handling in the standalone command

**Scope** The standalone command reports, classifies and recovers from failures of its own process.

**Inputs** A failing system call, an exception, an interrupt signal or a staging copy left by a killed attempt.

**Preconditions** The workspace is a private local POSIX directory.

**Postconditions** Standard error and the event log carry the failure class. Global sweeps fail before they start when the disk cannot hold one more generation.

**Invariants** The exit code of a failed command stays 1. Committed checkpoints stay valid after any interrupt.

**Failures** An unclassified exception reads as `failure`. A failure outside `std::exception` still writes `run.end`.

**Effects** A resumed workspace loses its stale staging copies. `--keep-sweeps` removes old sweep fields after writing their markers.

**Implementation** `apps/native/workflow.cpp`, `apps/native/main.cpp`, `engine/src/workflow/system_error.hpp`, `engine/src/workflow/sweeps.cpp`, `engine/src/workflow/transactions.hpp`, `engine/src/workflow/pipeline.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| OPS-087 | `docs/guides/operations/native-events.md` | WHEN a command fails, the command MUST record the failure class in the `error` record and on standard error. | Repeat a demo into an existing directory. Check class `input` in the log, on standard error and as `error_class` in `monitor`. | TEST | `tests/scripts/native-events.sh` |
| OPS-088 | `docs/guides/field/native-sweeps.md` | WHEN `scroll solve` takes the workspace lock, the solver MUST remove stale `.sweep-*` staging directories. | Plant a hidden sweep copy. Check that the next solve removes it. | TEST | `tests/scripts/native-integration.sh` |
| OPS-089 | `docs/guides/field/native-sweeps.md` | WHEN `--keep-sweeps K` is set, the solver MUST keep the field of the latest K sweeps and the receipt chain of all sweeps. | Solve with `--keep-sweeps 1`. Check the `PRUNED` marker of sweep 0, the retained latest field, a verified replay and a rejected replay after the marker is removed. | TEST | `tests/scripts/native-integration.sh` |
| OPS-090 | `docs/guides/field/native-sweeps.md` | IF the output filesystem cannot hold one more generation, THEN the solver MUST fail before the sweep starts. | Inspect the free space check and the `posix_fallocate` reservation in `scroll_solve`. | INSPECTION | `engine/src/workflow/sweeps.cpp` |
| OPS-096 | `docs/guides/field/native-recovery.md` | WHEN a validated solve resumes with retention, the solver MUST apply retention before reserving the next field. | Inject a space error while sweep zero exists. Restart with one retained field. Expect the same sweep two as the uninterrupted solve. | TEST | `tests/scripts/native-recovery-faults.sh` |
| OPS-091 | `docs/guides/operations/native-events.md` | WHEN a second SIGINT or SIGTERM arrives, the command MUST end at once with the default action. | Inspect the signal handlers of the workflow and prepared commands. | INSPECTION | `apps/native/workflow.cpp` |
| OPS-092 | `docs/guides/operations/native-events.md` | WHEN a system call fails, the error MUST carry the errno text. | Inspect `wf::sys::require_io` and its use at file, sync and publication calls. | INSPECTION | `engine/src/workflow/system_error.hpp` |
