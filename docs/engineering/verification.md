# Build, verify and hand off a change

Use Linux and Python 3.12 at the repository root. This guide covers local integration and the release plan.
Use the [qualification procedure](../migration/qualification.md) for a release campaign.

## Prepare a reproducible build

Install the [root prerequisites](../../CONTRIBUTING.md#reproduction) and the [CPU runtime dependencies](../../CONTRIBUTING.md#run-the-native-cpu-tests).
Use an isolated environment with Python 3.12 as `python`.
Keep the SDK, Studio and optional scientific environments separate.
Set `BASE` to the reviewed commit before the change. Use a fresh build tree for a different toolchain or profile.

```sh
make doctor PYTHON=python
make affected BASE="${BASE:?set the reviewed baseline}" PYTHON=python
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CT=ON \
  -DPython3_EXECUTABLE="$(command -v python)"
cmake --build build/cpp --parallel 2
ctest --test-dir build/cpp --output-on-failure --no-tests=error
```

`doctor` reports tool availability. Examine the test counts. Identify the tests that did not run.
The [test registration](../../engine/tests/CMakeLists.txt) selects cases by build profile and checkout contents.
An extracted archive has a different test scope from the complete checkout.

## Match the failure to a check

| Change | Evidence to examine | Regression to include |
| --- | --- | --- |
| Stage publication | [Native workflow tests](../../tests/scripts/native-workflow.sh) | Pause and resume. Reject an altered input. |
| SDK dispatch | [C++ SDK tests](../../engine/tests/sdk.cpp) and [Python tests](../../python/sprezzatura/tests/workflow_sdk.py) | Check cancellation, a busy call and producer identity. |
| Solver arithmetic | [Numerical contracts](../specs/science.md) and [rational oracle](../explanation/oracle.md) | Examine an anchored case, budget exhaustion and the declared tolerance. |
| Large volume | [Volume test](../../tests/scripts/native-volume.sh) | Check restart, calibration and corruption refusal. |
| Service admission | [Queue test](../../tests/scripts/native-queue.sh) and [Studio integration](../../studio/tests/integration/native_queue.py) | Examine a stale attempt, duplicate submission and unauthorized input. |
| Distribution | [External consumer test](../../tests/scripts/check-cpp-package.sh) | Build against the extracted SDK with the source tree excluded from include paths. |

For a logic defect, reproduce it on the baseline. Record the failing input, expected outcome and actual result.
After a fix, rerun the affected cases and the mandatory checks. Preserve failed evidence.

## Check the stable batch

Stage intended new paths for repository validation. Before you start the checks, examine the staged diff.
Install the [documentation tools](../api.md#build-the-documentation-site) and [package build tools](../../CONTRIBUTING.md#reproduction) in their designated environments.
For the certificate check, put Lake on the search path.
Use the [pinned Lean toolchain](../../components/core/lean-verification/lean-toolchain).

```sh
make check-fast PYTHON=python
make verify-pilot PYTHON=python BINARY=build/cpp/sprezzatura-native
make docs-site PYTHON=python
make qualify PLAN=1 PYTHON=python
```

Run the distribution check in the package build environment from the repository root.
Give it an unused absolute output path outside the checkout.

```sh
parent=$(mktemp -d)
make test-packages PYTHON=python OUT="$parent/packages"
```

Examine the [fast workflow](../../.github/workflows/ci-fast.yml) for the GitHub-hosted runner and path selection.
The [site workflow](../../.github/workflows/pages.yml) builds the guides and generated API. Publication has a separate gate.
A green pilot covers its executed checks. A successful plan reports `NOT_RUN` for campaign work.

## Measure an optimization

1. Before you measure the times, fix the conditions for a [paired comparison](../migration/benchmarks.md).
2. Select the same dataset revision, crop, calibration, masks and quality criteria.
3. Record hardware, compiler, runtime, thread count, memory limits and actual backend.
4. Separate initialization, input decoding, computation, transfers, publication and verification.
5. Before you compare the times, examine the scientific acceptance criteria.
6. Report warm-ups, measured repetitions, aggregation, variation and unmeasured phases.

The [stage benchmark](../guides/operations/benchmark.md) estimates throughput. Keep projected whole-scroll times separate from measured durations.
A skipped inference stage supplies no model performance measurement.

## Hand off the result

Provide the baseline, scoped diff, contract, reproducer, commands, executed counts, failures and missing evidence to an independent reviewer.
For a scientific change, use a fresh read-only review and recheck fixes.
Follow the [trace format](../specification.md#attach-evidence) for requirement evidence.
Update the [handoff](../migration/STATUS.md) and [state](../../records/state.json). Keep bulk logs and private inputs outside Git.
Report remaining hardware, deployment or physical review work explicitly.
