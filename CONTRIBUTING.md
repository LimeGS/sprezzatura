# Contributing to Sprezzatura

This guide covers the build, the checks, the documentation rules and CI.
Start with the [quick start](README.md#quick-start) to build the command.

## Before you change code

Read the [repository rules](AGENTS.md), [component guide](docs/imports.md) and [glossary](docs/glossary.md).
Before changing an interface, check its [contract and acceptance criteria](docs/specification.md).
Use Python 3.12 for the repository checks.
Run `make spec-check` to validate the register. Run `make spec-trace` to inspect the requirement matrix.
The [specification audit](docs/spec-audit.md) records the original review.
To replay the evidence, use the [snapshot that includes the results](https://github.com/LimeGS/sprezzatura/tree/a1634952c60286c4e749bb408f80328902929dae).

Before you replace a scientific function, check the [Python and C++ inventory](docs/migration/science-inventory.md).
For an interface change, [compare the operation routes](docs/migration/native-studio.md) and [test Studio on localhost](docs/guides/studio/runbook.md).

The repository rules cover boundaries, controlled English, verification and handoff.
Never weaken a check to make it pass.

## Use OpenCode for a change

See the [OpenCode guide](docs/guides/development/opencode.md) for examples,
agent permissions, Hindsight and `/docs-audit`.

Run `/context <topic>` to check Hindsight coverage against this checkout.
Use `/investigate <problem>` to plan without editing. Use `/implement <change>`
for an agreed plan or `/regression <failure>` to reproduce and fix a bug.
Use `/benchmark <comparison>` for paired measurements and `/verify-change <scope>`
for repository checks. Use `/handoff <scope>` to update the status and state.

Run `/scientific-review <paths and evidence>` for an independent assessment
in a fresh child session. The default comparison covers current changes against
HEAD. For another baseline, supply a scoped diff. Include new files and safe
evidence references. A reviewer reports `BLOCKED` for defects, `INCOMPLETE`
for missing evidence or `PASS` for the reviewed scope. Resolve findings and
repeat the review after changes. This review does not grant release approval.

### Delegate a scoped task

Start OpenCode at the repository root. Give each subagent the revision,
paths, contract and expected result. A child session needs its own context.

| Agent | Scope |
| --- | --- |
| `architect` | Read contracts, callers and Git diffs. Draft a message from the index. |
| `scientist` | Design experiments. Request approval for paired and stage measurements. |
| `native-engineer` | Edit `engine/src`, `engine/tests` and `apps/native`. |
| `sdk-engineer` | Edit `engine/include/wf/*.h` and `python/sprezzatura`. |
| `scientific-reviewer` | Inspect a diff and report independent findings. |
| `qualification` | Request approval for repository checks and the release plan. |

The parent integrates changes and runs checks outside these scopes.
Keep concurrent writers on separate branches with separate worktrees and data.
Review the actual command, adapters and paths before approving execution.
Prefer one-time approval. Shell commands run with the host user's access.

### Record an experiment and close a session

1. Run `/experiment <hypothesis>` to prepare the experiment record without
   running adapters. Freeze the input and acceptance criteria before measuring.
2. Run `/benchmark <approved protocol and paths>` for a
   [paired CPU case](docs/migration/benchmarks.md) or a
   [stage estimate](docs/guides/operations/benchmark.md). Keep the completed
   record with the external campaign. Preserve negative and inconclusive results.
3. Run `/handoff <scope>` with evidence from the reviewed revision. Keep a
   sanitized summary, blockers and the next command in the session record.
4. After staging the intended changes, run `/commit-message` to draft a message.
   Check that the rationale and validation apply to the index. The command
   leaves the index and history unchanged.

The three reusable forms live in `.opencode/templates/`. A command supplies
instructions to an agent. CI and the benchmark harness enforce their own checks.

## Run the native CPU tests

For the CPU tests, install LP64 LAPACK, SQLite 3, Blosc and Zstandard.
On Debian 13, use `sudo apt-get install liblapack3 libsqlite3-0 libblosc1 libzstd1`.
Use the build directory from the quick start.

```sh
cmake --build build/cpp --parallel 2
ctest --test-dir build/cpp --output-on-failure --no-tests=error
```

## Reproduction

For source verification, use a full Git checkout with the [pinned P02 tree](provenance/import.json).
Use Python 3.12, Bash, Git, Make, jq 1.7 with decimal support, a C++20 compiler and SQLite 3 development files for repository checks.
Install Ruby with Psych for the YAML syntax tree in the CI workflow tests.
Install `pkg-config` and the libxml2 development files for the documentation audit and its unit tests.
Install ICU development files for Unicode handling in the specification checker.
Install OpenSSL 3, Boost, nlohmann/json and zlib development files for the [certificate checks](docs/explanation/certificate.md).
On Linux, install `flock` and `unzip` for the native and local SSH tests.

| Command | Scope |
| --- | --- |
| `make doctor` | List available tools. This command does not test them. |
| `make affected BASE=<commit>` | Select pilot checks for your changes. |
| `make check-fast` | Check specifications, sources, root unit tests and historical metadata. |
| `make verify-pilot BINARY=build/cpp/sprezzatura-native` | Add native tests, the catalog and numerical comparisons. Run this after the full CPU build. |
| `make qualify PLAN=1` | Inspect the release plan without running it. |

Both `make check-fast` and `make verify-pilot` run `make bench-check`.
Install the [benchmark dependencies](docs/migration/benchmarks.md#commands)
first. The full CPU workflow job also runs `make bench-workflow-check`.
The pilot needs no external CT data, model, CUDA, scientific Python libraries or running services.
It does not run the original component suites.
Read the [qualification guide](docs/migration/qualification.md) before running `make verify` or `make qualify`.

<details>
<summary>Build Python packages and check installed products</summary>

In a dedicated Python 3.12 environment, install `build==1.6.1`, `setuptools==84.2.1`, `wheel==0.48.0` and their prerequisites.
Run `make test-packages OUT=/new/build/path` with an unused path.
The build packages SDK and Studio wheels and the native archive.
`science.txt` pins the SDK. `control.txt` pins SDK and Studio.
For historical comparisons, `make reference-packages OUT=/new/comparison/path`
also builds the archived Core and writes `reference.txt`. See the
[isolated checks](docs/migration/isolated-products.md).

Follow the [isolated installation guide](docs/migration/isolated-products.md).
From the output directory, run `python -m pip install --no-index --no-deps --require-hashes -r science.txt` in the science environment.
Use `control.txt` in the separate control environment. Install external dependencies beforehand.

For the historical Studio B test only, run `sha256sum -c SHA256SUMS` inside `studio-reference-B`.
Set `STUDIO_CONTRACT_PATH` to the absolute path of its `cli-contract.snapshot.json`.
Run Alembic from that directory against a disposable database.
The wheel requires external contract and migration files. Keep this test separate from the candidate.

</details>

<details>
<summary>Check source identity, compare results and review CI</summary>

- Run `make sources-check` to verify the frozen map, import trees, files, modes and reviewed path changes.
  Add `SOURCES=/absolute/path` to check six original Git identities in clean sibling clones.
  See [active sources](provenance/active.lock.json), [historical sources](provenance/sources.lock.json),
  [reviewed changes](provenance/import.json) and [rollback](docs/migration/rollback.md).
- Run `make deps-audit` to check the [static catalog](docs/migration/catalog.md).
  Run `make history-check HOST=1 CLI=/path/to/winding-field-cli CORE=/path/to/winding-field` to compare the historical source parser with the snapshot.
  Verify the deployed image separately.
- With a frozen external Core checkout and CPU dependencies, run `make parity CORE=/path/to/winding-field CAMPAIGN=/new/external/path`.
  Omit `CORE` to compare against the rational oracle alone.
  Use `make baseline CORE=/path/to/winding-field CAMPAIGN=/different/new/path` to record the original API.
  Never overwrite an earlier campaign. See the [measurement protocol](docs/migration/benchmarks.md) and [ramp fixture](benchmarks/ramp.md).
- To compare the stage throughput of two machines, run the [stage benchmark](docs/guides/operations/benchmark.md) on each.
- Review [migration checks](.github/workflows/migration.yml), [Lean proofs](.github/workflows/lean-pilot.yml) and [GPU checks](.github/workflows/gpu-qualification.yml).
  Follow the [private runner guide](docs/migration/ci-runner.md) to enable CI.
  Merge a pull request after its fast checks pass. Check the nightly Linux and Lean results before a release.
  Run GPU and Apple Silicon checks separately. Skipped jobs supply no evidence.
  Require independent review for fixtures, thresholds, manifests, workflows and verifiers.
  The Studio web job alone cannot qualify the service image.

For the historical P05 bundle only, run `git clone -b migration/p05-recovery Sprezzatura.bundle sprezzatura` from the unpacked delivery directory.
Enter `sprezzatura` before running the checks.

</details>

## Write documentation

Use the [documentation map](docs/README.md). It sorts the guides into tutorials,
how-to guides, reference and explanation. Add each new guide to the matching section.

- Document every public declaration in `engine/include/wf/*.h` and `*.hpp` with a `///`
  comment. State units, ownership, buffer sizes, thread safety and status codes.
  Put internal helpers in a `detail` namespace.
- Run `make docs-check`. It builds the C API reference into `build/docs/api`
  and fails on any undocumented public symbol or comment error. It needs Doxygen 1.9 or later.
- Run `make docs-audit` from the repository root to check the guide indexes and shell examples.
  `make check-fast` includes the auditor tests (`make docs-audit-test`).
- To preview the published site, run `make docs-site` after installing
  `docs/requirements.txt` (see [docs/api.md](docs/api.md#build-the-documentation-site)).
  Main deploys it to <https://limegs.github.io/sprezzatura/>.
- Run `make spec-check`. Among other checks, it fails on a broken local Markdown link or anchor.
- Record each approved design decision as an architecture decision record in
  [docs/adr](docs/adr). Use the next free number.
- Add each notable change to the `Unreleased` section of the [changelog](CHANGELOG.md).

## Continuous integration

GitHub-hosted runners are not available for this repository.
The [fast checks](.github/workflows/ci-fast.yml) run on the private gpu-1 runner.
Follow the [runner guide](docs/migration/ci-runner.md) to set one up.
When no runner is available, run `make check-fast`, `make docs-check` and the native CPU tests locally.
Use the [pull request template](.github/pull_request_template.md) when opening a pull request.
