# Contributing to Sprezzatura

Contributions are welcome under the [MIT License](LICENSE).
Read the [Code of Conduct](CODE_OF_CONDUCT.md) before you participate.
This guide covers the build, the checks, the documentation rules and CI.
Start with the [quick start](README.md#quick-start) to build the command.

## Submit a contribution

1. Open an [issue or discussion](SUPPORT.md) before a large interface change.
2. Fork the repository and create a branch from `main`.
3. Keep each pull request focused and follow the [coding standards](https://limegs.github.io/sprezzatura/ref/coding-standards/).
4. Run the applicable local checks listed below.
5. Submit your pull request with the [template](.github/pull_request_template.md).

By submitting a contribution, you agree to license it under the root [MIT License](LICENSE).
External pull requests from forks run the fast CI checks automatically on GitHub-hosted `ubuntu-latest` runners.

## Before you change code

Read the [repository rules](AGENTS.md), [component guide](https://limegs.github.io/sprezzatura/imports/) and [glossary](https://limegs.github.io/sprezzatura/glossary/).
Before you change an interface, check its [contract and acceptance criteria](https://limegs.github.io/sprezzatura/specification/).
Use Python 3.12 for the repository checks.

Run `make spec-check` to validate the register. Run `make spec-trace` to inspect the requirement matrix.
The [specification audit](https://limegs.github.io/sprezzatura/spec-audit/) records the original review.
To replay the evidence, use the [snapshot that includes the results](https://github.com/LimeGS/sprezzatura/tree/a1634952c60286c4e749bb408f80328902929dae).

Before you replace a scientific function, check the native inventory and
compatibility routes. For an interface change,
[compare the operation routes](https://limegs.github.io/sprezzatura/migration/native-studio/) and
[test Studio on localhost](https://limegs.github.io/sprezzatura/guides/studio/runbook/).

The repository rules cover boundaries, controlled English, verification and handoff.
Never weaken a check to make it pass.

## Use OpenCode for a change

See the [OpenCode guide](https://limegs.github.io/sprezzatura/guides/development/opencode/) for examples,
agent permissions, Hindsight and `/docs-audit`.

Run `/context <topic>` to check Hindsight coverage against this checkout.
Use `/investigate <problem>` to make a plan. This command does not edit files. Use `/implement <change>`
for an agreed plan or `/regression <failure>` to reproduce and fix a bug.
Use `/benchmark <comparison>` for paired measurements and `/verify-change <scope>`
for repository checks. Use `/handoff <scope>` to update the status and state.

Run `/scientific-review <paths and evidence>` for an independent assessment
in a fresh child session. The default comparison covers current changes against
HEAD. For another baseline, supply a scoped diff. Include new files and safe
evidence references.

A reviewer reports `BLOCKED` for defects, `INCOMPLETE`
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
| `scientific-reviewer` | Examine a diff. Report independent findings. |
| `qualification` | Request approval for repository checks and the release plan. |

The parent integrates changes and runs checks outside these scopes.
Keep concurrent writers on separate branches with separate worktrees and data.
Before you approve execution, examine the actual command, adapters and paths.
Prefer one-time approval. Shell commands run with the host user's access.

### Record an experiment and close a session

1. Run `/experiment <hypothesis>` to prepare the experiment record. This command does not start the adapters.
   Before you take measurements, fix the input and acceptance criteria.
2. Run `/benchmark <approved protocol and paths>` for a
   [paired CPU case](https://limegs.github.io/sprezzatura/migration/benchmarks/) or a
   [stage estimate](https://limegs.github.io/sprezzatura/guides/operations/benchmark/). Keep the completed
   record with the external campaign. Preserve negative and inconclusive results.
3. Run `/handoff <scope>` with evidence from the reviewed revision. Keep a
   sanitized summary, blockers and the next command in the session record.
4. After you stage the intended changes, run `/commit-message` to draft a message.
   Make sure that the rationale and validation apply to the index. The command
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
Use Python 3.12, Bash, Git, Make and jq 1.7 with decimal support.
Install a C++20 compiler and the SQLite 3 development files.

Install Ruby with Psych for the YAML syntax tree in the CI workflow tests.
Install `pkg-config` and the libxml2 development files for the documentation audit and its unit tests.
Install ICU development files for Unicode handling in the specification checker.
Install OpenSSL 3, Boost, nlohmann/json and zlib development files for the [certificate checks](https://limegs.github.io/sprezzatura/explanation/certificate/).
On Linux, install `flock` and `unzip` for the native and local SSH tests.

| Command | Scope |
| --- | --- |
| `make doctor` | List available tools (including `ruff`, `shellcheck`, and `pre-commit`). This command does not test them. |
| `make install-hooks` | Install local `.pre-commit-config.yaml` Git hooks for staged Python, `shellcheck`, Studio web, generated docs, and CI workflow contract checks. |
| `make check-local` | Run local root/SDK Ruff, `shellcheck`, `make -C studio lint`, `make -C studio env-docs-check`, conditional `make -C studio client-check`, Studio web `typecheck`, `test:unit`, and `build`, `make docs-portal-test`, and `bash tests/integration/ci_workflows.sh`. |
| `make affected BASE=<commit>` | Select pilot checks for your changes. |
| `make check-fast` | Check specifications, sources and root unit tests. |
| `make verify-pilot BINARY=build/cpp/sprezzatura-native` | Add native tests, the catalog and numerical comparisons. Run this after the full CPU build. |
| `make qualify PLAN=1` | Examine the release plan. This command does not start the campaign. |

Run targeted lint, format, and unit checks when editing shell scripts, Python, Studio, or CI workflow components:

- Shell scripts: `shellcheck -S warning $(git ls-files '*.sh' ':!**/vendor/**' ':!**/third_party/**')`.
- Root and SDK Python: `ruff check tools tests benchmarks python/sprezzatura deploy/native studio/tools studio/tests/standalone` and `ruff format --check tools tests benchmarks python/sprezzatura deploy/native studio/tools studio/tests/standalone`.
- Studio backend: `make -C studio lint`, `make -C studio test`, and `make -C studio env-docs-check`.
- Studio web (in `studio/apps/web`): `npm run format:check`, `npm run typecheck`, `npm run test:unit`, and `npm run build`.
- CI workflow contracts: `bash tests/integration/ci_workflows.sh`.

Both `make check-fast` and `make verify-pilot` run `make bench-check`.
Install the [benchmark dependencies](https://limegs.github.io/sprezzatura/migration/benchmarks/#commands)
first. The full CPU workflow job also runs `make bench-workflow-check`.
The pilot needs no external CT data, model, CUDA, scientific Python libraries or running services.
It does not run the original component suites.
Before you use `make verify` or `make qualify`, read the [qualification guide](https://limegs.github.io/sprezzatura/migration/qualification/).

<details>
<summary>Build Python packages and check installed products</summary>

In a dedicated Python 3.12 environment, install `build==1.6.1`, `setuptools==84.2.1`, `wheel==0.48.0` and their prerequisites.
Run `make test-packages OUT=/new/build/path` with an unused path.
The build packages SDK and Studio wheels and the native archive.
`science.txt` pins the SDK. `control.txt` pins SDK and Studio.

Use the [isolated installation guide](https://limegs.github.io/sprezzatura/migration/isolated-products/).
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
  [reviewed changes](provenance/import.json) and [rollback](https://limegs.github.io/sprezzatura/migration/rollback/).
- Run `make parity BINARY=build/cpp/sprezzatura-native` to compare the native
  executable with the independent rational oracles. Use
  `make verify-pilot BINARY=build/cpp/sprezzatura-native` for the fast checks
  and native oracles together. Verify the deployed image separately.
- Never overwrite an earlier paired measurement campaign. See the
  [measurement protocol](https://limegs.github.io/sprezzatura/migration/benchmarks/) and ramp fixture.
  To compare the stage throughput of two machines, run the
  [stage benchmark](https://limegs.github.io/sprezzatura/guides/operations/benchmark/) on each.
- Review [migration checks](.github/workflows/migration.yml), [Lean proofs](.github/workflows/lean-pilot.yml) and [GPU checks](.github/workflows/gpu-qualification.yml).
  CPU workflows and GitHub Pages run on GitHub-hosted `ubuntu-latest` runners.
  Use the [self-hosted GPU runner guide](https://limegs.github.io/sprezzatura/migration/ci-runner/) only for maintainer-dispatched GPU qualification.
  Merge a pull request after its fast checks pass. Examine the nightly Linux and Lean results before a release.
  Run GPU and Apple Silicon checks separately.
- Examine the CI evidence. Skipped jobs supply no evidence.
  Require independent review for fixtures, thresholds, manifests, workflows and verifiers.
  The Studio web job alone cannot qualify the service image.

For the historical P05 bundle only, run `git clone -b migration/p05-recovery Sprezzatura.bundle sprezzatura` from the unpacked delivery directory.
Before you start the checks, enter `sprezzatura`.

</details>

## Write documentation

Use the [writing guide](https://limegs.github.io/sprezzatura/engineering/writing/) and [documentation map](https://limegs.github.io/sprezzatura/).
Add each page to the index and the [navigation](tools/docs-ui/navigation.yml). Keep task links stable.
Run `make docs-examples BUILD=build/cpp` against the Linux workflow build for tutorial changes.

- Document every public declaration in `engine/include/wf/*.h` and `*.hpp` with a `///`
  comment. State units, ownership, buffer sizes, thread safety and status codes.
  Put internal helpers in a `detail` namespace.
- Run `make docs-check`. It builds the C API reference into `build/docs/api`
  and fails on any undocumented public symbol or comment error. It needs Doxygen 1.9 or later.
- Use the [Issue 9 review](https://limegs.github.io/sprezzatura/engineering/writing/#check-the-language) for changes to the documentation.
- Run `make docs-audit` from the repository root to check the guide indexes and shell examples.
  `make check-fast` includes the auditor tests (`make docs-audit-test`).
- Install the [site tools](https://limegs.github.io/sprezzatura/api/#build-the-documentation-site) from `docs/requirements.txt`.
  Install the UI with `npm ci --prefix tools/docs-ui --ignore-scripts`.
  Run `make docs-site` to preview the published site. Run the browser tests in the site guide.
  Main deploys it to <https://limegs.github.io/sprezzatura/>.
- Run `make spec-check`. Among other checks, it fails on a broken local Markdown link or anchor.
- Record each approved design decision as an architecture decision record in
  [docs/adr](https://limegs.github.io/sprezzatura/adr/). Use the next free number.
- Add each notable change to the `Unreleased` section of the [changelog](CHANGELOG.md).

## Continuous integration

The [fast checks](.github/workflows/ci-fast.yml), [documentation site](.github/workflows/pages.yml), [Lean proofs](.github/workflows/lean-pilot.yml), [release workflow](.github/workflows/release.yml) and Linux CPU jobs in [migration checks](.github/workflows/migration.yml) run on GitHub-hosted `ubuntu-latest` runners.
Pull requests from forks run `ci-fast` automatically.
See the [release guide](https://limegs.github.io/sprezzatura/guides/operations/releases/) for dry-run rehearsals, release gates and SLSA provenance verification.

The [GPU qualification workflow](.github/workflows/gpu-qualification.yml) runs on a maintainer-controlled self-hosted Linux runner (`gpu-1`) for reviewed `main` commits.
Use the [runner guide](https://limegs.github.io/sprezzatura/migration/ci-runner/) to provision that GPU host.
When no runner is available, run `make check-fast`, `make docs-check` and the native CPU tests locally.
For each pull request, use the [template](.github/pull_request_template.md).
