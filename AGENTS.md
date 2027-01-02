# Repository rules

These rules cover this checkout. Keep client adapters linked here.
Before editing, read the applicable CLAUDE.md, REVIEW.md, contribution and CI rules.
Use the [import guide](https://limegs.github.io/sprezzatura/imports/) to select the component rules.
Review [Core](components/core/REVIEW.md), [CLI](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/REVIEW.md)
and [Studio](studio/CONTRIBUTING.md) before modifying their contracts.

## Protect the boundaries

Keep source repositories read-only. Preserve component licenses, pins and tests.
Never format vendor files or `surface_render.py`.
Keep secrets, CT data, weights and bulk results out of Git.
Keep the [standalone engine](https://limegs.github.io/sprezzatura/tutorials/native-workflow/) independent of the Python adapters.

## Specify and implement

Write controlled English. Follow the [specification standard](https://limegs.github.io/sprezzatura/specification/)
and [glossary](https://limegs.github.io/sprezzatura/glossary/). Use explicit BCP 14 terms for approved obligations.
Separate observations from decisions. Preserve contract semantics.
Give each material requirement one observable response.
Trace changes through the contract, implementation and acceptance check to the evidence.

Define success and regression cases first. Reproduce logic bugs on the original.
Implement behavior and tests together. Keep changes scoped, typed and reproducible.
Use configured formatters, linters and locked tools. Justify new dependencies and interface changes.

Batch reads and run independent work concurrently.
Target at most 1 s per blocking wait and 2 s total before final checks.
Give each parallel writer a separate branch, worktree and test data.
Validate the stable batch once. After diagnosis, repeat only affected or mandatory checks.
Never weaken checks. Obtain independent diff review.
For scientific changes, request a fresh read-only review with the baseline,
scoped diff, contracts and evidence. In OpenCode, use `scientific-reviewer`.
Report missing review or evidence as pending. Recheck fixes before handoff.

## Verify and hand off

Use Python 3.12 at the root. Follow the [build and isolation instructions](README.md).

- Run `make install-hooks` to install local `.pre-commit-config.yaml` Git hooks.
- Run `make check-local` for local Python Ruff, Studio lint, env docs, conditional `client-check` (when `studio/.venv` exists), Studio web typecheck/unit tests/build, portal checks, and CI workflow validation.
- Run `make check-fast` for specifications, source integrity and unit checks.
- Run `make verify-pilot` for native tests and the rational oracle.
- Run `cmake -S . -B build/workflow -DCMAKE_BUILD_TYPE=Release -DWF_WERROR=ON -DWF_WORKFLOW=ON -DWF_CT=ON -DWF_NN=ON && cmake --build build/workflow --parallel 4 && ctest --test-dir build/workflow --parallel 4 --output-on-failure --no-tests=error -R '^(workflow-|scroll-audit-selftest)' -E '^workflow-sdk-package$'` for fast C++ workflow, SDK, NN, and scroll audit checks.
- Run `shellcheck -S warning $(git ls-files '*.sh' ':!**/vendor/**' ':!**/third_party/**')` for shell script lint checks.
- Run `ruff check tools tests benchmarks python/sprezzatura deploy/native studio/tools studio/tests/standalone` and `ruff format --check tools tests benchmarks python/sprezzatura deploy/native studio/tools studio/tests/standalone` (plus `cd studio && ruff check . && ruff format --check .`) with `ruff==0.17.6` for Python lint and formatting checks.
- Run `npm run format:check`, `npm run typecheck`, `npm run test:unit`, and `npm run build` in `studio/apps/web` for Studio web checks.
- Run `STUDIO_ENGINE_BIN=<build>/sprezzatura make -C studio contract-check` (with `sprezzatura_sdk`, `workflow_turn_test`, and `workflow_winding_import_test` built beside `sprezzatura`), `make -C studio client-check env-docs-check`, and `cd studio && STUDIO_TEST_ENGINE=<build>/sprezzatura PYTHONPATH= .venv/bin/python -m pytest -q --tb=short` (after `cd studio && uv sync --frozen --extra test --extra dev`) for Studio backend checks.
- Run `cd studio && DOCKER_BUILDKIT=1 docker build --build-context engine_src=.. --target <worker|control|preview> -t sprezzatura-studio-<target>-test -f deploy/Dockerfile .` and smoke-test each image with `docker run --rm --network none` (UID `10001`, no `python`/`python3` and `sprezzatura doctor` for `worker`; exported `STUDIO_ENGINE_SHA256` and `studio_api.main`/`studio_scheduler.main`/`studio_preview.main` imports for `control` and `preview`).
- Run `make test-packages OUT=<new-path>` for distributions.
- Inspect the release campaign with `make qualify PLAN=1`.
- Run `bash tests/integration/ci_workflows.sh` to validate GitHub workflows and CI lock files under `tools/ci/locks/`.
- Verify release packaging locally with `bash tools/packaging/package-cpp.sh --output <new-path>`, `PYTHON=python3.12 bash tools/packaging/packages.sh --component sdk <new-path>`, and `python3.12 -m pip install --require-hashes -r tools/ci/locks/ci-build.txt` in a clean virtual environment.
- Verify downloaded release assets against `SHA256SUMS` (`sha256sum --check --strict SHA256SUMS`) and `gh attestation verify <asset> --repo LimeGS/sprezzatura`.

These checks do not confer release qualification.
See [qualification](https://limegs.github.io/sprezzatura/migration/qualification/) for isolated environments,
`make verify`, hardware checks and immutable output directories.
Report commands, failures and missing evidence. Limit claims to the verified scope.
Update [status](https://limegs.github.io/sprezzatura/migration/STATUS/) and [state](records/state.json) at handoff.
