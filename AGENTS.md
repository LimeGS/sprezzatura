# Repository rules

Read this file and applicable component CLAUDE.md, REVIEW.md, contribution and CI rules before editing. Keep client adapters linked here. Use English. Preserve component licenses, pins and tests. Never format vendor files or surface_render.py. Keep source repositories read-only and secrets, CT, weights and bulk results out of Git.

Define success and regression cases first. Keep changes scoped, typed and reproducible. Use configured formatters, linters and locked tools. Justify new dependencies and interface changes. Reproduce logic bugs on the original. Implement behavior and tests together. Target at most 1 s per blocking wait and 2 s total before final checks. Batch reads and run independent work concurrently. Give each parallel writer its own branch, worktree and test data. Validate the stable batch once, repeat only affected or mandatory checks after diagnosis. Never weaken checks. Obtain independent diff review. Report commands, failures and missing evidence. Update docs/migration/STATUS.md and state.json at handoff.

Use Python 3.12 at the root. Run `make check-fast` for source integrity and unit checks, `make verify-pilot` for native tests and the rational oracle, and `make test-packages OUT=<new-path>` for distributions. See README.md for isolation, scope and component checks. Review [core](components/core/REVIEW.md), [CLI](components/cli/REVIEW.md) and [Studio](studio/CONTRIBUTING.md) before modifying their contracts. These checks do not confer release qualification.

Use `make qualify PLAN=1` to inspect the release campaign. See [qualification](docs/migration/qualification.md) for isolated environments, `make verify`, hardware checks and immutable output directories.
