# Imported upstream components (`core` and `cli`)

`components/core/` and `components/cli/` (together with `studio/` at the repository root) are **provenance-locked upstream trees** governed by [import decision ADR 0001](../docs/migration/decisions/0001-private-snapshots.md) and audited by [sources.py](../tools/sources.py).

- **Do not treat nested configuration or CI files as active.** Files such as `components/*/.github/workflows/`, `components/*/CLAUDE.md`, `components/*/REVIEW.md`, and `components/*/CONTRIBUTING.md` come from the upstream snapshots. GitHub Actions runs only the root [.github/workflows/](../.github/workflows) pipelines.
- **Keep upstream subtrees audited.** Both initial snapshot cuts (`docs/migration/files.csv`, 1,120 rows) and authorized integration adaptations (`provenance/import.json` `active_trees` / `adaptations` and `provenance/active.lock.json` `delta`) are verified automatically by `make sources-check` and package build checks.
- **Follow the integration rules.** Read [working with imported components](../docs/imports.md), the [root rules](../AGENTS.md), and the [import contracts](../docs/specs/imports.md) before touching anything under `components/` or `studio/`.
