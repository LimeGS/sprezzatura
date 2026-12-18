# Imported upstream components (`core` and `cli`)

The [import decision](../docs/adr/0001-private-snapshots.md) fixes the Core, CLI and Studio inputs. Git preserves the historical Python CLI and all Core Python files. The Lean proofs, metadata, documentation and licenses remain here.

Use a full clone. Before an editable Core install or a direct Core test, run
`make core-reference PYTHON=python3.12` at the repository root. This restores
the [145 Python files](https://github.com/LimeGS/sprezzatura/tree/2a158bd47a8ef9ac188b89c1467e47cd8d433306/components/core)
in their original directories under `components/core/`. These include the 39 modules,
tests, benchmarks, examples, tools and Lean bridges. The command refuses a partial or
modified copy. It checks cached bytecode against a fresh compilation.
Move local edits or a rejected `src/__pycache__` directory elsewhere before
retrying. For direct tests, unset `PYTHONPYCACHEPREFIX` and use
`PYTHONDONTWRITEBYTECODE=1` to keep the reference reusable. The native CLI needs
no restore. Only `make reference-packages OUT=/new/comparison/path` adds the
Core distribution to the normal package set. It reads the pinned tree directly from Git.

- **Do not treat nested configuration or CI files as active.** Files such as `components/*/.github/workflows/`, `components/*/CLAUDE.md`, `components/*/REVIEW.md`, and `components/*/CONTRIBUTING.md` come from the upstream snapshots. GitHub Actions runs only the root [.github/workflows/](../.github/workflows) pipelines.
- **Keep upstream subtrees audited.** Both initial snapshot cuts (`records/inventory/files.csv`, 1,120 rows) and authorized integration adaptations (`provenance/import.json` `active_trees` / `adaptations` and `provenance/active.lock.json` `delta`) are verified automatically by `make sources-check` and package build checks.
- **Follow the integration rules.** Read [working with imported components](../docs/imports.md), the [root rules](../AGENTS.md), and the [import contracts](../docs/specs/imports.md) before touching anything under `components/` or `studio/`.
