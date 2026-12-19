# Imported upstream components

Git preserves the historical component metadata, licenses, documentation and
Lean proofs. Historical Core Python and its restoration, comparison and
reference-package tooling were removed from the active tree.

The Lean proofs remain under `components/core/lean-verification` and run
without a Python Core environment. The native CLI, SDK and Studio do not
import Core.

- **Do not treat nested configuration or CI files as active.** Files such as `components/*/.github/workflows/`, `components/*/CLAUDE.md`, `components/*/REVIEW.md` and `components/*/CONTRIBUTING.md` come from upstream snapshots. GitHub Actions runs only the root [.github/workflows/](../.github/workflows) pipelines.
- **Follow the integration rules.** Read [working with imported components](../docs/imports.md), the [root rules](../AGENTS.md) and the [import contracts](../docs/specs/imports.md) before touching anything under `components/` or `studio/`.
