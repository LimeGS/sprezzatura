# ADR 13 — Public MIT open-source release

**Status:** Accepted

Release the complete Sprezzatura repository as public open-source software under the root [MIT License](../../LICENSE), including `studio/`.
Preserve all component and third-party notices: [Core](../../components/core/LICENSE), [CLI](../../engine/licenses/cli/LICENSE), [third-party notices](../../engine/licenses/cli/THIRD_PARTY.md), and [Studio font license](../../studio/apps/web/public/fonts/OFL.txt).
Data terms stay separate under [DATA.md](../../components/core/DATA.md). Real CT scan data, model weights, and credentials never belong in Git.

Remove `github.event.repository.private` gates from all GitHub Actions workflows.
Run fast checks, documentation builds, GitHub Pages, Lean proofs, and Linux CPU migration suites on GitHub-hosted `ubuntu-latest` runners so fork pull requests receive CI automatically.
Keep self-hosted GPU qualification and preflight jobs strictly gated to `workflow_dispatch`, `LimeGS/sprezzatura`, and `refs/heads/main`, with exact commit SHA confirmation for GPU hardware runs.

Sanitize host-specific paths, cloud instance identifiers, and internal runner references from documentation and tracked records while keeping generic Linux example paths and test fixtures intact.

Cost: GitHub-hosted CPU jobs consume public runner minutes and install system libraries at job start. Self-hosted GPU checks still require maintainer dispatch on a reserved device.
