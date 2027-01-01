## Summary

<!-- Describe the problem, intended behavior change, and scope. -->

## Affected specifications and contracts

<!-- List affected contract IDs (for example `C-CLI-001`, `OPS-012`) or `none`. -->

- Contracts / specs (`docs/specs/*.md`):

## Verification

<!-- Run all applicable checks and record exact commands and outcomes. -->

- [ ] `make check-fast PYTHON=python3.12`
- [ ] `make docs-check` (when public headers in `engine/include/wf/` or docs change)
- [ ] `make verify-pilot PYTHON=python3.12` (when `engine/`, `apps/native/`, `engine/tests/`, or `fixtures/` change)
- [ ] `make docs-ste` and [Issue 9 review](https://limegs.github.io/sprezzatura/engineering/writing/#check-the-language) for documentation changes
- [ ] Independent diff review completed

## Handoff checklist

- [ ] Followed [CONTRIBUTING.md](../CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](../CODE_OF_CONDUCT.md)
- [ ] Confirmed contributions are submitted under the root [MIT License](../LICENSE)
- [ ] Added user-visible changes under `Unreleased` in `CHANGELOG.md` (when applicable)
- [ ] Updated `docs/migration/STATUS.md` and `records/state.json` (when qualification/evidence changed)
- [ ] Kept `components/core/`, `engine/`, and `studio/` aligned with `provenance/import.json`

<!-- Fork pull requests run `ci-fast` automatically on GitHub-hosted `ubuntu-latest` runners. -->
