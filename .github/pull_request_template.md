## Summary

<!-- Describe the problem, intended behavior change, and scope. -->

## Affected specifications and contracts

<!-- List affected contract IDs (for example `C-CLI-001`, `OPS-012`) or `none`. -->

- Contracts / specs (`docs/specs/*.md`):

## Verification

<!-- Run all applicable checks and record exact commands and outcomes. -->

- [ ] `make check-fast PYTHON=python3`
- [ ] `make docs-check` (when public headers in `engine/include/wf/` or docs change)
- [ ] `make verify-pilot PYTHON=python3` (when `engine/`, `apps/native/`, `tests/native/`, or `fixtures/` change)
- [ ] Independent diff review completed

## Handoff checklist

- [ ] Added user-visible changes under `Unreleased` in `CHANGELOG.md` (when applicable)
- [ ] Updated `docs/migration/STATUS.md` and `docs/migration/state.json` (when qualification/evidence changed)
- [ ] Kept `components/core/`, `components/cli/`, and `studio/` aligned with `provenance/import.json`
