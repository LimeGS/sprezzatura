# Automatic AFV + Lasagna run preparation

Approved flow: select AFV + Lasagna → configure ROI / field spacing → execute.

- [x] Replace manual-set rejection with server-selected bounded native preparation for direct pairs; require positive field spacing and retain coverage/storage admission.
- [x] Automatically select a project-owned, exited, sealed preparation with identical input revisions and preparation settings when available. Preserve explicit legacy reuse and prepared-asset compatibility. Otherwise prepare within the new run.
- [x] Update Simple's field-spacing requirement and copy; explain automatic preparation rather than directing users to Assets.
- [x] Integration tests: direct plan/run/claim, missing spacing, budget/ROI validation, exact-match reuse and mismatches. Browser test: select pair + spacing → submit normal run request.
- [x] Focused suites, build, full Studio suite and independent review.

Reuse is conservative: only existing validated donor formats supported by the CLI qualify. Unsealed historical outputs are never inferred to be reusable. Source files remain immutable. No new dependencies, automatic deployment or scientific run launch.

## Progress

- Existing isolated branch/worktree preserved, with earlier uncommitted deployment and overlay changes.
- RED: direct-pair plans rejected with ASSET_PREPARATION_REQUIRED; browser incorrectly allowed missing field spacing. GREEN: 35 focused backend tests and 9 browser tests, frontend build.
- Test environment investigation: local free disk fell below 335544320 bytes; existing preparation lifecycle fixtures consequently failed capacity admission. Lifecycle tests now mock available capacity deterministically; production admission and dedicated insufficient-space tests remain active.
- Reuse search is bounded to the most recent 100 terminal workflows; cache misses perform bounded preparation. Exact settings comparison intentionally permits false misses rather than unsafe matches.
- Full Studio suite: 389 tests passed. Focused browser suite: 9 passed. Frontend build/typecheck, touched Python lint and git diff whitespace check passed. Independent focused review found no important new bugs.
- Verification limit: automatic donor selection/dispatch is integration-tested with a synthetic sealed donor; no new end-to-end scientific CLI computation was launched. Existing CLI donor admission remains authoritative.

## Deployment (authorized)

- Deployed plans.py and frontend to self-hosted Linux runner release `20261112-automatic-run-preparation`; rollback copies retained.
- API/scheduler/worker PIDs 3912296/3912297/3912298, start tokens 62268665/62268665/62268666. Source hash, service identities, runtime.env, donor receipt and mount guards verified.
- Authenticated TLS HTML/JS/CSS hashes match build; worker ONLINE.
- Live MCP direct-pair preflight `2843fd23-33d3-4610-b881-0e7fc941a818` is READY with no errors, `--bounded-preparation`, stride 1, spacing 40 µm, ROI [1490,1538,0,48,0,48], and field goal. No scientific run launched.
