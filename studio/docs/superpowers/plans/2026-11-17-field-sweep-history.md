# Field sweep history implementation plan

> **For agentic workers:** Use executing-plans for inline implementation. No subagents, commits, scientific edits or run actions.

**Goal:** Show completed sweeps and genuinely measured global residuals while the field runs.

**Architecture:** Extend the existing bounded monitoring projection, not the scientific producer. Read `progress.completed_sweeps`; associate global measurements only through checkpoint-bound trusted reports and the checkpoint's explicit extension chain. Render a compact live history table with missing measurements labelled honestly.

**Tech stack:** Python/FastAPI/SQLAlchemy; React/TypeScript; pytest and Playwright. No new dependencies.

**Spec:** User's approved “Completed sweeps” choice in this conversation.

## Global constraints

- Preserve all science inputs, parameters, implementation hashes, checkpoints and retained work.
- Never start computation or change run controls; no commits or cleanup.
- No residual reconstruction or extra global verification.
- Active attempt 10 targets 16 sweeps; do not restart API/worker while science or claims are active.
- Legacy attempt 8 has norms but no checkpoint-bound completion report: do not silently attach it to the current history.

## Review focus

- Wrong checkpoint/generation: leave residual unmeasured.
- Malformed, duplicate, incomplete or future sweep rows: never advertise completed work.
- Legacy historical snapshots: never read current workspace into an older attempt.
- Missing polling reads: retain last observations with explicit labels, never enable actions.
- Large metadata: bound projection/history and disclose any omitted rows.

## Task 1 — Bounded backend projection

Files: `services/api/studio_api/services/field_progress.py`,
`services/api/studio_api/services/monitoring.py`, a focused
`services/api/studio_api/services/field_history.py` if needed, and
`tests/integration/test_field_monitoring.py`.

Interface: optional `field_monitor.sweep_history` with checkpoint SHA, budget,
completed-sweep rows (`sweep`, `cores`, `max_core_update`), optional measured
verification (relative/global norms, rtol, checkpoint SHA, attempt and observation
time), and omitted-row count. Null means unavailable, not zero.

- [x] Write RED tests: live appended sweeps; zero versus missing update; final measured residual only on its sweep; extension-bound historical result; unrelated/malformed evidence rejected; old-attempt isolation; bounded rows.
- [x] Run focused pytest and confirm missing-history failures.
- [x] Implement using existing numeric validation and saved trusted completion reports. No payload scans, writes or changed science admission.
- [x] Run focused pytest; then the Studio suite (not the scientific suite).

## Task 2 — Existing field UI

Files: `apps/web/src/api/types.ts`, `apps/web/src/components/RunMonitor.tsx`,
`apps/web/src/components/FieldProgress.tsx`, `apps/web/e2e/run-detail-style.spec.ts`.

- [x] Write RED browser tests: live append; Not measured gaps; distinct maximum change/global residual; provenance; retained polling values; attempt/budget/regression replacement; mobile layout.
- [x] Run new tests and confirm absent history.
- [x] Add one table, preserving existing UI styling and results/specification tables. Keep source/time visible for measured residuals; full precision remains available.
- [x] Run connected browser tests and production build.

## Task 3 — Verification and safe activation

- [x] Review only this increment and record verification evidence.
- [x] Stage exact API/static artifacts side by side, preserving rollback.
- [x] Activate backend only after a verified idle/claim gate; otherwise report it staged and leave running science untouched.
- [ ] Verify live API projections/static manifests without new scientific calculations; disclose public-browser authentication limitation.
