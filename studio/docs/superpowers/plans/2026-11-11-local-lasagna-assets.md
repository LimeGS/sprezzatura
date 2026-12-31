# Local Lasagna Assets Implementation Plan

> **For agentic workers:** Use executing-plans inline and test-driven-development. Track the checkboxes here; do not implement the separate any-resolution plan.

**Goal:** One Assets screen authorizes a dataset folder under `<fast-storage>` for read-only project imports and binds a local Lasagna manifest to an explicitly selected CT without copying channel data.

**Architecture:** Persist project-scoped folder authorizations in an additive table. Reuse existing import APIs and CT selection fields, creating a small managed bound manifest while retaining verified references to the original local files. Existing upload/copy/URL streaming, authentication and integrity/coverage checks remain intact.

**Tech Stack:** Existing FastAPI, SQLAlchemy, React, pytest, Playwright; no dependencies.

**Spec:** Approved conversation: same person, same Assets screen, `<fast-storage>` only; explicit CT confirmation; originals untouched; no OS permission changes.

## Global Constraints
- Never authorize `/`, an entire mount, a relative path, a symlink or any folder outside the configured boundary.
- Existing project authorization applies; no new admin screen or role separation for this flow.
- No chmod, chown, sudo or raw file browsing endpoint in the web API.
- Preserve original and channel byte hashes and authoritative coverage; user confirmation is not producer-certified alignment.
- No automatic import of the active download or scientific run; no runtime/CLI changes.
- Preserve all preexisting dirty changes; use the existing isolated worktree. No commits or deployment until verification/review of the new delta.

## Review Focus
1. Authorization cannot leak across projects or survive symlink substitution into a forbidden folder.
2. Normalized local manifests do not lose original-file, channel or provenance integrity checks.
3. Missing/mismatched CT confirmation, base shape, crops or channel grids must fail closed.
4. Switching import mode/path/CT clears confirmation and cannot send stale selections.
5. Viewer-only clients cannot authorize folders or import even though the normal single-person UI exposes the full flow.

## Task 1: Authorize project folders
**Files:** `models.py`, new migration, `services/import_roots.py`, `routers/resources.py`, `schemas.py`, resources integrity callers; new `tests/integration/test_import_roots.py`.
**Interface:** GET/POST `/v1/projects/{project_id}/import-roots`, POST `{path: string}`; `effective_import_roots(session, project_id, config) -> list[Path]`. Only strict child directories under `<fast-storage>` can be newly authorized. Endpoint uses existing OperatorProject; roots are project scoped and audited.
- [x] Write tests: outside-root/symlink/relative/full-mount refused; valid folder permits registration; another project remains blocked; viewer refused; duplicate authorization idempotent; later symlink substitution blocked.
- [x] Run `.venv/bin/python -m pytest tests/integration/test_import_roots.py -q`, observe RED.
- [x] Implement additive model/migration, bounded authorization and shared resolution for import creation, processing and re-verification.
- [x] Repeat focused tests to GREEN and run existing server-path tests.

## Task 2: Bind local Lasagna without copying channels
**Files:** new `services/lasagna_binding.py`; `services/lasagna_stream.py`, `services/resources.py`; new `tests/integration/test_local_lasagna_binding.py`.
**Interface:** Existing register request plus `stream_ct_revision_id` OR `stream_scroll`+`stream_scan`, and `confirm_ct_binding`; legacy names retained for API compatibility. Shared `selected_ct(session, project_id, request) -> dict` resolves the authoritative frame. Bound metadata lives under the resource's managed revision; local source dependencies retain read-only project authorization and full hashes.
- [x] Write tests: original bytes/channels unchanged; normalized CT identity correct; user-confirmed provenance retained; no unconfirmed or conflicting binding; wrong channel/base geometry/crops rejected; mutated original/channel/bound metadata fail verification; other-project CT rejected.
- [x] Run `.venv/bin/python -m pytest tests/integration/test_local_lasagna_binding.py -q`, observe RED.
- [x] Implement normalized manifest + original metadata snapshot, no channel copies, keeping coverage and registered-dependency checks at import and resolve time.
- [x] Repeat tests to GREEN together with streaming, resources and coverage regressions.

## Task 3: Single-screen Assets flow
**Files:** `apps/web/src/screens/Resources.tsx`, generated `api/schema.ts`, response types; new `e2e/local-lasagna-binding.spec.ts`.
- [x] Write RED browser test for operator using folder authorization and local CT binding on the same screen. Assert no uploads, mode/path/CT resets confirmation, and viewer cannot mutate.
- [x] Add folder authorization input/list inside Server path mode and an optional local Lasagna CT-binding control using existing CT picker and explicit confirmation. Keep generic AFV/field imports unchanged.
- [x] Generate client with `.venv/bin/python tools/generate_client.py`; run focused Playwright and build to GREEN.

## Task 4: Integration/review and delivery
- [x] Run `.venv/bin/python -m pytest -q`, frontend build, full Playwright with isolated QA stack and `git diff --check`.
- [x] Review only this task's delta independently of earlier uncommitted features; security and integrity findings get RED→GREEN fixes.
- [x] Report any baseline Admin Action-header failure by name; do not hide it.
- [x] If deploying, use versioned Studio code + additive DB migration + matching frontend. Shadow-check a DB copy; preserve CLI, contract, auth, data and active workers. Never deploy backend changes as assets-only.
- [x] Stop only owned QA processes; keep download running. Report whether implemented locally versus deployed and any real-data validation not performed.
