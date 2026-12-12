# Server-path Assets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let operators import Lasagna, fibres and winding-field files/directories from the Studio server by reference, without copying, moving or deleting originals.

**Architecture:** Reuse the existing POST imports API with mode=register, its queued scheduler processing, authorized import roots and unmanaged ResourceLocation. Make that existing capability explicit in Assets and enforce registered-source integrity through the shared revision resolver rather than adding another importer. Preserve existing uploads, copy mode and protected URL streaming.

**Tech Stack:** FastAPI, SQLAlchemy, pytest; React, TanStack Query, existing UI controls and Playwright. No new dependency or schema migration expected.

**Spec:** Approved in chat: Assets accepts a server file/directory path for Lasagna/fibres/winding-field; use the original location without duplication; validate format/access, detect missing/changed sources, and never delete originals when archiving the asset.

## Global Constraints
- Implement in winding-field-studio, not winding-field-cli or the numerical core. Preserve the separate dirty CLI worktree and all existing Studio .superpowers files.
- Use mode=register, source_path, scheme=local, is_managed=False and read_only=True. Never invoke copy/upload/materialization for this path.
- Preserve authorized import roots and operator/admin permissions. Never authorize / or all /workspace merely to make an import work; external paths need an explicit configured import root.
- Do not alter original data, scientific settings, authentication, existing imported revisions or user runs. Deployment and source publication require their own explicit scope; no automatic run retries.
- Keep existing byte/file-count budgets and honest verification scopes. Hash large registered files in bounded-memory chunks within the configured import budget, rather than pretending metadata-only identity detects payload changes.
- A multi-file asset must retain its relative layout. Prefer registering its containing directory; do not silently copy dependent files or rewrite descriptors. Reject unsafe local references rather than allowing descriptor paths to bypass authorized roots.

## Review Focus
- A file changes with unchanged size: digest comparison must reject it before execution.
- A directory member disappears, changes or becomes a symlink: verification must reject it, not skip it silently.
- A registered path or descriptor reference escapes its authorized root: reject without reading outside the boundary.
- A viewer attempts import or a project attempts to use another project's revision: preserve authorization failures.
- Archiving an asset must preserve external file/directory contents and must not count them as managed garbage-collection targets.

---

### Task 1: Pin and complete safe server registration

**Files:** `services/api/studio_api/services/resources.py`, `services/api/studio_api/storage.py` only where needed; `tests/integration/test_resources_flow.py`, `tests/unit/test_storage.py`.

**Interfaces:** Keep `create_import_job(..., payload, config, ...)`, `process_import_job(session, job, config, *, correlation_id)` and `ImportCreate` unchanged. Reuse `inspect_path`, `_detect_kind`, `component_kind` and `_record_revision`; no new import mode.

- [ ] Add parameterized registration tests for a local v2 Lasagna manifest, .afv database, field .npy and winding-field run directory using existing valid fixture formats. Assert completed import, correct component classification, exact original location, is_managed=False/read_only=True and no managed-data payload created. Directory inspection must preserve run_bundle classification instead of letting JSON inspection overwrite its kind.
- [ ] Test missing/disallowed/unreadable paths, unsupported explicit type mismatches and symlinked directory members. Assert stable API/job errors, no partial available revision and no original modification. Exercise operator/viewer and cross-project boundaries with existing auth fixtures.
- [ ] Run `.venv/bin/python -m pytest tests/integration/test_resources_flow.py tests/unit/test_storage.py -q`; retain meaningful RED failures before changes. Existing passing behaviors need tests, not rewrites.
- [ ] Make minimal shared fixes: validate actual scientific formats rather than trusting kind hints; retain Lasagna component classification from manifest content; reject symlinked descendants consistently in registered-tree inspection/hashing. Keep original layout and validate local descriptor references before reading them.
- [ ] Rerun the same tests GREEN; inspect unmanaged location and managed-data assertions. Stage/commit only this task's files if committing is authorized, never unrelated files.

### Task 2: Reject changed registered sources and preserve originals

**Files:** `services/api/studio_api/services/resources.py`; `tests/integration/test_resources_flow.py`; existing archive/garbage-collection tests that own unmanaged-location behavior.

**Interfaces:** Preserve `resolve_revision_path(session: Session, project_id: str, revision_id: str) -> Path` and `verify_revision(...) -> Verification`. Existing managed streaming keeps STREAM_METADATA_CHANGED. Registered missing sources keep PAYLOAD_UNAVAILABLE; changed registered content returns HTTP409 REGISTERED_PAYLOAD_CHANGED and requests a new import/revision.

- [ ] Add RED tests: register an unchanged file/tree and resolve successfully; mutate same-size bytes, remove a member or substitute a symlink and reject resolution; missing root path reports PAYLOAD_UNAVAILABLE. Reverification must return MISMATCH/MISSING without rebinding revision identity.
- [ ] Add a registration case above HASH_FULL_LIMIT using a reduced monkeypatched threshold and small fixture: require full streaming SHA within max_import_bytes and reject later byte changes. Preserve honest behavior for pre-existing METADATA_ONLY revisions: refuse execution until a fully verified reimport, not implicit acceptance.
- [ ] Add archive/GC assertions that original file and directory bytes still exist unchanged after archive and cleanup. Locate all `resolve_revision_path` callers first and verify plan/dispatch routes surface the 409 instead of launching work.
- [ ] Run targeted tests RED, then validate registered paths against authorized roots and original hashes in the shared resolver, using existing streaming hash/tree helpers; map permission failures into controlled unavailable errors. Never update the stored hash to match changed bytes.
- [ ] Run targeted tests GREEN. No resource-copy stage, data migration, hash-cache abstraction or background watcher.

### Task 3: Expose and explain the server-path flow in Assets

**Files:** `apps/web/src/screens/Resources.tsx`, `apps/web/e2e/server-path-assets.spec.ts`, `README.md`; adjust existing UI tests only for deliberate label changes.

**Interfaces:** Keep existing mode state and POST body `{mode:'register', source_path, kind_hint, name, tags}`. Preserve upload default and existing import accordion; expose register as “Server path · no copy” with an absolute server-path input and automatic type detection. Include fibre formats in the existing hint options without inventing an API kind named lasagna.

- [ ] Write browser tests for selecting the server path mode, entering a spaced absolute file/directory path and submitting. Assert exact mode=register/source_path, no upload requests, no copy requests, clear asynchronous job outcome and existing error display for rejected roots. Blank paths must disable submission.
- [ ] Test explanatory copy: path is on the Studio server, files remain at that location, originals must remain available, and archive does not delete them. Keep copy mode distinct; do not accidentally use a stale selected upload filename when naming a server import.
- [ ] Run `cd apps/web && npx playwright test e2e/server-path-assets.spec.ts` RED using existing fixture routing and Playwright server configuration; do not use production data or jobs.
- [ ] Update only the existing form/labels/hints and submit gating; preserve uploads and protected Lasagna URL CT-binding flow. Document import-root configuration and native versus Docker path visibility in README.
- [ ] Run new browser tests plus `e2e/reference-ui.spec.ts` and `e2e/lasagna-stream.spec.ts` GREEN. Run `make verify` and the full configured browser suite; report every failure/skip rather than describing partial checks as full acceptance.
- [ ] Review the complete diff for unmanaged deletion safety, source-change admission and descriptor reference boundaries. Verify no user runs/data were touched. Report implementation evidence and any remaining deployment step separately.

## Execution

Use an isolated Studio worktree at implementation time, following using-git-worktrees; do not move or reset the current protected-streaming CLI work. Recommended execution is native/inline: the backend already implements most registration machinery and these three tasks share its interfaces. No parallel agents needed. Plan review precedes implementation.
