# Custom-input coverage implementation plan

> **For agentic workers:** Use executing-plans inline. Track progress with the checkboxes below.

**Goal:** Automatically constrain Simple ROI selection to declared custom-input coverage and enforce the same limits on the server.

**Architecture:** One server coverage service resolves trusted resource revisions and the native CT frame, intersects declared box unions and exposes a read-only query. Planning recomputes coverage; the browser never supplies authoritative geometry. Simple selects one covered box at a time rather than drawing across gaps.

**Tech Stack:** Existing FastAPI, SQLAlchemy, NumPy, React and Playwright; no new dependencies.

**Spec:** Approved proposal in this conversation, made concrete by Global Constraints below.

## Global Constraints
- Native level-0, half-open ZYX bounds; preserve Demo and CT-only workflows.
- Lasagna v2 crops are XYZ-width-height-depth boxes; require explicit selected-source binding, not shape equality alone.
- AFV coverage must be declared in its bounded embedded header, separately from sparse point bounds. Missing declarations block custom-input planning with an actionable explanation.
- Require compatible source, shape, origin and spacing. Reject ROI-local Lasagna grids the current CLI cannot consume, rather than advertising unsupported execution.
- Intersect all declared box unions and CT bounds; never fill holes with an outer bounding box. Bound metadata and region complexity.
- Existing-field extraction stays intrinsic to the whole array, reports its dimensions, and does not claim CT alignment or silently accept ROI cropping.
- Full scroll with partial custom coverage becomes an explicit covered-region run in Simple; direct server requests outside coverage are rejected, not silently changed.
- Preserve private/authenticated deployment, saved defaults and untracked `tmp/` artifacts. No all-levels changes.

## Review Focus
- Late query responses after switching CT/project/custom input must not enable stale planning.
- Non-finite, Boolean, fractional or oversized metadata must fail closed.
- Empty/disconnected overlaps cannot become a full-scroll run.
- NPY placeholder geometry is not evidence of physical alignment.
- Client-side ROI restrictions must not be the execution security boundary.

### Task 1: Server coverage and execution boundary
**Files:** create `services/api/studio_api/services/coverage.py`, `tests/integration/test_coverage.py`; modify `services/api/studio_api/{schemas.py,routers/execution.py,services/plans.py}`; share the public scan catalog between Python and TypeScript.
**Interface:** `input_coverage(session, project_id, parameters, input_revisions) -> dict` returns `status`, `regions`, `inputs`, `errors`, optional `shape_zyx`. Regions are `[z0,z1,y0,y1,x0,x1]`. Query: `POST /projects/{project_id}/input-coverage` with parameters and revision IDs. Planning invokes the same function and validates ROI containment before compiling.
- [x] Write integration tests for partial/disjoint Lasagna, AFV unknown/declared coverage, source mismatch, empty overlap, malformed metadata, intrinsic field bounds, server bypass and project access.
- [x] Run `.venv/bin/python -m pytest tests/integration/test_coverage.py -q`; observed missing endpoint and unenforced ROI failures.
- [x] Implement bounded metadata/frame resolution, intersection and server enforcement; regenerate the API client.
- [x] Run coverage tests and complete backend suite; PASS before review, then 29 coverage tests PASS after review fixes.

### Task 2: Simple UI restrictions
**Files:** modify `apps/web/src/{api/types.ts,screens/Simple.tsx,screens/RoiPicker.tsx}`; create `apps/web/e2e/coverage.spec.ts`.
**Interface:** consume Task 1's coverage response; RoiPicker accepts one optional six-number `limits` box. All numeric commits, drawings and presets stay inside it.
- [x] Add browser regressions for automatic clipping, presets/numeric bounds, disconnected-region selection, unknown coverage blocking, field dimensions and Demo switching.
- [x] Run new browser tests; observed missing coverage UI failures.
- [x] Query coverage only for selected custom inputs; show limiting inputs/status, select covered region, auto-clip ROI, include bounded ROI for Full scroll; disable preflight until current coverage resolves.
- [x] Run typecheck, lint, build, backend, contract/client checks and complete browser suite; PASS: 168 backend tests, 24 browser tests, lint/types/build/contract/client checks.

### Task 3: Review and deployment
- [x] Review the connected code and tests, fix important findings with regression tests.
- [x] Deploy only the verified Studio changes through the existing private route; verified authenticated loading, unknown-coverage handling and unauthenticated HTTP 401. No production-sized computation launched.

## Execution ledger
- Ruling: Continue on existing `feat/studio-defaults-assets` branch — this extends the already approved in-progress Studio work; do not move or discard prior smoke artifacts.
- Ruling: Missing acquisition coverage blocks custom-input runs — warning-only execution would imply an unverified ROI is safe; existing unannotated AFVs need an acquisition declaration before this automatic restriction can be guaranteed.
- Ruling: No field cropping or ROI-local Lasagna conversion — neither is supported by the current execution path; report the limitation rather than adding an unrelated reconstruction pipeline.
- Independent review: `ses_e3e8cec52ffexcGxP28H0QcGni`, five Important findings and one numeric-overflow finding. All addressed in one fix pass; no deferred findings.
- Final: fixed CLI identity incompatibility — fixtures now bind real `Volume.identity`, and an accepted manifest opens in the actual `LasagnaInput` reader. CT metadata digest matches the native CLI contract.
- Final: fixed real mask-group bypass — `groups.mask` and `groups.validity` regressions observed RED→GREEN.
- Final: fixed AFV key/value byte-budget bypass — huge/UTF-8 metadata regressions observed RED→GREEN; SQLite also has a record-size limit before header materialization.
- Final: fixed Docker frontend layout — reproduced missing-catalog build using the old COPY layout, then built successfully with the preserved repository layout and catalog copy. Actual Docker execution unavailable (no local daemon; remote Docker socket permission denied); no privilege changes attempted.
- Final: fixed cached CT return leaving ROI blank — browser A→B→A regression observed RED→GREEN.
- Final: fixed numeric overflow HTTP 500 — endpoint regression observed RED→GREEN. Treated as a trust-boundary correctness issue rather than deferring it as polish.
- Private Mac tunnel was absent during verification; restored the previously approved loopback SSH forward, authenticated access remains mandatory (unauthenticated HTTP 401).

## Deployment evidence
- Deployed through `gpu-1-remoto` to `/mnt/bulk/vesuvius/winding-field-studio-20261109`; verified deployed baseline checksums before overwriting existing Python files. No active runs were present. Only API/scheduler/worker restarted; Caddy bindings/authentication and preview service were unchanged.
- Backup: `/mnt/bulk/vesuvius/winding-field-studio-20261109/backups/coverage-20261109T180821Z.tar.gz`. Old browser assets retained; new index published after uploading its assets.
- Live browser verified bundle `index-iiCX5XAd.js`, authenticated Simple loading, actual imported field region `8 × 9 × 10`, hidden CT ROI for that field, and switching back to Demo.
- Server API environment has no pytest installed; no test dependencies were added to production. Instead an assert-based TestClient check used the deployed service in an isolated temporary database and verified disjoint Lasagna crops, rejection of a gap-spanning ROI, and unknown-AFV blocking. Artifact directory: `/mnt/bulk/vesuvius/winding-field-studio-20261109/tmp/coverage-selfcheck-lh9zynup`.
- Actual Docker image execution and CUDA/full-scroll computation remain unverified. Docker COPY-layout build was separately checked RED→GREEN without privileged Docker access.
- Existing untracked `tmp/` artifacts preserved; no merge, push or branch cleanup performed.
