# Compatible prepared-stage reuse Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reuse verified complete imported preparation/fibre stages in a new MCP field attempt.

**Architecture:** Explicit donor selection creates a fresh run with copied, validated
upstream products and preserved producer provenance. Studio resolves a same-project
run ID to a pinned server-owned donor receipt; CLI admission skips both upstream
stages and invokes the normal field workflow. Existing resume identity checks remain.

**Tech Stack:** Python, SQLite, pytest, Studio API/MCP, existing frozen argparse contract.

**Spec:** `docs/superpowers/specs/2026-11-12-prepared-stage-reuse-design.md`

## Global Constraints

- Scientific execution/control/results through Studio MCP/API only.
- Exact GPU `GPU-838d3361-1ab1-68b0-7043-6fb0ef3afb7b`; no CPU fallback.
- Preserve donor files, receipts, imported resources, explicit-only resource reverification and fast4 authority.
- First scope: complete unbounded external-Lasagna/external-AFV preparation/fibres.
- New output; `until=field`; trial02 donor `343d774b-d064-46df-8970-0f1fb4f13408`.
- Leave all changes uncommitted/unpushed and preserve existing unrelated work.

## Review Focus

- Source resumed/retried between plan and execution: pinned digest plus source lock must reject stale selection.
- Validation helpers open SQLite writable: validate only the private copy; original file hashes must remain equal.
- Symlink/export-path escape or live journal: fail admission before following/copying unsafe files.
- Admission interrupted mid-copy: no recorded complete stages, no implicit import fallback or unsafe resume.
- Inherited durations and failed downstream artifacts: report reuse distinctly and start field with no donor field state.

## File map

CLI root: `/Users/user/Software.nosync/Factory/winding-field-cli`.

- Add `src/winding_field/reuse.py`: donor admission, compatible settings, safe copying, provenance.
- Modify `src/winding_field/workflow.py`: integrate admission before normal stages; reject incomplete reuse on resume.
- Modify `src/winding_field/cli.py`: two reuse flags and normalization; honor fresh-run stopping goal.
- Add `tests/test_stage_reuse.py`; extend CLI parser tests using the repository's existing fixtures.
- Studio `services/api/studio_api/services/plans.py`: same-project donor resolution and metadata pinning.
- Studio `services/api/studio_api/services/runs.py`: revalidate donor selection at run creation.
- Studio `services/api/studio_api/services/monitoring.py`: distinguish reused stage records.
- Frozen contract artifacts and `tests/contract/test_contract_snapshot.py`: recapture real parser and update expected digest.
- Add `tests/integration/test_stage_reuse.py`; extend `tests/integration/test_monitoring.py` and adapter tests.
- `apps/web/src/components/RunMonitor.tsx`: display the existing stage mode as Reused when applicable.
- README: one MCP reuse example and supported producer scope.

### Task 1: CLI reuse admission and execution

**Interfaces:** `reuse_stages(source: Path, root: Path, config: dict, volume,
expected_sha: str, stop=None) -> dict` returns validated stage records and donor
provenance. `validate_reuse_request(source: Path, config: dict, expected_sha: str)
-> dict` performs bounded donor metadata/config checks for `plan` and `run`.

- [x] Add `test_field_retry_reuses_complete_stages`: real tiny AFV/Lasagna fixtures;
  fail if prepare, trace or export execute; assert field sees the same tile/fibre
  hashes, field-only goal, new implementation identity and original producer hash.
- [x] Add parametrized rejection tests for incomplete prepare/fibres, mismatched ROI,
  field geometry, inputs/preparation config, changed receipt/tile/fibre/export,
  missing ledger, unknown schema, unsupported bounded producer and donor RUN drift.
- [x] Add lock, symlink/path escape, journal, overlapping destination and interrupted
  transfer tests; assert donor bytes unchanged, no field invoked, and incomplete
  reuse cannot be resumed as a normal partially prepared run.
- [x] Run `python -m pytest tests/test_stage_reuse.py -q` in the CLI test environment;
  confirm failures identify missing reuse functionality.
- [x] Implement the two interfaces and workflow integration. Allow only the exact
  config exceptions in the spec, copy finite known product roots, validate on the
  destination, publish provenance and stage records only after complete admission.
- [x] Add parser flags `--reuse-from` / `--reuse-from-sha256`; require both together,
  validate SHA256 syntax and reject reuse with same-output resume. CLI `plan` checks
  metadata without starting conversion or claiming content admission succeeded.
- [x] Run reuse tests plus existing AFV import, Lasagna input, exports and workflow
  tests; run Ruff on changed files and `git diff --check`.

### Task 2: Studio plan binding and visible reuse

**Interfaces:** `resolve_reuse_source(session, project_id: str, run_id: str) -> dict`
in `plans.py` returns donor run/attempt IDs, managed output and RUN SHA256. Client
parameter `reuse_run_id` is translated to CLI `reuse_from` / `reuse_from_sha256`
before adapter validation, and retained in the plan's provenance metadata.

- [x] Add integration tests for same-project terminal donor resolution, retry output
  selection and frozen digest; reject active/missing/cross-project donors, arbitrary
  reuse paths through parameters or input_revisions and stale donor at run creation.
- [x] Add monitoring assertions: reused prepare/fibres report `mode=reused`, inherited
  progress and zero new calculation seconds; source durations stay in provenance;
  field remains calculated. No payload rehash in plan/monitor paths.
- [x] Run `.venv/bin/python -m pytest tests/integration/test_stage_reuse.py tests/integration/test_monitoring.py -q`;
  verify the new cases fail for the missing behavior.
- [x] Implement metadata-only resolver, server-owned parameter protection and run
  creation recheck. Use the donor's latest compiled output, not an assumed first
  attempt directory. Runtime CLI still takes the lock and checks the pinned digest.
- [x] Recapture the actual CLI parser using existing contract freeze tooling; update
  generated contract/inventory/help artifacts and pinned digest tests together.
- [x] Implement monitoring and the Reused label in RunMonitor; document one MCP
  example using `parameters.reuse_run_id` with unchanged scientific parameters.
- [x] Run Studio adapter/contract and affected integration tests, backend suite,
  existing frontend typecheck and `git diff --check`. Record actual results.

### Task 3: Guarded deployment and bounded MCP field attempt

**Interfaces:** New READY plan/run via existing Studio MCP, unchanged resource revisions
and scientific settings, plus `reuse_run_id=343d774b-d064-46df-8970-0f1fb4f13408`.

- [x] Review the complete diff against the spec, especially trust boundaries and
  provenance. Confirm no existing local changes were removed or overwritten.
- [x] Use MCP to confirm idle execution state. Verify host fast4 mounts and deployed
  baseline hashes, source donor inventory availability, boundary-fix hash and exact
  CUDA environment. Preserve rollback copies and a deployment manifest.
- [x] Deploy only reviewed changed CLI/Studio files and frozen contract; restart
  affected services with verified PID/start guards and unchanged runtime settings.
- [x] Create the bounded plan through MCP; require READY and verify exact GPU env,
  --until field, donor path/digest and all unchanged scientific settings in argv.
- [x] Create one run with a stable idempotency key; observe through a bounded MCP
  watcher and target-process GPU observer. No direct CLI scientific launch.
- [x] Record terminal receipt/outcome, reuse timing and target GPU evidence. Verify
  donor receipt/product hashes unchanged; report any failure without automatic
  conversion fallback, fabricated field success or scientific qualification.

## Self-review

Spec coverage maps to Tasks 1–3. All five review-focus cases have explicit tests.
Global resume compatibility is preserved; producer identity is inherited, not
rewritten. Deployment and MCP success remain separate acceptance gates. No commits
or unrelated algorithm/performance changes are included.

## Recorded outcome

Trial04 `04dad76d-bff7-42e4-88d9-9e013739a7e8` exercised the deployed feature
through MCP. Reuse admission took25.3556s, retained32 preparation tiles and24
curves, and preserved both original receipts/producer identity. The target process
was observed on the exact requested GPU. The bounded field attempt FAILED at its
first conditional block with `conditional block did not converge` under maxiter50;
no FIELD.json or converged field is claimed. All245 donor file hashes/inventory are
unchanged. See the execution ledger and saved MCP/GPU observations for evidence.
