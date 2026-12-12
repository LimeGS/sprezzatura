# Studio README and Two-Path Installation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Provide a clear repository front page and two truthful, tested install paths: Docker Compose and Ubuntu quick installation that runs the CLI installer before Studio setup.

**Architecture:** Reuse the layered Docker image and host process launcher. Add one native installer, optional API serving of the built frontend, and installation-focused tests; keep CLI and Studio environments isolated. No production changes or scientific capability bypasses.

**Tech Stack:** Bash, existing uv/Python3.12/FastAPI, Node22/npm/Vite, pytest, Docker Compose/PostgreSQL and GitHub authenticated Git access.

**Spec:** `docs/superpowers/specs/2026-11-10-studio-onboarding-design.md`

## Global Constraints

- Native quick install targets Ubuntu24.04 x86_64 with Bash, curl, authenticated Git and Node22/npm; document sudo use for CLI-owned system prerequisites.
- Run the official CLI installer first in the sibling-checkout parent; abort on its failure. Never duplicate scientific dependency/backend setup or source that installer in the caller's shell.
- Studio and CLI use separate `.venv` directories; Docker preserves `/opt/studio`, `/opt/winding-field` and `/opt/lasagna`.
- Default listeners are127.0.0.1. No host/Docker fallback, token-in-command instructions, driver changes, user-run retries or production mutations.
- Never overwrite existing configuration, credentials, data, dirty repositories or incomplete environments. No automatic pulls/upgrades.
- Repository remains private and currently lacks a root LICENSE; do not claim anonymous access, unrestricted open-source licensing, a published Studio image or unrestricted CLI compatibility.
- Installation does not auto-start background services, run inference, download models or migrate a running database.
- No commits or pushes unless separately authorized for this increment.

## Review Focus

1. Caller directory and paths with spaces must not send the CLI bootstrap into the wrong checkout (Task2 installer test).
2. A built frontend must not swallow API404s or expose files through traversal/symlinks (Task1 HTTP tests).
3. Docker installed on a host must not switch a native user's start/stop commands to Compose (Task1 lifecycle test).
4. A failed or repeated installation must preserve secrets, dirty source, data and previous CLI identity (Task2 failure/rerun tests).
5. Private Git access, unpublished artifacts and blocked scientific capabilities must not be disguised as an anonymous one-command production install (Tasks3–4 documentation/acceptance checks).

## File map

| File | Responsibility |
| --- | --- |
| `tools/install.sh` (new) | CLI-first native installer and safe generated runtime configuration |
| `tools/local_stack.sh` | Existing owned host services, generated config loading and correct UI URL |
| `services/api/studio_api/settings.py` | Optional `web_root: Path | None` setting |
| `services/api/studio_api/web.py` (new) | Secure built-SPA file/fallback handling, no scientific code |
| `services/api/studio_api/main.py` | Register optional web serving after API routes |
| `.gitignore`, `.dockerignore` | Exclude generated `.studio-runtime.sh` |
| `docker-compose.yml`, `.env.example` | Localhost publishing defaults and current supported configuration |
| `README.md`, `docs/RUNBOOK.md` | Consistent user installation/lifecycle documentation |
| `CONTRIBUTING.md`, `SECURITY.md` (new) | Real contribution/private-reporting guidance, no invented policy contacts |
| `tests/unit/test_install_script.py` (new) | Installer subprocess/failure/environment tests |
| `tests/unit/test_local_stack.py` (new) | Native lifecycle/config routing tests |
| `tests/integration/test_web.py` (new) | Real HTTP frontend boundary tests |
| `tests/unit/test_docker_deployment.py` | Docker configuration invariants |

## Task1: Make the native host path serve the full application

**Consumes:** existing `tools/local_stack.sh`, installed Studio entrypoints, frontend `apps/web/dist`.
**Produces:** `STUDIO_WEB_ROOT` serving and explicit native lifecycle usable by Task2; unset setting preserves backend-only development behavior.

- [ ] Add HTTP tests `test_web_root_and_deep_links`, `test_unknown_api_is_not_html`, `test_missing_asset_is_404`, `test_web_rejects_traversal_and_external_symlinks`, `test_missing_configured_web_root_fails`, and `test_unset_web_root_preserves_api_only`. Assert200 HTML at `/` and a real client route, real asset bytes, JSON404 for unknown `/v1/*`,404 for missing assets, no outside bytes for encoded traversal/symlinks and clear configuration error for missing configured build.
- [ ] Add native launcher subprocess tests for generated-config loading, externally configured data/database paths, startup/stop/status/log behavior and a fake available Docker executable that is never invoked. Assert owned service process groups terminate without touching an unrelated sentinel process.
- [ ] Run `.venv/bin/python -m pytest tests/integration/test_web.py tests/unit/test_local_stack.py -q`; expect new assertions to fail before implementation, not import/fixture errors.
- [ ] Add `Settings.web_root: Path | None = None`; implement `mount_web(app: FastAPI, root: Path) -> None` in `services/api/studio_api/web.py` using existing FastAPI/Starlette file handling with strict resolved-path containment. Register after API routes only when configured. Preserve unknown API and missing asset errors; do not globally catch API exceptions for SPA fallback.
- [ ] Extend `tools/local_stack.sh` to load optional trusted generated `.studio-runtime.sh`, honor configured data/database paths, retain backend-only defaults without it, print the UI URL when available, and start/stop only its owned processes. Do not call `dev_up.sh`, `dev_down.sh` or Docker for native lifecycle.
- [ ] Repeat targeted tests; expect all pass. Run `.venv/bin/python -m pytest -q`; expect entire backend suite green. Record exact command/result, no hardcoded test-count claim in README.

## Task2: Add the CLI-first Ubuntu quick installer

**Consumes:** Task1 host UI/lifecycle contract; official CLI `https://raw.githubusercontent.com/LimeGS/winding-field-cli/main/tools/install.sh`, sibling CLI `.venv/bin/python` and `.venv/bin/uv` produced by that script.
**Produces:** executable `tools/install.sh` and preserved generated `.studio-runtime.sh` for the existing launcher. Bootstrap command is the authenticated clone-and-run block in the spec.

- [ ] Add subprocess tests named `test_cli_installer_precedes_studio_setup`, `test_download_failure_never_executes_partial_script`, `test_cli_failure_preserves_exit_status`, `test_npm_failure_never_reports_success`, `test_install_resolves_parent_independent_of_cwd`, `test_paths_with_spaces`, `test_rerun_preserves_dirty_source_config_and_data`, `test_unrelated_checkout_and_incomplete_venv_are_rejected`, `test_runtime_config_is_private_and_secrets_are_not_logged`, `test_unsupported_host_and_missing_node_are_actionable`. Use PATH stubs for package/network commands and actual filesystem/shell execution; logs must show command order and separate interpreters, not merely mock call counts. Include truncation/interruption and rerun after a failed first install.
- [ ] Run `.venv/bin/python -m pytest tests/unit/test_install_script.py -q`; expect meaningful RED against missing installer behavior.
- [ ] Implement script entry `main "$@"` with strict error handling in its own Bash process. Resolve root from script location, validate platform/dependencies/destinations, download to an owned temporary file, invoke upstream Bash installer with parent cwd and propagate errors. Do not modify the CLI repo or reimplement its apt/uv/backend logic.
- [ ] After CLI success, create/reuse only Studio `.venv`, install Studio non-editably via CLI-provided uv, build frontend with `npm ci`/`npm run build`, and create missing mode0600 `.studio-runtime.sh` with Bash-safe quoted paths and generated secrets. Explicitly set `STUDIO_CONTRACT_PATH` to the checkout's frozen snapshot and `STUDIO_WEB_ROOT` to its built `apps/web/dist`; test contract loading from an installed package outside repository cwd. Use conditional creation without truncating an existing config. Exclude it from Git and Docker context.
- [ ] Print installation-only checks, capability limitations and explicit native start/browser/stop/status/log instructions. No automatic service start/migration, demo run, model download, update or shell activation. Keep partial-success messages distinct from overall success.
- [ ] Repeat installer tests; expect GREEN. Run `bash -n tools/install.sh tools/local_stack.sh` and `make verify`; expect exit0. Check existing test fixtures and developer launcher behavior remain valid.

## Task3: Align Docker onboarding and rewrite the user-facing documentation

**Consumes:** existing layered CLI base plus Tasks1–2 commands and verified behavior.
**Produces:** two complete README workflows, consistent examples/runbook, loopback-safe Compose defaults and real contribution/security guidance.

- [ ] Extend `test_docker_deployment.py` with loopback publication/defaults and generated-runtime-file exclusion assertions. Run `.venv/bin/python -m pytest tests/unit/test_docker_deployment.py -q`; expect RED for currently unrestricted ports and missing exclusions.
- [ ] Bind web/API published ports to127.0.0.1 by default, with explicit documented bind overrides if needed. Keep internal service hosts, healthchecks, auth, volumes and role paths unchanged. Replace obsolete `WINDING_FIELD_CLI_SPEC` comments/examples with `WINDING_FIELD_CLI_IMAGE` and pinned-digest guidance. Never auto-enable GPU or advertise the current CLI base as supporting blocked recipes.
- [ ] Rewrite `README.md` in the exact information order from the spec. Show actual prerequisites, both authenticated installation blocks, start/open/verify/stop commands, persistent storage, safe demo, current blockers and links. Remove local Factory paths, editable core installs, stale test/inventory counts and generated digests from the quick-start narrative.
- [ ] Update `docs/RUNBOOK.md` and `.env.example` to match the two explicit lifecycle paths. Distinguish native SQLite from Docker PostgreSQL, local development from production OIDC/TLS, and `down` from destructive volume deletion. Explain native reruns do not upgrade, manual update/backup responsibilities, log locations, permission and private-repository failures.
- [ ] Add concise `CONTRIBUTING.md` covering existing verification commands and contract-change expectations. Inspect actual GitHub private vulnerability-reporting availability before writing `SECURITY.md`; use only a verified facility, otherwise state reporting setup is pending and do not invent an address. Clearly state the absent root license and private access; preserve dependency licenses and do not add a license grant.
- [ ] Run targeted Docker tests, `docker compose config` (no secret-bearing output) and `make verify`; expect exit0. Manually verify README links/anchors and every displayed command against checked-in scripts. Do not publish badges for nonexistent CI workflows or releases.

## Task4: Qualify the real documented workflows and finalize

**Consumes:** both installation paths and documentation from Tasks1–3.
**Produces:** evidence-backed onboarding, an explicit unresolved-blocker list and a whole-increment review.

- [ ] On a fresh isolated Ubuntu24.04 x86_64 environment with Node22/npm and authorized Git credentials, run the exact native bootstrap. Verify CLI installer executes first, scientific environments remain separate, configured absolute CLI paths are used and CLI installed version/commit is recorded. Do not use an existing production data directory or put credentials in saved commands/logs.
- [ ] Start via the documented native command, verify root/deep-link/assets/API health, worker registration and a tiny offline demo; stop via the documented command and confirm no owned services/scientific children survive. Rerun installer and confirm credentials/data/dirty edits preserved. Do not run inference or claim GPU correctness.
- [ ] Build/start an isolated full Compose project with unique project name, ports and disposable volumes. Verify frontend/PostgreSQL/API/scheduler/preview/worker and tiny offline demo, inherited CLI/native fingerprints and stop/cancel cleanup. Stop only that named test project. Never prune or remove shared volumes.
- [ ] Record the current compatibility blockers as expected qualification failures where applicable; fix real installer/documentation bugs without weakening scientific guards. An unsupported CLI release must not produce an unrestricted ready claim. If compatible CLI publication or a fresh qualification environment is unavailable, leave this acceptance task explicitly blocked rather than reporting the plan complete.
- [ ] Run `make verify` and browser smoke on both install paths. Preserve useful logs, platform versions and package identities outside Git-tracked runtime data. Expect all implementation tests green; list external scientific qualification gaps separately.
- [ ] Request one fresh whole-increment review against the spec and Review Focus. Fix Critical/Important findings with RED→GREEN tests; record deferred minors. No implementation-per-task subagents required.
- [ ] Report files changed, exact verified commands, private-access/license limitations and remaining CLI/GPU blockers. Ask for commit/push authorization if not already supplied for this increment; do not change production.

## Planning self-review

Spec coverage: README structure/links and truthful licensing/access → Task3; full host UI/lifecycle/security boundaries → Task1; CLI-first order/failure/idempotency/isolation → Task2; fresh real installation and runtime/demo acceptance → Task4. Task2 consumes only the launcher/config interface established by Task1; Task3 documents those outputs; Task4 validates both paths. All five Review Focus cases have named tests or explicit acceptance checks. No numerical-core edits, invented release artifacts, new supervisor or automated upgrade path are planned.

## Implementation status

- [x] Tasks1–3 implemented on `feat/studio-onboarding`, uncommitted: host UI/lifecycle, CLI-first installer, localhost Docker configuration and rewritten documentation.
- [x] Regression tests observed RED→GREEN; `make verify`, separate Bash syntax checks and local documentation-link checks pass.
- [x] One independent source review completed; relative-path, interrupted-config and backend method-dispatch findings fixed with regression tests. No second review required.
- [x] Native launcher in an isolated Ubuntu runtime passed the real offline demo and all12 live smoke checks, then stopped its four owned services. Local Playwright UI navigation passed.
- [x] Final rebuilt isolated Compose/PostgreSQL/frontend/control-plane stack passed the offline demo and12 live smoke checks after review corrections; inherited native/Lasagna/CPU runtime verification also passed. QA services were shut down.
- [ ] Fresh authenticated clone-and-install on a clean Ubuntu host: uncommitted installer is not yet available at the documented GitHub bootstrap URL; no installation into production to satisfy this gate.
- [ ] Docker browser qualification through the current SSH connection: remote readiness succeeds, but forwarded channels are administratively prohibited. Do not bypass the host forwarding policy.
- [ ] Full scientific/GPU deployment qualification: current published CLI compatibility/driver blockers remain; do not weaken admission or change drivers.

These external acceptance limits are not missing installer code and are not reported as passing. The user's subsequent request authorizes committing, pushing and opening a PR targeting `main`; it does not authorize a production cutover or bypass these acceptance gates.
