# Implementation status

This file separates what is tested from what is only implemented. Do not upgrade a
claim here without new evidence.

## Pinned inputs

The pinned CLI image, its frozen parser contract and the core revision it was built
with are recorded in `deploy/cli-image.env` and `cli-contract.snapshot.json`
(`cli.git`, `core`, `counts`). Change them only through the
[contract workflow](docs/RUNBOOK.md#contract-drift); `make contract-check`,
`make client-check` and `tests/contract/` fail on drift.

Generated and checked artifacts:

- `cli-contract.snapshot.json`: parser of every public operation
- `workflow-inventory.json`: reconciliation with the reference inventory
- `runtime-capabilities.json`: runtime probe of the pinned image
- `coverage-matrix.csv`: one row per operation and the Studio route that runs it

## Tested in this repository

| Capability | Evidence |
| --- | --- |
| Parser freeze, provenance and drift detection | `tests/contract/`, `make contract-check` |
| Every CLI operation reachable from UI, API and MCP | `tests/contract/test_cli_parity.py` |
| Generated API client and endpoint map | `make client-check`, `tests/contract/test_generated_client.py` |
| Projects, roles, resources, revisions, imports, uploads, server-path assets | `tests/integration/`, `tests/adversarial/` |
| Plans, idempotent runs, actions, stage actions, events, logs, artifacts, run bundles | `tests/integration/test_run_lifecycle.py`, `test_cli_stages.py` |
| Run monitoring: CLI stages, field sweeps, two-level Schwarz, memory tier, checkpoints, historical meshes | `tests/integration/test_monitoring.py`, `test_field_monitoring.py`, `test_mesh_monitoring.py` |
| Native C++ Mesh extractor, Mesh flattener (`POST /mesh-flatten`), engine product staging, Mesh viewer | `tests/integration/test_mesh_*.py` (incl. real C++ `sprezzatura` e2e), Playwright `mesh-*.spec.ts` |
| Worker launcher: CLI argv only, pinned image, mounts, limits | `tests/unit/test_launcher_container.py` |
| MCP catalog, identity, byte transfers, error shape | `tests/integration/test_mcp.py` |
| Structured API errors, path and identity refusals | `tests/adversarial/test_api_security.py` |
| Production settings refuse dev auth and weak tokens | `tests/unit/test_settings.py` |
| Backup and isolated restore verification | `tests/unit/test_backup.py`, `make backup`, `make restore-test` |
| Web UI | `npm run typecheck`, Playwright suites in `apps/web/e2e` |

Tests that need the CLI runtime (`vc_reader`, the native tools, CUDA) or Docker
fail in environments without them; they are not skipped.

## Implemented but unqualified

| Area | Why unqualified |
| --- | --- |
| OIDC bearer/JWKS authentication and admin-group mapping | no live identity provider in the test suite; dev header auth is exercised instead |
| PostgreSQL and Alembic against PostgreSQL | the suite runs on SQLite |
| Numerical results of the CLI operations | Studio records the CLI's receipts; it does not validate the science |
| Project archive/restore admin jobs | implemented and wired; not exercised end to end |
| Remote imports | disabled by default; refusal is tested, a live allowlisted fetch is not |
| Destructive retention apply | preview and the admin guard are tested; no real deletion is performed |

## Out of scope

Physical sheet identity, writing or ink detection and other physical claims.
Receipts keep `physical_review` at `UNVALIDATED` and never promote a numerical
success into a physical one.

## Known risks

- Dev auth trusts the `X-Studio-User` header by design; never expose it to a
  network. Production settings refuse to start without OIDC and HTTPS.
- Studio trusts the pinned CLI's receipts. A receipt that lacks required keys is
  stored as unverified rather than interpreted.
- Payload backup hashing excludes the live SQLite/WAL/SHM files; the database
  snapshot inside the archive is the consistent copy. Back up payloads that a run
  is still writing with the stack idle.
