# Imported components and Studio interfaces

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be interpreted as described in BCP 14, RFC 2119 and RFC 8174, when they appear in uppercase.

These contracts apply to the integrated distribution. The [review guide](../imports.md) maps original checklist identifiers and records differences between revisions.
Use the named check in its component environment. Record the revision, fixture, observed result and assertion or review evidence.
Acceptance examples describe probes. A simulated assignment cannot qualify a deployment.

## C-SRC-001 Preserve the import

**Scope** Repository maintainers preserve the reviewed cut for reproduction and auditing. The integrated checkout also contains recorded adaptations.

**Inputs** The [original lock](../../provenance/sources.lock.json) identifies source trees. The [active lock](../../provenance/active.lock.json) identifies later inputs. The [integrated manifest](../../provenance/import.json) records the selected files.

**Preconditions** Use Git objects for the selected revision. Use clean original checkouts for a separate origin comparison.

**Postconditions** The source audit reports its scope, counts and file map digest. The local snapshot check does not authenticate remote origins.

**Invariants** Original Git identities remain distinct from the integrated tree. The root MIT license covers the repository including `studio/`, while component and third-party notices retain their upstream terms.

**Failures** A mismatch invalidates the comparison. Investigate the selected revision and manifest before using the result.

**Effects** The default audit reads repository data and constructs temporary indexes. Map creation is a separate operation.

**Implementation** `tools/repo/sources.cpp`, `tools/repo/sources.sh`, `provenance/import.json`, `LICENSE`, `studio/LICENSE`, `components/core/LICENSE`, `engine/licenses/cli/LICENSE`, `studio/CONTRIBUTING.md`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SRC-001 | `docs/adr/0001-private-snapshots.md` | The maintainer MUST preserve the reviewed source identities. | Compare the original commit, tree and file map records against the source lock. Record any missing objects separately. | INSPECTION | `tools/repo/sources.cpp` |
| SRC-002 | `docs/adr/0001-private-snapshots.md` | The maintainer MUST preserve each imported file's identity (Git mode, exact bytes). | Compare each reviewed tree against its corresponding manifest. Distinguish recorded integration edits from unexplained differences. Require zero unexplained differences. | ANALYSIS | `tools/repo/sources.cpp` |
| SRC-003 | `docs/adr/0013-public-mit-release.md` | The distributor MUST preserve the root MIT license and every component and third-party notice. | Inspect the repository and distribution manifests against `LICENSE`, `studio/LICENSE`, `components/core/LICENSE`, `components/core/DATA.md`, `engine/licenses/cli/LICENSE`, `engine/licenses/cli/THIRD_PARTY.md`, and `studio/apps/web/public/fonts/OFL.txt`. | INSPECTION | `engine/licenses/cli/THIRD_PARTY.md` |
| SRC-004 | `docs/adr/0013-public-mit-release.md` | The distributor MUST exclude secrets, credentials, real CT data, model weights, and host-specific internal paths from public repository trees and packages. | Inspect public repository trees, documentation, and package contents against the exclusion list and internal-path checks. Reject exposed secrets, scan data, weights, or host-specific paths. | INSPECTION | `SECURITY.md` |
| SRC-005 | `AGENTS.md` | IF a file contains secrets, CT data, model weights or bulk results, THEN the contributor MUST NOT commit it. | Inspect additions and staged artifacts against the exclusion list. Record findings without reproducing sensitive data. | INSPECTION | `components/core/CONTRIBUTING.md` |

## C-SRC-004 Map Studio operations

**Scope** Studio accepts browser and MCP requests for the selected CLI contract. The [runbook](../../studio/docs/RUNBOOK.md#contract-drift) defines capture and client checks.

**Inputs** The parser snapshot supplies operations, argument types, choices and defaults. The [API schemas](../../studio/services/api/studio_api/schemas.py) define requests. The browser consumes generated [request types and routes](../../studio/apps/web/src/api/schema.ts). Response [view types](../../studio/apps/web/src/api/types.ts) are handwritten.

**Preconditions** Use one consistent set of contract, capability and inventory files. Select the matching service environment and an authorized project.

**Postconditions** Preflight reports validation issues or returns a plan with effective parameters. Compilation yields an argument vector. The server assigns paths.

**Invariants** A recipe, stage action or lifecycle action exposes each frozen operation. The API delegates science to separate services. The browser does not determine physical validity.

**Failures** Unexpected parameters or client output paths prevent dispatch. A failed client comparison requires review of API changes and regeneration in the designated environment.

**Effects** Preflight can persist a plan. The client check covers generated requests and routes only. Neither step demonstrates execution of the scientific workload.

**Implementation** `studio/packages/contracts/studio_contracts/introspect.py`, `studio/packages/adapters/studio_adapters/generic.py`, `studio/services/api/studio_api/services/plans.py`, `studio/tools/generate_client.py`, `studio/apps/web/src/api/client.ts`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SRC-017 | `studio/CONTRIBUTING.md` | The browser client MUST match the selected API schema. | Run `make client-check` against live OpenAPI. Require zero differences in generated request types and routes. | TEST | `studio/tests/contract/test_generated_client.py` |
| SRC-018 | `studio/docs/ARCHITECTURE.md` | The Studio adapters MUST expose a route for every frozen operation. | Compare the selected snapshot against recipe, stage and lifecycle mappings. Require zero missing operations. Record the selected snapshot identity. | TEST | `studio/tests/contract/test_cli_parity.py` |
| SRC-019 | `studio/docs/ARCHITECTURE.md` | IF a parameter is unknown or mistyped, THEN the adapter MUST reject it during preflight. | Send an unknown name and a value of the wrong type separately. Require a validation issue for each case. | TEST | `studio/tests/contract/test_adapters.py` |
| SRC-020 | `studio/docs/ARCHITECTURE.md` | The Studio API MUST NOT accept client overrides for server-owned output paths. | Submit `output`, `run` and `field_run` overrides to the plan endpoint. Require HTTP 422 with `SERVER_OWNED_PATH` in each response. | TEST | `studio/tests/adversarial/test_api_security.py` |
| SRC-021 | `studio/docs/ARCHITECTURE.md` | The Studio API MUST NOT import the scientific runtime. | Scan API imports against the forbidden module list. Require zero matches. The check covers static imports. | TEST | `studio/tests/unit/test_science_boundary.py` |

## C-SRC-005 Control access to Studio

**Scope** Studio serves authenticated HTTP clients through `/v1` and Streamable HTTP at `/mcp`. The [deployment policy](../../studio/SECURITY.md) limits development identity headers to local use.

**Inputs** The connection supplies identity. Membership determines viewer, operator and admin permissions. Worker tokens belong to the worker interface. The [MCP protocol](../../studio/docs/MCP.md) defines transport limits and response fields.

**Preconditions** Keep development on loopback. Remote or multi-user deployment requires OIDC, HTTPS, reviewed proxy configuration and qualified runtimes. Keep credentials outside URLs and logs.

**Postconditions** The same project permissions apply through either interface. MCP preserves the API result in structured content. Event reads return finite snapshots.

**Invariants** Authentication is independent of tool arguments. Private certificates require a trusted CA. Never use wildcard browser origins.

**Failures** HTTP failures retain their error details through MCP. After a transport or size error, inspect mutation state before retrying.

**Effects** Authorized tools can change project state. Uploads accept up to 1 MiB decoded per chunk. The response limit applies before MCP encoding. Use pagination or ranges.

**Implementation** `studio/services/api/studio_api/settings.py`, `studio/services/api/studio_api/auth.py`, `studio/services/api/studio_api/mcp_server.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SRC-022 | `studio/SECURITY.md` | The deployment operator MUST restrict quick-start access to loopback. | Inspect active listener addresses and published ports after local setup. Require no externally reachable quick-start endpoint. | INSPECTION | `studio/docs/RUNBOOK.md` |
| SRC-023 | `studio/SECURITY.md` | WHERE access is remote or supports multiple users, the deployment operator MUST require OIDC. | Inspect production configuration and exercise a request without a valid bearer identity. Require denied access. Record gateway and application results separately. | DEMONSTRATION | `studio/tests/integration/test_oidc_mcp.py` |
| SRC-024 | `studio/SECURITY.md` | WHERE access is remote or supports multiple users, the deployment operator MUST require HTTPS. | Review the proxy and external listeners. Require a verified TLS connection for API and MCP access. Record the deployment evidence without credentials. | INSPECTION | `studio/docs/RUNBOOK.md` |
| SRC-025 | `studio/docs/MCP.md` | The MCP server MUST exclude worker-only endpoints from its tool catalog. | Compare tool names with the user-facing operation set. Require no registration, assignment or heartbeat tool. | TEST | `studio/tests/integration/test_mcp.py` |
| SRC-026 | `studio/docs/MCP.md` | The MCP server MUST NOT accept caller identity from tool arguments. | Attempt an identity override through tool inputs. Require an error with no access under the substituted identity. | TEST | `studio/tests/integration/test_mcp.py` |
| SRC-027 | `studio/docs/MCP.md` | The MCP server MUST enforce the API's project permissions. | Attempt a prohibited mutation as a viewer. Require `isError` and HTTP status 403 in structured content. | TEST | `studio/tests/integration/test_mcp.py` |
| SRC-028 | `studio/docs/MCP.md` | The MCP server MUST limit the API response body to 4 MiB. | Request a 5 MiB file range. Require an error naming the 4 MiB limit. | TEST | `studio/tests/integration/test_mcp.py` |

## C-SRC-006 Dispatch and observe a Studio attempt

**Scope** An authorized operator creates a run. A worker claims a compiled attempt. The API interprets receipts through the operation adapter.

**Inputs** Supply a plan or recipe, project input revisions, parameters and an idempotency key for repeatable creation. The assignment binds the workspace and operation. Production requires a qualified image digest.

**Preconditions** Revalidate the plan and selected runtime. For [native prepared jobs](../../studio/docs/RUNBOOK.md#native-image-capture), select the locked native profile and register the recipe's declared inputs.

**Postconditions** A queued run has a durable identity. The worker executes CLI arguments in the selected image. Completion records execution, numerical and publication state separately.

**Invariants** The worker uses an argument vector. The [module rules](../../studio/docs/RUNBOOK.md#contract-drift) cover patch continuation and TIFXYZ builds. Only assigned modules can run. A generic run receipt cannot complete a dedicated module job. Physical review remains independent.

**Failures** Observed in the [lifecycle test](../../studio/tests/integration/test_run_lifecycle.py), reuse of a key with a different name returns HTTP 409. A missing image prevents launch. Unknown or inconsistent evidence cannot establish successful publication. An incomplete native prepared run can pause for a larger absolute iteration budget.

**Effects** Run creation reserves storage. Attempts can write logs, checkpoints and artifacts. Resume retains the original native partition and input identities. Simulated tests do not exercise the real image.

**Implementation** `studio/services/api/studio_api/routers/execution.py`, `studio/services/api/studio_api/services/runs.py`, `studio/services/worker/studio_worker/launcher.py`, `studio/services/api/studio_api/services/worker_service.py`, `studio/packages/adapters/studio_adapters/module_receipts.py`, `studio/packages/adapters/studio_adapters/native.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SRC-029 | `studio/docs/ARCHITECTURE.md` | WHEN an identical keyed creation request repeats, the API MUST return the existing run. | Send the same project request twice with one key. Require the same run ID in both accepted responses. | TEST | `studio/tests/integration/test_run_lifecycle.py` |
| SRC-030 | `studio/docs/ARCHITECTURE.md` | The worker MUST NOT execute assigned CLI jobs directly on the host. | Remove the image setting in a launcher fixture. Require refusal before process creation. Check container construction for accepted operations. | TEST | `studio/tests/unit/test_launcher_container.py` |
| SRC-031 | `studio/docs/ARCHITECTURE.md` | The worker MUST NOT interpret CLI arguments as shell commands. | Compile a value containing shell syntax. Check that it remains an argument through launch without shell evaluation. | ANALYSIS | `studio/tests/contract/test_adapters.py` |
| SRC-032 | `studio/docs/RUNBOOK.md` | The worker MUST restrict each dedicated module to its assigned operation. | Assign the accelerator module to the patch operation. Require launcher refusal for the mismatched assignment. | TEST | `studio/tests/unit/test_launcher_container.py` |
| SRC-033 | `studio/docs/RUNBOOK.md` | The module adapter MUST NOT accept a generic `RUN.json` as proof of completion. | Present only the generic receipt to each dedicated module observer. Require no completed module publication. | TEST | `studio/tests/integration/test_module_receipts.py` |
| SRC-034 | `studio/docs/RUNBOOK.md` | WHERE Studio launches a native prepared job, the worker MUST disable container networking. | Inspect the simulated locked assignment. Require the generated Docker network argument to equal `none`. | TEST | `studio/tests/integration/test_native_prepared.py` |
| SRC-035 | `studio/docs/RUNBOOK.md` | The native prepared adapter MUST withhold publication until the complete generation passes receipt validation. | Compare simulated paused, complete and damaged receipts. Require matching generation, residual, field and mask evidence before publication. | TEST | `studio/tests/integration/test_native_prepared.py` |
