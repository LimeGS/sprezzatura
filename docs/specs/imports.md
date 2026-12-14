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

**Invariants** Original Git identities remain distinct from the integrated tree. The two MIT licenses apply within their respective components.

**Failures** A mismatch invalidates the comparison. Investigate the selected revision and manifest before using the result.

**Effects** The default audit reads repository data and constructs temporary indexes. Map creation is a separate operation.

**Implementation** `tools/sources.py`, `provenance/import.json`, `components/core/LICENSE`, `components/cli/LICENSE`, `studio/CONTRIBUTING.md`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SRC-001 | `docs/migration/decisions/0001-private-snapshots.md` | The maintainer MUST preserve the reviewed source identities. | Compare the original commit, tree and file map records against the source lock. Record any missing objects separately. | INSPECTION | `tools/sources.py` |
| SRC-002 | `docs/migration/decisions/0001-private-snapshots.md` | The maintainer MUST preserve the imported file modes and bytes. | Compare each reviewed tree against its corresponding manifest. Distinguish recorded integration edits from unexplained differences. Require zero unexplained differences. | ANALYSIS | `tools/sources.py` |
| SRC-003 | `docs/migration/decisions/0001-private-snapshots.md` | The distributor MUST preserve each component's license scope. | Inspect the distribution manifest against the two MIT notices and CLI third-party terms. Reject a blanket license covering Studio. | INSPECTION | `components/cli/THIRD_PARTY.md` |
| SRC-004 | `docs/migration/decisions/0001-private-snapshots.md` | The distributor MUST keep Studio private. | Inspect public package contents and access settings. Reject public exposure of Studio sources or assets. | INSPECTION | `studio/CONTRIBUTING.md` |
| SRC-005 | `AGENTS.md` | The contributor MUST NOT commit secrets, CT data, model weights or bulk results. | Inspect additions and staged artifacts against the exclusion list. Record findings without reproducing sensitive data. | INSPECTION | `components/core/CONTRIBUTING.md` |

## C-SRC-002 Exchange numerical results with Core

**Scope** The integrated scientific CLI consumes the [public Core interfaces](../migration/core-boundary.md). Core owns numerical state. The CLI owns workflow state.

**Inputs** Use paired wheels and preserve their hashes. The [method](../../components/core/docs/METHOD.md) defines evidence and limitations. The [formats](../../components/cli/docs/FORMATS.md) define geometry, masks and product receipts.

**Preconditions** Use the matching implementation, immutable inputs and the original partition for checkpoint comparisons. Use disposable copies of synthetic checkpoints.

**Postconditions** A successful resume continues the compatible computation. A completed workflow retains its output identity.

**Invariants** Core R3 and R4 govern numerical comparisons. CLI R2 and R6 govern workflow compatibility and execution settings. Numerical agreement alone gives no physical acceptance.

**Failures** Checkpoint refusal leaves the original available for recovery. Restore the compatible pair before retrying. A missing baseline leaves the comparison unverified.

**Effects** A successful resume can write checkpoints and receipts. Verifiers compare synthetic runs and write separate evidence.

**Implementation** `components/core/src/block_solver.py`, `components/core/src/field_store.py`, `components/cli/src/winding_field/workflow.py`, `components/cli/src/winding_field/execution.py`, `components/cli/src/winding_field/field_workflow.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SRC-006 | `docs/migration/core-boundary.md` | The integrated CLI MUST use the public Core names for the migrated imports. | Scan CLI source, examples, tests and tools. Require zero private accesses to the mapped interfaces. Include the alias and nesting controls. | TEST | `tests/core_boundary_test.py` |
| SRC-007 | `components/core/REVIEW.md` | WHEN Core resumes a compatible checkpoint, the solver MUST reproduce the uninterrupted result. | Core R3. Select a successful resume. Compare synthetic chunk hashes and completed sweep history with the uninterrupted control. Require exact equality in the cross-version evidence. | TEST | `components/core/tools/verify.py` |
| SRC-008 | `components/core/REVIEW.md` | IF Core refuses a checkpoint, THEN the solver MUST leave that checkpoint unchanged. | Core R3. The automated refusal probe compares only CHECKPOINT.json. Independently compare all remaining checkpoint files before and after refusal. | ANALYSIS | `components/core/tools/verify.py` |
| SRC-009 | `components/core/REVIEW.md` | WHEN cache, reader or prefetch settings change, the solver MUST preserve numerical output. | Core R4. Compare `block.case` with `block.case.perf` in the golden probe. Require identical hashes. | TEST | `components/core/tools/verify.py` |
| SRC-010 | `components/cli/REVIEW.md` | IF the CLI refuses a prior run, THEN the CLI MUST preserve that run. | CLI R2. Compare regular file contents before and after refusal. Independently inspect the captured diagnostic for an explanation without a traceback. | ANALYSIS | `components/cli/tools/verify.py` |
| SRC-011 | `components/cli/REVIEW.md` | WHEN execution settings change, the CLI MUST preserve scientific results. | CLI R6. Compare field bytes with the covered performance options enabled and disabled. Require exact equality and check option coverage. | TEST | `components/cli/tests/test_perf_equivalence.py` |

## C-SRC-003 Resolve scientific CLI settings

**Scope** The scientific CLI parses command settings for callers and workflow adapters. See [flag mappings](../../components/cli/docs/CLI-FLAGS.md) and the [prepared interface](../../components/cli/docs/PREPARED.md).

**Inputs** The selected command determines types, choices and defaults. `--cli-config` accepts JSON or YAML. A command with its own `--config` recipe retains that meaning.

**Preconditions** Select the command before applying defaults. Resolve file paths against the configuration directory and flag paths against the invocation directory.

**Postconditions** Effective settings distinguish omission, false, zero and supported automatic values. A flag list replaces the configured list in encounter order.

**Invariants** Scientific validators apply in both modes. Prepared builds default to Python in this CLI. The explicit native CPU path requires the matching SDK and executable.

**Failures** Invalid options fail validation before execution. The [prepared contract](../migration/decisions/0008-prepared-cpu.md) separates resumable progress from a publishable field.

**Effects** Parsing reads settings. Execution can write output-bound requests, checkpoints, masks and receipts. Keep the original inputs and workspace for resume.

**Implementation** `components/cli/src/winding_field/cli.py`, `components/cli/src/winding_field/cli_settings.py`, `components/cli/src/winding_field/field_workflow.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SRC-012 | `components/cli/docs/CLI-FLAGS.md` | The CLI MUST resolve settings in descending precedence of explicit flag, configuration and command default. | Supply conflicting values and then omit each higher priority input. Compare the resulting options, including false and zero, against the expected source. | TEST | `components/cli/tests/test_cli_settings.py` |
| SRC-013 | `components/cli/docs/CLI-FLAGS.md` | WHEN flags supply a list, the CLI MUST replace the configured list in flag order. | Supply a file list and repeated flags. Require the parsed list to equal the ordered flags alone. | TEST | `components/cli/tests/test_cli_settings.py` |
| SRC-014 | `components/cli/docs/CLI-FLAGS.md` | The CLI MUST resolve relative setting paths against the directory associated with their source. | Invoke from outside the configuration directory. Compare relative paths from the file and a flag against their respective bases. | TEST | `components/cli/tests/test_cli_settings.py` |
| SRC-015 | `components/cli/docs/CLI-FLAGS.md` | IF a configured value violates the argument schema, THEN the CLI MUST reject the configuration. | Supply invalid types, choices and conflicting sources. Require a parser error in each case. | TEST | `components/cli/tests/test_cli_settings.py` |
| SRC-016 | `components/cli/docs/PREPARED.md` | WHILE a native prepared generation lacks verified convergence, the CLI MUST withhold its field descriptor. | In the installed cross-frontend case, inspect the first unconverged receipt and the verified continuation. Require a field only in the latter. | TEST | `tests/native_prepared.py` |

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
| SRC-023 | `studio/SECURITY.md` | The deployment operator MUST require OIDC for remote or multi-user access. | Inspect production configuration and exercise a request without a valid bearer identity. Require denied access. Record gateway and application results separately. | DEMONSTRATION | `studio/tests/integration/test_oidc_mcp.py` |
| SRC-024 | `studio/SECURITY.md` | The deployment operator MUST require HTTPS for remote or multi-user access. | Review the proxy and external listeners. Require a verified TLS connection for API and MCP access. Record the deployment evidence without credentials. | INSPECTION | `studio/docs/RUNBOOK.md` |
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
