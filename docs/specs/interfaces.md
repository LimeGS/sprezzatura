# Native interfaces and recovery

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be interpreted as described in BCP 14, RFC 2119 and RFC 8174, when they appear in uppercase.

The tables identify approved obligations. The contract fields describe the operating context. OBSERVED details describe implementation behavior outside the approved requirements. A valid receipt gives no physical qualification.

## C-CLI-001 Prepared problem input

**Scope** The prepared CLI reads assembled CPU FP64 problems for `sprezzatura-native` and `sprezzatura wfrows`. The integration SDK can invoke the prepared executable.

**Inputs** Use the [WFROWS1 format and storage limits](../ref/native.md#wfrows1). The caller supplies a regular file, an explicit gauge and a zero-based ZYX grid. Coefficients include spacing and scaling. The default storage is resident.

**Preconditions** Supply unique anchors, positive row weights and a positive diagonal on free nodes. The caller establishes positive definiteness of the reduced problem.

**Postconditions** `canonical` emits deterministic row text. `inspect` and `plan` report the canonical problem digest. OBSERVED behavior includes importing a [WFSEED1 field](../ref/native.md#start-from-a-field) at cursor zero.

**Invariants** Canonicalization sorts anchors and retains row and term order. The problem digest excludes paths and solver selection.

**Failures** Invalid counts, unsupported arithmetic and malformed rows fail with a diagnostic. A planning result gives no rank or convergence guarantee.

**Effects** Spill storage uses temporary files. Inspecting or canonicalizing a problem creates no solver session.

**Implementation** `apps/native/main.cpp`, `engine/src/solvers/prepared.cpp`, `engine/src/storage/session.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| CLI-001 | `docs/ref/native.md` | The canonical writer MUST preserve the order of row terms. | Canonicalize the ramp fixture in resident and spill modes. Compare both outputs byte for byte with the ordered fixture. | TEST | `tests/scripts/native.sh` |
| CLI-002 | `docs/ref/native.md` | IF a token exceeds 128 bytes, THEN the prepared reader MUST reject the input. | Place a 129-byte token across a spill buffer boundary. Check rejection with the oversized token diagnostic. | TEST | `tests/scripts/native.sh` |
| CLI-003 | `docs/ref/native.md` | IF a count exceeds the selected storage limit, THEN the prepared reader MUST reject the input. | In spill mode, exceed the node, row and per-row term limits separately. Check the count diagnostic for each case. | TEST | `tests/scripts/native.sh` |

## C-CLI-002 Prepared session and notifications

**Scope** The solver and `wf::Session` publish and reopen [prepared checkpoints](../ref/native.md#wfpcg1-and-recovery) under one local directory lock.

**Inputs** Use the same problem, build, method, partition and coarse factor. Supply 0 to 1,000,000 total iterations or sweeps. `resume` adds work. `resume-to` selects an absolute target. The default method is Jacobi PCG.

**Preconditions** Use a fresh path for creation. Keep the parent private. Provide POSIX locks, directory synchronization and space for immutable generations.

**Postconditions** `CURRENT` selects one complete generation by SHA-256. `snapshot` includes the digest. Verification recomputes the free residual against the [reference scale](../ref/native.md#wfrows1). An unconverged snapshot remains readable.

**Invariants** Readers share a lock. The writer holds an exclusive lock across load, advance and publication. Method tags distinguish WFPCG1, WFAMG1, WFSCHWARZ1 and WFSCHWARZ2.

**Failures** Damage, contention or incompatible state blocks the operation. SIGINT or SIGTERM can stop a solve at a completed step. After lost output or abrupt interruption, inspect the [durable snapshot](../ref/native.md#publication-and-recovery) before retrying.

**Effects** The writer publishes generation zero before solving. Schwarz publishes whole sweeps. PCG normally publishes the final advance. `--events` publishes every new step before writing a JSON line to stderr.

**Implementation** `apps/native/main.cpp`, `engine/include/wf/session.hpp`, `engine/src/storage/session.cpp`, `engine/src/solvers/prepared.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| CLI-004 | `docs/ref/native.md` | BEFORE the first solve step, the writer MUST publish generation zero. | Force a first-step arithmetic failure. Recover the same zero-cursor report as a zero-budget solve. | TEST | `tests/scripts/native.sh` |
| CLI-005 | `docs/ref/native.md` | WHEN verification finds a valid unconverged state, the prepared CLI MUST return exit code 2. | Solve one ramp iteration. Compare the verification report with the paused report and check exit 2. | TEST | `tests/scripts/native.sh` |
| CLI-006 | `docs/ref/native.md` | IF the problem digest changes, THEN the session MUST reject resume. | Change the first ramp anchor. Check the incompatibility diagnostic and compare `CURRENT` with its saved bytes. | TEST | `tests/scripts/native.sh` |
| CLI-007 | `docs/ref/native.md` | IF the generation checksum fails, THEN the session MUST reject the load. | Truncate the committed generation. Check that verify and resume fail without advancing the cursor. | TEST | `tests/scripts/native.sh` |
| CLI-008 | `docs/ref/native.md` | IF an absolute target precedes the cursor, THEN the prepared CLI MUST reject the advance. | Request target zero after a committed step. Check rejection and confirm that repeating an achieved target preserves the report. | TEST | `python/sprezzatura/tests/sdk_integration.py` |
| CLI-009 | `docs/adr/0004-ordered-schwarz.md` | The Schwarz writer MUST NOT publish a partial sweep. | Induce arithmetic failure in a local block. Compare the surviving generation with the zero-sweep control. | TEST | `tests/scripts/native.sh` |
| CLI-010 | `docs/ref/native.md` | BEFORE emitting a step notification, the solver MUST publish the corresponding generation. | Deny writes to stderr on a coupled sweep. Check exit 1 and a snapshot at cursor 1 matching `CURRENT`. | TEST | `tests/scripts/native.sh` |
| CLI-011 | `docs/ref/native.md` | WHEN a SIGTERM pause completes with events, the prepared CLI MUST return 128 plus the signal number. | Send SIGTERM after the first PCG event on Linux. Check exit 143 and compare the resumed cursor with uninterrupted execution. | TEST | `tests/scripts/native.sh` |

## C-CLI-003 Checkpoint C interface

**Scope** The `wf_checkpoint_*_v1` functions exchange dense chunks and maintain the field store. This store uses `CHECKPOINT.json` independently of prepared `CURRENT` sessions.

**Inputs** The caller owns contiguous ZYX buffers. Use the [public declarations](../../engine/include/wf/checkpoint.h) for sizes, output ownership and status codes. OBSERVED widths are 4 and 8 bytes. Width 8 requires zero offset.

**Preconditions** Provide a private local root and one writer. Use a single component for each member name. For resume, read the manifest before publication. Finish active operations before closing the handle.

**Postconditions** Successful `wf_checkpoint_read_v1` calls transfer a buffer to the caller. Release it with `wf_checkpoint_free_v1`. A write-through commit publishes its chunk before the manifest. A sweep commit references previously staged chunks.

**Invariants** Only publication advances the manifest. The writer checks its lease and the previous manifest identity. The packed support mask uses the high bit first.

**Failures** Discard output values on error. Status 1 indicates invalid data, 2 indicates failed storage admission and 3 indicates an operation or ownership failure. POSIX errors use negative error numbers.

**Effects** Staging can leave unreferenced files. Reopen the manifest before retrying an interrupted publication. Retire a generation only after its consumers finish.

**Implementation** `engine/include/wf/checkpoint.h`, `engine/src/storage/checkpoint.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| CLI-012 | `engine/include/wf/checkpoint.h` | WHEN storage admission fails, the checkpoint API MUST return status 2. | Request two additional bytes with a one-byte cap. Check the admission status. | TEST | `engine/tests/checkpoint.cpp` |
| CLI-013 | `engine/include/wf/checkpoint.h` | The checkpoint writer MUST NOT replace an immutable chunk. | Publish the same name twice with different bytes. Check rejection and read the original manifest. | TEST | `engine/tests/checkpoint.cpp` |
| CLI-014 | `engine/include/wf/checkpoint.h` | BEFORE a resumed publication, the checkpoint writer MUST require a manifest read. | Reopen the store and attempt publication before reading. Check failure and confirm the previous manifest. | TEST | `engine/tests/checkpoint.cpp` |
| CLI-015 | `engine/include/wf/checkpoint.h` | IF the manifest changes during the lease, THEN the writer MUST reject publication. | Modify the manifest outside the writer after a commit. Check a nonzero publication result. | TEST | `engine/tests/checkpoint.cpp` |

## C-CLI-004 Managed sweep policy

**Scope** The integration Python SDK coordinates [managed Schwarz recovery](../explanation/recovery.md) through `Session.run_policy`. The native executable owns solver writes.

**Inputs** Supply a Schwarz session, an absolute sweep target, a lowercase policy SHA-256 and a pure Boolean decision function. The cancellation predicate is optional.

**Preconditions** Use a fresh private workspace with its sibling journal. Preserve both directories together. Keep the same policy, plan and executable. Avoid external callback effects.

**Postconditions** The result contains a verified snapshot and a reason. A true decision ends the managed run. Check the snapshot for numerical convergence.

**Invariants** One consumer reconciles at most one outstanding generation. The consumer reuses durable decisions. Interruption before a decision commits can cause another callback.

**Failures** A foreign directory, inconsistent history, a competing consumer or a rewind blocks progress. Wait for an inherited writer lock to clear before retrying.

**Effects** The SDK publishes the version 2 journal before the workspace. It records decisions, advances, cancellations and budget extensions. Existing version 1 sessions retain their binding.

**Implementation** `python/sprezzatura/src/sprezzatura/__init__.py`, `python/sprezzatura/src/sprezzatura/sweeps.py`, `apps/native/main.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| CLI-016 | `docs/explanation/recovery.md` | The managed SDK MUST NOT adopt a foreign journal directory. | Place a foreign directory at the journal path. Check refusal before native creation. | TEST | `python/sprezzatura/tests/sdk_integration.py` |
| CLI-017 | `docs/explanation/recovery.md` | IF a target reduces the committed budget, THEN the managed SDK MUST reject the request. | Extend the budget to 2 and request 1. Check for a budget reduction error. | TEST | `python/sprezzatura/tests/sdk_integration.py` |
| CLI-018 | `docs/explanation/recovery.md` | BEFORE another sweep, the consumer MUST reconcile the outstanding committed snapshot. | Interrupt decision 1. Restart with cancellation and check that the callback sees only cursor 1 before the pause. | TEST | `python/sprezzatura/tests/sdk_integration.py` |
| CLI-019 | `docs/explanation/recovery.md` | WHEN a decision is durable, the consumer MUST reuse it on restart. | Stop at sweep 3. Restart with a larger budget and check the same result without another callback. | TEST | `python/sprezzatura/tests/sdk_integration.py` |
| CLI-020 | `docs/explanation/recovery.md` | BEFORE acknowledging cancellation of an unpublished advance, the consumer MUST revoke the outstanding intent. | Cancel an interrupted intent before publication. Check that a subsequent standalone advance fails reconciliation. | TEST | `python/sprezzatura/tests/sdk_integration.py` |

## C-CLI-005 Workflow JSON

**Scope** `wf::flow::Json` parses files and messages for workflow callers. The [JSON input guide](../tutorials/native-workflow.md#json-input) records the accepted subset.

**Inputs** Supply a UTF-8 string view or a regular JSON file. OBSERVED limits are 16 MiB, 500,000 values and depth 64. Numeric tokens occupy at most 256 bytes.

**Preconditions** Provide readable bytes for the call. Keep files stable. Worker and MCP inputs have smaller transport limits.

**Postconditions** The result owns its values and numeric token text. Accessors return typed values or references into the unmodified owner.

**Invariants** Counts and dimensions use integer conversion of the original token. OBSERVED parsing also checks finite `double` conversion.

**Failures** Malformed UTF-8, trailing data, duplicate decoded keys, type mismatches and out-of-range conversions raise exceptions.

**Effects** `read_json` reads the file. Parsing and serialization write no application state.

**Implementation** `engine/include/wf/json.hpp`, `engine/src/workflow/json.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| CLI-021 | `engine/include/wf/json.hpp` | The JSON integer accessor MUST preserve representable integer values without floating-point rounding. | Parse, dump and parse 9007199254740993. Compare the signed integer result with the exact input value. | TEST | `engine/tests/workflow.cpp` |
| CLI-022 | `engine/include/wf/json.hpp` | IF input contains invalid UTF-8, THEN the JSON parser MUST reject the input. | Parse a string with an overlong sequence. Check the exception in `json_cases`. | TEST | `engine/tests/workflow.cpp` |
| CLI-023 | `engine/include/wf/json.hpp` | IF a size token contains a decimal point, THEN the size accessor MUST reject the token. | Call `size_value` on `1.0` and check rejection despite the integral numerical value. | TEST | `engine/tests/workflow.cpp` |

## C-CLI-006 Recipe and workflow execution

**Scope** The C++ SDK and `sprezzatura` share the [workflow stages](../tutorials/native-workflow.md). The standalone engine accepts calibrated CT and frozen numerical inputs. Inference uses a separate provider interface.

**Inputs** Use one [reconstruction route](../tutorials/native-workflow.md#select-inputs-and-numerical-policies), a calibrated grid, a frame and a positive sheet step. Use XYZ micrometres and ZYX indices for native recipes. The default solve uses resident CPU FP64 Jacobi PCG.

**Preconditions** Resolve inputs from the recipe base. Keep them available. For creation, choose an unused output under an existing private parent. For recovery, use the original executable.

**Postconditions** `plan` lists selected stages. `run` and `resume` return `PAUSED` or `COMPLETE`. `status` checks stored history. `verify` also checks input identity and numerical results for solved fields.

**Invariants** A stage publishes its payload, receipt and commit marker together. The receipt binds the predecessor and payload. `--until` limits new work. The [exit codes](../tutorials/native-workflow.md#interpret-process-results) depend on the command.

**Failures** A failed field check blocks field publication. A conflicting lease, changed input or broken history blocks recovery. Preserve published output for diagnosis.

**Effects** The workflow publishes `PLAN.json` and `RUN.json` at initialization. Only session mode persists numerical iterations during a solve. A stop request takes effect at a supported boundary.

**Implementation** `apps/native/workflow.cpp`, `engine/include/wf/workflow.hpp`, `engine/include/wf/pipeline.hpp`, `engine/src/workflow/recipe.cpp`, `engine/src/workflow/pipeline.cpp`, `engine/src/workflow/transactions.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| CLI-024 | `docs/tutorials/native-workflow.md` | The standalone workflow MUST support classical CT reconstruction without a Python interpreter. | Run the demo with an empty executable search path. Check completion and verify the rendered TIFXYZ product. | TEST | `tests/scripts/native-workflow.sh` |
| CLI-025 | `docs/tutorials/native-workflow.md` | IF the requested stage is absent from the plan, THEN the workflow MUST reject the request. | Use an unknown stage for a demo recipe. Check failure and absence of the output directory. | TEST | `tests/scripts/native-workflow.sh` |
| CLI-026 | `docs/tutorials/native-workflow.md` | IF the output already exists, THEN the workflow MUST reject creation. | Invoke `run` on the completed demo. Check the rejection from the existing-output case. | TEST | `tests/scripts/native-workflow.sh` |
| CLI-027 | `docs/tutorials/native-workflow.md` | IF a session target precedes the committed cursor, THEN the workflow MUST reject the advance. | Pause at 3, request 1 and check rejection. Resume with the recipe budget and check completion. | TEST | `engine/tests/workflow.cpp` |
| CLI-028 | `docs/tutorials/native-workflow.md` | WHILE a session lacks convergence, the workflow MUST NOT publish the field stage. | Give the prepared gradient case a zero budget. Check `PAUSED` and absence of the field directory. | TEST | `engine/tests/workflow.cpp` |
| CLI-029 | `docs/tutorials/native-workflow.md` | WHEN verification finds a valid incomplete workflow, the CLI MUST return exit code 3. | Run the demo recipe with a zero budget. Check the verification code and `PAUSED` result. | TEST | `tests/scripts/native-workflow.sh` |
| CLI-030 | `docs/tutorials/native-workflow.md` | IF an input changes, THEN the workflow MUST reject resume. | Append bytes to the demo CT after completion. Check that resume fails. | TEST | `tests/scripts/native-workflow.sh` |
| CLI-031 | `docs/tutorials/native-workflow.md` | IF the executable digest differs, THEN the verifier MUST reject the workspace. | Change one digit in the supplied executable digest. Check the verification exception. | TEST | `engine/tests/workflow.cpp` |
| CLI-032 | `docs/tutorials/native-workflow.md` | IF a committed stage lacks its predecessor, THEN the workflow MUST reject resume. | Move the preparation stage out of a completed run. Check rejection without regeneration. | TEST | `engine/tests/workflow.cpp` |
| CLI-033 | `docs/tutorials/native-workflow.md` | WHEN the workflow sees `STOP` before a new stage, the coordinator MUST pause. | Add `STOP` after the zero-budget pause. Check reason `stop`, remove the marker and resume to the field. | TEST | `tests/scripts/native-workflow.sh` |
| CLI-054 | `docs/tutorials/native-workflow.md` | The field bytes from consecutive preparation and field stages MUST match those from a run paused between these stages. | Solve the Qual case in one invocation and with a pause after preparation. Require equal field bytes. | TEST | `engine/tests/qual.cpp` |
| CLI-055 | `docs/tutorials/native-workflow.md` | The workflow MUST NOT carry constraint rows from one invocation to the next. | Inspect the reset of `carried_rows` at the start of the stage loop in `run`. | INSPECTION | `engine/src/workflow/pipeline.cpp` |

## C-CLI-007 Local MCP server

**Scope** The native stdio server accepts one trusted local client. It exposes the [six workflow tools](../ref/native-mcp.md#tools) on CPU.

**Inputs** Use one UTF-8 JSON-RPC 2.0 message per line, up to 1 MiB. Supply a dedicated directory with `--root`. Resolve recipe paths from the recipe directory.

**Preconditions** Keep the root, ancestors and mounts under exclusive control. Initialize the connection and send `notifications/initialized` before tool requests. The client chooses whether to accept the returned protocol version.

**Postconditions** Successful calls return JSON in a text block. A pause is a normal result. A known tool failure returns `isError` true. Protocol errors use the JSON-RPC error object.

**Invariants** Requests execute serially. Only run and resume advance workflows. No tool starts inference, a downloader or an arbitrary command.

**Failures** Invalid requests and oversized lines receive [protocol errors](../ref/native-mcp.md#tools). Concurrent replacement of paths by another writer falls outside the trust boundary.

**Effects** Calls can read local inputs, create outputs and advance existing runs. The server exits at end of input. Tool calls have no asynchronous cancellation channel.

**Implementation** `apps/native/mcp.cpp`, `apps/native/workflow.cpp`, `engine/src/workflow/pipeline.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| CLI-034 | `docs/ref/native-mcp.md` | BEFORE initialization completes, the MCP server MUST reject tool discovery. | Request `tools/list` before initialization. Check error −32600 and successful discovery after the handshake. | TEST | `tests/scripts/native-mcp.sh` |
| CLI-035 | `docs/ref/native-mcp.md` | WHEN a notification arrives, the MCP server MUST NOT send a reply. | Send the initialized notification between requests. Count the replies and confirm that only requests receive them. | TEST | `tests/scripts/native-mcp.sh` |
| CLI-036 | `docs/ref/native-mcp.md` | IF an input line exceeds 1 MiB, THEN the MCP server MUST reject that message. | Send a 1,048,577-byte line and a ping. Check one size error followed by the ping reply. | TEST | `tests/scripts/native-mcp.sh` |
| CLI-037 | `docs/ref/native-mcp.md` | IF a tool path leaves the configured root, THEN the MCP server MUST reject the call. | Request an outside sibling output. Check `isError` and absence of the sibling directory. | TEST | `tests/scripts/native-mcp.sh` |
| CLI-038 | `docs/ref/native-mcp.md` | IF a recipe requests CUDA, THEN the MCP server MUST reject the call. | Plan a recipe requesting `cuda:0`. Check the CPU restriction diagnostic. | TEST | `tests/scripts/native-mcp.sh` |

## C-CLI-008 Local worker assignment

**Scope** The scientific worker executes one [staged CPU assignment](../ref/native-worker.md#assignment-format) in process. A supervisor owns authorization, quotas and isolation. The local worker has no authority to update Web UI runs.

**Inputs** Supply at most 1 MiB of `sprezzatura-attempt-v1` JSON. Use the executable digest, tokenized arguments, workspace, output and operation-specific digests. Omit environment overrides.

**Preconditions** Use a private supervisor-controlled root. Keep assignment files and inputs stable. For existing outputs, supply the matching manifest digest. The output is one child of the workspace.

**Postconditions** A normal return carries one `sprezzatura-completion-v1` record. [Codes 0, 3 and 4](../ref/native-worker.md#completion-and-service-boundaries) distinguish success, pause and a failed scroll audit.

**Invariants** A stop request acknowledges intent only. The supervisor checks the actual process code after signals. Direct assignments accept no shell, environment override, inference or download. An isolated resident CUDA field assignment requires a [pinned library](../ref/native-worker.md#optional-cuda-field-solver).

**Failures** A direct rejection or engine failure returns 1 with a diagnostic. A failure after dispatch can leave committed work. Inspect the output before retrying.

**Effects** A job can create, advance or verify a workflow. A matching cancellation request creates or retains its `STOP` marker. Remove the marker after the active process exits.

**Implementation** `apps/native/worker.hpp`, `apps/native/worker.cpp`, `apps/native/workflow.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| CLI-039 | `docs/ref/native-worker.md` | IF the executable digest differs, THEN the worker MUST reject the assignment. | Submit an incorrect executable digest. Check exit 1 and absence of the requested product. | TEST | `tests/scripts/native-worker.sh` |
| CLI-040 | `docs/ref/native-worker.md` | IF a config digest differs, THEN the worker MUST reject the assignment. | Supply an incorrect config digest on a new run. Check exit 1 without product creation. | TEST | `tests/scripts/native-worker.sh` |
| CLI-041 | `docs/ref/native-worker.md` | IF an assignment overrides the environment, THEN the worker MUST reject the assignment. | Submit a nonempty `env` with `PYTHONPATH`. Check exit 1 without dispatch. | TEST | `tests/scripts/native-worker.sh` |
| CLI-042 | `docs/ref/native-worker.md` | IF a winding input has multiple hard links, THEN the worker MUST reject the assignment. | Link a nested NPZ member twice. Check rejection before publication and successful preparation after removing the extra link. | TEST | `tests/scripts/native-worker.sh` |
| CLI-043 | `docs/ref/native-worker.md` | IF a cancellation carries a stale manifest digest, THEN the worker MUST NOT create `STOP`. | Send a stale cancellation to a paused product. Check exit 1 and absence of the marker. | TEST | `tests/scripts/native-worker.sh` |
| CLI-044 | `docs/ref/native-worker.md` | WHEN a valid cancellation repeats, the worker MUST acknowledge the request. | Cancel twice with the same verified manifest. Check `STOP_REQUESTED` and exit 0 both times. | TEST | `tests/scripts/native-worker.sh` |
| CLI-045 | `docs/ref/native-worker.md` | WHEN a direct run pauses normally, the worker MUST return exit code 3. | Run with zero iterations. Check exit 3 and a `PAUSED` completion carrying the original assignment hash. | TEST | `tests/scripts/native-worker.sh` |

## C-CLI-009 Private local queue

**Scope** The worker serializes local attempts under one exclusive queue lease. A supervisor reconciles interrupted attempts. [Queue operations](../ref/native-worker.md#private-local-queue) grant no remote scheduling authority.

**Inputs** Use a direct child of the worker root. Supply worker-owned directories with mode 0700 and single-link assignment files with mode 0600. Publish a unique visible `ID.json` per attempt.

**Preconditions** Use a local filesystem with locks, synchronization and exclusive rename. Keep workspaces below the root and outside the queue. The ID equals `attempt_id`. Reserve hidden names for staging.

**Postconditions** A terminal directory contains an event and a result. The event binds the claim and result digests. A single poll reports one outcome. Continuous polling retains the outcomes.

**Invariants** The queue retains original claims. IDs remain permanent. Supervisors keep queue history together. The [queue policy](../ref/native-worker.md#optional-project-operations) controls the inference provider, approved checkpoints, CUDA inference and online fetch. Jobs cannot supply provider paths or environment overrides. OBSERVED sorting uses the attempt ID without the extension.

**Failures** A claimed job failure yields `FAILED`. An unusable inbox entry yields `REJECTED` and moves to `rejected/`. Integrity or publication errors stop the consumer. A missing terminal publication requires [reconciliation](../ref/native-worker.md#recover-an-interrupted-queue) before a new attempt.

**Effects** Claiming moves the file before dispatch. Recovery can create a missing claim event or a reconciliation record. Queue-wide `STOP` requests a checkpoint stop and ends polling. A queued cancellation waits its turn.

**Implementation** `apps/native/worker_queue.hpp`, `apps/native/worker_queue.cpp`, `apps/native/worker.cpp`, `engine/src/workflow/transactions.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| CLI-046 | `docs/ref/native-worker.md` | WHILE a consumer holds the queue lease, the queue MUST reject another consumer. | Hold the directory lock. Check that an overlapping single poll exits 1 with a busy diagnostic. | TEST | `tests/scripts/native-queue.sh` |
| CLI-047 | `docs/ref/native-worker.md` | IF an inbox file has mode 0644, THEN the consumer MUST move it to `rejected/` before dispatch. | Publish an inbox file with mode 0644. Check exit 6 and the reason in `rejected/a-1/event.json` before dispatch. Publish it again with mode 0600 and check normal consumption. | TEST | `tests/scripts/native-queue.sh` |
| CLI-048 | `docs/ref/native-worker.md` | IF an attempt ID repeats, THEN the queue MUST preserve the previous result. | Resubmit ID `a` with a different output. Check the duplicate reason in `rejected/a-2`, the retained pause record and no new product. | TEST | `tests/scripts/native-queue.sh` |
| CLI-053 | `docs/ref/native-worker.md` | IF an inbox entry has an invalid name, THEN the consumer MUST move it to `rejected/`. | Publish `editor.json~`. With `--once`, expect exit 6. Check the reason in `rejected/editor_json_/event.json`. | TEST | `tests/scripts/native-queue.sh` |
| CLI-056 | `docs/ref/native-worker.md` | WHERE polling is continuous, AFTER rejecting a misnamed entry, the consumer MUST continue polling. | Publish a misnamed entry before a valid assignment. Check that the same consumer rejects the first entry and processes the assignment. | TEST | `tests/scripts/native-queue.sh` |
| CLI-049 | `docs/ref/native-worker.md` | WHEN an interrupted claim lacks a terminal record, the consumer MUST publish `RECONCILIATION_REQUIRED`. | Simulate interruption before and after workspace mutation. Check code 5 and the result digest for each claim. | TEST | `tests/scripts/native-queue.sh` |
| CLI-050 | `docs/ref/native-worker.md` | The queue MUST NOT replay an interrupted claim. | Move an unexecuted job into `claimed`. Recover with one poll and check that the requested output remains absent. | TEST | `tests/scripts/native-queue.sh` |
| CLI-051 | `docs/ref/native-worker.md` | IF a retained result digest differs, THEN the consumer MUST stop polling. | Append bytes to a terminal result. Check exit 1 and the changed result diagnostic at startup. | TEST | `tests/scripts/native-queue.sh` |
| CLI-052 | `docs/ref/native-worker.md` | WHEN the consumer publishes a terminal result, the queue MUST expose both files atomically. | Inspect `Attempt::publish` and `Staging::publish`. Confirm one exclusive directory rename after both files have been synchronized. | INSPECTION | `apps/native/worker_queue.cpp` |
