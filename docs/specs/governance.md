# Repository changes and verification reports

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be interpreted as described in BCP 14, RFC 2119 and RFC 8174, when they appear in uppercase.

These contracts apply to work in the integration repository.
Use the [standard](../specification.md) for review procedures.
Use [import contracts](imports.md) for upstream licenses and component-specific rules.

## C-GOV-001 Change review

**Scope** A contributor hands a scoped change to a reviewer. The [repository rules](../../AGENTS.md) govern edits across components.

**Inputs** Select a reviewed base revision, a candidate tree and the relevant component instructions. Keep original source checkouts read-only.

**Preconditions** Identify the intended behavior and its observable failure case. Give concurrent writers separate branches, worktrees and test data.

**Postconditions** A reviewer can locate the cause, intended change, affected checks and remaining uncertainty from the diff and handoff.

**Invariants** Preserve public contracts unless a decision authorizes a change. Retain identifier history and the original reference evidence.

**Failures** Record failures and unavailable checks separately. Keep unresolved decisions open. A missing reference prevents a claim of equivalence.

**Effects** Edit the integration checkout. Keep generated campaign products outside Git. Record the handoff in the migration status and state files.

**Implementation** `AGENTS.md`, `Makefile`, `tools/repo/check.sh`, `docs/specification.md`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| GOV-001 | `AGENTS.md` | BEFORE implementing a logic fix, the contributor MUST reproduce the defect on the original. | Inspect the change record for a failing base case with the original revision, input and observed failure. | INSPECTION | `AGENTS.md` |
| GOV-002 | `AGENTS.md` | WHEN behavior changes, the contributor MUST include the associated tests. | Compare the behavior diff to the test diff. Identify a matching successful case and regression case. | INSPECTION | `AGENTS.md` |
| GOV-003 | `AGENTS.md` | The contributor MUST NOT weaken existing checks. | Compare each changed check with the base. Reject any reduced acceptance threshold or loss of covered cases. | INSPECTION | `AGENTS.md` |
| GOV-004 | `AGENTS.md` | The contributor MUST obtain independent diff review. | Locate a second review of the change and its findings in the handoff or review record. | INSPECTION | `AGENTS.md` |
| GOV-005 | `AGENTS.md` | The contributor MUST record the handoff in both migration records. | Compare the new status entry with the state JSON. Confirm the same scope and outstanding checks. | INSPECTION | `AGENTS.md` |
| GOV-006 | `AGENTS.md` | The contributor MUST justify new dependencies. | For each new dependency, locate its purpose and affected build or runtime in the review. | INSPECTION | `AGENTS.md` |
| GOV-007 | `AGENTS.md` | The contributor MUST justify interface changes. | For each changed public signature, locate the reason and compatibility assessment in the review. | INSPECTION | `AGENTS.md` |

## C-GOV-002 Specification validation

**Scope** The repository checker validates the [controlled tables](../specification.md#author-a-contract) for maintainers. It runs in the root Python environment.

**Inputs** Supply UTF-8 Markdown, tracked repository paths and the reviewed JSON baseline. Use a full base commit ID for historical comparison.

**Preconditions** Stage new input paths. Use a stable checkout on a trusted filesystem. Select the prior revision independently of the proposed update.

**Postconditions** Valid input yields a report or JSON projection. Each row has a contract, source, implementing paths, acceptance criterion and verification reference.

**Invariants** A spelling change does not authorize an identifier replacement. Style advice cannot decide technical correctness.

**Failures** Structural errors return a nonzero exit. An absent baseline prevents comparison. A comparison difference requires review before baseline replacement.

**Effects** The reader inspects local files and Git metadata. It writes reports to standard output and diagnostics to standard error. It never dispatches a command from a row.

**Implementation** `tools/repo/specs.cpp`, `tools/repo/specs_main.cpp`, `tools/repo/specs.mk`, `Makefile`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| GOV-008 | `docs/specification.md` | The specification checker MUST reject duplicate requirement identifiers. | Repeat a row in a valid table and repeat its ID across documents. Expect rejection in both cases. | TEST | `tests/unit/specs_test.cpp` |
| GOV-009 | `docs/specification.md` | The baseline comparison MUST detect a removed requirement. | Compare one surviving row against a two-row base. Expect the absent identifier in a removal diagnostic. | TEST | `tests/unit/specs_test.cpp` |
| GOV-010 | `docs/specification.md` | The baseline comparison MUST detect a changed normative modality. | Replace an absolute requirement with permission under the same ID. Expect a modality diagnostic. | TEST | `tests/unit/specs_test.cpp` |
| GOV-011 | `docs/specification.md` | The specification checker MUST reject a missing acceptance criterion. | Clear the acceptance cell of a valid row. Expect a validation error. | TEST | `tests/unit/specs_test.cpp` |
| GOV-012 | `docs/specification.md` | The specification checker MUST reject an unresolved verification path. | Replace the test path with an absent file. Expect rejection before tracing. | TEST | `tests/unit/specs_test.cpp` |
| GOV-013 | `docs/specification.md` | The specification checker MUST NOT reject a row solely for a style warning. | Supply a structurally valid compound phrase with a vague adverb. Expect advisory findings and an available matrix. | TEST | `tests/unit/specs_test.cpp` |

## C-GOV-003 Evidence review

**Scope** The reviewer attaches scoped results to the trace. A result covers one requirement and one verification in the declared environment.

**Inputs** Use the [evidence format](../specification.md#attach-evidence), the expected source, specification and baseline hashes, and the exact environment descriptor.

**Preconditions** Verify the identity of the runner separately. Keep the result directory private and stable during review.

**Postconditions** A valid trace associates each supplied decision with the intended row. Missing records leave the implementation unknown and the check unexecuted in this trace.

**Invariants** Keep the applied backend, precision, input and revision within the claim. A passing CPU check gives no CUDA result.

**Failures** Reject the entire input on a mismatched identity, invalid record or unsafe reference. Retain the previous evidence unmodified.

**Effects** Read bounded local JSON. Emit one report after validation. Evidence inspection starts no solver, service or device operation.

**Implementation** `tools/repo/specs.cpp`, `tools/repo/specs_main.cpp`, `docs/specification.md`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| GOV-014 | `docs/specification.md` | The evidence reader MUST reject duplicate JSON keys. | Submit nested keys with equivalent escaped spellings. Expect rejection during decoding. | TEST | `tests/unit/specs_test.cpp` |
| GOV-015 | `docs/specification.md` | The evidence reader MUST reject a result outside the selected environment. | Change the environment in the index or result while retaining the trusted descriptor. Expect rejection. | TEST | `tests/unit/specs_test.cpp` |
| GOV-016 | `docs/specification.md` | The evidence reader MUST reject stale source identities. | Change the source digest in the index and supplied expectation. Retain the actual checkout. Expect rejection. | TEST | `tests/unit/specs_test.cpp` |
| GOV-017 | `docs/specification.md` | The evidence reader MUST reject a digest mismatch. | Replace a verified result with an empty object. Keep the original digest. Expect rejection. | TEST | `tests/unit/specs_test.cpp` |
| GOV-018 | `docs/specification.md` | The evidence reader MUST reject unsafe result references. | Supply a parent path, symbolic link and hard link separately. Expect rejection in each case. | TEST | `tests/unit/specs_test.cpp` |
| GOV-019 | `docs/specification.md` | The evidence reader MUST NOT accept a skipped check as a pass. | Change skipped to one in a passing result. Recompute its hash. Expect rejection. | TEST | `tests/unit/specs_test.cpp` |
| GOV-020 | `docs/specification.md` | The evidence reader MUST reject an unjustified recommendation deviation. | Omit the impact from a deviation alongside an applied record. Expect rejection. | TEST | `tests/unit/specs_test.cpp` |
| GOV-021 | `docs/specification.md` | The evidence reader MUST reject mandatory omissions. | Submit an omitted mandatory row with a reason. Expect an invalid disposition error. | TEST | `tests/unit/specs_test.cpp` |
| GOV-022 | `docs/specification.md` | The trace MUST distinguish unverified work from absent implementation. | Query a row without an evidence entry. Expect implementation UNKNOWN and verification NOT_RUN. | TEST | `tests/unit/specs_test.cpp` |
