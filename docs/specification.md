# Specification and verification standard

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be interpreted as described in BCP 14, RFC 2119 and RFC 8174, when they appear in uppercase.

Use this guide with the [repository rules](../AGENTS.md) and [glossary](glossary.md).
It adapts controlled English from ASD-STE100 Issue 9, BCP 14, EARS and ISO/IEC/IEEE 29148:2018.
The contracts use Design by Contract and examples of observable behavior.
This local process makes no certification or full conformity claim.

## Find the authority

Start with the [entry points](../README.md). Choose the product, operation, version and backend.
Read the applicable [architecture decisions](adr) and [import boundaries](imports.md).
Use the [handoff](migration/STATUS.md) for current work and the [audit](spec-audit.md) for reviewed discrepancies.

| Scope | Contract and requirement tables | Authority for details |
| --- | --- | --- |
| GOV | [Repository controls](specs/governance.md) | Repository rules and this policy |
| SRC | [Imports and Studio](specs/imports.md) | Component review rules, deployment instructions and pinned [sources](../provenance/import.json) |
| CLI | [Commands and recovery](specs/interfaces.md) | [Prepared protocol](ref/native.md), [workflow](tutorials/native-workflow.md), [worker](ref/native-worker.md), [MCP](ref/native-mcp.md) and [recovery](explanation/recovery.md) |
| NUM | [Numerical methods](specs/science.md) | Linked method definitions, [oracle](explanation/oracle.md), [certificate](explanation/certificate.md) and [measurement protocol](migration/benchmarks.md) |
| VOL | [Volumes and products](specs/volume.md) | [Volume recipe](tutorials/native-volume.md) and stage-specific file, coordinate and acceptance rules |
| SDK | [SDK and model exchange](specs/sdk.md) | [SDK](ref/sdk.md), [field dispatch](ref/field-dispatch.md), adapter formats and [optional provider](../providers/pytorch/README.md) |
| OPS | [Operations and recovery](specs/operations.md) | [Qualification](migration/qualification.md), validation, [packaging](guides/operations/native-package.md) and [rollback](migration/rollback.md) |

Each table owns its obligation, stable ID and acceptance criterion.
The cited source supplies authority, scope, formulas, defaults and exceptions.
Keep the detailed procedure in that source. Link to it from other guides.
Treat examples as illustrations unless the source designates a compatibility fixture.
The public header controls the signature. A schema controls its own serialized format.
A test shows what it exercises. It cannot authorize a different domain or tolerance.

When sources disagree, retain the controlling decision within its original scope.
Record both sources, expected and observed behavior, affected components, impact, proposed resolution and remaining uncertainty.
Classify behavior before editing.

| Class | Use |
| --- | --- |
| APPROVED | An applicable decision, instruction or explicit public contract supports this obligation. Only approved statements enter normative rows. |
| OBSERVED | The implementation or a recorded run exhibits this behavior under the stated conditions. |
| INFERRED | Evidence suggests this interpretation. Identify what could disprove it. |
| PROPOSED | A suggested change awaits authorization. Record the expected effect. |
| UNRESOLVED | Evidence is absent or inconsistent. Identify the decision owner or missing evidence. |

Keep imported trees, versioned decisions, prior evidence, generated files and third-party material intact.
Use the integration guide to resolve scope differences. Change the owning source only through its review process.

## Write an obligation

Use active English, an explicit subject and a concrete verb.
Use equivalent clarity for other languages. Preserve established scientific terms.
Prefer one term per concept within its scope. Expand unfamiliar abbreviations on first use.
State prerequisites first. Give each procedural instruction one primary action in the imperative.
Move rationale and illustrative examples outside the statement.

Target 20 words per obligation or procedural instruction. Target 25 per descriptive sentence.
Exclude identifiers, code, formulas and exact literals from the target.
If a domain, exception or numerical limit needs more words, keep those words.
Replace vague adjectives with a measurement or observable outcome.
Where no threshold exists, retain the intent and record the decision as unresolved.

Use MUST for an absolute duty and MUST NOT for a prohibition.
Use SHOULD for a strong recommendation and SHOULD NOT for a discouraged action.
Record the reason and consequences of a departure from either recommendation.
MAY grants permission. It creates no implementation obligation.
Retain the original force when rewriting an existing rule.
Lowercase descriptions and examples establish no new obligation.

Choose one form. Replace the actor and response with the actual names and observable result.
The modal shown is illustrative. Use one uppercase modal outside code literals.

```text
The actor MUST respond.
WHEN an event occurs, the actor MUST respond.
WHILE a state holds, the actor MUST respond.
WHERE a feature is enabled, the actor MUST respond.
IF an unwanted condition occurs, THEN the actor MUST respond.
WHERE a feature is enabled, WHILE a state holds, WHEN an event occurs, the actor MUST respond.
The actor MUST NOT perform the prohibited action.
BEFORE an event occurs, the actor MUST respond.
AFTER an event occurs, the actor MUST respond.
```

Use at most one event. Split independent outcomes into separate rows.
For an indivisible publication, define the commit point and the visible state on either side.
Keep dependent conditions with their response. Avoid clauses that join unrelated duties.

## Author a contract

Use the existing Markdown document for the domain. Start a new one only for a new scope.
Add its link to the index. Include the declaration above on one line.
Use a level-two heading such as `C-CLI-001 Prepared problem input`.
Use the eight bold fields in the order shown in [the prepared contract](specs/interfaces.md#c-cli-001-prepared-problem-input).
Keep each field on one source line. Keep the table contiguous.
Do not use raw HTML, code fences or unescaped table separators in a contract document.

| Field | Information relevant to the boundary |
| --- | --- |
| Scope | Actor, consumers, operation, product, intent, dependencies and applicable environment |
| Inputs | Types, defaults, nullability, domain, shape, order, units, encoding, ownership and lifetime |
| Preconditions | Caller responsibilities and trust assumptions. Retain defined invalid-input cases within the interface. |
| Postconditions | Successful observable results, returned ownership and publication point |
| Invariants | Properties preserved across calls, failures, retries and compatible replacements |
| Failures | Conditions, status, exceptions, diagnostics, partial effects, recovery and rollback |
| Effects | State, resources, I/O, ordering, concurrency, cancellation, timeouts, retries, atomicity and determinism where defined |
| Implementation | Backticked repository-relative file paths separated by a comma and space |

Do not infer thread safety, retry safety or rollback from silence.
For compatible replacements, retain caller obligations, guarantees, invariants and externally visible failures.
Preserve annotations, directives, doctests, runtime-visible docstrings and example behavior.

Use the existing six columns. Cite one tracked authority and one primary check by backticked path.
Use links in the fields for additional checks or dependencies.
The contract, method and scenario jointly define the criterion.
State the initial state, input, stimulus, observable outcome and decision rule.
Record the exact environment, command or inspection procedure and result in the evidence.
Use exact comparisons for discrete decisions. Use only the cited tolerance for numerical decisions.
Select TEST, ANALYSIS, INSPECTION or DEMONSTRATION.
Treat a referenced test that covers only part of a criterion as partial evidence.

For illustration, the following unexecuted example shows the boundary of a verification claim.

```gherkin
Feature: Evidence review
  Scenario: Reported success includes a skipped check
    Given a passing result for a registered verification
    When the reviewer supplies a positive skipped count and a matching digest
    Then the evidence reader rejects the record
```

Review nominal, boundary, empty, invalid, minimum and maximum inputs where applicable.
Include transitions, interrupted writes, compatibility and recovery examples.
Check each row for necessity, scope, feasibility, singularity, clarity, correctness and verifiability.
Prefer the observable interface over an internal implementation choice.
Compare the full set for gaps, duplicates, contradictory outcomes and unreachable conditions.
Review stakeholder intent against the upstream decision before accepting a change.

## Preserve identities

Retain existing phase, review, protocol and test identifiers in their original namespaces.
Give new persistent obligations an uppercase domain prefix and a positive decimal number padded to at least three digits.
Use `C-` for contracts and derive verification IDs by prefixing the requirement ID with `V-`.
Never assign an ID to narrative text. Never reuse a retired ID.

Keep the ID for an editorial change. For a replacement, split, merge or retirement, record the mapping in this section.
Record the revision, reason, approval source and affected checks. Reserve all retired IDs.
This initial register introduced the table IDs without retiring any upstream identifiers.
Keep the change history in Git. Even if you have a new lock, compare it with the previous reviewed register.

The approved winding cache integrity repair (A1, baseline `7e345515`) splits the published-grid check.
SDK-092 keeps the no-inference guarantee for validated grids.
SDK-120 rejects incompatible or damaged publications.
SDK-090 retains the rule for matching partial windows.
The [winding regression](../engine/tests/winding_stream.cpp) covers all three checks.

The requested P0 and P1 repairs retain the contract IDs from the same baseline.
C-SDK-021 binds reusable inference to the validated provider and CT.
C-SDK-022 separates CLI signals from library cancellation and diagnostics (SDK-121).
C-VOL-004 covers reduced predictions and physical pair pages (VOL-069 and VOL-070).
The [sweep checks](../engine/tests/sweeps.cpp) distinguish pauses from validated convergence (VOL-071 and VOL-072).
OPS-093 covers the extracted source, CLI, SDK and external consumer.
No historical operation ID, frozen reference or acceptance tolerance is retired.

The requested interface parity changes retain C-CLI-008 and C-CLI-009 from `b16108f`.
C-CLI-008 describes the existing isolated CUDA field option. Direct assignments still exclude inference and downloads.
C-CLI-009 binds optional inference and online fetch to the administrator's queue policy.
The [worker checks](../tests/scripts/native-worker.sh) and [Studio checks](../studio/tests/integration/native_queue.py)
cover admission and isolation. The CLI requirement rows retain their original acceptance criteria.

The documentation audit against `b16108f` corrects the C-SDK-005 preconditions
to match the [array SDK](ref/field-sdk.md) and its existing CUDA dispatch.
SDK-014 through SDK-016 retain their statements and checks. Studio field
admission still requires FP64 Jacobi PCG.

The documentation review against `76cfe01` separates independent results without changing their force.
The original requirement retains its first result. Each new row retains its original authority. OPS-100 retains the index test.
OPS-099 cites the [isolated installation test](../tests/unit/isolated_products_test.sh) for the built wheels.
The table records the additional verification IDs. No ID was retired.

| Original | Additional result | Verification |
| --- | --- | --- |
| CLI-053 | CLI-056 continues polling in continuous mode after a rejection. | V-CLI-056 |
| OPS-099 | OPS-100 rejects Core in the distribution index. | V-OPS-100 |
| OPS-087 | OPS-101 reports the failure class on standard error. | V-OPS-101 |
| OPS-089 | OPS-102 preserves the receipt chain after field pruning. | V-OPS-102 |
| NUM-014 | NUM-040 compares final fields across device counts. | V-NUM-040 |
| NUM-030 | NUM-041 rejects malformed witness bundles. | V-NUM-041 |
| SDK-103 | SDK-133 stops the active command at a cancellation checkpoint. | V-SDK-133 |

OPS-038 and OPS-039 now cite the [matrix tests](../tests/unit/matrix_test.cpp) that mutate checkpoint and field digests.
The method and acceptance criteria remain unchanged.

## Scientific scope

Identify the domain, coordinates, orientation, spacing, arrays, boundary conditions and mathematical operation.
Record dtypes, normalization, reference scales, precision, termination, random seeds, memory limits and fallback policy.
Refer to the [numerical contracts](specs/science.md) for solver-specific choices.
A residual, an error bound and a physical accuracy measurement answer different questions.

| Claim | Evidence boundary |
| --- | --- |
| Mathematical equivalence | The same mapping under explicit assumptions. For proofs, identify proposition, model, hypotheses and proof checker. |
| Bitwise equality | Identical compared bytes in the declared representation. Name the compared files or arrays. |
| Numerical agreement | A specified metric meets a declared tolerance on the stated domain. |
| Determinism | Fixed inputs and execution conditions yield the stated repeatability. Identify scheduling and device restrictions. |
| Statistical reproducibility | Independent samples support the declared statistic under the stated procedure. |
| Empirical similarity | Record the observed resemblance and its limits. Avoid extrapolation. |

An execution backend cannot establish verification of another backend.
Separate requested and effective devices. Record any fallback and the actual arithmetic.
For model claims, identify training, validation, test and untouched holdout sets.
Distinguish annotations, derived labels and predictions. Describe preprocessing, evaluation and leakage checks.
Use the [provider evidence limits](../providers/pytorch/README.md) for synthetic tests.

For timing, use the [paired protocol](migration/benchmarks.md).
Pin dataset and size, both revisions, compiler, runtime, hardware and resource limits.
Record warm-ups, measured repetitions, synchronization, cache state, measurement boundaries, aggregation and variability.
Separate initialization, execution and total latency. Report throughput with its denominator.
Separate peak and average memory. Limit each performance claim to the measured configuration and authorized threshold.

## Validate a change

Run the checker from the root of the integration Git checkout. Stage new paths before validation.
The root Make targets run the checker during `check-fast` and `verify-pilot`.
The repository checker uses C++20, Git, ICU, nlohmann/json and OpenSSL.

```sh
make build/repo/specs
build/repo/specs lint
build/repo/specs contracts
make spec-selftest
make spec-check
make spec-trace > /tmp/sprezzatura-trace.json
build/repo/specs pins
```

Lint and contracts share the structural parser. Lint also reports advisory findings.
The check operation compares the current register with the tracked [derived lock](specification.lock.json).
It rejects malformed or repeated IDs, missing references or criteria, invalid fields and differing locked content.
It checks direct local Markdown links and simple heading fragments in active guides.
It detects opposite polarities with matching normalized actions. Preserve case in code literals.
Length, vague wording, overlapping rows, unreachable documents and possible compound actions require human review.
Syntax checks cannot prove semantic completeness or scientific validity.

For an authorized change, inspect the table diff first. Regenerate the derivative and review its diff.
Choose a trusted earlier commit with a register. Set `BASE` to its full 40-character Git ID.

```sh
(
  set -e
  candidate=$(mktemp docs/specification.lock.XXXXXXXX)
  trap 'rm -f "$candidate"' EXIT
  build/repo/specs freeze > "$candidate"
  chmod 644 "$candidate"
  mv "$candidate" docs/specification.lock.json
)
git diff -- docs/specification.lock.json
build/repo/specs compare --base "$BASE"
```

Compare allows additions against the older register. It reports removals, changed modalities and edited records as differences.
A deliberate revision still produces a difference. Resolve it against the recorded decision before accepting the new baseline.
An absent prior register prevents this comparison. See the [initial audit](spec-audit.md) for the first migration.
A candidate and its own regenerated lock alone cannot demonstrate preservation.

## Attach evidence

The trace emits `requirements`, `contracts` and reverse `by_path` maps.
Find the implementation, authority, check or contract file to recover related IDs.
Follow each ID to the contract and criterion. The derived verification ID selects its result.
Keep run records separate from normative tables. The [audit](spec-audit.md) links a worked example.

- Implementation states are NOT_STARTED, IN_PROGRESS, IMPLEMENTED, BLOCKED and UNKNOWN.
- Verification states are NOT_RUN, PASS, FAIL, BLOCKED and UNKNOWN.
- APPLY retains the obligation. DEVIATE applies only to a recommendation. OMIT applies only to permission.
- Missing rows remain visible as APPLY with UNKNOWN implementation and NOT_RUN in this trace.
- Supply a reason for unexecuted rows. For a deviation, separate the rationale and consequences with the literal ` Impact: `.
- Neither an omission nor a deviation can carry an executed result. Retain at least one applied record.

Use the following closed JSON format. Encode UTF-8 with unique keys and integer counts.
Supply the index and its results as separate regular files of at most 1 MiB each.
Use relative child paths with ASCII letters, digits, underscores, dots, plus signs, hyphens or `@`.
Do not use traversal, links, URLs or absolute artifact paths.
Select a trusted private directory. Keep its contents stable during validation.

| Object | Exact fields |
| --- | --- |
| Index | `schema` set to `sprezzatura-evidence-1`, `source_sha256`, `specification_sha256`, `baseline_sha256`, `environment` and nonempty `records` |
| Record | `requirement`, `verification`, `implementation`, `verification_state` and `disposition`. Add `evidence` and `sha256` for PASS or FAIL. Otherwise add `reason`. |
| Result | The four identity fields from the index, `requirement`, `verification`, `verification_state`, `check`, `executed`, `failed`, `skipped` and `observation` |

Require a positive executed count and zero skipped checks. Count failures within the executed total.
PASS requires IMPLEMENTED and zero failures. FAIL requires an executed check with at least one failure.
Keep command strings and observations inert. Review the runner, provenance, actual log and observed result independently.
Hash equality alone cannot authenticate execution.
A successful trace command indicates a valid report. Inspect its row states for failures and blocked checks.

Obtain all three expected hashes from the approved checkout independently of the submitted records.
Select the environment from the intended run configuration.
Use lowercase SHA-256. The specification digest covers all contract documents.
The baseline digest covers the lock bytes. The source digest covers tracked working files and executable flags.
It excludes `records/spec-reports/`, the audit and the two handoff files to avoid self-reference.
Those excluded files cannot serve as row authorities, implementations or checks.

```sh
build/repo/specs trace --evidence "$INDEX" --environment "$ENVIRONMENT" \
  --source-sha256 "$SOURCE" --specification-sha256 "$SPEC" --baseline-sha256 "$LOCK"
```

The [migration result schema](../schemas/migration-result.json) retains its independent campaign vocabulary.
Keep INCONCLUSIVE distinct in campaign records. Do not translate it to PASS.
The specification trace supplements the release gates. The [qualification procedure](migration/qualification.md) governs release readiness.
