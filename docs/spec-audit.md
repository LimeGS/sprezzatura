# Specification migration audit

**14 December 2026 · Private integration repository.** The specification review covers the seven domains in the [register](specification.md).
Release qualification remains open at P01. Use the [release procedure](migration/qualification.md#release-evidence) to assess a candidate.

## Baseline and disposition

The checked [integration revision](https://github.com/LimeGS/sprezzatura/commit/1151ff0fc63c8576d523715e158312c493ce3da4) matches the locally tested Git tree.
The starting point was [4d1179e](https://github.com/LimeGS/sprezzatura/commit/4d1179ece53bbf50458cb54d66ee8481fad6e0c1), tree `d85d2dabfc3b6b4fffd15075c75b914494acfc14`.
Before editing, the inventory recorded Git modes, blob identities, byte sizes and SHA-256 digests.
The working files matched all original Git blobs.
Git preserves the full comparison baseline, including the original text and file modes.

The scan covered 1,612 paths. It decoded 1,579 text files and identified 2,190 Python docstrings.
It parsed Python sources, JSON, notebooks and TOML. The initial terminology search returned 242 candidate lines with obligation markers.
A line can contain multiple rules or none. The register counts reviewed requirements separately.
The 33 non-UTF-8 files received identity and mode checks. The review did not interpret every binary payload.

| Original scope | Files | Disposition |
| --- | ---: | --- |
| Imported Core, CLI and Studio | 1,194 | Preserved 213, 564 and 417 files respectively. Reviewed contracts and integration behavior through the [import guide](imports.md). |
| Versioned architecture decisions and prior evidence | 11 | Preserved nine decisions and two historical results. |
| Oracle fixtures, provenance and generated inventories | 14 | Preserved seven oracle inputs, three provenance files, three CSVs and the compressed catalog. |
| Remaining first-party scope | 393 | Reviewed current instructions, guides, source, build rules, tests, schemas and examples. Updated 119 files. Retained 274 unchanged. |

The 1,219 protected paths are a subset of the 1,493 unchanged originals.
No original path was removed or renamed. The change adds 36 files, including 22 small evidence files.
The resulting tree has 1,648 paths. The 119 changed originals comprise 73 Markdown files,
43 C/C++ headers, one deployment script, the Makefile and the migration state.
The status and state changes add a handoff while preserving prior entries.

All 228 original Markdown files have a disposition. The 155 protected documents retain their original authority and scope.
The remaining 73 include the handoff and the human-authored inventory guide.
The catalog generator owns the data files. The guide explains how to check them.
The two tutorial notebooks keep their executable cells, metadata and text.
Runtime-visible docstrings, public signatures, configuration keys, schema definitions, licenses and fixture bytes remain unchanged.
Seven public engine headers needed no edits. The interface tables cover their operating context.

No tracked path lacks a disposition. One historical Studio plan references a missing local mockup.
The [import notes](imports.md#resolve-scope-differences-before-testing) identify the plan and the wiki link convention.
The missing external mockup was unavailable for inspection. Private scans, model weights and off-repository campaign inputs were outside the inventory.

## Requirements coverage matrix

Each linked table contains the authoritative source, statement, acceptance criterion, method and primary check.
The parent contract supplies applicability and implementation paths. `make spec-trace` provides the reverse lookup.
These are the material obligations identified and formalized in this review. Upstream review IDs and release phases retain their own namespaces.

| Domain | Requirements | Contracts | Criteria | Primary boundary |
| --- | ---: | ---: | ---: | --- |
| [GOV](specs/governance.md) | 22 | 3 | 22 | Change control, validation and evidence |
| [SRC](specs/imports.md) | 35 | 6 | 35 | Imports, scientific package boundaries and Studio |
| [CLI](specs/interfaces.md) | 52 | 9 | 52 | Native commands, recovery, queues and MCP |
| [NUM](specs/science.md) | 36 | 12 | 36 | Solvers, precision, oracle, proofs and measurements |
| [VOL](specs/volume.md) | 62 | 16 | 62 | CT, volumes, geometry, layers and export |
| [SDK](specs/sdk.md) | 55 | 18 | 55 | Bindings, observations, model interchange and optional AI |
| [OPS](specs/operations.md) | 62 | 14 | 62 | Packaging, release, hardware and recovery |
| **Total** | **324** | **78** | **324** | **276 TEST, 35 INSPECTION, 9 DEMONSTRATION, 4 ANALYSIS** |

The trace contains 90 distinct source paths, 196 implementation paths and 113 primary check paths.
Some files fill several roles. The reverse map covers 366 unique paths including contract documents.
The register contains 288 duties and 36 prohibitions. It does not promote suggestions, candidate performance targets or historical measurements to obligations.
The initial register has no predecessor lock. The first comparison used the original Git tree, scoped review rules, code and tests.
For a future independent comparison, select the full Git ID of the checked integration revision above.

## Reconciliation

The following twelve discrepancies affected interpretation or verification.
Each row identifies the source boundary, the competing reading, its impact and the disposition.
“Resolved” here describes the documentation. It grants no product qualification.

| Boundary and authority | Competing reading and observable impact | Decision or remaining uncertainty |
| --- | --- | --- |
| [CLI selection](ref/sdk.md) and [installed commands](../python/sprezzatura/README.md) | Two examples placed the native binary before the same-named Python command. SDK subcommands could reach the wrong parser. | Resolved. Prefer the active environment in both examples. Keep absolute paths for the standalone binary. |
| [Integrated solver selection](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/src/winding_field/flattening/selection.py) and [standalone workflow](tutorials/native-workflow.md) | A broad CUDA default obscured platform checks, explicit overrides and the standalone LSCM default. | Resolved. Use the [platform-specific guidance](migration/slim.md). Never infer GPU execution from the selected default. |
| [Field calibration](ref/native-observations.md) and [recipe](tutorials/native-workflow.md) | Treating every scalar as turns changes levels when `sheet_step` differs from one. | Resolved. Use raw units in the recipe and normalized turns after scaling. |
| [Winding adapter](../engine/src/workflow/observations.cpp) and [prediction inputs](guides/models/native-prediction.md) | Applying the threshold to a raw tile or treating phase as a probability changes support. | Resolved. The adapter compares blended binary32 probability with `0.2f`. Keep phase in turns. |
| [Exact residual](../engine/src/solvers/exact.cpp) and [PCG](ref/field-cpu.md) | A shared zero-reference rule would misclassify exact verification. | Resolved. Exact verification requires zero residual in that case. The iterative scale uses one. |
| [Prepared CLI](ref/native.md) and [workflow](tutorials/native-workflow.md) | Treating all valid pauses as one exit code can cause an invalid retry or a false success. | Resolved. Distinguish prepared verification exit 2, incomplete workflow exit 3 and [failed scroll convergence](guides/field/native-stream-verify.md) exit 4. |
| [Checkpoint ownership](explanation/recovery.md) and [native sessions](ref/native.md) | One lock or publication rule for every profile would allow the wrong writer or misidentify the last durable state. | Resolved. Use the profile's readers, owner, generation boundary and recovery sequence. |
| [CPU replay](migration/gpu-runner.md) and [CI](../.github/workflows/migration.yml) | The example reused the GPU interpreter and omitted the 242-case acceptance check. A partial replay could appear complete. | Resolved. Select the installed CPU interpreter and evaluate the JUnit result against the CI count. The replay itself remains unverified here. |
| [Imported CLI verifier](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/tools/verify.py) and [upstream instructions](imports.md) | A historical Flatboi check could mask missing CUDA execution. | Resolved in the integration guide. Separate strict CUDA and historical checks. Keep the imported text pinned. |
| [Studio snapshot](migration/studio.md) and [current inventory](migration/qualification.md) | The historical 35 roots and 55 operations differ from the host candidate's 39 and 59. A host parser cannot attest deployment. | Resolved by scope. Capture and compare the deployed image and parser before dispatch. |
| [Chart limit](guides/surfaces/native-mesh.md) and [implementation](specs/volume.md) | The nominal 2% limit differs from the observed comparison with an additional `1e-10`. A boundary case could change verdict. | UNRESOLVED. Preserve the nominal rule. The numerical owner needs to decide whether the guard belongs in the acceptance limit. |
| [Seam limit](guides/surfaces/native-stitch.md) and [implementation](specs/volume.md) | The implementation uses five times the directional median with a `1e-9` µm floor on that median. Very short edges can receive a wider cutoff. | UNRESOLVED. Preserve the nominal multiplier. The geometry owner needs to decide whether to adopt the floor. |

The shared [glossary](glossary.md) distinguishes six commonly confused concepts.
These are array order versus physical axes, raw units versus turns, probability versus phase,
the two `sprezzatura` entry points, Studio versus its Web UI, and verification versus qualification.
The contributor review also distinguished a two-node library probe from a separate three-node session in the [SDK image check](../python/sprezzatura/verify_runtime.py).
The original keyword scan flagged seven lines. Four imprecise phrases were replaced.
Three instances of “robust” describe a mathematical objective or its factors.

Additional decisions and evidence gaps remain explicit.

- **Model evaluation.** The [provider](../providers/pytorch/README.md) has synthetic fixtures. Model owners have not supplied independent split provenance, leakage controls, ground truth or an approved accuracy bound.
- **SLIM comparisons.** The [campaign](specs/operations.md) still needs its private reference arrays and approved comparison bound. Select them before judging a candidate.
- **Historical timing.** The [tile observation](explanation/tiles.md) lacks a complete replay identity. Preserve its original scope. A new performance claim needs a pinned workload and host.
- **Compatibility.** The [cross-version probes](specs/imports.md) can take different branches. Inspect the branch that ran. Check all prior files on refusal and read the diagnostic separately.
- **Studio dispatch.** The [prepared decision](adr/0008-prepared-cpu.md) records an earlier boundary. The current opt-in adapter still needs validation with the deployed candidate and its image contract.

## Adversarial audit

Independent reviewers compared the proposed contracts and changes with the original sources.
They reviewed every modified header after comment removal, the deployment script's Python syntax tree,
the root rules, command examples, test stimuli, evidence validation and the CI entry point.
The review found no change to product instructions executed by the compiler or interpreter.
The Makefile adds repository checks. The standalone export keeps its C++ runtime boundary.

| Severity | Confirmed finding | Correction and regression evidence |
| --- | --- | --- |
| High | A source or check could reference a file excluded from snapshot identity. | Reject volatile references. Exercise a handoff path in `test_disguised_obligations`. |
| High | Placeholder or skipped observations could support a reported pass. | Reject empty or disguised results and incompatible counts. Exercise changed hashes and recomputed invalid reports in `test_observations`. |
| High | A fence or comment could hide rows. Titles and acceptance fields could introduce a second obligation. | Reject hidden regions, detached rows and extra modal statements. Exercise each mutation in `test_disguised_obligations`. |
| Medium | Zero IDs, punctuation-only triggers and formatted placeholders passed validation. | Validate positive IDs and meaningful content. Test both valid inputs and malformed variants. |
| Medium | Keyword checks rejected quoted literals. Case folding conflated distinct literal values. | Mask literal spans for grammar and retain exact case during comparison. Exercise `test_quoted_keywords_and_case`. |
| Medium | Several acceptance examples differed from actual fixtures or exceeded the probe's coverage. | Correct the stimulus or require separate inspection for SRC-008, SRC-010, SRC-014, OPS-004, OPS-009, OPS-010, OPS-015, NUM-035 and SDK-030. |
| Medium | Redirecting a failed freeze directly to the lock could truncate the reviewed copy. | Generate a temporary file and replace the lock only after success. |
| Low | Some active guides lacked a root path. Conjunction warnings included paired quantities and joint predicates. | Link all 83 active guides from the root graph. Retain the 14 advisory findings after reviewing each response. |

The [negative suite](../tests/unit/specs_test.py) also covers duplicate keys and IDs, invalid states, unsupported omissions, unsafe paths,
missing or altered evidence, incorrect environment and revision, empty sets and inert command text.
In a disposable worktree, changing GOV-004 from MUST to MAY and deleting GOV-004 each failed the locked check.
Regenerating a local lock allowed a local check to pass. Comparing with the independent prior register detected both changes.
Never trust an edited register solely because its own lock matches.

The checker covers direct local Markdown references and simple anchors. It does not render every Markdown extension or check external availability.
The review compared 141 original fenced blocks in current guides with 149 after editing, excluding the handoff.
135 were byte-identical. Six changed blocks covered interpreter resolution, replay guards, packaging or a temporary directory display.
Shell, JSON and Python syntax checks supplement execution. They cannot validate an unavailable environment.
The checker can miss paraphrased contradictions or a plausible false observation. A human reviews meaning, provenance and applicability.
The review left no known uncorrected defect in the new checks within their stated scope.

## Verification record

Local Linux x86-64 CPU checks used Python 3.12.16, GCC 14.2.0 and CMake 3.31.10.
The Release build enabled `WF_CT`, `WF_CURL` and `WF_WORKFLOW` with `-Werror`.
Hardware campaigns and full release checks use separate environments.

| Check | Recorded outcome |
| --- | --- |
| Ruff check and format, Git whitespace check | PASS on the integration scope |
| Specification lint, contracts, check, compare, trace and selftest | PASS. 17 selftests. The comparisons include intentional negative cases. |
| CMake build and CTest | PASS. All 41 CPU tests passed. A targeted replay of four tests also passed. |
| `make check-fast` and `make verify-pilot` | PASS. The final pilot ran 169 root unit tests, including the specification suite. It also checked sources, historical metadata, catalog, native cases, rational oracle and Schwarz. |
| `make test-packages`, isolated product checks and `make test-profiles` | PASS. The SDK profile records 37 tests. These counts overlap other checks. |
| `tools/packaging/package-cpp.sh` and archive checksum checks | PASS. 223 regular source files and 93 regular binary-package files. Neither archive contains Python source or notebooks. |
| `make qualify PLAN=1` | Plan generated. Campaign execution remained NOT_RUN. |
| `python -I tools/qualification/qualification.py check-matrix docs/migration` | Expected release refusal, exit 2. The historical inventory has 245 outstanding entries. |

The last row comprises four obligations for each of 59 operations, plus nine release or identity items.
These include the Studio inventory, repository and component identities, a real scroll, macOS arm64, Playwright with OIDC, GPU SLIM, multiple GPUs and P01.
Missing qualification evidence alone cannot establish implementation status.
This run did not execute live CUDA, multi-GPU, real CT/model qualification, independent Lean proof replay, service deployment, remote recovery or a performance campaign.
See [handoff](migration/STATUS.md) for remote CI status.

### Replay selected evidence

The [result index](../records/spec-reports/2026-12-14-cpu/index.json) contains 21 scoped passing checks and one blocked check, VOL-041.
The remaining 302 rows have no attached result in this trace.
They retain UNKNOWN implementation and NOT_RUN verification by default.
The evidence files summarize observed outcomes. They are neither signed attestations nor raw campaign logs.

Use the reviewed checkout for the following pins. Verify the index and result files independently.
Changes to the protected inputs make the historical trace stale by design.

```sh
python tools/repo/specs.py trace \
  --evidence records/spec-reports/2026-12-14-cpu/index.json \
  --environment 'Linux x86_64 CPU | CPython 3.12.16 | GCC 14.2.0 | CMake 3.31.10 Release -Werror | WF_CT,WF_CURL,WF_WORKFLOW=ON' \
  --source-sha256 4826e5201a60acecadf0e0642be33226822e5ee3b5667aec9ccd4e45cf6eecbc \
  --specification-sha256 ed39f5f6ccf7ff78e207352b801683b2a3dad6a5d4150ae0ae4cccdf5396bcad \
  --baseline-sha256 802cb0ad38e3ef2e595cd033d6bc50373616b877b6066170b3455761d29441e1
```
