# Working with the imported components

Use the [repository rules](../AGENTS.md) for this checkout.
Use the [component contracts](specs/imports.md) for the obligations that cross an import boundary.
See [components/README.md](../components/README.md) for how the provenance-locked upstream copies are isolated from root CI.
Keep the retained Core and Studio files intact.

Git history preserves the
retired Python CLI and historical Core Python files.
The working tree omits
Core Python and its restoration tooling. See [components/README.md](../components/README.md).
Use the [current Studio architecture](guides/studio/architecture.md) and
[native runbook](guides/studio/runbook.md). References below to CLI images,
the parser and its installation apply only to historical comparisons.

## Select the correct source

| Question | Authority | How to use it |
| --- | --- | --- |
| What came from the original repositories? | [Import decision](adr/0001-private-snapshots.md), [source lock](../provenance/sources.lock.json), [file map](../records/inventory/files.csv) | Reproduce the original cut with its own revisions. Nested CI workflows have no authority over root builds. |
| What is in this checkout? | [Active revisions](../provenance/active.lock.json), [integrated blobs](../provenance/import.json), [source audit](../tools/repo/sources.cpp) | Compare the integrated files and modes against the import manifest. Upstream counts omit integration changes. |
| Which distribution am I reviewing? | [Product boundaries](migration/isolated-products.md), [standalone C++ package](guides/operations/native-package.md), [qualification](migration/qualification.md) | Select the distribution before interpreting dependencies, installation instructions or test results. |
| How does the numerical library work? | [Core index](../components/core/docs/README.md), [method](../components/core/docs/METHOD.md), [certificate coverage](../components/core/lean-verification/COVERAGE.md) | Check model assumptions, gauge, observation support and proof premises. Separate solver convergence from evidence of layer separation. |
| How does the scientific CLI use Core? | Public imports, [CLI setup](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/README.md), [settings](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/docs/CLI-FLAGS.md), [product formats](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/docs/FORMATS.md) | Use the paired wheels. Even if the versions agree, examine the hashes. Distinguish physical XYZ from array ZYX. |
| Which native path applies? | [Field dispatch](ref/field-dispatch.md), [prepared builds](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/docs/PREPARED.md), [flattening](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/docs/FLATTENING.md) | Distinguish the block kernel, explicit prepared CPU engine and GPU surface solver. Each selects different dependencies and receipts. |
| What can Studio dispatch? | [Native queue](guides/studio/architecture.md), [worker](ref/native-worker.md), [MCP](../studio/README.md) | Check authenticated operations and capabilities on the selected deployment. |

Preserve the root [MIT License](../LICENSE), the [Studio license](../studio/LICENSE), the [Core license](../components/core/LICENSE), the [CLI license](../engine/licenses/cli/LICENSE) and [third-party terms](../engine/licenses/cli/THIRD_PARTY.md).
Studio is included under the root MIT License ([ADR 13](adr/0013-public-mit-release.md)).
Keep CT data, labels, coordinates, AFV files, weights and new scan screenshots outside Git.
See [data terms](../components/core/DATA.md) for the existing illustrations and review process.
Store original run manifests in the external data workspace. Record corrections separately.

Keep tokens, credentials and runtime files private. Redact logs before sharing.
Follow the affected component's [Core reporting policy](../components/core/SECURITY.md) or [Studio reporting policy](../studio/SECURITY.md).
For Studio, establish a trusted private channel before sending details. Rotate exposed credentials through their provider.

## Review a change

1. Identify the product, changed paths, input revision and affected contracts.
2. Examine the [Core rules](../components/core/CLAUDE.md), [Core contribution guide](../components/core/CONTRIBUTING.md), [CLI rules](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/CLAUDE.md) or [Studio guide](../studio/CONTRIBUTING.md) as applicable.
3. Apply the [Core checklist](../components/core/REVIEW.md) and [CLI checklist](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/REVIEW.md) in their own scopes.
4. Run the [root checks](../README.md) for this checkout. Preserve the prescribed root checks even when an upstream exception applies.
5. Record command, baseline, warnings, approved differences and missing evidence. Distinguish local results from release qualification.

### Original Core and CLI repositories

The following instructions apply to work authorized in a separate upstream checkout.
Each checklist defines path filters, optional diff expressions, incident history and severity.
A rule matches a changed path and any required added or removed line. Context lines do not count.
The table preserves the local identifiers. A number alone cannot identify the component.

| Core ID | Core review | CLI ID | CLI review |
| --- | --- | --- | --- |
| R1 | Check public API and runner changes against approvals with reasons and migrations. | R1 | Check command, flag and choice removals or renames against equivalent approvals. |
| R2 | Check golden outputs against baseline. Document the expected effect of each approved change. | R2 | Check resume, refusal and defaults for older run configurations. |
| R3 | Compare resumed chunks and sweep history. Check prior checkpoint integrity on refusal. | R3 | Preserve the exact provenance hash of `surface_render.py`. Never format it. |
| R4 | Compare `block.case` and `block.case.perf`. | R4 | Keep tested README sections and badges consistent with installation tests. |
| R5 | Run the CLI verifier against the new Core before moving its pin. | R5 | Check golden output. Route LSCM through `flattening/lscm.py` and native SLIM through `flattening/flatboi.solve_batch`. |
| R6 | Check flat wheel modules, source distribution, examples and installed Lean verifier. | R6 | Require equivalence coverage before adding adjustable performance settings to `EXECUTION`. |
| R7 | Compare documented commands and expected output with installed examples. | R7 | Review mounts, packaged files and image dependencies before upstream main runs the distribution suites. |
| R8 | Apply the test policy below. | R8 | Apply the same test policy. |
| R9 | Explain verifier, rule and approval edits in the pull request. Remove approvals after merge. | R9 | Compare the embedded AppImage pin with provenance through [the pin test](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/tests/test_native_slim.py). |
| — | — | R10 | Explain verifier, rule and approval edits. Name the baseline in approvals. Remove approvals after merge. |

Use the component's configured Ruff checks. Format only changed files. Keep Core type checks and its aggregate 90% statement coverage floor.
Run the Core `proofs-and-bridges` check for changes to mathematics, the checker or packaging.
Exclude CLI vendor code from formatting.

Examine the [Core verifier guide](../components/core/.claude/skills/verify/SKILL.md) for evidence requirements.
Before each upstream commit intended for push, run `python tools/verify.py` from that component's root.
Use `--baseline <ref>` to select a different comparison from `origin/main`.
Review the base rules, candidate fixtures and `tools/verify-approved.json`.
Inspect each step in `.verify/VERIFY.json`. An overall pass can include warnings and approved differences.
Use the applicable stamp `Verified: tools/verify.py PASS (baseline <sha7>)` or `Verified: none (<reason>)`.
Merge upstream pull requests only with explicit authorization. Use a fresh clone after an upstream history rewrite.

Diagnose failures. Never hide them with skips, expected failures, quarantine, sleeps, retries or longer timeouts.
After three unsuccessful rounds without progress on the same upstream failure, stop and involve the user.
Both upstream R8 rules direct removal of unexplained flaky tests with a written reason.
That instruction applies only in the upstream repository. Preserve the pinned tests here and report unresolved failures.

### Studio development

Use an isolated Studio environment. Keep it separate from the CLI and Lasagna environments.
The sibling `uv` fallback in its contribution guide assumes separate repositories. Use the configured tool on `PATH` here.
Run Studio's `make verify` and `make e2e` in an isolated Studio checkout with its documented dependencies.
Check keyboard access, mobile layouts and regression cases for UI changes. Use synthetic data.
Keep installer and Docker tests away from production storage. An installer mock cannot establish clean installation.

## Resolve scope differences before testing

- **CLI verification.** The [imported verification instructions](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/.claude/skills/verify/SKILL.md) describe an older Flatboi check.
  The [current verifier](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/tools/verify.py) uses `WINDING_REQUIRE_CUDA=1` for strict native CUDA admission.
  Without strict mode, an unavailable runtime can yield a warning and a diagnostic run.
  `--historical-slim` or `WINDING_REQUIRE_FLATBOI=1` selects a separate comparison. Report the two results separately.
- **Parser coverage.** The [architecture overview](../studio/docs/ARCHITECTURE.md) describes the [historical snapshot](../studio/cli-contract.snapshot.json) with 35 roots and 55 operations.
  The [host comparison](migration/studio.md) records 39 roots and 60 operations for the candidate, including all 59 earlier invocations.
  Use the selected image for capture. Keep its lock, snapshot, inventory and capabilities together.
  Run `make contract-check` and `make client-check` in Studio. Never edit generated digests by hand.
  Keep contract capture separate from routine installation.
- **Prepared launch.** [Decision 8](adr/0008-prepared-cpu.md) records an earlier refusal before dispatch.
  The [historical runbook](../studio/docs/RUNBOOK.md#native-image-capture) describes opt-in `prepared.build.npy` admission for a locked native profile.
  [Simulated assignments](../studio/tests/integration/test_native_prepared.py) exercise that path. Real image execution and recovery require separate evidence.
  Keep the [deployment restrictions](migration/image.md) in force.
- **Historical examples.** The [dated Studio redesign plan](../studio/docs/superpowers/plans/2026-11-09-shadcn-reference-redesign.md) references a local mockup absent from the import.
  Use the [browser checks](../studio/apps/web/e2e/reference-accessibility.spec.ts) for current UI review.
  The [wiki checks](../studio/tests/contract/test_wiki.py) resolve extensionless page names in the generated wiki.
  Treat upstream changelogs, benchmark results and design plans as records for their stated revision and environment.


## Archived settings parser

SRC-012 through SRC-015 record the behavior of the retired Python command parser. Inspect the [original parser tests](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/tests/test_cli_settings.py) at the import baseline. The C++ worker uses strict JSON recipes. Its queue tests do not certify Python flag precedence or YAML behavior.
