# Documentation delivery plan

This plan describes the open-source research portal for the checkout based on `76cfe01`.
Use the [handoff](../migration/STATUS.md) for results and missing evidence.
This plan does not change scientific acceptance criteria.

## Outcome and scope

A new operator can reconstruct a synthetic sheet, examine its layers and identify what still needs physical review.
An experienced operator can select a workflow from available inputs, estimate resource needs and recover interrupted work.
A scientist can trace each product to assumptions, units and evidence.
An integrator can reproduce the same demo with the executable or a library.
A maintainer can find the interface, implementation and check for a change.

Keep the current Markdown paths and the GitHub Pages publication workflow.
Keep Doxygen at `reference/` and narrative references at `ref/`.
Keep the standalone C++ distribution independent of the portal build.
The English editorial profile adapts ASD-STE100 Issue 9. It makes no conformity claim.

## Baseline inventory and risks

The baseline has 145 Markdown sources under `docs/`. This set includes 70 task guides, five tutorials and seven explanatory pages.
The native catalogue points from 86 entries to 44 files.

A shared guide cannot identify each option at a glance.
The former map puts historical results next to active instructions.
The SDK reference starts with remote services before it describes installation.
The integrated Studio sources include screens from a retired deployment.

Keep all guide links, requirement identifiers, prior evidence and public spellings.
Use synthetic examples and diagrams. Keep scans, coordinates from real subjects, weights and credentials outside Git.
Keep experiment results separate from current operating instructions.

## Delivery sequence and acceptance

| Work | Expected product | Observable acceptance | Regression to prevent |
| --- | --- | --- | --- |
| 1. Inventory and navigation | Eight destinations, entry by input, complete guide index and separate archive | Follow a link from the home page to each manual. Compare the navigation against each Markdown source. | An orphan, duplicate page or link to an obsolete default |
| 2. Daily operation | First run, native Studio walkthrough, own CT, monitoring, export and diagnosis | On the synthetic example, locate the central TIFF, geometry mask and paired depth masks. Identify the next step after a pause. | A successful process implies physical acceptance |
| 3. Advanced work | Method selection, calibration, constraints, resource decisions and reproducibility | Start with a verified field and locate the procedure to export several levels without a new solve. | A change to an input reuses an incompatible checkpoint |
| 4. Pipeline and science | Nine stage pages and six scientific chapters | Trace a flat pixel through its mask and frame to CT. Distinguish level, turn, numerical residual and evidence of sheet identity. | Optional inference becomes compulsory or units change across an interface |
| 5. Integrations | CLI, Python, C and C++ examples, service discovery and internal architecture | Compare the synthetic workflow across interfaces in separate directories. Examine lifetime, error and cancellation rules. | The local MCP server inherits Studio permissions or operation names |
| 6. Reference | Command pages, SDK signatures, format and recovery references | Compare generated coverage with the catalogue and Python source. Keep the generated tree out of Git. | Missing options, false defaults, stale symbols or a Doxygen path collision |
| 7. Maintenance | Editorial rules, provenance labels, review checklist and build checks | Reject an invalid catalogue entry, a missing guide and an omitted page. Run the rendered link audit. | Historical evidence becomes a current capability claim |

After you define the entry paths, use independent worktrees for steps 2–5.
Integrate the branches before the final checks. Resolve differences against the owning interface.
Use the [specification standard](../specification.md) for any proposed contract change.

## Verification and publication

1. Review the scoped diff against the baseline. Examine the source of each numerical limit.
2. Run the [documentation checks](../api.md) and the synthetic examples. Record the tested platform.
3. Run the [repository checks](../../CONTRIBUTING.md). Use a new directory for each packaging attempt.
4. Request an independent review of the scientific claims and tool changes. Recheck affected paths after corrections.
5. Record results and missing evidence in the handoff and [state](../../records/state.json).
6. Use the existing gated Pages workflow after review and merge. Keep deployment approval separate from a successful build.

For a rollback, restore the previous reviewed documentation and build configuration together.
Rebuild the site from its pinned dependencies. Do not change run directories or migrate scientific data.
