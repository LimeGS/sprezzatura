# Research status and qualification

**Private research candidate. Hold production.** No release has production qualification.
Use this page to separate documentation currency, test evidence and deployment decisions.

| Decision | Authority |
| --- | --- |
| Can I run this operation here? | Installed build, [diagnostics](../ref/diagnostics.md) and [Studio discovery](../guides/studio/architecture.md) |
| Did a run pass its numerical checks? | Receipts from that run and the [applicable contracts](../specification.md) |
| Does this reconstruction follow one physical sheet? | Independent [physical review](../operator/review.md) of the original scan |
| Can I generalize the measured speed? | [Paired measurement protocol](../migration/benchmarks.md) and measured configurations |
| Is deployment authorized? | [Release checklist](../migration/native-studio.md), [campaign](../migration/qualification.md) and [current handoff](../migration/STATUS.md) |

## Read the page labels

**Current** identifies instructions for the candidate. Individual options can still be experimental.
**Experimental** identifies a study or pilot. Check its data, revision and evidence limits.

**Deprecated** identifies a retained interface with a documented replacement.
**Historical** identifies material scoped to an earlier revision or recorded result.
**Proposed** identifies a plan that cannot establish implemented behavior.

The [model worker](../guides/field/native-networks.md) accepts explicitly pinned Qual V2 and WSM v3 checkpoints.
Neither has production qualification. Published WSM v1 and v2 checkpoints remain retired.
Historical GPU measurements do not validate a new model, machine or complete scroll.

## Gather evidence

Record the input revision, recipe, executable or library identity, device, result and unresolved questions.
Keep original records outside Git. Redact logs and use synthetic inputs for shared examples.
Follow the [specification evidence format](../specification.md#attach-evidence) for contract checks.
Use the [archive](../archive/README.md) to investigate a previous result.
