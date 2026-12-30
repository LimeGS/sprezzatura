# 6 · Evidence for a reconstructed sheet

Decide which evidence supports each scientific claim. Keep unavailable measurements visible in the report.

## Start with a counterexample

Take two adjacent layers A and B with independent labels.
Assume their expected signed separation is one normalized turn.
Suppose two points on each layer belong to the same local fibre.

| Hypothetical normalized field | A values | B values | Within-fibre change | Signed separation of means |
| --- | --- | --- | --- | --- |
| Ordered | 2, 2 | 3, 3 | 0 | 1 |
| Compressed | 2, 2 | 2.2, 2.2 | 0 | 0.2 |
| Constant | 2, 2 | 2, 2 | 0 | 0 |

All three fields agree along each fibre.
Only the first has the expected separation in this example.
If fibre drift decreases, also measure the layer separation.
The example illustrates a failure mode. It supplies no universal physical tolerance.

## Match the claim to the observation

| Claim | What to examine | Unresolved uncertainty |
| --- | --- | --- |
| A job completed | Producer, status, stage history and requested scope | A completed preparation can precede an unfinished solve. |
| A product is intact | [TIFXYZ inventory and masks](../ref/native-render.md) | Identify the source and producer independently. |
| A field solved the equations | [Saved global residual and anchors](../guides/field/native-sweeps.md) or the matching resident check | The observations and calibration can be incorrect. |
| A delivered surface agrees with the source | [Field error, support, geometry and CT replay](../guides/surfaces/native-surface-audit.md) | A locally consistent surface can follow an incorrect sheet. |
| A sheet follows the intended material | [Registered physical review](../pipeline/review.md), independent labels and separation controls | The review gives no result for unobserved regions and untested contacts. |

A small residual measures the equation defect.
A [certified algebraic bound](../ref/native-solve.md) addresses the difference from the mathematical solution under its assumptions.
To measure physical error, use observations that you obtained independently.
Neither numerical measurement determines ink detection accuracy.

## Design an independent evaluation

1. Define the acquisition, physical frame, crop, intended material and claim.
2. Before you select a model or its parameters, fix the evaluation groups.
3. Keep related fibres, overlapping regions and derived labels in the same group.
4. Record model training provenance and unresolved overlap.
5. Before you make measurements, select the metrics, units, acceptance limits and exclusion policy.
6. Compare candidates on the same initial reference set.
7. Record changes in coverage as a distinct result.
8. Examine close contacts, folds, seam crossings and unsupported samples on the source CT.
9. Keep the observation record apart from the run receipts.

The [evaluation split tools](../guides/models/native-evaluation.md) group related records from supplied metadata.
Missing lineage can leave hidden dependencies.
A held-out trace from the same CT can share acquisition errors.
A [correction fit](../guides/field/native-correction.md) and its held-out gain need independent physical controls.

## Report support and failure modes

Give the denominator with each fraction.
Use a fixed set of requested locations.
Record the counts for supported, unsupported, excluded and unresolved locations under the declared policy.
If you remove difficult regions, the measured error and the usable coverage can decrease.
Compare matched locations as one group and newly covered areas as a different group.

For turns, keep [radial gaps and reversals](../guides/surfaces/native-spiral-quality.md).
Two turns with no shared coverage provide no gap measurement.
For tiled products, a successful within-tile contact check leaves cross-tile contact open.
When applicable, use the separate [atlas contact check](../guides/surfaces/native-surface-audit.md).

Record the input identities, implementation revision, actual hardware and precision with the results.
Use the [evidence standard](../specification.md) to classify each comparison as mathematical, numerical, bitwise or empirical.
A synthetic example, a CPU result and a GPU measurement each have distinct scopes.
[Release qualification](../migration/qualification.md) has more requirements.

Go to [technical verification](../pipeline/verification.md), [physical review](../pipeline/review.md)
or the [handbook index](README.md).
