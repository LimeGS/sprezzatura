# Align observations and constrain the field

Use this guide to prepare a field solve from calibrated CT, predictions or fibre measurements.
A **prediction** becomes an **observation** after conversion to the field grid.

## Register the inputs

1. Record each acquisition and source resolution separately.
2. Examine the frame, axis directions, first sample position and spacing of each array.
3. Convert corresponding locations to physical XYZ positions in µm.
4. Compare at least the corners and an interior landmark on the CT and each map.
5. Compare the support masks over the target region.

For example, the XYZ spacing is `[2,3,5]` µm and the XYZ origin is `[10,20,30]` µm.
The ZYX index `[4,6,8]` then represents XYZ position `[26,38,50]` µm.
An array transpose alone cannot correct an origin error.

Use [calibrated prediction sampling](../guides/models/native-resample.md) for a supported map on a different lattice.
`scroll prepare` expects aligned arrays. After you resample the arrays, examine the overlap again.
If frames differ by an unknown rotation or reflection, stop and resolve registration first.

## Select the evidence

Select one main source for [disk preparation](../guides/field/native-prepare-grid.md).

| Source | Use | Check |
| --- | --- | --- |
| `ct` | Classical observations on one calibrated volume | Compare the selected intensity threshold with representative CT sections. |
| `presence` | Aligned probability and optional validity arrays | Examine lost support near invalid samples. |
| `winding` | Aligned probability, normal and phase arrays | Examine XYZ component order, normal sign and phase. |
| `winding_manifest` | Published winding tiles | Examine the tile hashes, overlaps, sign synchronization and treatment of air windows. |

For on-demand inference, start with the [native worker and trusted pins](../guides/field/native-networks.md).
Use the [WSM v3 stream](../guides/field/native-winding.md) for winding predictions.
Use the [fibre stream](../guides/field/native-fibres.md) for horizontal and vertical traces.
The current worker accepts explicitly pinned Qual V2 weights. Production qualification remains open.

Keep model weights outside Git. Examine the worker identity, checkpoint digest, precision and actual device in the receipts.
An all-zero region can represent either air or missing data. Compare the skipped windows with the acquisition inventory.

## Add constraints deliberately

Start with a baseline without the extra constraint. Use a new workspace for each comparison.

| Information | Input | Diagnostic |
| --- | --- | --- |
| Known field value | `fixed` | Examine the value, units and anchor error. |
| Initial estimate | `initial` | Examine its lattice. An initial estimate alone does not fix an arbitrary additive offset. |
| Reference field | `reference` and `reference_weight` | Record the weight and any shared data with the evaluation set. |
| External fibre traces | [`fibres.afv`](../guides/field/native-afv.md) | Before import, close the archive writer. Examine the source frame. |
| Same-fibre pairs | [`fibres.fibre_pairs`](../guides/field/native-fibre-pairs.md) | Supply the source CT origin and spacing. Examine pairs crossing folds. |
| Two-channel probabilities | [`fibres.qual`](../guides/field/native-qual-workflow.md) | Examine vertical and horizontal channel order, layout and pooling. |
| Explicit sparse relations | [`constraints`](../ref/native-solve.md) | Examine node indices, targets, group IDs and units. |

For disk preparation, select `fibres` or `constraints` for those rows.
Huber sweeps with `solver.robust_delta` require ungrouped rows.
Trace the selected configuration into `complete/solve.json`.
After the solve, compare `pair_rows` and `stencil_rows` with the intended inputs.
Investigate an unexpected zero before extraction. Row counts alone cannot show that the constraints are correct.

## Check drift before a correction

Use [`correct-field`](../guides/field/native-correction.md) with `apply` omitted for a diagnostic fit.
Keep the source field and support. Examine the held-out chain count, decision lag and uncertainty interval in `SATISFACTION.json`.
If the decision is `NO_GAIN`, keep the baseline.
If the decision is `GAIN`, evaluate a separate corrected output against the source CT and independent evidence.
Keep the original mask with the corrected field.
