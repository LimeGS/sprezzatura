# Illustrated failure atlas

Use these synthetic diagrams to select a diagnostic check.
The examples illustrate possible symptoms. They do not establish a cause or an acceptance threshold.

![A trace jumps to an adjacent layer. A mask has a hole. A grid stretches. A sample reaches another sheet. A join shifts. A normal reverses.](atlas.svg)

The letters below match the diagram. A dashed line marks a suspect interval or a missing connection.
Keep each original result. Compare any corrected result in a separate workspace.

## A. The candidate changes sheets

**Inspect.** Map consecutive flat pixels back to the CT on both sides of the suspected transition.
Follow the surface in the CT. Does it stay on one physical layer or cross the gap?
Examine the local support, field gradient and fibre constraints near the contact.

**Try.** Isolate the crop. Compare the baseline with a [surface cell guard](../guides/surfaces/native-mesh.md#surface-cell-guards).
For predictions, examine [transverse profiles](../guides/surfaces/native-topology.md) for plausible neighboring layers.

**Recheck.** Compare removed nodes and retained coverage. Examine the transition again on registered CT sections.
A gap where a jump used to occur remains unresolved.

## B. The flat image has a hole

**Inspect.** Examine `mask.tif` first. Zero means missing geometry.
A valid geometry pixel with a zero layer mask lacks a sample at that depth.
Examine the original observation mask and whether the selected level crosses supported cells.

**Try.** For a depth-only hole, compare the zero offset with smaller signed depths.
For a geometry gap, check source chunks, support, cuts and `excised_nodes`.
Restore missing source data from a trusted copy before you calculate the result again.

**Recheck.** Use the [TIFXYZ masks](../ref/native-render.md) to compare coverage before and after the change. Compare the valid sample counts for each layer.
If a method bridges unobserved cells, label that region for review.

## C. Fibres appear stretched or bent

**Inspect.** Compare distances in the flat chart with distances on the 3D surface.
Before you change the solver, make sure the display aspect ratio is correct.
Read the UV distortion statistics. Look for flipped faces. For SLIM, examine `iterations`, `energy` and `converged`.

**Try.** Compare a smaller [connected chart](../guides/surfaces/native-surface-charts.md) with the original.
For a suitable seed, test [SLIM refinement](../guides/surfaces/native-slim-cpu.md).

**Recheck.** Compare the same source faces, local stretch, coverage and orientation.
A lower optimization energy can still leave unacceptable distortion.

## D. An adjacent layer enters the image

**Inspect.** Examine the signed offsets and units.
Locate the surface and the furthest layer sample on a CT section through the contact.
Look for a reversal of normal direction or a decrease in sheet spacing.

**Try.** Reduce the requested depth range on a separate export.
For the supported render path, evaluate the [clearance control](../ref/native-render.md).

**Recheck.** Compare `cleared_pixels`, layer masks and registered CT samples.
Before you interpret a feature, examine the evidence for an adjacent sheet.

## E. A seam appears across a join

**Inspect.** Determine whether the discontinuity exists in the field, the mesh or only the image.
For independent field tiles, compare common support, signs and offsets.
For spiral turns, compare the registered cut, physical pitch and radial gap.

**Try.** Resolve registration before a [tile merge](../ref/native-tile-merge.md).
For turns, examine the [open turn report](../guides/surfaces/native-spiral-quality.md) before you stitch the turns again.

**Recheck.** Examine the global residual for a merged field. For a stitched surface, examine continuity across each internal cut.
A smooth color blend can hide a geometric discontinuity.

## F. The apparent surface side changes

**Inspect.** Examine the acquisition axes, mesh winding, normal direction and offset order.
For a spiral, compare handedness and phase with the original [calibration](../guides/surfaces/native-calibration.md).

**Try.** Resolve the earliest inconsistent transform in a new recipe.
Keep all original coordinate planes intact.

**Recheck.** Map points on both sides of the transition to the CT.
Compare the two signed offsets with the zero layer.
Run the [surface audit](../guides/surfaces/native-surface-audit.md) on a supported product.

## Record an unresolved case

Keep a private record of the region, symptom, independent comparison, evidence and remaining uncertainty.
Before you select the region for more work, use the [review procedure](../operator/review.md).
