# Scientific handbook

Read the assumptions for a reconstructed sheet. Use the [pipeline](../pipeline/README.md) for the procedures.

Sprezzatura estimates a continuous layer coordinate from a CT volume and optional predictions.
A surface at a chosen coordinate is a hypothesis about the material.
All images from this surface depend on that hypothesis.

## Reading path

| Chapter | Question | Practical decision |
| --- | --- | --- |
| [1 · Foundations](foundations.md) | Where is a sample in the original scroll? | Before you combine inputs, make sure that the physical positions agree. |
| [2 · Observations](observations.md) | What constrains the field? | Select gradients, fibre evidence and weights. |
| [3 · Field equations](field.md) | How does the solver reconcile measurements? | Select the objective, gauge and stopping rule. |
| [4 · Surfaces](surfaces.md) | Which sheet does a level select? | Distinguish local levels from calibrated turns. |
| [5 · Flattening and rendering](flattening.md) | Which CT position produced a pixel? | Examine distortion, normals, depth and support. |
| [6 · Validation](validation.md) | What does each measurement establish? | Record the evidence. Identify unresolved uncertainties. |

## Notation

This handbook uses `W` for the **raw native field**.
It uses `w = W / sheet_step` for the coordinate in turns.
Some [Core descriptions](../../components/core/docs/METHOD.md) name the normalized coordinate `W` and the raw potential `phi`.
Before you compare formulas, examine the units.

Use the [glossary](../glossary.md) for shared terms and the [technical reference](../ref/README.md) for interface details.
The [numerical contracts](../specs/science.md) and [volume contracts](../specs/volume.md) define the acceptance criteria.
The examples show the mathematics. They do not set new thresholds.
