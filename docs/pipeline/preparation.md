# 03 · Prepare observations

Convert calibrated inputs into the target gradient, weights and support for the field solver.

## Inputs and outputs

For `scroll prepare`, select one source from `ct`, `presence`, `winding` or `winding_manifest`.
Supply optional constraints separately.
The [disk preparation](../guides/field/native-prepare-grid.md) workspace records the input identities in `PREPARE.json`.

| Output under `complete/` | Content |
| --- | --- |
| `target.npy` | ZYX grid with a trailing XYZ gradient in raw field units per micrometre |
| `weights.npy` | Positive weight at each node |
| `observed.npy` | Binary observation support |
| `solve.json` | Prepared solver request with references to the arrays and selected terms |

## How it works

![With one raw unit per turn, the arrows have half the correct length for this recipe.](../assets/pipeline/preparation.svg)

With one raw unit per turn, the arrows have half the correct length for this recipe.

[Enlarge the diagram](../assets/pipeline/preparation.svg) · [Test step 03](../notebooks/patch.ipynb)

**Related notebooks** · [Field from Drive](../../notebooks/02_field/05_build_field_from_drive.ipynb)

### Real CT example

The classical method finds 64,085 observed nodes. All 108,800 weights are positive.
If you use a positive weight as the support test, you admit 44,715 extra nodes.
The viewer counts one plane at a time. On plane 8, it shows 4,397 observed nodes and 2,003 extra nodes.

[Replay step 03 on PHerc0139](../notebooks/real-ct.ipynb) · [Show private figures](../notebooks/README.md#replay-a-real-crop)

<div data-ct-stage="preparation"></div>

### Method

The solver needs a direction and a rate of change at each grid node.
The [classical CT method](../science/observations.md) separates material from background with an intensity threshold.
It combines local gradients of the binary material map to estimate the axis across the layers.
Crossings along that axis give an estimate of layer density. An orientation rule selects the sign.

With winding predictions, the adapter estimates the change in phase per unit distance.
It uses the normal and prediction confidence to adjust the direction of that change.
The result on either route is a target vector in the physical frame.
The weight controls the influence of the target. The mask records where observations support it.

### Worked example

Use one turn in 8 µm along positive X and `sheet_step = 2` raw units per turn.
The [example patch](README.md#follow-one-patch) has no change along Y or Z.

```text
X rate = 2 raw units / 8 µm = 0.25 raw units/µm
target vector in XYZ = (0.25, 0, 0)
```

This rate describes a local change. It cannot tell us the value of W at the first node.
The [field solver](field.md#how-it-works) needs a reference for that value.

## Procedure

1. Examine the grid, calibration and source paths. Resolve relative paths from the recipe directory.
2. Align each observation source with the solution lattice.
3. Select the required [constraints](../ref/native-solve.md). Examine the units of each weight and target.
4. Run `scroll prepare` with a new output path. Use the [sample recipe](../guides/field/native-prepare-grid.md) to test the procedure.
5. Examine the support across the intended surface region.
6. Keep the entire prepared workspace available to the solver.

### Select a disk input

For the [disk recipe](../guides/field/native-prepare-grid.md), use a new directory for `grid`.

```sh
sprezzatura scroll prepare --config scan.json --output grid
```

| Source key | When to use it | Setting to check |
| --- | --- | --- |
| `ct` | No prediction is available. | Omit `threshold` for the Otsu estimate. Supply a number only for a known intensity scale. Samples above the threshold count as material. |
| `presence` | A registered probability map identifies material. | For invalid samples, include `validity` with the map. Examine support near the excluded region. |
| `winding` | One aligned set of probability, phase and normal arrays is available. | Use `sign` of 1 or −1 for the measured orientation. Examine the normal directions on several sections. |
| `winding_manifest` | The WSM stream supplied an archive of windows. | Keep the manifest with its matching tiles. Examine the frame and tile digests. |

For winding inputs, use `winding_confidence_weights` to vary weights with prediction confidence.
For a single map, omit `winding.confidence_weights` when you use the top-level key.
The default is `false`. Set it to `true` only after you examine the confidence distribution.
Use `unobserved_weight` above zero and at most 1 to control the contribution outside support.
It cannot replace the binary observation mask.

## Variants

The native `run` workflow can include its own `prepare` stage.
Use [calibrated prediction sampling](../guides/models/native-resample.md) for a supported resident recipe with a different observation grid.
The disk preparation command expects aligned input. It does not run inference or resample misaligned maps.

## Check and recover

A `COMPLETE` preparation makes the solver request available. It gives no convergence decision.
Make sure that the request references the expected optional terms.
A low weight still contributes to the equations, even where the mask is zero.

To resume a paused disk preparation, remove its `STOP` marker after the writer exits.
Repeat the same command. A changed source needs a new workspace.

See [observation construction](../science/observations.md), [implementation](../../engine/src/workflow/prepare_grid.cpp)
and [preparation tests](../../engine/tests/prepare_grid.cpp).

**Next** · [Solve the field](field.md).
