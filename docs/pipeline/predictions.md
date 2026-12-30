# 02 · Predict orientation and trace fibres

Use this optional stage to derive evidence from a calibrated CT volume.
For a classical run, go directly to [preparation](preparation.md).

## Inputs and outputs

Use a supported CT array and a trusted checkpoint for each model.
The winding path also needs the planned windows. Keep source weights outside Git.

| Path | Product | Downstream use |
| --- | --- | --- |
| [Winding Surface Model](../guides/field/native-winding.md) | `winding_tiles.json`, `winding_receipt.json` and referenced records | Prepare observations from phase, normals and confidence |
| [Fibre stream](../guides/field/native-fibres.md) | `fibres.bin` and `fibres.json` | Examine curves or supply fibre directions to a compatible extractor |
| [Ridge pairs](../guides/field/native-fibre-pairs.md) | `pairs.bin` when the ridge tracer has nonempty `pair_lags_um` | Add same-fibre constraints to the field solve |

## How it works

![The normal points across the bands. The false trace crosses to the next band.](../assets/pipeline/predictions.svg)

The normal points across the bands. The false trace crosses to the next band.

[Enlarge the diagram](../assets/pipeline/predictions.svg) · [Test step 02](../notebooks/patch.ipynb)

**Related notebooks** · [Fibre traces](../../notebooks/01_inference/01_fibres_ridge_and_qual.ipynb) · [Winding predictions](../../notebooks/01_inference/02_winding_surface_scroll.ipynb)

### Real CT example

WSM v3 processes one window for the 17 × 80 × 80 crop. Compare the probability map with the center plane.
The control moves the prediction six columns to the right. The array shape stays the same.
On the shared part of plane 8, the mean absolute change in probability is 0.1192.

The reference solve uses the classical CT route.

[Replay step 02 on PHerc0139](../notebooks/real-ct.ipynb) · [Show private figures](../notebooks/README.md#replay-a-real-crop)

<div data-ct-stage="predictions"></div>

### Method

A dark gap can indicate a boundary or damage to the sheet.
We use two different clues to estimate which locations belong together.

- The winding model estimates a local phase and a normal in CT windows that contain material.
  The normal describes the direction across layers. Changes in phase help estimate how fast the layer coordinate changes.
  Adjacent windows can disagree about the sign. The [winding stream](../guides/field/native-winding.md) uses their overlap to select consistent signs.
- The [ridge tracer](../guides/field/native-ridge.md) finds narrow peaks in the fibre probabilities and links their centers.
  A trace along a sheet can connect points that should have similar field values.
  On the ridge pair route, each selected pair supplies a constraint on the difference between two field values.

An isolated window has no overlap evidence for its sign relative to the other windows.
A trace that crosses a contact can connect two different sheets.
Examine these regions on the CT before you give the predictions more weight.

### Worked example

In the [example patch](README.md#follow-one-patch), suppose the layers face positive X.
A fibre extends along Y from `(27, 26, 55)` to `(27, 32, 55)` µm.
If the fibre stays on one sheet, W changes very little between those points.
This pair alone gives no estimate of the distance to the next sheet along X.

## Procedure

1. Examine the [native worker and checkpoint pins](../guides/field/native-networks.md).
2. Match the CT level, spacing and window positions to the selected plan.
3. Select the supported device and precision for each worker.
4. Run `winding`, `fibres` or both according to the required products.
5. Compare the recorded worker, checkpoint, device and window counts with the plan.
6. Examine predicted support and traces on the source CT before you use them.

### Select a prediction route

Use this CPU example for the [PHerc0139 fixture](../tutorials/native-real-crop.md).
Use its local `ct.npy` and the pinned [WSM v3 checkpoint](../guides/field/native-networks.md#winding-surface-v3).
Set `WF_WSM_MODEL` to its path and `PIN` to its expected SHA-256. Use a new output path.

```sh
sprezzatura reconstruct --ct ct.npy --voxel-um 9.362 --wsm "${WF_WSM_MODEL:?}" --wsm-sha256 "${PIN:?}" --device cpu --wsm-ratio 1 --until winding --output model
```

The ratio of 1 keeps the CT pitch for the prediction grid. The command stops after the winding product.
Examine `model/winding/winding-surface/winding_tiles.json`.
For an existing `model/winding/winding-surface/PLAN.json`, use `winding` with `--output model/winding`.
For `fibres`, supply a new output directory and expect `TRACED`.

| Fibre setting | When to use it |
| --- | --- |
| `tracer: ridge` | Default for links between measured centers. Use near-isotropic samples. The largest pitch can exceed the smallest by at most 5%. |
| `pair_lags_um` | For ridge pairs, start with the default arc lengths of 250, 500, 1000 and 2000 µm. Use an empty list for traces alone. |
| `tracer: qual` | Use for comparison with the pooled Qual method. Omit `pair_lags_um` and `sheet_spacing_um`. |

For custom ridge lags, use at most eight values in increasing order.
The minimum is twice the largest sample pitch. The maximum is 100,000 µm.
Examine long traces for crossings before you use their pairs.

## Variants

[Imported predictions](../guides/models/native-prediction.md) can bypass inference.
Use the declared encoding and channel order. Keep the prediction grid separately from the CT grid.
For an existing [AFV archive](../guides/field/native-afv.md), keep its source calibration.
A curve file and a file of field constraints have different formats.

## Check and recover

For `winding`, expect `READY` and a matching manifest and receipt.
An interrupted run can reuse validated windows with the same identity.
Keep a damaged publication for diagnosis. Start a new plan for changed inputs.
For `fibres`, a stopped run has no completed receipt. Restart in a new directory.

Review the [prediction model](../science/observations.md), [winding tests](../../engine/tests/winding_stream.cpp)
and [fibre tests](../../engine/tests/fibre_stream.cpp).
A supported checkpoint has no implied physical accuracy or production qualification.

**Next** · [Prepare observations](preparation.md).
