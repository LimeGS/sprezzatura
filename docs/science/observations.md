# 2 · From predictions to observations

Understand how local CT patterns, model outputs and traced fibres contribute different evidence to the same field.

## Across and along the sheet

Suppose `n` is the oriented unit normal toward increasing layer number.
Let `ρ` denote the local density of turns per micrometre.
For a locally parallel stack, an idealized gradient is

```text
∇w ≈ ρ n                    turns per micrometre
∇W ≈ sheet_step · ρ n       raw units per micrometre
∇W · t ≈ 0                  for a unit tangent t along a layer
```

A local orientation axis permits two signs.
A predicted normal alone also leaves the density unspecified.
Inconsistent signs between overlapping regions can make two plausible measurements cancel.

## Build a target

**Classical CT.** The [native observation adapter](../ref/native-observations.md) uses a threshold to separate intensities.
The default calibration estimates that threshold from sampled patches.

Spatial derivatives measure intensity change.
A structure tensor aggregates local gradient directions and supplies a candidate axis.
The method uses crossings along this axis to estimate layer density.
It measures coherence and applies a planar or radial orientation rule.

A strong edge can also come from a break or a void.

**Winding predictions.** The aligned adapter uses probability, an XYZ normal and phase in turns.
Physical differences of phase supply a rate of change.
The adapter orients the local axis and combines derivative information with its projection on that axis.

Overlapping tiles can supply relative sign evidence.
A disconnected overlap graph can leave relative orientation uncertain.
A shared sign does not determine the additive zero of the reconstructed field.

**Frozen products.** A map can encode probability, a direction, phase or a different feature.
Before conversion, read the [channel definitions](../guides/models/native-prediction.md).
A normalized probability and a gradient component have distinct domains and units.

The result at each node includes a target vector, a positive weight and an observation mask.
The mask describes support. A small background weight can affect a solution in an unobserved region.
A finite W at such a node gives no evidence of a CT observation.

## Add fibre constraints

The [ridge tracer](../guides/field/native-ridge.md) detects local maxima across predicted fibre directions.
It connects these centers to make curves.
A useful local hypothesis is that two points on the same fibre have similar field values.

For off-grid points `p` and `q`, let `B(p)` and `B(q)` be trilinear interpolation rows.
A same-fibre penalty with weight `λ ≥ 0` has the form

```text
λ · ((B(p) − B(q)) W)²
```

Each row evaluates the field at one physical point.
If you add the same constant to all values of W, the difference stays the same.
Thus the pair cannot fix the absolute field offset.

A trace can cross into a different layer. A large weight on this error encourages a false connection.
[Pair screening](../guides/field/native-fibre-pairs.md) can examine endpoint disagreement and changes along the path.
A path with insufficient evidence can escape that test.
Examine movement across sheets independently of agreement along a fibre.

## Add a separation hypothesis

A [directed relation](../guides/field/native-coherence.md) asks two locations to differ by at least a declared number of sheets.
For a minimum separation of `m` sheets from `a` to `b`, the shortfall in raw units is

```text
max(0, m · sheet_step − (W(b) − W(a)))
```

When the separation is at least `m` sheets, the quadratic penalty for this shortfall is zero.
The resident relations solver supports these lower bounds.
Record the source of the ordering. A constraint from predicted geometry cannot also serve as independent physical evidence.

## Implementation and evidence

- [Observation code](../../engine/src/workflow/observations.cpp) and [tests](../../engine/tests/observations.cpp) cover calibrated targets, support and sign changes.
- [Fibre pair conversion](../../engine/src/workflow/fibre_pairs.cpp) and [tests](../../engine/tests/fibre_pairs.cpp) cover physical rows.
- [Prediction import example](../guides/field/native-winding-import.md) illustrates overlapping tiles with opposing signs.

Go to [preparation](../pipeline/preparation.md) or continue to [field equations](field.md).
