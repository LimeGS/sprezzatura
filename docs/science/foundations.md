# 1 · From a CT sample to physical space

Understand the coordinate system before you combine a volume, a prediction map and a surface.

## Why the image is difficult to interpret

A rolled papyrus sheet can pass through one CT section many times.
Folds and close contacts can place distant parts of the sheet in adjacent voxels.
CT supplies sampled intensities. A voxel contains no explicit sheet identifier.

Locally, an ideal layer coordinate varies little along a sheet and increases across successive layers.
The diagram shows a small calibrated patch with a constant orientation.
The numbers show example values in turns.

```text
                       along the sheet →
candidate A        2 ────── 2 ────── 2
across the layers  ↓
candidate B        3 ────── 3 ────── 3
```

The gap in the sketch represents a change of one turn.
The physical distance between the surfaces can vary.
A fold can change the direction of the local normal.
For a full spiral, also specify an angular convention.

## Map an array index to a position

For an axis-aligned native grid, let `o` be the center of the first sample in XYZ micrometres.
Let `s` be its positive XYZ spacing. Scalar storage follows ZYX order.
For zero-based indices the physical point is

```text
volume[z, y, x]  →  p = (ox + x·sx, oy + y·sy, oz + z·sz)
flat index in C order = (z·Y + y)·X + x
```

No half-voxel shift enters this formula.
If a level starts at a different sample, use its own origin.
For a registered world point, subtract the grid origin.
Then divide each component by its spacing to get the fractional indices.

### Worked crop

Take origin `(10, 20, 30)` µm and spacing `(2, 3, 5)` µm.
A crop begins at array index `[4, 2, 7]` in ZYX.
Its first sample has physical position `(24, 26, 50)` µm.
For a newly stored crop this becomes its origin.
Array index `[0, 0, 1]` in that crop gives `(26, 26, 50)` µm.

Compare this result with the position at full-array index `[4, 2, 8]`.
If you exchange X and Z, the array can have the expected shape but an incorrect physical position.
If an API keeps full-array indices, it uses the source origin.

## Connect several grids

A prediction can use coarser spacing than its acquisition CT.
The field can use a third spacing.
Before you evaluate a prediction at a field node, register all three grids in physical space.
Resampling does not change the units of a gradient in field units per micrometre.
The grid step enters later, when the solver constructs edge increments.

A TIFXYZ coordinate plane uses **output voxel units**.
Before you compare the result with physical CT coordinates, apply the metadata transform.
The output origin can differ from the CT origin.

## Implementation and evidence

- [Array reader](../../engine/include/wf/arrays.hpp) and [array fixtures](../../engine/tests/arrays.cpp) cover numeric storage.
- [Resampling](../guides/models/native-resample.md) and [calibration tests](../../engine/tests/resample.cpp) cover distinct aligned lattices.
- [Grid operators](../ref/grid-operators.md) define physical interpolation and support.

Go to [calibration](../pipeline/calibration.md) or continue to [observations](observations.md).
