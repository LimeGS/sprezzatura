# Native prediction adapters

[The C++20 API](../../../engine/include/wf/prediction.hpp) accepts frozen model
outputs already aligned on a regular lattice. It runs without Python, CUDA,
model weights or a CT volume. The caller supplies physical XYZ spacing in
micrometres and handles any model-specific sampling, cropping and inference.
All probability values must be finite in [0, 1]. A validity mask is a boolean
ZYX array on the same lattice. All products must be finite even under a mask.

Keep input buffers unchanged during each call. The caller owns the returned
arrays. The decoder reports invalid input through an exception.
For different physical lattices, use [calibrated sampling](native-resample.md).

## Qual fibre probabilities

Pass the layout explicitly to `qual_channels`. Both layouts use vertical then
horizontal channels. `ZYX2` stores adjacent pairs and `2ZYX` stores complete
volumes consecutively.

The result always uses `2ZYX` and keeps the input
dtype. No dimension identifies channel order reliably when both ends have
extent two. In a recipe, specify `"layout": "ZYX2"` under `fibres` for
interleaved pairs. The default for existing recipes is `2ZYX`.

## Lasagna

Supply matching ZYX arrays for `grad_mag`, `nx`, `ny`, `cos` and mandatory
`validity`. Use nonnegative `grad_mag` and encoded values in [0, 255]
for `nx`, `ny` and `cos`. Both `encode_scale` and `grad_mag_factor` must be positive finite
numbers. Use the input pitch corresponding to these full-resolution maps.

1. `decode_lasagna` decodes X and Y about 128 with divisor 127. It reconstructs
   the positive Z hemisphere, clipping a negative squared remainder to zero
   before normalization.
2. Divide each component by the corresponding input pitch and take the vector
   length. Density in turns per micrometre equals this length times
   `grad_mag * (grad_mag_factor / encode_scale)`. Normalize the physical
   direction. The decoder returns `surface_phase = cos / 255`.
   This normalized intensity differs from Winding Surface phase in turns. A masked or zero-gradient node
   has no support and zero values in each output.
3. `lasagna` applies [field calibration](../../ref/native-observations.md) to density
   and normals. The target is a signed physical gradient scaled by
   `sheet_step`. Surface phase remains available separately from the decoder.

## SD2 or Qual surface presence

`from_presence` takes a single ZYX probability map and optional `validity`.
A sample at or above 0.5 is material, including the historical round-to-even
tie at 127.5. The native CT structure tensor and sheet crossing filters run
on that mask with replicated edges. A missing sample excludes each output
within 40 nodes on each axis.

The adapter applies the validity window in
three linear passes before global orientation. The input and result are resident,
and these passes use two additional bytes per node. Both field preparation
routes require at least two samples per axis and reject empty support.
Fibre tangents are a separate product.

## CPU checks

[Native tests](../../../engine/tests/prediction.cpp) cover channel order, the
threshold tie, a mask hole spanning two processing tiles, anisotropic spacing,
support and invalid products. A development comparison against the historical
`decode_observations` exercised all 65,536 pairs of byte-valued X and Y with
spacing (1.5, 2.75, 3.75), varying gradients, phases and validity. Density,
normals, support and phase matched exactly on this CPU. The tests also freeze
oriented targets from a small Lasagna volume and a padded SD2 presence probe.
These synthetic checks leave real-volume accuracy and model inference
validation open.
