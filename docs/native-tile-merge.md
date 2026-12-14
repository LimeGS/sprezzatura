# Native tile merge

`wf::flow::merge_tiles` consumes tiles on a common axis-aligned grid. Tile origins and shapes are in ZYX node order. Field values are in turns. The physical grid origin and spacing are XYZ micrometres. Pass an empty prior when none is available. A prior on a different grid needs `MergeOptions::prior_geometry`.

An absent mask treats all nodes as observed. A mask must contain zeroes and ones. A finite value outside observed support contributes to blending and seam statistics. A masked NaN is absent. The output mask is the union of observed nodes. Stored and observed counts are reported separately. Nodes with no stored value are zero with a false mask.

## Joins

* `overlap` fits four coefficients per tile. Set `align_signs=false` when the input signs are already known. The default winding-surface mode synchronizes signs from physical gradients in observed intersections. It uses a maximum spanning forest, a sparse shifted power iteration and deterministic single-tile flips. A coarse prior orients each component when it gives a usable gradient. The fallback order is radial XY, radial XYZ, dominant planar axis and canonical sign.
* The fit uses observed pairs sampled on the global four-node lattice with at least 16 samples per pair. The basis is constant plus local normalized ZYX. The normal equations combine sparse eight-column overlap contributions, a ridge of `1e-9` times the largest shared count and a tilt penalty of `0.1` times each shared count. Projected diagonally preconditioned conjugate gradients remove the shared level ambiguity per component and verify the assembled relative residual at `1e-12`. Failure to converge raises an exception.
* `coarse` subtracts a smoothed residual against the prior. It pools every four nodes per axis, applies a separable normalized Gaussian in physical units and interpolates back to the tile. Zero sigma disables the correction.
* `none` blends without corrections. All joins use linear face ramps of width `2 * overlap + 1`, and report corrected seam histograms. Optional global phase weights enable circular phase calibration and enumeration of interior levels.

## Scope and evidence

This CPU API holds the output in memory. It permits at most 64 Mi nodes per array, 65,536 tiles and 262,144 intersecting pairs. It expects global phase weights to have been selected by the caller. The merge does not certify a global field solve. The sparse sign heuristic can choose a different local optimum on frustrated graphs from a dense eigensolver. Encoded file bytes, checkpoint state and GPU execution are outside this numerical test.

`tests/native/tile_merge.cpp` freezes independently computed dense least-squares results for a two-tile 9 × 9 × 128 fixture with opposite signs, drift, missing support and a prior at half resolution. The field tolerance is 3e-7 turns and coefficient tolerance is 1e-7. It also exercises disconnected and frustrated components, a 257-tile chain, physical smoothing, missing nodes, invalid shapes, masks, inputs and join options.
