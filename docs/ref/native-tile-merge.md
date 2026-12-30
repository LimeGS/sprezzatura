# Native tile merge

[wf::flow::merge_tiles](../../engine/include/wf/tile_merge.hpp) consumes tiles
on a common axis-aligned grid. Tile origins and shapes use ZYX node order.
Fields use turns. Grid origin and spacing use XYZ micrometres. For a
prior on a different grid, supply `MergeOptions::prior_geometry`. For
an overlap join without a prior, pass an empty array.

## Support and storage

An absent mask marks all nodes as observed. Supply only zeroes and ones
in a mask. The output mask is the union of observed nodes. The result
reports separate counts for stored and observed nodes.

| Input at a node | Blend and seam statistics | Overlap fit eligibility |
| --- | --- | --- |
| Observed finite value | Included | Eligible |
| Finite value outside support | Included | Excluded |
| NaN outside support | Absent | Excluded |

A node without stored values has output value zero and a false mask.

## Joins

* `overlap` (default) fits four coefficients per tile. For known input
  signs, set `align_signs=false`. The default winding-surface mode
  synchronizes signs from physical gradients in observed intersections.
  It uses a maximum spanning forest, sparse shifted power iteration and
  deterministic single-tile flips. A coarse prior orients each component
  when it gives a usable gradient. The fallback order is radial XY, radial
  XYZ, dominant planar axis and canonical sign.
* `coarse` requires a prior. It subtracts a smoothed residual against that
  prior. It pools every four nodes per axis, applies a separable normalized
  Gaussian in physical units and interpolates back to the tile.
  `coarse_sigma_mm` defaults to 0.5 mm. Zero disables the correction.
* `none` blends without corrections.

All joins use linear face ramps of width `2 * overlap + 1` and report
corrected seam histograms. Optional global phase weights enable circular
phase calibration and enumeration of interior levels. The current
[implementation](../../engine/src/workflow/tile_merge.cpp) accepts weights in
[0, 1] on the global grid. The caller selects the weights and keeps the
array during the call.

## Overlap fit

The fit samples observed pairs on the global four-node lattice. Each
pair needs a minimum of 16 samples. The basis contains a constant and three
local normalized ZYX coordinates. The normal equations combine sparse
eight-column overlap contributions with two penalties.

- The ridge equals `1e-9` times the largest shared count.
- The tilt penalty equals `0.1` times each shared count.

The projected, diagonally preconditioned conjugate gradient solver removes
the shared level ambiguity per component. It verifies the assembled
relative residual at `1e-12`. Failure to converge raises an exception.

## Scope and evidence

The CPU API holds the output in memory. It permits at most 67,108,864
nodes per array, 65,536 tiles and 262,144 intersecting pairs. The
[scroll planner](../guides/field/native-scroll.md) has a separate tile limit. A merge
cannot certify convergence of a global field solve. On frustrated graphs,
the sparse sign heuristic and a dense eigensolver can select different
local optima.

The [CPU test](../../engine/tests/tile_merge.cpp) uses independent dense
least-squares results for two tiles on a 9 × 9 × 128 grid. The fixture
includes opposite signs, drift, missing support and a prior at half
resolution. Absolute tolerances are `3e-7` turns for fields and `1e-7`
for coefficients. The test also exercises disconnected and frustrated
components, a 257-tile chain, physical smoothing, missing nodes, invalid
shapes, masks, inputs and join options. The comparison excludes encoded
file bytes, checkpoint state and GPU execution.
