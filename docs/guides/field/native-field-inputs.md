# Prepare field inputs in C++

Use [field_inputs.hpp](../../../engine/include/wf/field_inputs.hpp) in the
`wf::flow::field_inputs` namespace. Keep source files immutable during
each call. Use a private local directory with space for staged files.
The functions that write files require a new file name in an existing
directory. They never overwrite a previous result.

## Grid and surface data

- `grid_shape` accepts XYZ bounds and positive XYZ spacing. The high
  bound is exclusive. The returned shape is ZYX. An optional declared
  shape must agree with the bounds within four units in the last place.
- `high_xyz` returns the coordinates of the last node. `endpoint_grid`
  uses a maximum pitch and preserves the two endpoints on each axis.
- `load_centerline_points` reads the optional orientation declaration.
  It checks the frame and a supplied digest. An empty result means the
  dataset has no declared centerline.
- `tiles_from_volume_sources` takes resident scalar channels in a common
  frame. Supply three normal channels in XYZ order. Supply one array per
  optional embedding channel. It crops the phase grid with a two-node
  halo, samples the channels and aligns the normals to phase.
- `sample_surface_probability` accepts a scaled source or overlapping
  probability tiles. It checks coverage. The tile path filters weighted
  probabilities and feather weights separately before downsampling.
  Pass an array of ones for uniform weights. Use consistent physical
  units for source and destination grids.

## Direct fibre observations

Use physical XYZ points and the same [grid](../../ref/grid-operators.md) as the
field solver. Supply at least two nodes per axis. An optional flat ZYX mask
requires support at each corner with a positive interpolation weight.

| C++ call | Owned output |
| --- | --- |
| `sample_matrix` | A sparse trilinear sample matrix with unit row weights and zero targets. |
| `pair_stencils` | Sixteen slots per row for the difference between two supplied endpoints. |
| `consensus_stencils` | Eight slots per observation. Each row weight equals its length times its multiplier. |
| `canonical_rows` | The original slot layout with repeated coefficients folded into the first occupied slot of each node. |
| `concat_stencil_constraints` | Original slots padded with zeros to the widest input. Each block has separate group labels. |
| `quadratic_rows` | Sorted compressed sparse row (CSR) arrays with zero entries removed. Labels are compacted in ascending order. |
| `combine_constraints` | Stacked CSR blocks with independent group namespaces. An empty block list returns no value. |
| `with_targets` | A CSR block with one broadcast target or a finite target for each row. |

Use one weight and target per row, or pass one value for all rows.
An empty weight span selects one. For pair construction, an empty
target span selects zero. Supply each group label explicitly for
consensus. Use −1 for an absolute observation. Other labels range
from zero to 2⁵³. Lengths can be a single value or one per row. Each
length and multiplier must be nonnegative, even when their product
is positive.

Use `check_pair_resolution(a, b, empty)` to check a supplied mask of
empty difference rows. Supply one boolean per pair of finite endpoints.
Use `StencilBlock{shape, &rows}` to concatenate fixed-width inputs
on the same grid. A null pointer skips that block. If every block is
absent, the result is empty. A single block keeps its original numbers.
For multiple blocks, each block's nonnegative labels are compacted
in ascending order before assigning numbers to the next block.

Inputs stay with the caller except when explicitly moved. Pass
`std::move(block)` to `with_targets` to transfer CSR storage. Passing
an lvalue copies the structure. Core shares read-only arrays instead.

Use round-to-nearest arithmetic with gradual underflow. Distinct
endpoints that quantize to the same weights fail. Identical endpoints
retain an empty difference row.
Folding rejects sums that lose bits in binary64. Preserve the original
stencils for archive identity and crop membership. Pass the CSR result's
`rows` member to the resident field solver. The native limits below
apply to intermediate arrays as well as outputs.

## Constraint archives

Use `declared_float64` on each scalar before conversion to double.
The function rejects nonfinite values and loss of precision.

Use `save_stencils` and `load_stencils` for fixed-width rows. These
functions preserve repeated node slots. Use `save_quadratic` and
`load_quadratic` for canonical CSR rows with sorted distinct columns,
nonzero coefficients and contiguous nonnegative group IDs starting at
zero. Group −1 identifies an independent row. Supply explicit weight,
target and group vectors of the same length as the row count.

Both formats use compressed NPZ files. The native array limits apply.
Each member can have up to 67,108,864 values. The complete archive must
fit ZIP32. Integer indices must survive conversion to double. Check
`quadratic_digest` against the historical SHA-256 of canonical
little-endian arrays. This digest excludes the ZIP headers.

## Source identity

`read_presence` checks a pinned `winding-presence-v1` manifest and
reads a half-open ZYX crop. A missing chunk counts as zero only inside
certified coverage when the inventory omits it. Keep compressed chunks
below 32 MiB and decoded chunks at or below 16 MiB. The reader uses the
native Zarr v2 codecs and temporary space for one verified chunk. The
result includes the byte array and receipts.

`write_fibre_fit` writes a development audit and returns the
`fibre_fit` member for a sibling metadata file. Supply the AFV digest,
the split assignment digest, the direct contributor IDs and the paths
of any parent metadata files. The function rejects incompatible parents.
`read_fibre_fit` checks the sibling audit digest and returns unique IDs.
Missing evidence does not authorize evaluation on held-out fibres.

See the [field input tests](../../../engine/tests/field_inputs.cpp).


## Compare against installed Core

**Historical comparison.** This fixture imports the retired `winding_field`
package. Use the original isolated environment. The current SDK wheel does
not supply those modules.

Run the [fibre comparison](../../migration/operation-replay.md#compare-candidate-binaries-with-the-historical-wheels) in the isolated
scientific environment with the matching Core and CLI wheels. Use the
workflow build directory for the native test binary.

```sh
cmake --build build --target workflow_field_inputs_test wf_solver
bash tools/qualification/operation_history.sh fibres "$PWD/build/engine/tests/workflow_field_inputs_test"
```

The launcher sets `WF_SOLVER_LIBRARY` from the build path. The comparison reads and writes both
archive formats, checks the original and folded slots, and compares the
stacked CSR digest. It compares padded original slots and replacement
targets before the solve. It uses a translated anisotropic grid, an AFV chain
across two blocks, two lags, two independently numbered consensus blocks
and two fixed field values. It checks residuals exactly at the same field.
It uses the [CPU comparison](../../../python/sprezzatura/tests/native_field.py) tolerances of
1e−10 absolute and relative for the solved field at 1e−12 relative residual.
This fixture covers supported synthetic chains. It does not assess
historical database clipping, unrestricted archive sizes or physical
layer separation.
