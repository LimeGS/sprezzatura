# Prepare field inputs in C++

Use [field_inputs.hpp](../engine/include/wf/field_inputs.hpp) in the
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

See the [field input tests](../tests/native/field_inputs.cpp).
