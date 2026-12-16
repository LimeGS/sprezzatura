# Native TIFXYZ and CT layer export

The C++20 functions in [render.hpp](../../engine/include/wf/render.hpp) consume
a supported grid in physical micrometres. The CT volume uses ZYX array
order. Supply XYZ voxel-centre origin and spacing in micrometres and signed
layer offsets in micrometres along unit normals. The file overload reads local
NPY or Zarr v2 crops with the native array reader. Keep inputs immutable and
record their identities in the enclosing run. In-memory sampling uses the
same trilinear stencil.

`clear_render_offsets(grid, field, mask, geometry, sheet_step, offsets,
max_sheet_fraction)` clears each covered pixel whose largest absolute depth
offset exceeds `max_sheet_fraction * |sheet_step| / |grad field|`. The
gradient uses central differences at one field spacing and one-sided
differences at the support boundary. A pixel without a gradient is cleared.
XYZ and normals do not change. A file-backed overload also accepts `Path` field
and optional `Path` mask arrays with `slab_cells`, binning covered pixels by Z
plane across bounded Z crops with identical clearance results. The recipe key
`surface.max_sheet_fraction` in (0, 1] applies clearance in the render stage and
adds `cleared_pixels` to the render report (and to `stitch.json` in `sheets`
mode). Layer samples then cannot reach the neighbouring sheet.

Create an empty private staging directory before calling `export_tifxyz`.
The writer reads back each plane for a bitwise comparison. After
`verify_tifxyz` succeeds, publish the directory. On interruption, preserve
the previous product. Restart with a fresh directory. The receipt
detects changes to individual files. Authenticate the enclosing run separately.

* `x.tif`, `y.tif` and `z.tif` contain little-endian float32 coordinates
  with deflated 256 × 256 tiles and -1 fill. `mask.tif` uses 255 for
  geometry and 0 for holes. The existing spiral patch and turn readers
  accept the segment.
* `meta.json` records the frame. Coordinates use isotropic output
  voxels with the smallest CT spacing. The output origin on each axis
  is the lesser of the CT origin and the minimum supported grid coordinate.
  Recover physical points with
  `XYZ_um = XYZ * voxel_um + output_origin_xyz_um`. Scale estimates use
  the mean of supported adjacent lengths separately in the column and
  row directions.
* `normal-{x,y,z}.tif` stores unit-normal components in float32. Sampling
  uses the verified float32 coordinates and normalized directions. The current [writer](../../engine/src/workflow/render.cpp) allows
  absolute normal-length errors up to `1e-7` on input and `2e-7` after
  encoding. `read_tifxyz` checks the product and returns that physical grid
  so a later export can use a different CT or new layer offsets.
* `layers/0000.tif` and subsequent float32 planes follow the requested
  depth order. Each has its own `0000-mask.tif` with values 0 and 255.
  Unsupported CT samples carry NaN. A layer can be empty, but a complete
  stack needs at least one supported sample. Missing input chunks abort
  sampling. Geometry holes always lack CT data.
* `VERIFIED.json` identifies this native profile and hashes every other
  file. The reader enforces this inventory, layout and padding, validates
  masks and normals and recomputes geometry and support statistics. It
  does not replay inference, prove mesh quality, run the historic
  direct-field projection audit or establish physical acceptance.
  Use [audit-surface](../guides/surfaces/native-surface-audit.md) to check the delivered
  grid against the field and the CT at every recorded layer.

The grid needs covered neighbours in both directions. Each dimension is
between 2 and 65,536. A raster admits up to 16,777,216 pixels and a depth
stack admits up to 1,024 layers. The writer processes each layer in batches
of up to 65,536 pixels. Budget for the input grid, one intensity plane and
mask, one batch of geometry and codec buffers. Disk use grows with the
number of layers. The reader returns one complete geometry grid. The file
overload avoids holding the entire CT volume. The writer needs neither
Python nor libtiff. It uses zlib and the existing OpenSSL
dependency. See [the native test](../../engine/tests/render.cpp) for resident,
NPY and Zarr comparisons, partial support, corruption and restart inputs.
