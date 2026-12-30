# Native TIFXYZ and CT layer export

The C++20 functions in [render.hpp](../../engine/include/wf/render.hpp) consume
a supported grid in physical micrometres. The CT volume uses ZYX array
order. Supply the XYZ origin at the voxel center and the spacing in micrometres.
Supply the signed layer offsets in micrometres along the unit normals. The file overload reads local
NPY or Zarr v2 crops with the native array reader.

Do not change the inputs.
Record their identities in the enclosing run. In-memory sampling uses the
same trilinear stencil.

`clear_render_offsets(grid, field, mask, geometry, sheet_step, offsets,
max_sheet_fraction)` clears each covered pixel whose largest absolute depth
offset exceeds `max_sheet_fraction * |sheet_step| / |grad field|`. The
gradient uses central differences at one field spacing and one-sided
differences at the support boundary. The function clears each pixel without a gradient.
XYZ and normals do not change.

The file overload accepts a `Path` field array, an optional `Path` mask array and `slab_cells`.
It groups covered pixels by Z plane across bounded Z crops.
The two overloads give the same clearance results.

To apply clearance in the render stage, set `surface.max_sheet_fraction` to a value in (0, 1].
The writer adds `cleared_pixels` to the render report.
In `sheets` mode, it also adds this count to `stitch.json`. This estimate cannot guarantee separation. Look for samples from adjacent sheets in the initial CT.

Before you call `export_tifxyz`, make an empty private staging directory.
The writer reads back each plane for a bitwise comparison. After
`verify_tifxyz` succeeds, publish the directory. On interruption, keep
the previous product. Restart with a new directory.

The receipt detects changes to individual files. Authenticate the enclosing run independently.

* `x.tif`, `y.tif` and `z.tif` contain little-endian float32 coordinates
  with deflated 256 × 256 tiles and -1 fill. `mask.tif` uses 255 for
  geometry and 0 for holes. The existing spiral patch and turn readers
  accept the segment.
* `meta.json` records the frame. Coordinates use isotropic output
  voxels with the smallest CT spacing. The output origin on each axis
  is the lesser of the CT origin and the minimum supported grid coordinate.
  Recover physical points with
  `XYZ_um = XYZ * voxel_um + output_origin_xyz_um`. Scale estimates use
  the mean of supported adjacent lengths independently in the column and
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
  Use [audit-surface](../guides/surfaces/native-surface-audit.md) to examine the delivered
  grid against the field and the CT at each recorded layer.

The grid needs covered neighbors in the two directions. Each dimension is
between 2 and 65,536. A raster admits up to 16,777,216 pixels and a depth
stack admits up to 1,024 layers. The writer processes each layer in batches
of up to 65,536 pixels. Budget for the input grid, one intensity plane and
mask, one batch of geometry and codec buffers. Disk use grows with the
number of layers.

The reader returns one complete geometry grid. The file
overload avoids holding the full CT volume. The writer needs neither
Python nor libtiff. It uses zlib and the existing OpenSSL
dependency. See [the native test](../../engine/tests/render.cpp) for resident,
NPY and Zarr comparisons, partial support, corruption and restart inputs.
