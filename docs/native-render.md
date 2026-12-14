# Native TIFXYZ and CT layer export

The C++20 functions in [render.hpp](../engine/include/wf/render.hpp) consume
a supported grid in physical micrometres. The CT volume uses ZYX array
order. Supply XYZ voxel-centre origin and spacing in micrometres and signed
layer offsets in micrometres along unit normals. The file overload reads local
NPY or Zarr v2 crops with the native array reader. Keep inputs immutable and
record their identities in the enclosing run. In-memory sampling uses the
same trilinear stencil.

Give `export_tifxyz` a fresh private staging directory. Each plane is read
back and compared bit for bit. Publish the directory only after
`verify_tifxyz` succeeds. On interruption, preserve the previous product
and start with a fresh directory. The receipt detects changes to individual
files. Authenticate the enclosing run separately.

* `x.tif`, `y.tif` and `z.tif` contain little-endian float32 coordinates
  with deflated 256 × 256 tiles and -1 fill. `mask.tif` uses 255 for
  geometry and 0 for holes. The segment can be read by the existing
  spiral patch and turn readers.
* `meta.json` records the frame. Each coordinate is measured in isotropic
  output voxels of the smallest CT spacing. The output origin on each axis
  is the lesser of the CT origin and the minimum supported grid coordinate.
  To recover physical points multiply XYZ by `voxel_um` and add
  `output_origin_xyz_um`. Scale estimates use the mean of supported
  adjacent lengths separately in the column and row directions.
* `normal-{x,y,z}.tif` stores unit-normal components in float32. Sampling
  uses the delivered coordinates and normalized directions read back from
  disk. `read_tifxyz` checks the product and returns that physical grid
  so a later export can use a different CT or new layer offsets.
* `layers/0000.tif` and subsequent float32 planes follow the requested
  depth order. Each has its own `0000-mask.tif` with values 0 and 255.
  Unsupported CT samples carry NaN. A layer can be empty, but a complete
  stack needs at least one supported sample. Missing input chunks abort
  sampling. No CT data is inferred for geometry holes.
* `VERIFIED.json` identifies this native profile and hashes every other
  file. The reader enforces this inventory, layout and padding, validates
  masks and normals and recomputes geometry and support statistics. It
  does not replay inference, prove mesh quality, run the historic
  direct-field projection audit or establish physical acceptance.

The grid needs covered neighbours in both directions. Each dimension is
between 2 and 65,536. A raster admits up to 16,777,216 pixels and a depth
stack up to 1,024 layers and 64 million total samples. Budget for the
input grid, one decoded grid, one CT plane and codec buffers. The file
overload avoids holding the entire CT volume. No Python interpreter or
libtiff runtime is used. The writer uses zlib and the existing OpenSSL
dependency. See [the native test](../tests/native/render.cpp) for resident,
NPY and Zarr comparisons, partial support, corruption and restart inputs.
