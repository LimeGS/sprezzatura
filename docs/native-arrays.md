# Native numeric arrays

The [C++20 array API](../engine/include/wf/arrays.hpp) accepts local NPY
files and Zarr v2 array directories. Supply the selected Zarr array
directory, for example `scan.zarr/0`. Choose an NPZ member separately by
its key without the final `.npy`. Each array is returned in C order with a
source dtype descriptor, the original shape and binary64 values.

Use `array_shape` before requesting a half-open `load_crop`. Coordinates
follow the stored axis order, including any channels. A crop uses only the
necessary NPY runs or intersecting Zarr chunks. For repeated CT reads, use a
single-consumer `ArrayReader` with an immutable source. It retains one
decoded Zarr chunk between calls. The calling workflow owns input hashes
and frame information. Keep sources and destination parents private and
unchanged while the workflow runs.

## Formats and limits

* NPY versions 1.0, 2.0 and 3.0 accept the numeric literal dictionary,
  up to 10,000 header bytes. Arrays can be C or Fortran ordered. Boolean
  elements must be 0 or 1. Little and big endian integers of 8, 16, 32
  and 64 bits must convert exactly to binary64. The reader supports
  IEEE binary16, binary32 and binary64, including nonfinite values.
  Callers validate each numerical role. Object arrays, pickles, complex
  values, records, trailing bytes and shape mismatches are rejected.
* `save_array` creates a new NPY 1.0 file with C-order little-endian
  storage. The default is binary64. Binary32 narrowing is explicit.
  Boolean and integer writes require exact conversion. Binary16 output
  is unsupported. A complete file is synchronized before publication by
  hard link, which needs a writable POSIX directory. Publication fails
  if the destination already exists.
* NPZ accepts flat numeric NPY members using stored or DEFLATE compression.
  The reader checks the directory, local headers, bounds and overlaps. A
  selected member also requires a valid CRC, exact decompressed length
  and valid NPY payload. ZIP64 local sizes from NumPy are supported.
  The ZIP32 directory limit is 4,096 members and 1 MiB. Streaming ZIP
  descriptors, multi-disk files, comments on the archive and encryption
  are unsupported. Each selected member must fit a 512 MiB payload plus
  header before conversion. Account for both compressed and expanded
  buffers in addition to the output array.
* Zarr v2 permits C or Fortran order, dot or slash chunk keys and a
  1 MiB metadata file. A chunk must decode to its full padded extent
  within 256 MiB. A missing chunk is an error even if metadata declares
  a fill value. Raw, zlib and gzip chunks work with the linked zlib.
  Blosc and Zstandard chunks need the corresponding installed native
  library with ABI major 1. These libraries load on demand by fixed
  name. Blosc requires `blosc_cbuffer_validate` and
  `blosc_decompress_ctx`. Unsupported codecs or filters fail explicitly.
* The output array or crop is limited to eight axes and 67,108,864
  values, up to 512 MiB of doubles. A source may exceed this limit
  for a bounded crop. The limit applies per array. Include the other
  inputs, encoded and decoded chunks and solver workspace when sizing
  a run. The API rejects non-regular array files.

The [native tests](../tests/native/arrays.cpp) cover exact round trips,
cropping, boolean and integer validation, NPY layout, ZIP checksums and
Zarr edge chunks. They require no Python interpreter or network.
