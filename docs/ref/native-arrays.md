# Native numeric arrays

The [C++20 array API](../../engine/include/wf/arrays.hpp) accepts local NPY
files and local Zarr v2 or regular unsharded v3 arrays. Supply the selected Zarr array
directory, for example `scan.zarr/0`. For NPZ, pass the member key without the
final `.npy` to `load_npz`. The reader returns the source dtype descriptor,
the result shape and caller-owned binary64 values in C order.

Use `array_shape` before requesting a half-open `load_crop`. Coordinates
follow the stored axis order, including any channels. A crop uses only the
necessary NPY runs or intersecting Zarr chunks.

For repeated CT reads, use an `ArrayReader` with an immutable source. `crop()`
accepts three-axis `Shape` bounds or `std::span` bounds over each stored axis,
including channels. Concurrent `crop()` and `bytes()` calls share the decoded
Zarr chunk cache safely. The reader keeps a byte-budgeted LRU cache of decoded
Zarr chunks between calls. By default, the budget holds one decoded Z-layer
clamped between 64 MiB and `min(512 MiB, usable memory / 8)`. Set
`WF_ZARR_CACHE_MIB` to a positive decimal mebibyte value to override the
budget; invalid or non-positive values fall back to the adaptive budget. When
`RLIMIT_AS` is at most 512 MiB or unreadable, the budget is capped at 8 MiB
even with an explicit override. The cache retains at least one decoded chunk
even when a single chunk exceeds the byte budget. References from `shape()` and
`chunks()` expire with the reader. For NPY, `chunks()` returns an empty vector.

The calling workflow owns input hashes
and frame information. Keep sources and destination parents private and
unchanged while the workflow runs.

## Formats and limits

* NPY versions 1.0, 2.0 and 3.0 accept the numeric literal dictionary,
  up to 10,000 header bytes. Arrays can be C or Fortran ordered. Boolean
  elements must be 0 or 1. Little and big endian integers of 8, 16, 32
  and 64 bits must convert exactly to binary64.
* For NPY, the reader supports IEEE binary16, binary32 and binary64, including nonfinite values.
  Callers validate each numerical role. The reader rejects object arrays,
  pickles, complex values, records, trailing bytes and shape mismatches.
* `save_array` makes a new NPY 1.0 file with C-order little-endian
  storage. The default is binary64. Binary32 narrowing is explicit.
  Boolean and integer writes require exact conversion. Binary16 output
  is unsupported.
* For `save_array`, use a writable POSIX directory. The writer synchronizes
  the complete file before publishing it by hard link. If the destination
  already exists, publication fails.
* NPZ accepts flat numeric NPY members using stored or DEFLATE compression.
  The reader checks the directory, local headers, bounds and overlaps. A
  selected member also requires a valid CRC, exact decompressed length
  and valid NPY payload. The reader accepts ZIP64 local sizes from NumPy.
  The ZIP32 directory limit is 4,096 members and 1 MiB. Streaming ZIP
  descriptors, multi-disk files, comments on the archive and encryption
  are unsupported.
* Each selected NPZ member must fit a 512 MiB payload plus
  header before conversion. The reader uses 64 KiB blocks for input
  and decompression. For `load_npz`, allow RAM for the expanded member
  and the output array. [Global sweeps](../guides/field/native-sweeps.md) and
  [streamed verification](../guides/field/native-stream-verify.md) expand explicit
  constraint members to temporary files and read rows in pages.
* Zarr v2 permits C or Fortran order, dot or slash chunk keys and a
  1 MiB metadata file. A chunk must decode to its full padded extent
  within 256 MiB. Numeric reads reject missing chunks. Only
  `ArrayReader::bytes` supplies zeros for missing chunks of a C-order,
  rank-three uint8 array when `fill_value` is zero, null or omitted.
  `absent_chunk_reads()` counts each such read. Other fill values
  require the chunk to exist.
* For Zarr v2, raw, zlib and gzip chunks work with the linked zlib.
  Blosc, Zstandard and LZ4 chunks need the corresponding installed native
  library with ABI major 1. The reader loads each library by fixed name
  on demand. Blosc requires `blosc_cbuffer_validate` and
  `blosc_decompress_ctx`.
* For standalone `lz4`, install liblz4. The
  numcodecs representation has a four-byte little-endian decoded length
  followed by one LZ4 block. The length must match the padded chunk.
* The reader supports the Zarr v2 filters `delta` and `shuffle` alone or
  in that order. For Delta, use an integer `dtype` that matches the array.
  Omit `astype` or set it to the same dtype. Each chunk starts with an
  absolute value. Shuffle accepts an `elementsize` of 1 to 8 bytes
  (default 4) that divides the padded chunk size.
* Allow one additional chunk buffer for unshuffling. The reader restores stored bytes before
  cropping or converting to C order. Other codecs and filters fail explicitly.
  Studio previews use the same v2 filter order and padded shape for 2D and
  3D arrays.
* Each level MUST have a single `.zarray` with explicit
  `zarr_format`, `order`, `filters` and `compressor`. Use `null` for
  disabled filters and compression. Duplicate members, mixed v2/v3
  metadata and integers that lose precision in binary64 fail.
  Compact or truncated edge chunks fail. A preview marks absent
  chunks in red and excludes them from intensity statistics. This display
  mask does not authorize filling a missing input for a numerical solve.
* For Zarr v3, use one `zarr.json` array with a regular chunk grid.
  The `default` chunk keys start with `c`. The `v2` keys omit this prefix.
  Each key format accepts slash or dot separators. Supply a `bytes` serializer.
* A single `transpose` codec can precede the `bytes` serializer. Use a permutation of all
  axes. The reader maps logical indices to stored offsets without copying
  a second chunk. Specify `little` or `big` endianness for multi-byte values.
* The Zarr v3 reader reports the stored byte order. It accepts boolean,
  signed and unsigned integers of 8 to 64 bits and real values of
  16, 32 or 64 bits. Use an explicit fill value.
* The optional v3 compressor is `gzip`, `blosc` or `zstd`. A final
  `crc32c` codec checks the stored bytes before decompression.
  The v2 size limits apply to v3. Numeric reads reject missing chunks.
  Only `ArrayReader::bytes` on rank-three uint8 v3 arrays with an explicit
  `fill_value` of zero treats missing keys as zeros and counts the reads.
* The two versions reject a file in place of a chunk directory or a symlink anywhere in the chunk key.
  This check also applies to sparse byte reads.
  Storage transformers, sharding, groups and directories
  with the two metadata versions are rejected. The separate remote
  fetcher and pinned v2 manifest readers still require v2 metadata.
* The reader limits each array or crop to eight axes and to the
  resident limit of the machine. One array can use a quarter of the
  usable memory: the limit is that memory in bytes divided by 32. It
  is never below 67,108,864 values (512 MiB of doubles) and never above
  4,294,967,296 values (32 GiB of doubles). Usable memory is the
  physical memory, or the control-group limit when that is smaller.
  A machine with 128 GiB or more reaches the upper bound. That bound
  admits an XYZ vector array for 1,431,655,765 nodes and keeps each
  node index of a scalar grid inside 32 bits.
* To replace the memory rule, set `WF_MAX_ARRAY_VALUES` to a decimal count from 67,108,864 to 4,294,967,296.
  You can use this setting on a machine with swap. Other text fails. The process reads the limit once.
* A source can exceed the limit for a bounded crop. The limit applies
  per array and does not reserve memory. Include the other inputs,
  encoded and decoded chunks and solver workspace when sizing a run.
  NPZ members and streamed sweep windows keep the fixed bound of
  67,108,864 values. The API rejects non-regular array files.

The [native tests](../../engine/tests/arrays.cpp) cover exact round trips,
cropping, boolean and integer validation, NPY layout, ZIP checksums and
Zarr edge chunks. They require no Python interpreter or network.

For the [differential check](../../python/sprezzatura/tests/native_zarr.py),
build the `workflow_arrays_test` and `sprezzatura_sdk` targets with
`WF_WORKFLOW=ON`. Use the installed SDK
wheel from this checkout, NumPy, numcodecs, Zarr and the
[pinned vc-reader](../../tools/ci/locks/cli-cu128.txt).
The test uses numcodecs to encode synthetic chunks and verifies the decoded bytes
with vc_reader. The C++ executable compares the reconstructed array with
the initial NPY values.

For each of the 288 OME-Zarr v2 arrays, the SDK
`Volume` reads the padded edge crop and the full array. The test checks
values, dtype, OME geometry and SHA-256 digests of metadata, encoded chunks
and the decoder. It calls `confirm()` before and after changing a chunk
or the OME metadata.

The cases test each filter alone and in combination.
They include three-byte shuffle groups across element boundaries.
They also include signed and unsigned 64-bit Delta streams in the two byte orders. The test checks
that the two readers reject inexact integer maxima in eight cases and
reject four malformed LZ4 blocks.

The v3 check uses Zarr 3.4.2 to write and reopen regular chunks. It compares the array, stored byte order and the uint8 CT byte path.
The comparison covers the two key encodings and all four compression choices, including raw bytes.
It corrupts a checksummed frame to test rejection before decompression.
This separate check needs all three codec libraries.

```sh
SPREZZATURA_LIBRARY="$PWD/build/cpp/libsprezzatura.so" \
  "$SCIENCE_PYTHON" -I python/sprezzatura/tests/native_zarr.py \
  build/cpp/engine/tests/workflow_arrays_test
```
