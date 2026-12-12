# Resampling CT from a saved surface grid

This opt-in Linux CPU path reuses the raster from `surface-export` or an
atlas chart. It requires no winding field, mesh extraction, UV solve or GPU.
Build the sampler in a trusted directory. Use the existing CLI scientific
environment for the differential tests. The command itself needs Python
3.12 and NumPy. The library exposes the C interface in
[ct.h](../engine/include/wf/ct.h) for callers without Python.

```sh
cmake -S . -B build/ct -DWF_CT=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/ct --target ct_test
ctest --test-dir build/ct -R '^surface-grid$' --output-on-failure
python -I tests/native_ct.py build/ct/libwf_ct.so
```

Use the frame and micrometres per world unit from the original surface
metadata. The grid alone cannot establish either. Verify the grid hash
against the original export before use. Choose a new output directory
and a trusted sampler library. Keep the inputs and library immutable.

```sh
python -I tools/native_ct.py --library build/ct/libwf_ct.so \
  --grid surface/grid.npz --frame local --voxel-um 9.6 \
  --ct ct.npy --ct-metadata ct.json --ct-support support.npy \
  --depth-offsets -4 0 4 --output resampled
```

The grid contains C-order, native-endian Float64 `points_xyz` and
`normals_xyz` of shape H × W × 3 and a boolean H × W `valid` map.
The reader accepts the NPY 1.0 members emitted by the exporter. Input CT
is a C-order ZYX NPY volume in native uint8, uint16, float32 or float64.
Use the original CT metadata with `frame`, `voxel_um`, `origin_xyz` and
`spacing_xyz`. The origin is the center of the first voxel. A separate
boolean ZYX support NPY is optional. The command maps CT read-only and
hashes the input files before and after sampling. The latter reads the
full volume even when the grid covers only a small region.

The kernel follows the signed offsets along unit normals in world units.
Only positive-weight corners count. Unsupported, nonfinite, out-of-volume
or unrepresentable samples have NaN values and false validity. Grid holes
remain holes. The adapter limits rasters to four million pixels and output
to 64 million samples. It holds the grid and stack in memory. The library
borrows caller memory and performs FP64 interpolation with FP32 output.
Do not mutate buffers during the call. Python releases the GIL in ctypes.

The output `ct_stack.npz` preserves the exporter keys `values`, `valid`,
`depth_offsets` and `depth_offsets_um`. Accept only complete outputs whose
`receipt.json` reports `SAMPLED` with the expected input and stack digests.
A failed publication can leave a partial directory. Retain the prior export
and use a fresh directory on recovery. No support is inferred outside the
source mask. This operation cannot determine the writing face, ink or
physical quality. Remote and compressed CT readers remain in the existing
CLI. Omit `WF_CT` to retain the regular build.

## Python and notebooks

Install the [SDK](sdk.md) in the notebook kernel and use an absolute path to
the trusted sampler build. Importing `sprezzatura.sampling` requires only
the standard library. Reading arrays requires NumPy. Only Zarr calls need
the installed scientific CLI and its reader.

```python
import json
from pathlib import Path
from sprezzatura.sampling import read_grid, sample_npy, sample_zarr

points, normals = read_grid("surface/grid.npz")
metadata = json.loads(Path("ct.json").read_text())
sampling = dict(frame="local", voxel_um=9.6, library=Path("build/ct/libwf_ct.so").resolve())
offsets = [-4, 0, 4]
values, valid, receipt = sample_npy(
    "ct.npy", metadata, points, normals, offsets, support="support.npy", **sampling
)
print(receipt["status"], receipt["valid_samples_per_layer"])
```

Omit `support` when there is no separate CT mask. An explicit support file
takes precedence over the support array in metadata. For an existing
in-memory CT array use `sample_ct_stack` with the array in place of the NPY
path and any boolean support array in `metadata["support"]`. To sample the
same grid from a matching Zarr source, use the same physical metadata
without a support array.

```python
values, valid, receipt = sample_zarr(
    "scan.zarr", metadata, points, normals, offsets,
    cache=Path("cache"), level=0, native_crops=True, **sampling
)
```

Each call returns Float32 values and a boolean mask ordered by depth layer,
height and width, plus a receipt. Check for `NO_COVERAGE` before using the
arrays. These calls allocate results in memory and skip the full NPY file
hash pass. For audited publication use `python -I -m sprezzatura.sampling`
with the command arguments above. The checkout entry point
`tools/native_ct.py` uses the same implementation. Its `source_sha256`
digest identifies the SDK sampling module.

## Zarr v2 with the installed CLI reader

Use `--zarr /path/to/scan --cache /path/to/cache --level 0` in place of
`--ct ct.npy`. Keep the same grid, CT metadata, frame, scale and outputs.
Omit `--ct-support` for this mode. Public HTTP, HTTPS and S3 paths use
the original CLI transport and its encoded chunk cache. Use `--offline`
to require cached metadata and data. Keep credentials out of URLs and
receipts. The output includes the public source name and consumed chunk
hashes.

The Zarr physical origin and spacing in micrometres must equal the CT
metadata in world units multiplied by `voxel_um`. Points are transformed
once into global fractional indices. Each group requests at most 33 samples
per axis including the forward interpolation neighbour. The underlying
reader decodes source chunks and enforces its own byte limits. The Python
planner binds the dense kernel once for the whole request and reuses it
across all crops and offsets. It hashes the trusted library before the
gather and again before accepting results. Both planners reject any crop
whose shape or scalar type differs from the requested box and source.
Keep the library and its path immutable throughout the operation. Missing
local chunks are errors. The sampler keeps the raster and result stack in
memory. The CLI's bounded ledger records each consumed chunk and rechecks
it before publication. This is a per-chunk snapshot. A live remote source
can change between requests.

### Native crop requests

Add `--native-crops` to the Zarr invocation to use the C++ crop planner.
Rebuild the opt-in library first. The receipt identifies `wf_ct_crop_stack_v1`.
The default Python crop planner and dense NPY route continue to use
`wf_ct_stack_v1`. Both implementations use the same interpolation and
coverage rules. No speedup on physical volumes is assumed.

The crop API takes the source shape and chunk extents in ZYX order,
including for volumes too large for one address space. C++ computes global
fractional coordinates and groups up to 65,536 queries at a time by cell
and both source chunk endpoints. It asks the caller to fill a single
Float64 crop at a time. Upper bounds are exclusive. A single voxel on
an exact chunk edge needs no forward chunk. The callback may provide
NaN for unsupported samples. A nonzero callback result cancels the entire
request. The Python adapter propagates the original reader exception and
publishes nothing. The ABI is synchronous, uses no worker threads, and
does not keep any of the caller's pointers after returning. The full
output stack and the reader's existing cache still require separate RAM.
