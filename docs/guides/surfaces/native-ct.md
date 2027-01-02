# Resampling CT from a saved surface grid

This Linux CPU sampler reuses a raster from `surface-export` or an atlas
chart. It requires no winding field, mesh extraction, UV solve or GPU.
The [C interface](../../../engine/include/wf/ct.h) and
[native TIFXYZ workflow](../../ref/native-render.md) run without Python. `WF_CT`
enables a separate shared library. It defaults to `OFF`.

## C interface and build

Build the sampler in a trusted directory. Run these commands from the
source root. For the differential test, install the [SDK wheel](../../ref/sdk.md)
from this checkout and NumPy in a Python 3.12 environment. The test checks
the import paths and SHA-256 digests of `sampling.py` and `_volume.py`
against the installed wheel and the checkout. It uses a loopback HTTP server
with `WF_TEST_ALLOW_LOOPBACK_HTTP=1`.

```sh
cmake -S . -B build/ct -DWF_CT=ON -DWF_WORKFLOW=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/ct --target ct_test sprezzatura_sdk
ctest --test-dir build/ct -R '^surface-grid$' --output-on-failure
export SPREZZATURA_LIBRARY="$PWD/build/ct/libsprezzatura.so"
python -I python/sprezzatura/tests/native_ct.py build/ct/libwf_ct.so
```

The caller owns the aligned, disjoint, contiguous buffers in native byte
order. Keep each buffer alive throughout the synchronous call. Supply at
least two voxels per axis, a finite origin, positive finite spacing and
finite signed offsets. Use one world unit consistently for all lengths.

The sampler computes `(point + offset * normal - origin) / spacing`
componentwise in XYZ. It indexes the volume in ZYX. Both entry points
return layer-major FP32 values and byte validity flags. Discard both
outputs on any nonzero status.

| Status | `wf_ct_stack_v1` | `wf_ct_crop_stack_v1` |
| --- | --- | --- |
| 0 | Success | Success |
| 1 | Invalid input | Invalid input |
| 2 | Unused | Reader failure |
| 3 | Unused | Scratch allocation failure |

The current [kernel](../../../engine/src/sampling/ct.cpp) accepts 1 to
64,000,000 total samples. For each finite point it checks
`abs(norm(normal) - 1) <= 1e-7`. A nonfinite point marks a hole.

## Optional Python adapter in the full repository

Install the [matching SDK](../../ref/sdk.md) with NumPy in a Python 3.12 environment.
The standalone C++ export omits
the Python scripts and SDK. Use the frame and micrometres per world unit
from the original surface metadata. The grid alone cannot establish either.
Compare the grid hash against the original export before use. Select a new output directory.

Use a trusted sampler library. Keep the inputs and library immutable.

```sh
python -I -m sprezzatura.sampling --library build/ct/libwf_ct.so \
  --grid surface/grid.npz --frame local --voxel-um 9.6 \
  --ct ct.npy --ct-metadata ct.json --ct-support support.npy \
  --depth-offsets -4 0 4 --output resampled
```

The grid contains C-order, native-endian Float64 `points_xyz` and
`normals_xyz` of shape H × W × 3 and a boolean H × W `valid` map.
The reader accepts the NPY 1.0 members emitted by the exporter. Input CT
is a C-order ZYX NPY volume in native uint8, uint16, float32 or float64.

Use the source CT metadata with `frame`, `voxel_um`, `origin_xyz` and
`spacing_xyz`. The origin is the center of the first voxel. A separate
boolean ZYX support NPY is optional. The command maps CT read-only and
hashes the input files before and after sampling. Hashing reads the full
volume even when the grid covers only a small region.

The kernel follows the signed offsets along unit normals in world units.
Only positive-weight corners count. Unsupported, nonfinite, out-of-volume
or unrepresentable samples have NaN values and false validity. Grid holes
remain holes.

The adapter limits rasters to four million pixels and output
to 64 million samples. It holds the grid and stack in memory. The library
borrows caller memory and performs FP64 interpolation with FP32 output.
Do not mutate buffers during the call. Python releases the GIL in ctypes.

The output `ct_stack.npz` preserves the exporter keys `values`, `valid`,
`depth_offsets` and `depth_offsets_um`. Accept only complete outputs whose
`receipt.json` reports `SAMPLED` with the expected input and stack digests.

A failed publication can leave a partial directory. Keep the prior export
and use a new directory on recovery. The adapter infers no support
outside the source mask. This operation cannot determine the writing
face, ink or physical quality. Omit `WF_CT` to keep the regular build.

## Python and notebooks

In the full repository, follow `docs/ref/sdk.md` to install the SDK in the
notebook kernel. Use an absolute path to the trusted sampler build.
Importing `sprezzatura.sampling` requires only the standard library.
Reading arrays requires NumPy. For Zarr, set `SPREZZATURA_LIBRARY` to
the matching `libsprezzatura.so` before you start the kernel.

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
takes precedence over the support array in metadata. For an in-memory CT array, use `sample_ct_stack` with the array in place of the NPY path.
If you have a boolean support array, put it in `metadata["support"]`. To sample the
same grid from a matching Zarr source, use the same physical metadata
without a support array.

```python
values, valid, receipt = sample_zarr(
    "scan.zarr", metadata, points, normals, offsets,
    cache=Path("cache"), level=0, native_crops=True, **sampling
)
```

Each call returns Float32 values and a boolean mask ordered by depth layer,
height and width, plus a receipt. Before you use the arrays, look for
`NO_COVERAGE`. These calls allocate results in memory and skip the full NPY file
hash pass. For audited publication use `python -I -m sprezzatura.sampling`
with the command arguments above. The `source_sha256` digest identifies
the SDK sampling module.

## Zarr v2 with the native array reader

Use `--zarr /path/to/scan --cache /path/to/cache --level 0` in place of
`--ct ct.npy`. Keep the same grid, CT metadata, frame, scale and outputs.
Omit `--ct-support` for this mode. The SDK caches encoded chunks from
allowlisted HTTPS and S3 sources in a private directory.

Remote Zarr URLs must target `s3://vesuvius-challenge-open-data/`,
`https://vesuvius-challenge-open-data.s3.amazonaws.com/`, or
`https://huggingface.co/datasets/<owner>/<repo>/resolve/<rev>/<path>`.
The SDK rejects plain HTTP except for `http://127.0.0.1:<port>` loopback
tests when `WF_TEST_ALLOW_LOOPBACK_HTTP=1` is set. URLs cannot contain
credentials, query strings, fragments, whitespace, or control characters.

Use `--offline`
to require cached metadata and data. Keep credentials out of URLs and
receipts. The output includes the public source name and consumed chunk
hashes.

The Zarr physical origin and spacing in micrometres must equal the CT
metadata in world units multiplied by `voxel_um`. The planner transforms points
once into global fractional indices. Each group requests at most 33 samples
per axis including the forward interpolation neighbour. The underlying
reader decodes source chunks and enforces its own byte limits.

The Python
planner binds the dense kernel once for the whole request and reuses it
across all crops and offsets. It hashes the trusted library before the
gather and again before it accepts results. Both planners reject any crop
whose shape or scalar type differs from the requested box and source.

Keep the library and its path immutable throughout the operation. Missing
local chunks are errors. The sampler keeps the raster and result stack in
memory. The SDK records each consumed chunk and rechecks its digest
before publication. This is a per-chunk snapshot. A live remote source
can change between requests.

### Native crop requests

Zarr sampling uses the C++ crop planner by default. The command also
accepts `--native-crops`. The receipt identifies `wf_ct_crop_stack_v1`.
The command with `--no-native-crops`, the Python API with
`native_crops=False` and the dense NPY route use
`wf_ct_stack_v1`. Both implementations use the same interpolation and
coverage rules. No speedup on physical volumes is assumed.

The crop API takes the source shape and chunk extents in ZYX order,
including for volumes too large for one address space. Each axis has
2 to `2^52` voxels. Each chunk extent exceeds zero. C++ computes global
fractional coordinates and groups up to 65,536 queries at a time by cell
and both source chunk endpoints.

It asks the caller to fill a single
Float64 crop at a time. Upper bounds are exclusive. A single voxel on
an exact chunk edge needs no forward chunk. The callback may provide
NaN for unsupported samples.

A nonzero callback result cancels the entire
request. The Python adapter propagates the original reader exception and
publishes nothing. The ABI is synchronous, uses no worker threads, and
does not keep any of the caller's pointers after returning. The full
output stack and the reader's existing cache still require separate RAM.
