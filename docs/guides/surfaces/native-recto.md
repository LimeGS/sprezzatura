# Correct a polygonal OBJ or local patch with E6

## Whole OBJ

Use a static polygonal surface in the CT coordinate frame. A prior native
extraction, level, vertex normal file or node table is unnecessary. Supply
the original OBJ, the CT and the winding field. The output must be a new
file in an existing directory. The command leaves both volumes unchanged.

```sh
sprezzatura correct-mesh --mesh turn_058.obj --ct PHerc1447.zarr \
  --field field.zarr --method e6 --output turn_058_corrected.obj
```

The command handles triangles, quads and larger polygons, negative indices,
separate normal and texture indices, UV seams, materials, groups and objects.
It reads the source a second time to retain face and texture records and
vertex suffixes. It recomputes referenced normal vectors. Keep the OBJ near
its original material files or copy those files separately. The reader
never opens material references. Use triangulated faces for nonconvex or
nonplanar polygons. Estimation and distortion testing use an internal fan.
Free-form curves, spline surfaces, line continuations and independently
transformed objects are outside this interface.

### Model and build

The open-only PHerc1447 forest uses 48 trees. The [paired replay](../../../benchmarks/hv_boundaries/FACTORIAL_RESULTS.md)
exports forest.npy. Keep the weights outside Git. Set WF_E6_MODEL during
configuration to verify and install a copy as e6.npy. This enables the
short command above. Network access also requires WF_CURL.

```sh
cmake -S . -B build/e6 -DWF_WORKFLOW=ON -DWF_CURL=ON \
  -DWF_E6_MODEL=/absolute/path/forest.npy -DCMAKE_BUILD_TYPE=Release
cmake --build build/e6 --target sprezzatura sprezzatura_sdk -j4
cmake --install build/e6 --component cpp --prefix "$HOME/.local"
```

At runtime, model resolution checks --forest, SPREZZATURA_E6_MODEL,
e6.npy beside the executable or SDK, then share/sprezzatura/e6.npy under
the installation prefix. The engine does not download weights. For the
tested forest the SHA-256 is
30b43bb4a021db3f77f583fe0c3e71f94d9b0aa862fd855b14781e54ec3cbeb3.
To use the generated Python SDK, call commands.correct_mesh with the
same keyword names and underscores in place of hyphens.

### Frames, Zarr and cache

- The default --units voxel means global XYZ indices at 8.64 µm. Use
  --units um for XYZ micrometres relative to the first CT sample.
  The output uses the same units as the input. Register the mesh first.
- The CT must use ZYX axes, intensity 0 to 255 and the training scale.
  Use the array path, including /0 for remote multiscale data. A local
  Zarr group with a level 0 array also works.
- Field samples use turns. The reader takes origin_xyz_um, ct_origin_xyz_um
  and spacing_xyz_um from field attributes when present. Defaults are
  coincident origins and two CT voxels per field cell. For other registered
  isotropic fields set --field-origin-vox x,y,z and --field-step N.
  PHerc1447 WSM uses 0,480,0 and 2. No frame inference from OBJ extents occurs.
- Use local Zarr v2, regular unsharded v3, or the native remote Zarr cache.
  URLs can refer to the public Vesuvius S3 bucket or a Hugging Face dataset.
  Use --online to allow downloads. Omit it for cache-only replay.
  --cache-dir defaults to .sprezzatura-zarr under the output parent.
  --max-cache-bytes limits disk use per remote source between batches.
  Zero retains all fetched chunks. A pinned batch can exceed this bound.
  The remote reader handles indexed v3 shards through byte ranges and
  caches an equivalent local unsharded array. For local sharded input,
  use the materialized cache. Keep local sources and caches immutable
  during a run. The engine avoids scanning entire volumes for a hash.

### Computation and receipt

The CPU job keeps the mesh in memory. It partitions vertex IDs by field
chunk and CT block with a default block edge of 64 CT voxels. Choose
--block-size from 16 to 256. The reader batches requests for the required
halos and can fetch CT and field chunks concurrently. Decoded CT and
field caches normally retain up to 64 and 192 MiB respectively. Total
memory also includes mesh storage, temporary chunks and transport buffers.

The initial normal is the normalized sum of incident triangle cross
products. Orient it toward increasing W. Keep a vertex fixed if it has
insufficient CT margin, a degenerate neighborhood, CT peak below 80,
contrast below 35, a negligible field gradient or absolute alignment
cosine below 0.2. The E6 recto displacement is relative to the input
vertex. This differs from pre-lock seeds in patch mode. Each point uses
its own W level. Check pitch and the 0.35-turn displacement bound, then
check every triangle globally, including those joining separate blocks.
The command rejects a mesh without usable support. Apply one pass to
the original OBJ. Iterating a model trained on fresh seeds is unvalidated.

The CLI returns JSON on stdout with input and output hashes for the model
and mesh, counts, and remote cache statistics when applicable. It also
writes the standard events log. The OBJ is published with a no-replace
hard link in the destination filesystem. Check supported, weak_ct, outside
and ambiguous_normal before relying on the result. See the
[whole-segment replay](../../../benchmarks/hv_boundaries/OBJ_RESULTS.md).
Physical acceptance remains false.

## Original native patch configuration

Use the experimental CPU commands on one PHerc1447 patch. See the
[paired test](../../../benchmarks/hv_boundaries/FACTORIAL_RESULTS.md) for
the training split, model export, input preparation and known limits.
Keep the original patch and write to a fresh directory under an existing parent.
The global field solve, extraction defaults and chain fit stay unchanged.

```sh
sprezzatura correct-mesh --config patch.json --output refined
sprezzatura correct-field --config patch.json --output adjusted
```

Both commands accept the same local patch. Example for crop 900 with all
arrays in the configuration directory and an exported model next to them.

```json
{
  "method": "e6",
  "ct": "ct.npy",
  "field": "w.npy",
  "level": -70.5,
  "field_origin_vox": [0, 0, 0],
  "nodes": "nodes.npy",
  "faces": "faces.npy",
  "forest": "forest.npy"
}
```

Use local NPY paths relative to the JSON file or absolute paths.

| Input | Contract |
| --- | --- |
| ct | 128 × 128 × 128 ZYX, integral intensity 0 to 255 at 8.64 µm |
| field | ZYX winding values at 17.28 µm with unit sheet step, 2 to 128 nodes per axis |
| level | Original Surface Nets level, within 0.35 turns of the sampled field at every seed |
| field_origin_vox | XYZ position of the first field sample in CT voxel coordinates |
| nodes | N × 9 rows of seed XYZ, pre-lock unit normal toward increasing W, native recto-locked XYZ. Positions use local CT voxels |
| faces | F × 3 triangles with zero-based vertex indices |
| forest | 48 trees in one table with nine columns. Each row gives tree ID, feature, threshold, global left and right row indices, then mean R, H, V and back depths. Number trees from zero. Use feature -2 and children -1 for leaves |

The native patch exporter in `benchmarks/hv_boundaries/recto_native.cpp`
provides nodes and faces. A final OBJ alone lacks the original seed and
normal. Use the open-only model from `factorial.py`. Inference uses 17
trilinear CT samples at integer depths from -8 through +8 and their 16
first differences. Only the pilot training stage uses dense fibre scores.
Treat imputed H and V depths as priors.

## Mesh

Read `vertices.npy` in local XYZ CT voxels or `mesh.obj` in local XYZ µm.
The faces and vertex order are unchanged. The command keeps the native
lock outside the 15-voxel margin. It limits the predicted recto move by
local pitch and the contiguous W interval. It freezes initially unsafe
faces and backtracks other moves to limit symmetric stretch to 1.45
and normal cosine to at least 0.35 relative to the original seed mesh.
These local tests cannot rule out distant self-intersection.

## Field

Only `method` set to `e6` selects this experimental path. It writes a new
`corrected.npy` directly. The chain settings and apply flag belong to
the separate [chain workflow](../field/native-correction.md).
The residual is the requested level minus W at the estimated material
midpoint. The correction is local and bounded by 0.09 turns.
The gradient check halves moves on conflicting finite difference stencils
until every nonzero original node gradient has positive dot product with
the new gradient. The command rejects failure to converge. For a diagnostic
replay only, `diagnostic_unguarded` set to true skips the reduction.

For a combined run, re-extract from corrected.npy at the same level,
repeat the native recto lock, and update field, nodes and faces together.
Run correct-mesh on this new patch. Never reuse the old vertex IDs across
extractions. Both commands publish input hashes and counts in
`CORRECTION.json`. Physical acceptance stays false.
