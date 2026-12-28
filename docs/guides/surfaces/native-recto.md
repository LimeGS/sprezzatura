# Correct local recto geometry with E6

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
