# Export winding crossings for a spiral fit

Use `sprezzatura export-spiral-crossings` to find points on successive sheets
of a calibrated winding field. The command writes a
`winding_inference_crossings` v1 store for the villa spiral fitter.
It runs on the CPU in C++20. A separate program fits the spiral.
The level difference between two points on a ray gives their relative winding.
A level alone does not identify an absolute turn.

## Try the synthetic field

Install the [native workflow](../../tutorials/native-workflow.md). Start in a new directory.

```sh
sprezzatura demo --output scan
cat >scan/crossings.json <<'EOF'
{
  "schema": "sprezzatura-native-crossings-v1",
  "field": "run/field/data/field.npy",
  "grid": {
    "shape_zyx": [6,8,32],
    "origin_xyz": [0,0,0],
    "spacing_xyz": [1.5,2.75,3.75]
  },
  "sheet_step": 1,
  "fit_voxel_um": 1,
  "seed_spacing": 4,
  "max_ray_um": 80,
  "edge_trim": 0
}
EOF
sprezzatura export-spiral-crossings --config scan/crossings.json --output scan/crossings
cat scan/crossings/REPORT.json
```

The synthetic example produced 64 rays with 384 crossings in a CPU test.
For a real field, use the calibration, spacing and support of that field.
Examine the report before you use the result. A valid store can have zero rays.

## Specify the input

Supply `field`, `grid.shape_zyx`, `grid.origin_xyz`,
`grid.spacing_xyz` and `sheet_step`. Set `fit_voxel_um` to the positive
width of a voxel in the isotropic fit volume.
If you include `schema`, use `sprezzatura-native-crossings-v1`.

- Give each array as a path or as an object with `path` and `sha256`.
  Relative paths start at the directory that contains the configuration.
  Use a numeric 3-D NPY file or a Zarr v2 array. Use the native artifact
  digest for a directory. Keep all inputs unchanged during the export.
- Use ZYX order for array dimensions and indices. Give the field origin
  and positive sample spacing in XYZ order in micrometres.
  The origin locates node zero. Use at least two nodes on each axis.
- Supply the nonzero change in field value per sheet as `sheet_step`.
  The normalized winding is `W = field / sheet_step`.
- Use `mask` for an optional array on the field grid. A zero or nonfinite
  value excludes the node. Nonfinite field values also exclude nodes.
- Use `support_mask` for an optional array on the fit volume. A sample
  needs a finite nonzero mask value. A point outside the array fails this test.
  Use `support_mask_voxels` to set the width of one mask cell in fit voxels.
  The default is 1. Cell `i` covers `[i * width, (i + 1) * width)` on each axis.

Set optional entries at the top level of the configuration.

| Entry | Default | Effect |
| --- | --- | --- |
| `fit_origin_um` | `[0,0,0]` | Locate the first fit voxel in XYZ micrometres. |
| `seed_spacing` | 60 | Set the requested distance between seeds in fit voxels. |
| `subnode_seeds` | false | Use fractional field indices instead of rounding each stride to the nearest whole node. |
| `z_range` | All | Keep seeds in the half-open interval `[low,high)` in fit voxels. |
| `edge_margin` | 2 | Erode valid support this many times with the six axial neighbours before seed selection. |
| `max_ray_um` | 4000 | Sample each half-ray for half this length, rounded up to whole steps. |
| `step_um` | Half the smallest node spacing | Reduce this value when a single step skips levels. |
| `retreat_tolerance` | 0.05 | If W falls by more than this amount in the forward direction, stop. |
| `gap_tolerance` | 0.25 | Keep gaps within this fraction of the median gap. |
| `edge_trim` | 2 | Discard this many crossings at each end of the retained interval. |
| `w_range` | All | Keep inclusive level bands, for example `[[1,4],[7,12]]`. |
| `min_crossings` | 3 | Discard shorter runs. The minimum setting is 2. |
| `max_crossings` | 32 | Limit each run around the crossing nearest the seed. |
| `min_gap_um` | Disabled | Discard runs whose median gap is below this positive distance. |
| `block_nodes` | 48 | Set the number of field nodes along each edge of a seed block. |

The lattice starts at field node zero. A central difference at each
supported seed gives a unit direction toward increasing W.

Each trilinear sample needs all eight corners. A ray stops at lost support,
a retreat, a lower integer level or a skipped level. Linear interpolation
locates each integer crossing. The exporter selects the contiguous run of
acceptable gaps around the seed. It trims both ends before it selects bands.
Disjoint runs produce separate rays.

## Read and recover the result

Read `manifest.json` for the array shapes, dtypes, file digests,
source digests, parameters and manifest fingerprint. The six arrays in
`shard_0` use the v1 contract for `dense_spacing_mode = winding_model`.
For ray `i`, take the half-open slice between offsets `i` and `i + 1` in
`crossing_offsets`. Each entry `j` in this slice gives a level
`crossing_level[j]` and a point in fit voxels in ZYX order.

```text
point = ray_origin_zyx[i] + crossing_t[j] * ray_step_zyx[i]
```

`seed_winding` is the nearest integer to W at the seed.
`REPORT.json` describes the arrays in `confidence`. They give the seed node,
the confidence score, the median gap and the reason each end stopped.
Codes 0 through 5 mean length, support, retreat, skip, gap and crossing limit.
A zero score indicates that the largest relative gap error reached the tolerance.

Use a new output name under an existing parent outside the inputs.
Keep the workspace on a private local POSIX filesystem. Retry the same
command after an interruption. The exporter checks the request and each
completed block in `OUTPUT.partial` before reuse.

A changed request or
damaged block fails the retry. Select a new output for a different request.
Native checkpoints have their own format. Do not reuse a Python partial.
The final rename refuses to replace an existing output.

Each crop includes a halo. Divide the sampled half-ray length, including
its last whole step, by the smallest node spacing. Round up and add two
nodes.

Use at least `edge_margin + 1` nodes. A crop must fit the
[resident array limit](../../ref/native-arrays.md). Reduce the ray length or block size if necessary.
Allow disk space for the block records and the final store at the same time.

The exporter streams the shard and reads the confidence columns again
to compute exact order statistics. Each half-ray permits at most 4,194,304
steps. Each axis permits at most 16,777,216 seeds. Levels and rounded seed
windings must fit signed 16-bit integers.

## Check the implementation

The [native tests](../../../engine/tests/crossings.cpp) check all ten NPY files
against the [reference cylinder fixture](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/tests/test_spiral_crossings.py).
They also check physical radii, shifted Zarr data, masks, fractional seeds,
empty output, invalid settings and checkpoint recovery.
The [API](../../../engine/include/wf/crossings.hpp) returns the same JSON summary
as the command. These synthetic checks do not qualify a specific CT scan
or a downstream fit.
