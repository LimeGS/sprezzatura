# Inspect local charts and transverse profiles

Use `field-topology` on a prediction crop to find connected surface
regions and possible gaps between layers. The command does not establish
physical layer identity. It never changes the field or adds constraints
to a solve.

## Prepare a crop

Use aligned NPY files or local Zarr v2 arrays. The command keeps the crop,
the graph labels and the profile results in memory. Each spatial axis must
have at least two nodes. Use a private directory for the output and keep
the input files unchanged.

| Key | Data |
| --- | --- |
| `probability` | Finite ZYX material probability in the range 0 to 1 |
| `directors` | Finite ZYX array with three XYZ components per node |
| `support` | Optional ZYX binary mask. Zero indicates missing data |
| `reference` | Optional ZYX field that gives a prior order to the layers |
| `origin_xyz` | Position of the first grid node in source voxels |
| `spacing_xyz` | Positive grid spacing in source voxels |
| `voxel_mm` | Physical size of one source voxel in millimetres |

Save this example as `topology.json`. Relative paths start in the recipe
directory. Supply the calibration of your crop.

```json
{
  "schema": "sprezzatura-field-topology-v1",
  "probability": "probability.npy",
  "directors": "directors.npy",
  "support": "support.npy",
  "reference": "prior.npy",
  "origin_xyz": [10, 20, 30],
  "spacing_xyz": [1, 1, 1],
  "voxel_mm": 0.0096,
  "patch_size_mm": 5,
  "max_profiles": 2000,
  "seed": 20261012
}
```

The last three settings show the defaults. To change the profile sampling
pitch, add `profile_step_mm`. The default is the smallest grid spacing in
millimetres. Select a positive pitch that gives 3 to 1,048,576 samples
over the interval from −0.35 to +0.35 mm.

```sh
sprezzatura field-topology --config topology.json --output regions
cat regions/TOPOLOGY.json
```

## Read the results

- `charts.npy` contains signed 64-bit ZYX chart IDs. A value of −1
  indicates that the node has no resolved chart. Charts connect observed
  material with probability at least 0.8 and compatible tangent directions
  in the same physical patch. A one-node interpolation halo can claim an
  observed node if all adjacent claims agree. A halo supplies coordinates.
  It does not add material observations.
- `TOPOLOGY.json` records the input and chart digests, chart counts and
  transverse relations. A profile starts at a sampled supported node with
  probability above 0.8. Consecutive peaks need a separation of 0.12 to
  0.30 mm, complete support between them and at least two interior samples
  below 0.2. The peak detector requires height 0.8 and prominence 0.3.
  The historical counter `ambiguous_profiles` counts rejected peak pairs.
- The command reports a pair of XYZ endpoints in source voxels only when
  the reference resolves the order. It counts other accepted gaps under
  `unresolved_order`. Without a reference, the relation list is empty.
  Check `physical_gap_mm` and the declared reference before further use.
  The report always sets `physical_acceptance` to false.

## C++ interface

The [topology API](../../../engine/include/wf/topology.hpp) exposes
`geometry_charts`, `chart_domains`, `profile_relations` and
`build_transversal_inventory`. It also provides three curve and chart
operations in `wf::flow::topology`.

- `split_segments` returns half-open index ranges. It splits at missing
  points, explicit breaks and chart changes. It omits single points.
- `sample_segment` returns equally spaced samples in voxel coordinates
  and trapezoidal weights in millimetres. The default pitch is 0.15 mm.
- `chart_offsets` assigns zero to the first chart of each connected group.
  It rejects contradictory transition cycles.

See the [native tests](../../../tests/native/topology.cpp) for examples.
