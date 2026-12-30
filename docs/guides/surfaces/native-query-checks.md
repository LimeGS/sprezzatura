# Check a guide or query winding tiles

Use [the C++ query API](../../../engine/include/wf/query_checks.hpp) with
`wf_workflow`. All operations run on the CPU. The
[guide command](native-guide.md) also runs the projection precheck automatically.

## Check the projected guide

Call `precheck_projection` with a field, optional support, physical geometry,
sampled guide, stride and level. Use the grid before projection. Mark only nodes
that belong to complete visible cells. Field arrays use ZYX order. The guide
stores XYZ locations in micrometres and directions in two YX arrays with three
components per sample. A window has 128 or 256 pixels on each side.

For each visible node the check estimates the distance to the closest field
boundary along either ray direction. The check keeps up to 64 nodes with the
smallest distances. Ties use the row-major pixel index. The check calls the
same root solver as the full projection. Each batch has up to eight rays.
The check stops after the first batch with a result other than `UNIQUE`.

- `selected_nodes` counts the ranked nodes. The size of `samples` gives the
  number of evaluated rays. Each sample includes its position, direction,
  pixel, exit distance and root result.
- If `failure` has a value, it indexes the first failed sample. The guide
  command reports the failed pixel before publication.
- An empty failure field gives no guarantee for the other pixels. The command
  reuses successful roots and tests all remaining visible nodes.
  `GUIDE.json` records `precheck_samples`. A separate geometry audit is still required.

## Bound one scalar residual

Call `segment_value_interval` to bound the trilinear value minus the level.
Supply eight finite double values in ZYX order, with X changing fastest.
Pass two endpoints in local **ZYX** coordinates. Each coordinate is a closed
interval in [0, 1]. For an exact binary64 coordinate, set both bounds to its value.

For a rational coordinate, supply a binary64 enclosure. The parameter `t`
runs from 0 at the first endpoint to 1 at the second.

The interval operations round outward. A bound that contains zero cannot
establish a crossing. Use `guide_ray_roots` for the exact cell traversal
and cubic root count. The residual API rejects overflow, invalid bounds
and unsupported floating point environments.

## Select synchronized winding tiles

Construct a `WindingQueryIndex` from ordered tile regions. Use physical XYZ
origins and spacing, ZYX sample counts and signs of +1 or −1. The index owns
the metadata. It stores no image arrays.

- `query_box` returns zero-based input indices in ascending order. Both
  endpoints are inclusive. The comparison tolerance is 1e−9 physical units.
  Empty indices and nonfinite bounds give no matches.
- `query_points` ignores any point with a nonfinite coordinate and queries
  the bounding box of all remaining points. A tile between two points can
  match even when neither point is inside that tile.
- Supply a loader that checks source identity and returns phase-aligned arrays
  before global sign correction. It runs once for each matching tile. Scalars
  use ZYX order. Vectors and embeddings put channels last. A negative sign
  reverses normals, phase and the optional phase gradient. It preserves
  probability, embedding and feather weights.

The caller owns the returned arrays. Bound the query extent if all matching
tiles together exceed memory. For metadata-only queries, call `query_box`.

See [the tests](../../../engine/tests/query_checks.cpp) for root failures, tie
ordering, invalid support, interval bounds and tile sign handling.
