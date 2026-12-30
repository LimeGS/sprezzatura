# Query UVW and XYZ coordinates

Use `sprezzatura query-uvw --config batch.json --output results` for up to 4,096 points.
Use a new output directory. This CPU command needs a field and a reference mesh.
It does not need a CT stack, Python or a GPU.

```json
{
  "field": "field.npy",
  "grid": {"origin_xyz": [10,0,0], "spacing_xyz": [2,1,1]},
  "reference": {"mesh": "sheet.obj", "w": 3},
  "direction": "uvw_to_xyz",
  "band": [1,5],
  "points": [[3,1,4], [2,2,2]]
}
```

- Use a ZYX NPY or Zarr v2 field. An optional `mask` uses the same layout. A value of 1 indicates support.
- Use a triangular OBJ with one UV pair per vertex. XYZ and grid distances are in micrometres.
  Keep UV in the units of the source mesh. W is the scalar field value.
- Paths are relative to the config. For a pinned input, replace a path with `{"path":"field.npy","sha256":"..."}`.
- The optional inclusive `band` must contain the reference W.
- For `xyz_to_uvw`, supply XYZ positions in `points`. The solver samples W at each point.

Read `QUERIES.json`. The file includes input digests and a summary with the valid and total counts.

The `queries` array preserves input order. For a valid point, read `coordinates`, the zero-based
OBJ face index `face` and the three `barycentric` weights in face order.
Shared edges use the first matching face. Invalid rows keep a `cause` and null result fields.
Even if the process succeeds, examine the valid count.

The solver follows the field gradient to the reference level. It checks the local trajectory
for distinct UV branches and replays the forward path. It rejects unsupported paths,
ambiguous branches and unresolved intersections. Its local search uses one quarter of the
smallest grid spacing. A valid point gives no guarantee about global mesh injectivity.

[The native test](../../../engine/tests/uvw_query.cpp) checks a shifted plane, a curved path with a
known invariant, shared edges, duplicate branches, masks, input hashes and publication conflicts.
