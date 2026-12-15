# Check a constant-W sheet

Use [sheet_checks.hpp](../../../engine/include/wf/sheet_checks.hpp) to calibrate
a UV chart, locate its reference anchor and check source ownership.
These CPU functions use in-memory meshes. They do not change the inputs.

## Calibrate a native chart

Use one XYZ frame and one length unit for the mesh, centerline and
reference height. Use micrometres if you plan to build a native atlas.
The centerline must contain at least two finite XYZ points in order of
strictly increasing Z.

```cpp
#include "wf/sheet_checks.hpp"
#include "wf/mesh.hpp"

wf::flow::SheetAnchor inspect(const wf::flow::Mesh& solved,
                              std::span<const wf::flow::Vec> centerline,
                              double height) {
    auto fit = wf::flow::calibrate_sheet(solved);
    wf::flow::check_chart(fit.mesh);
    return wf::flow::reference_anchor(fit.mesh, centerline, height);
}
```

Use the calibrated mesh and the returned UV pair together in the
[atlas recipe](native-atlas.md). An anchor is valid only in its own UV
frame. Save the calibrated mesh with `write_obj`.

* `scale_uv_to_world` removes the minimum U and V and multiplies both
  coordinates by the ratio of total XYZ length to total UV length.
  Each undirected mesh edge counts once. The function rejects collapsed
  edges, inconsistent winding and duplicate or degenerate source faces.
* `calibrate_sheet` also fits a linear height gradient by least squares.
  It rotates the UV coordinates to put that gradient along positive V.
  Check the returned direction and Z correlation. A horizontal sheet has
  no height direction and can use the scale operation alone.
* `reference_anchor` intersects nonhorizontal edges with the requested Z.
  It interpolates the centerline and uses its nearest endpoint outside
  the centerline range. The smallest absolute angle from positive X wins.
  Angles rounded to 12 decimal places can tie. The smaller U wins that
  tie. The return value includes the XYZ point and its source edge.
* `sheet_quality` computes two masks per triangle. Display requires a
  positive map, singular values from 0.5 to 2 and a ratio at most 1.25.
  The scientific mask requires both singular values within 0.02 of one.
  Inspect area fractions and the 95th percentile of valid face errors.
  These are geometric tests. They cannot establish physical acceptance.

## Check a prepared sheet against the source

1. Supply the trusted SHA-256 of a historical `PREPARED.json` to
   `load_prepared_sheet(directory, digest)`. Keep all files immutable.
   The reader checks the normalized W level, metadata and payload hashes.
   It compares `inputmesh.obj` with `initial-map.npz` and reads the
   disconnected source inventory.
2. Independently authenticate the original mesh database and manifest
   against the returned digests. Read that exact level in source order
   into a `SheetLevel`. Include the original vertex and face IDs. Keep
   the original orientation of each triangle.
3. Supply a trusted solver result with unchanged XYZ and face rows.
   For historical runs, check the checkpoint identity, completion status
   and solver settings before use. This interface takes the solved mesh
   directly. It does not launch a historical solver or authorize a run.
4. Call `validate_sheet(prepared, source, solved, reference_z)`. If the
   preparation lacks a centerline, set `prepared.centerline` first.
   The check verifies the exact principal vertex and face rows and the
   disconnected IDs. Every source face must occur exactly once. It rejects
   changed geometry, nonlocal UV contacts, inverted faces and charts with
   no displayable area.
5. Review `passes_native_metric` separately. A false value requires
   further work before native rasterization. The native contact check
   rejects overlaps instead of returning an overlap list.

Use up to one million vertices and two million triangles per prepared
part. Use nonnegative integer IDs up to 2⁵³. The source arrays, solved
mesh and calibrated chart must fit in memory. A valid file digest cannot
substitute for an independent source check.

## Inspect coverage and sample the volume

Use `sheet_coverage` with unique source face rows and their component
labels. The result includes mapped area, source area and component count.
Use `domain_edges` with one eligibility byte per face. It returns sorted
undirected edges whose incidence differs from two in the eligible domain
of finite, positively oriented UV triangles.

Construct `SheetPixelBounds` with the mesh, top-left UV, positive pitch
and canvas size. Call `batches` with the column, row, width, height and
a callback. Each batch lists candidate faces in source order. The list
can include false positives. Apply an exact coverage test before sampling.
The leaf budget defaults to 8 MiB. Allow extra space for one block box per
256 leaves and one output batch. Small budgets group adjacent source rows.

Use `sample_volume` for a Cartesian product of three nonempty ZYX index
lists. Repeated indices and arbitrary order are supported. The reader
opens local NPY or Zarr v2 volumes and reads crops for the selected
chunks. The output must fit the [resident array limit](../../ref/native-arrays.md). Missing required
chunks fail the operation. See the [native tests](../../../engine/tests/sheet_checks.cpp).

## Verify historical level data

Call `verify_level(level_directory, expected_identity, current_ct_ledger)`
before reusing a matrix level. It checks the identity in `LEVEL.json` and
the digest of every listed file. It compares the `chunks` tables of
`ct-used.sqlite` and the current ledger in key order. The current table
can contain extra rows. Every old key must retain its SHA-256.

Use checkpointed SQLite snapshots without pending journal data. Keep both
databases unchanged during verification. This check compares provenance
records. Check the actual CT data separately. For a local historical
export, call `verify_missing_ct(ct_root, level_record)` to confirm that
each chunk in `unavailable_ct_chunks` is still absent. Supply the root
for the recorded relative paths. The command cannot check a remote store.

## Publish a chart checkpoint

Create a private checkpoint directory with a trusted `IDENTITY.json`.
The `energy` value must be `symmetric_dirichlet`. The `source_obj_sha256`
value must match the immutable original OBJ. Supply a solved mesh with
the same XYZ and triangles. Only UV coordinates can change.

```cpp
#include "wf/sheet_checks.hpp"

wf::flow::Json save_batch(const wf::flow::Path& root, const wf::flow::Path& original,
                          const wf::flow::Mesh& solved, const std::string& identity_digest,
                          const std::string& previous_digest, double energy) {
    return wf::flow::publish_checkpoint(root, original, solved, identity_digest,
                                        previous_digest, 20, energy, false);
}
```

Pass the SHA-256 of the previous `LATEST.json` or an empty string for the
first publication. Use positive, finite energy and a cumulative iteration
count from 1 through 200. Each new batch must advance the previous count.
A converged batch is final. The writer holds an exclusive directory lease.
Do not run other writers outside this protocol.

The writer publishes a complete OBJ and batch receipt before replacing
`LATEST.json`. After an interruption, repeat the same request if the
latest pointer did not advance. The writer reuses an identical orphan
batch. A conflicting batch fails. Use `load_checkpoint` from
[chart_checkpoint.hpp](../../../engine/include/wf/chart_checkpoint.hpp) with
the current digests to reload the UV warm start. A checkpoint contains
no iterative solver state and grants no physical approval.
