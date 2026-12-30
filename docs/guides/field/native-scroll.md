# Native scroll planning and execution

The C++20 commands plan one isotropic CT level and solve independent
overlapping tiles in ZYX order. Optional stages join the fields, refine a
shared objective and produce a surface. The native CPU workflow runs
without an interpreter, network, model runtime or GPU.

## Geometry

Save this synthetic example as `scroll.json`. The geometry alone suffices
for `sprezzatura scroll plan --config scroll.json`, which reads no CT or
prediction data.

```json
{
  "schema": "sprezzatura-scroll-v1",
  "shape_zyx": [200, 200, 1030],
  "bounds": [4, 37, 8, 41, 3, 1027],
  "origin_xyz": [7, 20, 33],
  "level_spacing_um": 8.64,
  "field_spacing_um": 34.56,
  "tile_nodes": 192,
  "overlap_nodes": 32
}
```

`shape_zyx` is the full level shape. The XYZ origin in micrometres is
the first sample of that level. Bounds default to the full CT and use
half-open Z, Y, X pairs. The ratio
`field_spacing_um / level_spacing_um` must equal a positive integer
within relative tolerance `1e-9`. The first selected voxel is the first node.

The last node lies on the lattice inside the box. Each axis needs two
nodes. Core and halo node limits in the plan are inclusive, and CT
`roi` upper limits are exclusive.

Cores share 64-node chunks as evenly as possible, with extras at the
end. The core maximum must be a positive multiple of 64. The halo must
be a nonnegative multiple of 16. This example yields 9 × 9 × 256 nodes.
X cores cover 0–127 and 128–255, and their expanded tiles cover 0–159
and 96–255. The CT X ranges are [3,640) and [387,1024).

## Execute a local scan

Run `sprezzatura demo --output scan` once. Save the following as
`scan/scroll.json` for a synthetic test that assigns a new isotropic
calibration to the pattern. Real inputs need their own verified spacing,
frame, origin and sheet calibration. For the first tile run, select a new
output directory under an existing parent.

```json
{
  "schema": "sprezzatura-scroll-v1",
  "shape_zyx": [6, 8, 32],
  "origin_xyz": [0, 0, 0],
  "level_spacing_um": 1,
  "field_spacing_um": 1,
  "tile_nodes": 64,
  "overlap_nodes": 16,
  "frame": "synthetic/planar",
  "calibration": "Synthetic isotropic samples, four per period",
  "sheet_step": 1,
  "ct": "ct.npy",
  "solver": {"mode": "session", "maxiter": 1000}
}
```

```sh
sprezzatura scroll plan --config scan/scroll.json
sprezzatura scroll tiles --config scan/scroll.json --output batch --iterations 0
sprezzatura scroll tiles --config scan/scroll.json --output batch
sprezzatura scroll tiles --config scan/scroll.json --output batch
```

The first execution requests a pause at iteration zero. The next resumes
and the third verifies the completed run. The iteration limit applies to
each CPU session as an absolute target. To request a pause, create
`batch/STOP`.

Before you resume, remove `batch/STOP`. Keep the binary,
config path and bytes, input paths and contents unchanged. A directory
lock excludes concurrent batch writers.

The root contains `SCROLL.json`, `tile-ZZZ-YYY-XXX` native workspaces,
an optional `merged` workspace, and a terminal `complete/receipt.json`
binding the plan and final stage hashes. Examine the joined array at
`merged/field/data/field.npy` and the seam statistics and number of fitted
overlaps in `merged/field/receipt.json`.
The C++ entry point `verify_scroll_seal` takes a shared lock and requires
the original config, inputs, executable identity and a terminal receipt.
It does not resume an incomplete run.

## Other inputs and scope

Paths resolve relative to the config. Supply a local NPY file or a selected Zarr v2 array directory.
Use a string or an object with `path` and an optional `sha256`. See [array limits](../../ref/native-arrays.md).

* Classical `ct` needs a full-level scalar volume. At ratio one the
  recipe reads the CT crop directly. At larger ratios each tile takes
  samples at `roi_lo + ratio * local_node` on all three axes. There is no
  averaging or interpolation.

    Select a CT level appropriate for this
    sampling interval. NPY reads use bounded rows and Zarr reads reuse a
    decoded chunk. Each sampled tile needs eight bytes per node on disk
    plus its NPY header and checksum receipt in `sample-ZZZ-YYY-XXX`.
    Verification checks this derived input and the source CT. Surface
    sampling still uses the source CT at full resolution. Optional
    `threshold` applies only to this route.
* Instead, provide `observations` with `target`, `weights` and `observed`,
  or `winding` with `probability`, `normal`, `phase` and optional `sign`
  (+1 or −1). These are prealigned arrays on the **selected field grid**,
  including the selected bounds and stride. The target and normal append
  a final XYZ axis of length three. The workflow preserves prepared signs.
  Classical CT uses overlap sign alignment. An optional external model can
  export winding arrays.
* An optional [native surface](../../tutorials/native-workflow.md) requires an explicit
  `level` in field units. Add full-level `ct` to the prepared routes only
  for surface sampling. CT coordinates keep the original level origin
  and spacing.
* `merge` defaults to true and requires positive overlap for multiple
  tiles. Set it to false to keep independent solves without a joined
  field or surface. A plan allows up to 8192 tiles. Vector arrays must fit
  the [resident array limit](../../ref/native-arrays.md).

    The in-memory join needs all expanded
    fields and masks plus the global grid of at most 67,108,864 nodes and
    scratch storage. Budget memory separately. Crops bound numerical reads
    while integrity checks hash whole sources repeatedly.

Each tile has a local gauge and local boundary conditions. A
[merged field](../../ref/native-tile-merge.md) can contain separately gauged
components when observed overlaps are sparse. Review overlap support,
orientation, seam errors, and physical levels before you use the surfaces.

`COMPLETE` reports completed stages. Without refinement global convergence
remains `null`. Physical review stays `unassessed`. Use a
[streamed audit](native-stream-verify.md) to check a sealed merge against
its explicit observations.

## Global refinement

For a bounded grid with explicit observations and a merge, you can solve the full problem after the join.
To do this, set `refine` to true. This example uses the
same field grid for all arrays. Pairs can cross arbitrary tile boundaries.

```json
{
  "schema": "sprezzatura-scroll-v1",
  "shape_zyx": [5, 5, 128],
  "origin_xyz": [0, 0, 0],
  "level_spacing_um": 2,
  "field_spacing_um": 2,
  "tile_nodes": 64,
  "overlap_nodes": 16,
  "frame": "synthetic/planar",
  "calibration": "One turn per field sample",
  "sheet_step": 1,
  "observations": {"target": "target.npy", "weights": "weights.npy", "observed": "mask.npy"},
  "refine": true,
  "refinement_solver": {"maxiter": 4000},
  "fixed": "fixed.npy",
  "pairs": "pairs.npy",
  "pair_weight": 3,
  "reference": "reference.npy",
  "reference_weight": "lambda.npy"
}
```

All five global term settings in the example are optional and apply only
to refinement. `fixed` contains hard values with NaN at free nodes.
`pairs` contains N × 2 integer flat C-order indices on the selected ZYX
grid. Its nonnegative equality penalty defaults to 3.

`reference` requires
`reference_weight`, a nonnegative scalar array or nodal volume. References
and fixed values are in raw field units. The planner rejects global terms
without refinement, classical or winding refinement, fibres and arbitrary
stencils.

The ordinary `solver` handles individual tiles. The independent
`refinement_solver` uses a [prepared CPU FP64 session](../../ref/native-solve.md)
at relative tolerance 1e-12. The default profile permits up to 65,536
nodes and 131,072 rows including edges. Set `spill_rows` to true for up to 16,777,216 nodes and 67,108,864 rows.
The prepared byte and term limits also apply. Arrays, the join and preparation still need RAM.

The merged field supplies the initial values. The warm start shifts its
level to match the first hard anchor and imposes each anchor. With no
absolute term the global gauge fixes node zero. The solver rebuilds
the recurrence for the shared equations and publishes the seed and first
checkpoint together under `refined/state`. Use `--iterations` to pause and
resume at absolute CPU session iterations. With resident tiles this limit
applies only to refinement.

The final field is `refined/field/data/field.npy`. Requested surfaces
and renders also live under `refined`. The terminal receipt binds the
merged result, seed and refined result. It sets `global_converged` to true
only after the global solver and independent field verification pass.
