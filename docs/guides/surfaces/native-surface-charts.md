# Divide a mesh into connected charts

Save the following recipe as `split.json` beside the original OBJ.

```json
{"schema":"sprezzatura-surface-charts-v1","mesh":"sheet.obj","max_faces":50000,"max_charts":8,"max_depth":3}
```

Run `sprezzatura split-charts --config split.json --output parts`.
Choose a new output directory. This command groups faces that share edges.
Each large component splits at the median along the principal direction of
its triangle centres. The command finds connected components again after
each split. The command stops if it needs more than the configured chart
count or depth. The maximum values are eight charts and three cuts per path.

Read `CHARTS.json`. Each numbered directory has a disk mesh, `faces.npy` and
`vertices.npy`. The arrays map local indices to original indices. Seams can
duplicate vertices. Each source face appears once unless optional filtering is
enabled. The full source mesh and the edge index must fit in RAM. Tied
eigenvalues can change the cuts.

Optional keys `max_stretch` (> 0) and `min_chart_faces` (>= 1) prune bridge
necks and small islands before export. The command detaches nonmanifold pinch
vertices into local corner fans, computes per-face LSCM distortion on each
chart, excises faces above `max_stretch` over up to four rounds, and drops
components below `min_chart_faces`. When either key is set, `CHARTS.json` adds
`excised_faces` and `dropped_faces`. Without them, `CHARTS.json` does not change.

[Fit each disk](native-disk.md) and verify the UV maps before use.
The [patch API](native-patches.md) can align shared seams. This
partition uses a face budget. It cannot guarantee a distortion limit unless
`max_stretch` prunes high-distortion faces.

## Check face ownership at median ties

The cut uses the order in the [CLI atlas](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/src/winding_field/surface_atlas.py).
For triangle centres that vary on two coordinate axes, the solver uses
the two-dimensional covariance directly. It rounds the first projection
product and fuses the second product with the addition. It orders exact
ties by source face ID. A one-ulp change can separate an isolated face
from a different neighbour at the next cut.

Run `ctest --test-dir build -R '^workflow-surface_charts$' --output-on-failure`.
The native test reads the published OBJ and NPY files. It checks the
five charts on the square grid and the six on the grid with a hole.
The isolated source faces are 85 on the square and 14 and 105 on the
grid with a hole. A disconnected triangle adds a seventh chart with face
120. The check covers the source index at each corner and the receipt digests.

For an independent comparison, run the [historical wheels](../../migration/operation-replay.md#compare-candidate-binaries-with-the-historical-wheels)
against the compiled executable.

```sh
bash tools/qualification/operation_history.sh chart "$PWD/build/sprezzatura"
```

The comparison adds a disconnected island to the perforated grid. It also
checks the three coordinate planes, a reflection and a curved grid.
It compares the ordered face IDs, per-corner source IDs and XYZ positions
exactly. It verifies the receipt digests against the published files.
Repeated eigenvalues in three dimensions and arbitrary near-ties remain
outside this evidence. A matching partition does not establish physical
sheet identity or the absence of self-intersections.
