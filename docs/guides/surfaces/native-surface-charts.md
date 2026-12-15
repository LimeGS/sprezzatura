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
duplicate vertices. Each source face appears once. The full source mesh and
the edge index must fit in RAM. Tied eigenvalues can change the cuts.

[Fit each disk](native-disk.md) and verify the UV maps before use.
The [patch API](native-patches.md) can align shared seams. To view separate
charts with known anchors, [build a CT atlas](native-atlas.md). This
partition uses a face budget. It cannot guarantee a distortion limit.

## Check face ownership at median ties

The cut uses the order in the [CLI atlas](../../../components/cli/src/winding_field/surface_atlas.py).
For triangle centres that vary on two coordinate axes, the solver uses
the two-dimensional covariance directly. It rounds the first projection
product and fuses the second product with the addition. It orders exact
ties by source face ID. A one-ulp change can separate an isolated face
from a different neighbour at the next cut.

Run `ctest --test-dir build -R '^workflow-surface_charts$' --output-on-failure`.
The native test reads the published OBJ and NPY files. It checks the
five charts on the square grid and the six on the grid with a hole.
The isolated source faces are 85 on the square and 14 and 105 on the
grid with a hole. The check covers the source index at each corner.

For an independent comparison, run the installed scientific CLI environment
against the compiled executable.

```sh
"$SCIENCE_PYTHON" -I tests/integration/chart_reference.py build/sprezzatura
```

The comparison adds a disconnected island to the perforated grid. It also
checks the three coordinate planes, a reflection and a curved grid.
It compares the ordered face IDs, per-corner source IDs and XYZ positions
exactly. It verifies the receipt digests against the published files.
Repeated eigenvalues in three dimensions and arbitrary near-ties remain
outside this evidence. A matching partition does not establish physical
sheet identity or the absence of self-intersections.
