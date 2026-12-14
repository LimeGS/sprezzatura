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
