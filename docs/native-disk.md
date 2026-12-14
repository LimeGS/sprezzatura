# Prepare one chart from a triangle mesh

Use a connected, consistently oriented manifold OBJ. Supply coordinates in
physical units. Save this request beside the OBJ as `chart.json`.

```json
{"schema":"sprezzatura-chart-v1","mesh":"sheet.obj","method":"mvc"}
```

```sh
sprezzatura prepare-chart --config chart.json --output chart
```

Optionally supply `sha256` for the input. Choose a new output directory.
The command writes `mesh.obj`, `parent.npy`, `boundary.npy` and `CHART.json`.
Indices start at zero. Use the parent index of each output vertex to
recover its input vertex. Seams can duplicate a vertex. Face order and
world coordinates stay fixed.

| Method | Result |
| --- | --- |
| cut | Open a disk along edges. Preserve an existing disk. No UV fit. |
| pca | Project onto the first two principal axes. Use near-planar geometry. Tied eigenvalues can change the axes. |
| tutte | Fix a circular boundary by arc length. Solve with uniform weights. |
| mvc | Refine that solution with mean value weights. |
| arap | Start from MVC and perform 20 local and global steps with two fixed vertices. |

The cut follows a spanning tree and removes redundant seams. It does
not minimize seam length. The mesh and linear solver vectors must fit in RAM.
The command rejects invalid maps, including boundary crossings. A map
can still exceed the metric distortion limit. Inspect `metric_pass` and
check the physical surface before use.

In a native recipe, use `surface.seed` with `slim` or `cuda-slim`.
Choose `pca`, `tutte`, `mvc`, `arap`, `existing` (input OBJ with UVs)
or the default `lscm`. A seed does not bypass final validation.
