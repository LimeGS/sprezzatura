# Advanced operator manual

This manual helps you plan a reconstruction. Select a starting point. Record the conditions necessary to reproduce the result.
Start with a [small calibrated crop](../operator/scan.md). Keep the first successful run as a comparison.

## Select the workflow from your inputs

| Available input and goal | Entry point | Checks before you continue |
| --- | --- | --- |
| CT without model weights, or CT with compatible models | [`reconstruct`](../guides/field/native-reconstruct.md) for one isotropic crop | Examine the bounds, effective field spacing and generated stage configurations. |
| Calibrated arrays or CT with unequal axis spacing | [`plan` and `run`](../tutorials/native-workflow.md) with `sprezzatura-native-v1` | Examine the listed stages, source frame and memory limits. |
| Large CT, one global field and a surface | [`scroll run`](../tutorials/native-volume.md) with `sprezzatura-volume-v1` | Examine scratch space and the global convergence report. |
| Aligned maps or predictions for a large grid | [`scroll prepare`](../guides/field/native-prepare-grid.md) | Examine the support and the published solve recipe. |
| Already prepared observations | [`scroll solve`](../guides/field/native-sweeps.md) | Use the matching `complete/solve.json`. |
| Independent overlapping tiles | [`scroll plan`, `scroll tiles` and `scroll merge`](../guides/field/native-scroll.md) | Examine overlap, the join policy and a separate global verification. |
| Saved field and mask | [`sheets`](../guides/surfaces/native-sheets.md) | Make sure the previous solve converged. Examine the calibration. Provide CT for layer export. |
| Indexed triangle mesh | [Native mesh input](../guides/surfaces/native-mesh.md) | Examine XYZ units, cuts, topology and any existing UV coordinates. |
| Saved TIFXYZ grid | [C++ grid reader and export](../ref/native-render.md) | Call `read_tifxyz`. Examine registration and normals. Call `export_tifxyz` in a new staging directory. |
| Saved `surface/grid.npz` | [CT resampling](../guides/surfaces/native-ct.md) | Register the CT to the source surface. Examine the normals. |
| Repeated or remote jobs | [Developer portal](../developers/README.md) | Examine the active runtime and queue capabilities. |

## Plan the run

1. [Align inputs and select constraints](inputs.md).
2. [Size the solve and select a backend](compute.md).
3. [Select a surface, flattening method and sampling offsets](surfaces.md).
4. [Define the comparison and record the run](experiments.md).
5. [Monitor the job](../operator/monitor.md).
6. [Do the verification checks and physical inspection](../operator/review.md).

For a failed job, use [diagnostics](../troubleshooting/README.md).
For the mathematical assumptions behind these choices, see the [scientific handbook](../science/README.md).
