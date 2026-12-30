# Operator manual

Use this manual for private research with the current C++ engine. Keep scans, model weights and results outside Git.
[Production qualification](../migration/qualification.md) remains open.

Sprezzatura estimates where a papyrus sheet passes through a computed tomography (CT) volume.
A **candidate sheet** is a proposed surface. Each mapped pixel of its flat image retains a position in the scan.
Use those positions to make sure that the candidate follows the intended sheet.

## Choose your workspace

| What you have | Where to start | What you need |
| --- | --- | --- |
| A Linux computer and a terminal | [First sheet on CPU](first-sheet.md) | The native command and a writable private folder. The example generates its own data. |
| An existing Studio project | [Web UI walkthrough](studio.md) | Project permissions, a running native worker and an input revision or a file to import |
| A notebook environment | [Jupyter and Colab collection](../notebooks/README.md) | A compatible source revision and private storage. Examine the hardware and data requirements for each notebook. |
| Your own CT | [Select a calibrated crop](scan.md) | Acquisition metadata, a known region and a reference for your target level |
| A saved run | [Monitor or reopen a job](monitor.md) | Original workspace, inputs and executable |
| An exported image with its coordinate files | [Examine the surface](review.md) | The TIFXYZ folder, the source CT and the sampling geometry |
| Predictions, a field or a mesh | [Select a workflow](../advanced/README.md) | The source geometry and records for the earlier stages |

## Decide when to proceed

1. Examine the input identity, axis order and physical units.
2. Find which stages the job actually completed.
3. Do the verification checks for the saved run. Then do the checks for the exported files.
4. Compare the candidate with the source scan.
5. Record unresolved regions before you share an interpretation with an authorized reviewer.

If a check fails, keep the initial workspace. Use the [diagnostic guide](../troubleshooting/README.md).
See the [pipeline](../pipeline/README.md) for the purpose of each stage and the [glossary](../glossary.md) for the terms.
