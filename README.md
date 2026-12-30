# Sprezzatura

**Virtually unwrap papyrus scrolls from CT scans.** Sprezzatura reconstructs the curved
surfaces inside a scroll and turns them into flat images. Each mapped pixel retains its
3D position. If a mark appears in a flat image, you can find it in the original scan
and [sample nearby depths](docs/guides/surfaces/native-ct.md) with the same mesh.

[Installation and CPU demo](docs/tutorials/quick-start.md) · [What you can do](#what-you-can-do) · [Performance and quality](#performance-and-quality) · [Documentation portal](docs/README.md)

[Operator manual](docs/operator/README.md) · [Advanced operation](docs/advanced/README.md) · [Pipeline](docs/pipeline/README.md) · [Science](docs/science/README.md) · [Developers](docs/developers/README.md) · [Reference](docs/ref/README.md)

> **Private research software.** Compare each candidate sheet with the original scan.
> [Production qualification](docs/migration/qualification.md) is still open. Do not deploy.

## One scan, many candidate sheets

Sprezzatura estimates a **winding field**. Its value stays almost constant along a sheet.
The value increases by approximately one from one layer to the next.
One field can supply several surfaces.

[![Paris4 at six winding levels. Each column shows a 3D surface, its CT texture and the flat image where available.](components/core/assets/paris4-six-surfaces-preview.jpg)](components/core/assets/paris4-six-surfaces.png)

*Paris4, six winding levels.* Read each column from top to bottom. The flat image at
W = −120 is unavailable. Blank regions indicate a mask or an area with no mapping. Physical sheet identity
remains unverified. [Paris4 CT by the Vesuvius Challenge, AFV v2 by Bruniss](components/core/DATA.md#readme-illustrations).

## What you can do

Start with a scan, reuse existing predictions, or bring a field or mesh from another workflow.
The [C++ engine](apps/native/README.md) runs on CPU and supports CUDA for selected stages.

| Goal | What Sprezzatura gives you |
| --- | --- |
| Find the layers | [Trace papyrus fibres](docs/guides/field/native-fibres.md) and [predict surface orientation](docs/guides/field/native-winding.md) with trained models. The engine also accepts [AFV traces](docs/guides/field/native-afv.md) and [prediction maps](docs/guides/models/native-prediction.md). |
| Reconstruct a large volume | [Solve overlapping tiles](docs/guides/field/native-scroll.md) or [keep a global field on disk](docs/guides/field/native-sweeps.md) when it exceeds RAM. Resume interrupted runs and check convergence across the volume. |
| Follow a sheet through the roll | [Extract multiple levels](docs/guides/surfaces/native-sheets.md), isolate a [spiral turn](docs/guides/surfaces/native-turn.md) or [stitch adjacent turns](docs/guides/surfaces/native-stitch.md) into one continuous mesh. |
| Examine a possible ink feature | [Flatten a mesh](docs/guides/surfaces/native-mesh.md), sample CT layers on either side of it and export [TIFXYZ images, coordinates and masks](docs/ref/native-render.md) for visual review or downstream ink detection. |
| Evaluate a reconstruction | Measure [drift along fibres](docs/guides/field/native-correction.md), [check spacing between turns](docs/guides/surfaces/native-spiral-quality.md) and [compare the exported surface with the field and CT](docs/guides/surfaces/native-surface-audit.md). |
| Reuse and share results | [Map points between a flat sheet and the volume](docs/guides/surfaces/native-uvw-query.md), build [Deep Zoom images](docs/guides/surfaces/native-pyramid.md) or [export curves and predictions](docs/guides/surfaces/native-product-export.md) as AFV and Lasagna OME-Zarr. |

## Performance and quality

### Flattening against CPU Flatboi

In historical CLI benchmarks, CUDA SLIM on an NVIDIA L4 took **about one tenth
of the CPU time** to prepare, flatten and save each crop. Both crops had 18,432 faces.
Both paths used the same storage improvements.

| Crop | Flatboi on CPU | CUDA SLIM on L4 | Speedup |
| --- | ---: | ---: | ---: |
| PHerc 1447 | 12.185 s | 1.124 s | **10.84×** |
| PHerc 0306B | 23.389 s | 2.334 s | **10.02×** |

Both paths preserved all faces and source coordinates, with zero inverted triangles.
Flat corner coordinates differed by at most 0.000025 µm.
Both solvers hit the 200-step limit on the native PHerc 0306B starting mesh.

The SLIM solver alone ran **23–42× faster** across four combinations of crop and starting mesh.
The [measurements](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/tools/flatboi-recovery/slim-cuda.md#measured-results-2026-12-10-colab-l4)
use median wall times from three warm runs per backend with one CPU solver thread. The timings exclude startup,
CT sampling and TIFXYZ export. [Whole-scroll performance remains unmeasured](docs/migration/slim.md#recorded-l4-runs).

### Fibre detection against PyTorch

These historical measurements used the published Qual V2 checkpoint.
The native worker accepts [explicitly pinned Qual V2 weights](docs/guides/field/native-networks.md#qual-v2).
The checkpoint has no production qualification.

Both workers ran Qual V2 in FP32 on the same NVIDIA A100. Across 16 windows from
PHerc 175A, the native worker predicted fibre probabilities in **48 ms per window**
versus **63 ms** for PyTorch. The outputs matched exactly for 99.63% of probability
bytes. The rest differed by one level.

Locating points along fibre ridges took **64 ms per window** versus **186 ms**.
The [native worker found 56,432 points](docs/guides/field/native-networks.md#the-published-v2-checkpoint)
and PyTorch found 56,693. The cause of the difference is unknown.

### Drift before and after correction

A fibre should follow one sheet. Sprezzatura can use some fibres to correct the field
and others to test whether the correction helped. In [12 synthetic tests](docs/guides/field/native-correction.md#drift-on-synthetic-fibres),
eight met the gain criteria. Median drift fell by **67–92%** in those eight.
The other four had 29 held-out fibres each, below the minimum of 30.

These tests measure consistency. Physical sheet identity and ink detection accuracy
require separate evidence from real scans.

## Quick start

- **Try it locally.** [Install the native CLI and reconstruct a synthetic sheet](docs/tutorials/quick-start.md) on CPU without Python, weights or a GPU. Then [replay a real CT crop](docs/tutorials/native-real-crop.md).
- **Work with your scan.** Follow the [calibrated CT workflow](docs/tutorials/native-volume.md), explore [Colab and Jupyter notebooks](notebooks/README.md) or use the [Web UI](studio/README.md) to plan jobs and inspect results.
- **Automate a workflow.** Use the [C, C++ and Python SDK](docs/ref/workflow-sdk.md), [Studio web and MCP](studio/README.md), [queued workers](docs/ref/native-worker.md) or the [local MCP server](docs/ref/native-mcp.md).

[All how-to guides](docs/README.md) · [Troubleshooting](docs/tutorials/quick-start.md#troubleshooting) · [Current research limits](docs/migration/STATUS.md)

## Project information

Use the [Studio runbook](docs/guides/studio/runbook.md) for the native queue
and the [OpenCode guide](docs/guides/development/opencode.md) for repository work.

[Contributing](CONTRIBUTING.md) · [Specifications](docs/specification.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md)

Keep the repository and its artifacts private. The [MIT license](LICENSE) covers the code.
Preserve the [Core](components/core/LICENSE) and [CLI](engine/licenses/cli/LICENSE) licenses and
[third-party notices](engine/licenses/cli/THIRD_PARTY.md). [Scan data and illustrations](components/core/DATA.md) have separate terms.
