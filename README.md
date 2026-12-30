<div align="center">

<img src="studio/apps/web/public/brand/winding-field-mark.svg" width="68" height="68" alt="Sprezzatura spiral mark" />

# Sprezzatura

**Virtually unwrap ancient papyrus scrolls from 3D CT scans with one continuous winding field.**

[![Engine: C++20](https://img.shields.io/badge/engine-C%2B%2B20-00599C?logo=cplusplus&logoColor=white)](apps/native/README.md)
[![GPU: CUDA](https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white)](docs/migration/slim.md#recorded-l4-runs)
[![SDK: C · C++ · Python](https://img.shields.io/badge/SDK-C%20%C2%B7%20C%2B%2B%20%C2%B7%20Python-3776AB)](docs/ref/workflow-sdk.md)
[![Docs: ASD-STE100](https://img.shields.io/badge/docs-ASD--STE100-6E40C9)](docs/specification.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-2EA44F)](LICENSE)

[One Field](#one-field-every-sheet) · [Spiral Fit vs. Sprezzatura](#use-it-instead-of-or-with-spiral-fit) · [Pipeline](#how-the-pipeline-works) · [60-Second Quickstart](#60-second-quickstart) · [Measured Speed](#measured-speed-and-quality) · [All Guides](docs/README.md)

</div>

---

**Sprezzatura** turns 3D computed tomography (CT) volumes of rolled papyrus scrolls into flat, readable sheets.
Solve one continuous **winding field** across the scan, then extract many sheets without solving the volume again.
Every flat pixel keeps its exact 3D position in the scan.
When you see a mark, you can [sample nearby CT depths](docs/guides/surfaces/native-ct.md) without rebuilding the mesh.

| **One field, many sheets** | **Native C++20 and CUDA speed** | **Standalone or `villa` companion** |
| :--- | :--- | :--- |
| Estimate `W(x, y, z)` once over the volume. Extract single levels, full turns, or stitched multi-turn sheets from that field. | Flatten crops **10× faster** on GPU (`23–42×` faster SLIM solver) and trace fibre ridges **3× faster** than PyTorch. Core runs need zero Python. | Run end to end in one C++20 binary. Export crossings to `villa` spiral fit or `TIFXYZ` stacks to [`sprezzatura-ink`](https://github.com/LimeGS/sprezzatura-ink). |

<div align="center">

[![Paris4 at six winding levels. Each column shows a 3D surface, its CT texture and the flat image where available.](components/core/assets/paris4-six-surfaces-preview.jpg)](components/core/assets/paris4-six-surfaces.png)

*Six winding levels from one Paris4 field (click for the 9600 × 5400 PNG). Read each column from top to bottom: 3D geometry, CT texture, and flat sheet. The flat image at `W = −120` is unavailable. Blank areas are masked or unmapped, and physical sheet identity remains unverified. [Paris4 CT by the Vesuvius Challenge; Automated Fiber Volume (AFV) v2 by Bruniss](components/core/DATA.md#readme-illustrations).*

</div>

> [!IMPORTANT]
> **Private research software.** Always check each candidate sheet against the original CT volume. [Production qualification](docs/migration/qualification.md) and physical sheet validation remain open. Do not deploy this build in production.

---

## One field, every sheet

A **winding field** assigns a scalar layer number `W` to every supported point in a CT volume.
The value stays nearly constant along one papyrus sheet and rises by about one across each next layer.
This dense 3D field models tight folds and lets you extract many candidate surfaces without solving the scan again.

<div align="center">

[![Paris4 CT in XY, XZ and YZ views beside global B2 and fine-candidate winding contours](components/core/assets/ct-winding-preview.jpg)](components/core/assets/ct-winding.png)

*Predicted winding contours on real Paris4 CT at 9.6 µm per pixel (click for full resolution). Compare the original CT (left) with the 307.2 µm global B2 field (center) and the 19.2 µm candidate (right). Contour overlays show numerical QC and do not certify physical sheet identity. [Data attribution and terms](components/core/DATA.md#readme-illustrations).*

</div>

---

## Use it instead of, or with, spiral fit

Most scroll pipelines fit a parametric spiral surface directly to sparse patches, tracks, and surface normals.
Sprezzatura takes a field-first path.
Use it as a standalone alternative to spiral fitting, or feed its outputs directly into `villa`.

| Dimension | Parametric spiral fit (`villa`) | Sprezzatura winding-field pipeline |
| :--- | :--- | :--- |
| **Core model** | Fits a cylindrical spiral surface to sparse patches and tracks. | Solves a dense 3D scalar winding field `W(x, y, z)` across the volume first. |
| **Tight folds and hairpins** | Overhangs and compressed layers can crowd or slip across turns. | [Surface Nets and `turn-slim`](docs/guides/surfaces/native-sheet-extract.md) unfold S-folds in 3D without cylindrical overhang projection. |
| **Re-extraction cost** | Changing surface targets often needs a new fit. | Extract many levels, single turns, or stitched multi-turn sheets from one solved field. |
| **CT and fibre locking** | Depends on upstream tracks and patch anchors. | [Locks mesh vertices and pixels to CT peaks and H and V fibres](docs/guides/surfaces/native-sheet-extract.md) with bounded drift guards. |
| **Interop with `villa`** | Reference community pipeline for Grand Prize work. | Exports [`winding_inference_crossings` v1](docs/guides/surfaces/native-crossings.md), [AFV curves, and Lasagna OME-Zarr](docs/guides/surfaces/native-product-export.md) directly to `villa`. |
| **Runtime and scale** | Python and VC3D toolchain. | Single native C++20 binary with optional CUDA, disk-backed sweeps, [SDK](docs/ref/workflow-sdk.md), [Web UI](studio/README.md), and [MCP](docs/ref/native-mcp.md). |

Already running `villa` spiral fit? Run native C++20 inference and field solving, then call [`export-spiral-crossings`](docs/guides/surfaces/native-crossings.md) to supply dense relative-winding rays to your fitter.

---

## How the pipeline works

Start from a raw CT volume, reuse existing model predictions, or import a saved field from another workflow.
The [native C++20 engine](apps/native/README.md) runs on CPU and uses CUDA for selected inference, solver, and flattening stages.

```mermaid
flowchart TD
    A["3D CT Volume (NPY · Zarr v2 · Remote Cached Zarr v3)"] --> B["Native C++20 and CUDA Inference (WSM v3 + Qual V2 or Ridge Fibres)"]
    A2["Existing Inputs (AFV Fibres · Prediction Maps · Saved Fields)"] --> C
    B --> C["Global 3D Winding Field Solve (Overlapping Tiles · Disk-Backed Sweeps · Drift Correction)"]
    C --> D["Intrinsic Sheet Extraction (Surface Nets · CT Sheet Locking · Fibre-Aligned CUDA SLIM)"]
    C --> E["Villa Spiral Fit Interop (export-spiral-crossings · calibrate-spiral · AFV · Lasagna)"]
    D --> F["Audited Products (TIFXYZ Stacks · Deep Zoom Pyramids · UVW Queries)"]
    F --> G["Downstream Ink Reading (sprezzatura-ink · VC3D)"]
```

| Goal | What Sprezzatura gives you |
| :--- | :--- |
| **Find the layers** | [Trace papyrus fibres](docs/guides/field/native-fibres.md) and [predict surface orientation with Winding Surface Model v3 (WSM v3)](docs/guides/field/native-winding.md) using native workers. Import [AFV traces](docs/guides/field/native-afv.md) or [prediction maps](docs/guides/models/native-prediction.md). |
| **Solve a large scroll** | [Solve overlapping tiles](docs/guides/field/native-scroll.md) or [keep a global field on disk](docs/guides/field/native-sweeps.md) when a volume exceeds RAM. Resume interrupted runs with verified SHA-256 receipts. |
| **Follow a sheet through the roll** | [Calibrate the scroll axis and phase](docs/guides/surfaces/native-calibration.md), [extract sheet-locked, fibre-aligned meshes](docs/guides/surfaces/native-sheet-extract.md), [render multiple levels](docs/guides/surfaces/native-sheets.md), isolate a [spiral turn](docs/guides/surfaces/native-turn.md), or [stitch adjacent turns](docs/guides/surfaces/native-stitch.md). |
| **Flatten and inspect ink** | [Flatten meshes with Scalable Locally Injective Mappings (SLIM)](docs/guides/surfaces/native-mesh.md), sample CT offsets on both sides, and export [TIFXYZ images, coordinates, and masks](docs/ref/native-render.md) for visual review or [`sprezzatura-ink`](https://github.com/LimeGS/sprezzatura-ink). |
| **Check a reconstruction** | Measure [drift along fibres](docs/guides/field/native-correction.md), [check spacing between turns](docs/guides/surfaces/native-spiral-quality.md), and [audit each exported surface against the field and CT](docs/guides/surfaces/native-surface-audit.md). |
| **Share and interoperate** | [Export crossings for `villa` spiral fit](docs/guides/surfaces/native-crossings.md), [map points between flat sheets and 3D CT](docs/guides/surfaces/native-uvw-query.md), build [Deep Zoom pyramids](docs/guides/surfaces/native-pyramid.md), or [export AFV and Lasagna OME-Zarr](docs/guides/surfaces/native-product-export.md). |

---

<a id="quick-start"></a>

## 60-second quickstart

### 1. Reconstruct and verify a sheet on CPU

Build the native CLI on Linux without Python, model weights, external data, or a GPU.

```sh
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CT=ON
cmake --build build/cpp --target sprezzatura --parallel 2
build/cpp/sprezzatura demo --output scan
build/cpp/sprezzatura verify --output scan/run
build/cpp/sprezzatura verify-tifxyz --source scan/run/render/data/tifxyz
```

Check the JSON output from each command.
Both `demo` and `verify` print `"status":"COMPLETE"`, and `verify-tifxyz` prints `"status":"PASS"`.
Follow the [full installation tutorial](docs/tutorials/quick-start.md) for system packages, then [replay a real CT crop](docs/tutorials/native-real-crop.md).

### 2. Run one flag-driven command on a real CT volume

Use [`sprezzatura reconstruct`](docs/guides/field/native-reconstruct.md) to chain fibre tracing, WSM v3 inference, field solving, spiral calibration, flattening, and audit in one command.

```sh
sprezzatura reconstruct \
  --ct scan.zarr/2 --voxel-um 9.6 --z-range 11392:11456 \
  --wsm winding_surface_model_v3.pt \
  --fibres-model checkpoint_final.pth \
  --device auto --spiral --turns 5 --stitch \
  --flatten slim --guards safe --audit --output slice_run
```

Run the same command again to resume a paused job or check finished stages.
Follow the [calibrated CT workflow](docs/tutorials/native-volume.md) for full recipe details.

### 3. Pick your interface

- **Google Colab GPUs:** Run six whole-scroll and per-stage workflows on L4, A100, or T4 runtimes in the [notebook collection](notebooks/README.md).
- **Web UI and worker queue:** Plan jobs and view meshes in [Studio](studio/README.md), or operate [queued workers](docs/ref/native-worker.md) with the [Studio runbook](docs/guides/studio/runbook.md).
- **C, C++, and Python SDK:** Call native stages directly from your code through the [workflow SDK](docs/ref/workflow-sdk.md).
- **Agent automation:** Connect tools to the [local Model Context Protocol (MCP) server](docs/ref/native-mcp.md) or the Studio HTTP MCP endpoint.

---

## Measured speed and quality

All numbers below come from recorded benchmarks on pinned revisions and datasets.

### Flattening against CPU Flatboi (10× faster end to end)

In historical CLI benchmarks, CUDA SLIM on an NVIDIA L4 finished each 18,432-face crop in **one tenth of the CPU time**.
Both backends used the same storage improvements and preserved every face and source coordinate with zero inverted triangles.

| Crop | Flatboi on CPU | CUDA SLIM on L4 | Speedup |
| :--- | ---: | ---: | ---: |
| PHerc 1447 | 12.185 s | **1.124 s** | **10.84×** |
| PHerc 0306B | 23.389 s | **2.334 s** | **10.02×** |

Flat corner coordinates differed by at most `0.000025 µm`, and both solvers hit the 200-step limit on the native PHerc 0306B mesh.
The SLIM solver alone ran **23–42× faster** across four combinations of crop and starting mesh.
These [recorded measurements](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/tools/flatboi-recovery/slim-cuda.md#measured-results-2026-12-10-colab-l4) use median wall times from three warm runs with one CPU solver thread.
The timings exclude startup, CT sampling, and TIFXYZ export, and [whole-scroll performance remains unmeasured](docs/migration/slim.md#recorded-l4-runs).

### Fibre detection against PyTorch (3× faster ridge tracing)

Both workers ran Qual V2 in FP32 on the same NVIDIA A100 across 16 windows from PHerc 175A.

| Stage | PyTorch | Native `sprezzatura-nn` | Speedup |
| :--- | ---: | ---: | ---: |
| Fibre probability inference | 63 ms per window | **48 ms per window** | **1.31×** |
| Fibre ridge point tracing | 186 ms per window | **64 ms per window** | **2.91×** |

Probability bytes matched exactly for **99.63%** of samples, and the remaining bytes differed by one level.
The [native worker found 56,432 ridge points](docs/guides/field/native-networks.md#the-published-v2-checkpoint), while PyTorch found 56,693, for an unknown reason.
These measurements used retired Qual V2 weights.
For current runs, use [compatible, independently pinned weights](docs/guides/field/native-networks.md), because no replacement weights have production qualification.

### Drift reduction after fibre correction (67–92% lower median drift)

One papyrus fibre should follow one physical sheet.
Sprezzatura uses one subset of fibres to correct the winding field and a held-out subset to test the result.
In [12 synthetic tests](docs/guides/field/native-correction.md#drift-on-synthetic-fibres), eight tests met the gain criteria and cut median drift by **67–92%**.
The other four tests contained 29 held-out fibres each, below the minimum threshold of 30.
These tests measure internal consistency only, so physical sheet identity and ink accuracy require separate evidence from real scans.

---

## Scientific honesty and research limits

> [!NOTE]
> Numerical convergence, `verify-tifxyz`, and `audit-surface` checks measure mathematical and file consistency only.
> Automated receipts report `physical_review: "unassessed"` until you inspect the candidate sheet on the original CT scan.
> Read [current research limits](docs/migration/STATUS.md) and [production qualification](docs/migration/qualification.md) before you rely on any scroll product.

<details>
<summary><b>Documentation map, governance, and project references</b></summary>

- **Guides and troubleshooting:** [All how-to guides](docs/README.md) · [Troubleshooting](docs/tutorials/quick-start.md#troubleshooting) · [Native engine guide](apps/native/README.md)
- **Standards and workflow:** [Specifications and ASD-STE100 standard](docs/specification.md) · [OpenCode development guide](docs/guides/development/opencode.md) · [Studio runbook](docs/guides/studio/runbook.md)
- **Repository governance:** [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md)

</details>

---

## License and attribution

Keep this repository and its generated artifacts private.
The [MIT license](LICENSE) covers the repository code.
Preserve the [Core](components/core/LICENSE) and [CLI](engine/licenses/cli/LICENSE) licenses and [third-party notices](engine/licenses/cli/THIRD_PARTY.md).
[Scan data and illustrations](components/core/DATA.md) carry separate terms.
