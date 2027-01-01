<div align="center">

<img src="studio/apps/web/public/brand/winding-field-mark.svg" width="68" height="68" alt="Sprezzatura spiral mark" />

# Sprezzatura

**Virtually unwrap ancient papyrus scrolls from 3D CT scans with one continuous winding field.**

[![Engine: C++20](https://img.shields.io/badge/engine-C%2B%2B20-00599C?logo=cplusplus&logoColor=white)](apps/native/README.md)
[![GPU: CUDA](https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white)](https://limegs.github.io/sprezzatura/migration/slim/#recorded-l4-runs)
[![SDK: C · C++ · Python](https://img.shields.io/badge/SDK-C%20%C2%B7%20C%2B%2B%20%C2%B7%20Python-3776AB)](https://limegs.github.io/sprezzatura/ref/workflow-sdk/)
[![Docs: ASD-STE100](https://img.shields.io/badge/docs-ASD--STE100-6E40C9)](https://limegs.github.io/sprezzatura/specification/)
[![CI: Fast](https://github.com/LimeGS/sprezzatura/actions/workflows/ci-fast.yml/badge.svg)](https://github.com/LimeGS/sprezzatura/actions/workflows/ci-fast.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2EA44F)](LICENSE)

[One Field](#one-field-every-sheet) · [Spiral Fit vs. Sprezzatura](#use-it-instead-of-or-with-spiral-fit) · [Architecture](#how-the-pipeline-works) · [Measured Speed](#measured-speed-and-quality) · [Documentation](#quick-start)

[Documentation portal](https://limegs.github.io/sprezzatura/) · [Operator manual](https://limegs.github.io/sprezzatura/operator/) · [Pipeline](https://limegs.github.io/sprezzatura/pipeline/) · [Reference](https://limegs.github.io/sprezzatura/ref/)

</div>

---

**Sprezzatura** turns 3D computed tomography (CT) volumes of rolled papyrus scrolls into flat, readable sheets.
Solve one continuous **winding field** across the scan. Then extract many sheets from that field.

| **One field, many sheets** | **Native C++20 and CUDA speed** | **Standalone or `villa` companion** |
| :--- | :--- | :--- |
| Estimate `W(x, y, z)` once over the volume. Extract single levels, full turns, or stitched multi-turn sheets from that field. | WSM v3 runs **5.1× faster**. Fibres trace **up to 3× faster**. 3D fields solve **35.6× faster**. SLIM solves **23–42× faster**. Pure C++, zero Python. | Run end to end in one C++20 binary. Export crossings to `villa` spiral fit or `TIFXYZ` stacks to [`sprezzatura-ink`](https://github.com/LimeGS/sprezzatura-ink). |

<div align="center">

[![Paris4 at six winding levels. Each column shows a 3D surface, its CT texture and the flat image where available.](components/core/assets/paris4-six-surfaces-preview.jpg)](components/core/assets/paris4-six-surfaces.png)

*Six winding levels from one Paris4 field (click for the 9600 × 5400 PNG). Read each column from top to bottom: 3D geometry, CT texture, and flat sheet. The flat image at `W = −120` is unavailable. Blank areas have masks or no map. Physical sheet identity remains unverified. [Paris4 CT by the Vesuvius Challenge, Automated Fiber Volume (AFV) v2 by Bruniss](components/core/DATA.md#readme-illustrations).*

</div>

> [!IMPORTANT]
> **Research software.** Always check each candidate sheet against the original CT volume. [Production qualification](https://limegs.github.io/sprezzatura/migration/qualification/) and physical sheet validation remain open. Do not deploy this build in production.

---

## One field, every sheet

A **winding field** assigns a scalar layer number `W` to every supported point in a CT volume.
The value stays nearly constant along one papyrus sheet and rises by about one across each next layer.
This dense 3D field models tight folds. Extract many candidate surfaces from the same solve.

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
| **Tight folds and hairpins** | Overhangs and compressed layers can crowd or slip across turns. | [Surface Nets and `turn-slim`](https://limegs.github.io/sprezzatura/guides/surfaces/native-sheet-extract/) unfold S-folds in 3D without cylindrical overhang projection. |
| **Re-extraction cost** | Changing surface targets often needs a new fit. | Extract many levels, single turns, or stitched multi-turn sheets from one solved field. |
| **CT and fibre locking** | Depends on upstream tracks and patch anchors. | [Locks mesh vertices and pixels to CT peaks and H and V fibres](https://limegs.github.io/sprezzatura/guides/surfaces/native-sheet-extract/) with bounded drift guards. |
| **Interop with `villa`** | Reference community pipeline for Grand Prize work. | Exports [`winding_inference_crossings` v1](https://limegs.github.io/sprezzatura/guides/surfaces/native-crossings/), [AFV curves, and Lasagna OME-Zarr](https://limegs.github.io/sprezzatura/guides/surfaces/native-product-export/) directly to `villa`. |
| **Runtime and scale** | Python and VC3D toolchain. | Single native C++20 binary with optional CUDA, disk-backed sweeps, [SDK](https://limegs.github.io/sprezzatura/ref/workflow-sdk/), [Web UI](studio/README.md), and [MCP](https://limegs.github.io/sprezzatura/ref/native-mcp/). |

Already running `villa` spiral fit? Run native C++20 inference and field solving, then call [`export-spiral-crossings`](https://limegs.github.io/sprezzatura/guides/surfaces/native-crossings/) to supply dense relative-winding rays to your fitter.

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
| **Find the layers** | [Trace papyrus fibres](https://limegs.github.io/sprezzatura/guides/field/native-fibres/) and [predict surface orientation with Winding Surface Model v3 (WSM v3)](https://limegs.github.io/sprezzatura/guides/field/native-winding/) with native workers. Import [AFV traces](https://limegs.github.io/sprezzatura/guides/field/native-afv/) or [prediction maps](https://limegs.github.io/sprezzatura/guides/models/native-prediction/). |
| **Solve a large scroll** | [Solve overlapping tiles](https://limegs.github.io/sprezzatura/guides/field/native-scroll/) or [keep a global field on disk](https://limegs.github.io/sprezzatura/guides/field/native-sweeps/) when a volume exceeds RAM. Resume interrupted runs with verified SHA-256 receipts. |
| **Follow a sheet through the roll** | [Calibrate the scroll axis and phase](https://limegs.github.io/sprezzatura/guides/surfaces/native-calibration/), [extract sheet-locked, fibre-aligned meshes](https://limegs.github.io/sprezzatura/guides/surfaces/native-sheet-extract/), [render multiple levels](https://limegs.github.io/sprezzatura/guides/surfaces/native-sheets/), isolate a [spiral turn](https://limegs.github.io/sprezzatura/guides/surfaces/native-turn/), or [stitch adjacent turns](https://limegs.github.io/sprezzatura/guides/surfaces/native-stitch/). |
| **Flatten and inspect ink** | [Flatten meshes with Scalable Locally Injective Mappings (SLIM)](https://limegs.github.io/sprezzatura/guides/surfaces/native-mesh/). Sample CT offsets on both sides and export [TIFXYZ images, coordinates, and masks](https://limegs.github.io/sprezzatura/ref/native-render/) for visual review or [`sprezzatura-ink`](https://github.com/LimeGS/sprezzatura-ink). |
| **Review a reconstruction** | Measure [drift along fibres](https://limegs.github.io/sprezzatura/guides/field/native-correction/), [check spacing between turns](https://limegs.github.io/sprezzatura/guides/surfaces/native-spiral-quality/), and [audit each exported surface against the field and CT](https://limegs.github.io/sprezzatura/guides/surfaces/native-surface-audit/). |
| **Share and interoperate** | [Export crossings for `villa` spiral fit](https://limegs.github.io/sprezzatura/guides/surfaces/native-crossings/), [map points between flat sheets and 3D CT](https://limegs.github.io/sprezzatura/guides/surfaces/native-uvw-query/), build [Deep Zoom pyramids](https://limegs.github.io/sprezzatura/guides/surfaces/native-pyramid/), or [export AFV and Lasagna OME-Zarr](https://limegs.github.io/sprezzatura/guides/surfaces/native-product-export/). |

---

## Measured speed and quality

All numbers below come from recorded benchmarks on pinned revisions, with each baseline stated explicitly.

| Stage | Baseline | Sprezzatura | Result |
| :--- | ---: | ---: | ---: |
| **WSM v3 inference** (192³, RTX 5090) | 1.06 win per s (initial native FP32) | **5.45 win per s** (`~3.01 h` PHerc1447) | **5.14× faster** |
| **Fibre inference and tracing** (128³, RTX 5090) | — (5-stage GPU benchmark) | **39.62 win per s** (`~1.94 h` PHerc1447) | **25 ms per win** |
| **Fibre ridge detection** (128³ FP32, A100) | 186 ms per win (PyTorch Qual V2) | **64 ms per win** (native `sprezzatura-nn`) | **2.91× faster** |
| **Fibre tracing** (512³ Paris4 crop, 2× GTX 1660) | 234 s (`qual`, locked) | **77–121 s** (`ridge`) | **1.9–3.0× faster** |
| **3D field solve** (331.6M nodes, Paris4, RTX 4090) | 1,995.2 s (CPU MG-PCG) | **56.0 s** (CUDA MG-PCG wall) | **35.6× faster** |
| **SLIM solving** (18,432 faces FP64, NVIDIA L4) | 7.46–20.39 s (CPU Flatboi) | **0.18–0.89 s** (CUDA SLIM) | **23–42× faster** |

- **End-to-end SLIM crop export:** On NVIDIA L4, prepare, flatten, and save took `1.12–2.33 s` vs `12.19–23.39 s` on CPU Flatboi (**10.0–10.8× faster**).
- **Parity:** CUDA SLIM matches CPU Flatboi within `0.000025 µm` with zero inverted triangles, and native Qual V2 matches 99.63% of FP32 bytes.
- **Drift reduction:** In [12 synthetic tests](https://limegs.github.io/sprezzatura/guides/field/native-correction/#drift-on-synthetic-fibres), eight met the gain criteria and cut median fibre drift by **67–92%**.

<details>
<summary><b>Additional benchmarks, methodology, and scope limits</b></summary>

- **WSM v3 inference:** On RTX 5090, throughput rose from `1.06` windows per second (Dec 21 Paris4 FP32) to `5.45` (`sprezzatura benchmark` BF16, `~3.01 h` PHerc1447 ETA). Real Paris4 WSM v3 on one RTX 4090 reached `3.78–4.21` non-air windows per second (`579.4 s` across 3,552 windows, [PARIS4_REPORT.md](https://limegs.github.io/sprezzatura/migration/PARIS4_REPORT/)). An updated paired benchmark against `villa` PyTorch on SM 80+ GPUs remains pending. See [STATUS.md](https://limegs.github.io/sprezzatura/migration/STATUS/) and [v2 checkpoint notes](https://limegs.github.io/sprezzatura/guides/field/native-networks/#the-published-v2-checkpoint).
- **Fibre inference and tracing:** On RTX 5090, `sprezzatura benchmark` measured `39.62` windows per second (`~1.94 h` PHerc1447 ETA, [STATUS.md](https://limegs.github.io/sprezzatura/migration/STATUS/)). On A100, published Qual V2 FP32 ran in `48 ms` vs `63 ms` (`1.31×`) and found [56,432 ridge points](https://limegs.github.io/sprezzatura/guides/field/native-networks/#the-published-v2-checkpoint) vs 56,693 in PyTorch. On Paris4 512³, `qual` took `234 s` locked (`174 s` unlocked), while `ridge` took `77 s` initially and `78–121 s` after updates ([fibre benchmark](https://limegs.github.io/sprezzatura/guides/models/fibre-quality/)). The native worker accepts [explicitly pinned Qual V2 weights](https://limegs.github.io/sprezzatura/guides/field/native-networks/#qual-v2) without production qualification.
- **3D field solve (RTX 4090):** On 331.6M Paris4 nodes at `19.2 µm`, CUDA MG-PCG finished in `56.0 s` wall (`35.5 s` PCG) vs `1,995.2 s` on CPU ([PARIS4_REPORT.md](https://limegs.github.io/sprezzatura/migration/PARIS4_REPORT/)).
- **SLIM solving (NVIDIA L4):** PHerc 1447 ran in `1.124 s` vs `12.185 s` (`10.84×`), and PHerc 0306B ran in `2.334 s` vs `23.389 s` (`10.02×`). Both runs used three warm medians with one CPU thread, excluding startup, CT sampling, and TIFXYZ export. Both solvers hit the 200-step limit on native PHerc 0306B. See [recorded L4 measurements](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/tools/flatboi-recovery/slim-cuda.md#measured-results-2026-12-10-colab-l4) and [L4 scope limits](https://limegs.github.io/sprezzatura/migration/slim/#recorded-l4-runs). Whole-scroll performance remains unmeasured.
- **CPU speedups and drift:** Tiled CPU kernels cut Qual 64³ by `8.71×` and Winding 32³ by `7.04×` on EPYC 9V74 ([CPU measurements](https://limegs.github.io/sprezzatura/guides/field/native-networks/#cpu-measurements)). On i7-6700K, Surface Nets runs `10.34×` faster and CPU SLIM runs `3.77–4.15×` faster ([performance audit](https://limegs.github.io/sprezzatura/explanation/surface-extraction-flattening-performance/)). Four of 12 synthetic drift tests held 29 fibres each, below the minimum of 30. Physical sheet identity requires real scans.

</details>

---

<a id="quick-start"></a>

## Documentation

Read the full documentation at <https://limegs.github.io/sprezzatura/>. Or choose a guide below.

- **Manuals:** [Documentation portal](https://limegs.github.io/sprezzatura/) · [Repository map and maturity](https://limegs.github.io/sprezzatura/getting-started/overview/) · [Operator manual](https://limegs.github.io/sprezzatura/operator/) · [Advanced operation](https://limegs.github.io/sprezzatura/advanced/) · [Pipeline](https://limegs.github.io/sprezzatura/pipeline/) · [Science](https://limegs.github.io/sprezzatura/science/) · [Developers](https://limegs.github.io/sprezzatura/developers/) · [Reference](https://limegs.github.io/sprezzatura/ref/)
- **Install and first run:** [Installation and CPU demo](https://limegs.github.io/sprezzatura/tutorials/quick-start/) · [Replay a real CT crop](https://limegs.github.io/sprezzatura/tutorials/native-real-crop/) · [Calibrated CT workflow](https://limegs.github.io/sprezzatura/tutorials/native-volume/)
- **CLI and GPU workflows:** [Flag-driven `reconstruct` guide](https://limegs.github.io/sprezzatura/guides/field/native-reconstruct/) · [Whole-scroll CUDA solver](https://limegs.github.io/sprezzatura/guides/field/native-whole-scroll-cuda/) · [Google Colab GPU notebooks](notebooks/README.md) · [Native C++20 engine](apps/native/README.md)
- **Interfaces and automation:** [C, C++, and Python SDK](https://limegs.github.io/sprezzatura/ref/workflow-sdk/) · [Studio Web UI](studio/README.md) · [Queued workers](https://limegs.github.io/sprezzatura/ref/native-worker/) · [Local Model Context Protocol (MCP) server](https://limegs.github.io/sprezzatura/ref/native-mcp/)

---

## Scientific honesty and research limits

> [!NOTE]
> Numerical convergence, `verify-tifxyz`, and `audit-surface` checks measure mathematical and file consistency only.
> Automated receipts report `physical_review: "unassessed"` until you inspect the candidate sheet on the original CT scan.
> Read [current research limits](https://limegs.github.io/sprezzatura/migration/STATUS/) and [production qualification](https://limegs.github.io/sprezzatura/migration/qualification/) before you rely on any scroll product.

<details>
<summary><b>Documentation map, governance, and project references</b></summary>

- **Guides and troubleshooting:** [All how-to guides](https://limegs.github.io/sprezzatura/) · [Troubleshooting](https://limegs.github.io/sprezzatura/tutorials/quick-start/#troubleshooting) · [Native engine guide](apps/native/README.md)
- **Standards and workflow:** [Specifications and ASD-STE100 standard](https://limegs.github.io/sprezzatura/specification/) · [OpenCode development guide](https://limegs.github.io/sprezzatura/guides/development/opencode/) · [Studio runbook](https://limegs.github.io/sprezzatura/guides/studio/runbook/)
- **Community and governance:** [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md) · [Support](SUPPORT.md) · [Citation](CITATION.cff) · [Changelog](CHANGELOG.md)

</details>

---

## License and attribution

The [MIT License](LICENSE) covers the entire Sprezzatura repository, including `engine/`, `apps/`, `python/`, `studio/`, `docs/`, and repository tools.
Component copies and third-party assets retain their upstream notices: [Core](components/core/LICENSE), [CLI](engine/licenses/cli/LICENSE), [third-party notices](engine/licenses/cli/THIRD_PARTY.md), and [Studio font license](studio/apps/web/public/fonts/OFL.txt).
[CT scan data, model weights, and CT-derived illustrations](components/core/DATA.md) carry separate upstream terms and are not relicensed by MIT.
