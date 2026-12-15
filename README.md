# Sprezzatura

Sprezzatura reconstructs the surfaces of rolled papyrus from computed tomography (CT) scans.
It flattens each selected surface and samples the scan along it.
It exports flat images and a map that links each surface pixel to the original 3D scan.

**Start with the CPU demo.** It creates a synthetic scan and exports three image layers.
The demo runs without external data, a trained model, Python or a GPU.

[Quick start](#quick-start) · [Example result](#example-result) · [Use your own data](#use-your-own-data) · [Interfaces](#choose-an-interface) · [Troubleshooting](#troubleshooting) · [Contribute](#contribute)

> **Private research software. Do not deploy.** Real scans, hardware and service deployments still require
> [qualification](docs/migration/qualification.md). See the [current status](docs/migration/STATUS.md).

## Quick start

Use Linux with Bash and a local filesystem.
Install Git, Make, a C++20 compiler and CMake 3.20 or later.
Install the development files for OpenSSL 3.x and zlib.

On Debian 13, install the build dependencies with these commands.

```sh
sudo apt-get update
sudo apt-get install git build-essential cmake libssl-dev zlib1g-dev
```

### 1. Get the source

If you already have a checkout, open its root directory and go to step 2.
Otherwise, use a GitHub account with access to this repository.

```sh
git clone https://github.com/LimeGS/sprezzatura.git
cd sprezzatura
```

### 2. Build the C++ command

```sh
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CT=ON
cmake --build build/cpp --target sprezzatura --parallel 2
```

The executable is `build/cpp/sprezzatura`. Use this path to select the [C++ command](apps/native/README.md).
The optional Python package installs a command with the same name.

### 3. Reconstruct and verify a sheet

Run the following commands in the same shell. Each run creates a new temporary directory.

```sh
exe="$PWD/build/cpp/sprezzatura"
work=$(mktemp -d)
"$exe" demo --output "$work/scan"
"$exe" verify --output "$work/scan/run"
surface="$work/scan/run/render/data/tifxyz"
"$exe" verify-tifxyz --source "$surface"
printf 'Open this image: %s\n' "$surface/layers/0001.tif"
```

**Check the result.** Both `demo` and `verify` report `"status":"COMPLETE"`.
The `verify-tifxyz` command reports `"status":"PASS"`. All three commands exit with code 0.

Open the printed path in a TIFF viewer that supports 32-bit floating-point images.
The demo image is 21 pixels wide and 20 pixels high. Zoom in to inspect it.
The middle image samples the surface itself.
The other two images sample the scan 1.5 µm to either side.
Copy the temporary directory to permanent storage if you need the files later.

| File in the demo | What it contains |
| --- | --- |
| `$work/scan/ct.npy` | The synthetic 3D scan |
| `$work/scan/recipe.json` | The grid, calibration, solver settings and selected surface |
| `$surface/layers/0001.tif` | The flat CT image at zero offset |
| `$surface/mask.tif` | Valid geometry (255) and holes (0) |
| `$surface/x.tif`, `y.tif`, `z.tif` | The 3D coordinates of each mapped pixel in output voxels |
| `$surface/meta.json` | The output voxel size and origin for [conversion to micrometres](docs/ref/native-render.md) |

## Example result

The solver estimates a **winding field**. This field assigns a number to each point in the scan.
The solver tries to keep that number constant along each sheet and increase it across layers.
Sprezzatura extracts a surface at a selected field value. It then flattens the surface and samples the CT data.

This Paris4 example shows six field values. Read each column from top to bottom.
The rows show the surface geometry, the CT texture and the flat image where available.

[![Six Paris4 surfaces with their CT textures and five available flat images](components/core/assets/paris4-six-surfaces-preview.jpg)](components/core/assets/paris4-six-surfaces.png)

The flat image at `W = −120` is unavailable. Blank areas have no mapped data or fall outside the mask.
The physical identity of each sheet remains unverified.
The demo uses synthetic data and does not reproduce this panel.

Paris4 CT data courtesy of the Vesuvius Challenge. AFV v2 by Bruniss.
[Image credits and terms](components/core/DATA.md#readme-illustrations).

## Use your own data

Choose the guide that matches your input. Start with a small region of the scan.

| I have | Start here |
| --- | --- |
| A local CT volume | [Create a recipe](docs/tutorials/native-workflow.md#a-recipe-is-a-reproducible-input) and [check the array format](docs/ref/native-arrays.md). |
| A large volume that needs disk storage | [Run the disk-based workflow](docs/tutorials/native-volume.md) or [plan overlapping tiles](docs/guides/field/native-scroll.md). |
| Surface predictions or fibre traces | [Import a Winding Surface archive](docs/guides/field/native-winding-import.md), [load prediction maps](docs/guides/models/native-prediction.md) or [read AFV data](docs/guides/field/native-afv.md). |
| A field that the solver has already computed | [Extract several sheets](docs/guides/surfaces/native-sheets.md), [extract a spiral turn](docs/guides/surfaces/native-turn.md) or [verify the global residual](docs/guides/field/native-stream-verify.md). |
| A field and a known scroll axis | [Extract a range, join ranges or cut a mesh into pieces](docs/guides/surfaces/native-range.md). |
| A triangle mesh or adjacent turns | [Prepare UV coordinates](docs/guides/surfaces/native-disk.md) or [join turn patches](docs/guides/surfaces/native-splice.md). |
| Traced curves or prepared prediction maps | [Export AFV or Lasagna OME-Zarr](docs/guides/surfaces/native-product-export.md). |
| A rendered surface | [Check its geometry and CT samples](docs/guides/surfaces/native-surface-audit.md) or [check spiral continuity](docs/guides/surfaces/native-spiral-quality.md). |
| A stopped historical block solve | [Recover the field and observation mask](docs/guides/field/native-recovery.md). Use them to start a new solve. |
| A small real CT example | [Replay the PHerc0139 crop](docs/tutorials/native-real-crop.md) on CPU or CUDA. |
| A mesh or surface grid | [Flatten a mesh](docs/guides/surfaces/native-mesh.md), [sample the CT volume](docs/guides/surfaces/native-ct.md) or [export TIFXYZ](docs/ref/native-render.md). |
| A model and local weights | Use the optional [PyTorch provider](providers/pytorch/README.md) for [one window](docs/guides/models/native-infer.md) or [resumable tiles](docs/guides/models/native-infer-tiles.md). |
| A uint8 CT scan, Qual V2 weights and a GPU | [Predict presence and trace fibres in one stream](docs/guides/field/native-fibres.md) with the [ridge-graph tracer](docs/guides/field/native-ridge.md). |

**Check the calibration before you run the solver.** Use XYZ for physical coordinates and ZYX for array indices.
Use micrometres for spacing and offsets in a native recipe.
If the inputs use different grids, [align the maps](docs/guides/models/native-resample.md) first.
The demo settings apply only to the synthetic scan.
Check the [size and algorithm limits](docs/tutorials/native-workflow.md#scope-and-remaining-work) before you process a complete scroll.

To test a recipe before you change it, reuse the demo files in the same shell.
The `plan` command lists the stages. The `run` command writes a separate result.

```sh
"$exe" plan --config "$work/scan/recipe.json"
"$exe" run --config "$work/scan/recipe.json" --output "$work/replay"
"$exe" verify --output "$work/replay"
```

For a new scan, use a separate recipe and an unused output path.
Keep the inputs and recipe unchanged during the run.
Check the geometry against the original CT data before you interpret a flat image.

## Choose an interface

| Interface | When to use it | Requirements |
| --- | --- | --- |
| [C++ command and SDK](docs/tutorials/native-workflow.md) | Reconstruct, verify or export a sheet. [Build a standalone package](docs/guides/operations/native-package.md) for another machine. | C++20. The CPU workflow can use existing predictions without Python. |
| [Prepared solver](docs/ref/native.md) | Solve an assembled `WFROWS1` problem. Use `sprezzatura-native` or `sprezzatura wfrows`. | CPU. Use a matching executable for recovery. |
| Native field analysis | [Calibrate a spiral](docs/guides/surfaces/native-calibration.md), [correct a field](docs/guides/field/native-correction.md), [export crossings](docs/guides/surfaces/native-crossings.md) or [export UVW images](docs/guides/surfaces/native-uvw.md). | C++20 CPU. Use the CLI or SDK. |
| [Python SDK](docs/ref/sdk.md) | Call the solver from Python or use a notebook. | Install the [pilot package](python/sprezzatura/README.md) and its matching native runtime. |
| [Integrated CLI](docs/ref/field-pipeline.md) | Run an existing `winding-field` workflow. | Python. Select `--field-kernel native` to use the C++ block solver. |
| [Local worker](docs/ref/native-worker.md) or [Model Context Protocol server](docs/ref/native-mcp.md) | Process queued jobs or call local tools from an agent. | The standalone C++ executable. |
| [Studio Web UI](studio/docs/RUNBOOK.md) | Manage jobs through the web application. | Separate services and a verified contract from the [integrated image](docs/migration/image.md). |

For interactive examples, browse the [Colab and Jupyter notebook collection](notebooks/README.md),
try the [CPU solver notebook](notebooks/prepared_cpu.ipynb)
or try the [mesh notebook](notebooks/prepared_mesh.ipynb).
The [SDK example](docs/ref/sdk.md#from-a-verified-field-to-ct-and-tifxyz) connects a verified field to a CT scan and a surface export.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| The command rejects `demo`. | Use `build/cpp/sprezzatura` from the repository root. Check the executable with `build/cpp/sprezzatura doctor`. |
| The output directory already exists. | Choose a new path. To continue the same job, follow the [resume procedure](docs/tutorials/native-workflow.md#solve-stop-and-resume). |
| Workflow verification exits with code 3. | The workflow is paused. Read `reason` and `last_stage` in the JSON result. |
| Prepared solver verification exits with code 2. | The solver has not converged. Check the iteration budget and [session settings](docs/ref/native.md). |
| The result says `"physical_review":"unassessed"`. | Inspect the surface against the scan. File and numerical checks cannot establish physical sheet identity. |

For general help, [open an issue](https://github.com/LimeGS/sprezzatura/issues/new).
Include the Git revision, command, platform, exit code and a redacted diagnostic.
Keep scans, coordinates, credentials, model weights and bulk results out of Git.
Report vulnerabilities privately through the applicable [Core](components/core/SECURITY.md) or [Studio](studio/SECURITY.md) channel.

## Advanced use

<details>
<summary>Run a prepared case and resume it</summary>

### Run a prepared case

From the repository root, build the prepared solver. Use a fresh directory for each session.

```sh
cmake --build build/cpp --target sprezzatura-native --parallel 2
solver="$PWD/build/cpp/sprezzatura-native"
casefile=tests/fixtures/oracle/coupled.rows
sessions=$(mktemp -d)
"$solver" plan "$casefile"
"$solver" solve "$casefile" "$sessions/session" 1
"$solver" resume "$casefile" "$sessions/session" 99
"$solver" verify "$casefile" "$sessions/session"
```

The first solve stops after one iteration. The next command allows 99 more iterations.
Only the native executable writes the session. Keep the input, architecture, binary and arithmetic settings fixed.

For ordered Schwarz sweeps, run these commands in the same shell.

```sh
"$solver" --block-size 4 solve "$casefile" "$sessions/blocked" 2
"$solver" --block-size 4 snapshot "$casefile" "$sessions/blocked"
"$solver" --block-size 4 --workers 3 --spill-rows --events resume-to "$casefile" "$sessions/blocked" 128
"$solver" --block-size 4 verify "$casefile" "$sessions/blocked"
```

The fixtures have full support and explicit anchors. They test synthetic cases only.
See [managed recovery](docs/explanation/recovery.md), [the CPU oracle](docs/explanation/oracle.md) and [remote CPU checks](docs/guides/operations/remote-cpu.md).

</details>

<details>
<summary>Select a field solver or a GPU backend</summary>

The integrated CLI uses Python kernels by default.
Its [C++ block solver](docs/ref/field-dispatch.md) processes overlapping blocks, solves local and coarse systems,
checks energy, writes checkpoints and verifies the stored field.
Python supplies observations, geometry, callbacks and file formats.

Build `wf_solver`. Set `WF_SOLVER_LIBRARY` to the matching library path.

- For [CPU](docs/ref/field-cpu.md), select Jacobi or algebraic multigrid (AMG).
- For [CUDA](docs/ref/field-cuda.md) Jacobi, also build `wf_cuda`. Set `WF_CUDA_LIBRARY` to its path.

The default precision is FP64. Use `--field-dtype float32` for mixed precision with native Jacobi.
Both modes check the true residual in FP64.

The prepared solver supports Jacobi and bounded AMG preconditioning for the conjugate gradient method.
The in-memory SDK also supports nonlinear solves and absolute error bounds.
It also supports paged ordered Schwarz.
See the [in-process binding](docs/ref/sdk.md#in-process-cpu-solve), [in-memory field solver](docs/ref/field-sdk.md),
[spectral preconditioner](docs/explanation/field-preconditioners.md), [error certificates](docs/explanation/certificate.md) and [tile initialization](docs/explanation/tiles.md).

For [scientific NPY recipes](docs/ref/sdk.md#scientific-npy-recipes), use `winding-field prepared build --engine native` with the matching SDK.
For the [bounded fibre generator](components/cli/docs/NATIVE_QUAL.md), build with `-DWF_QUAL=ON` and set `WF_QUAL_LIBRARY`.

### GPU sheet flattening

The standalone mesh stage uses least squares conformal mapping (LSCM) when the recipe omits `surface.flattening`.
On Linux x86-64, new native exports in the integrated CLI default to FP64 CUDA SLIM unless you override the configuration.
On other platforms, the integrated CLI defaults to LSCM.

Install the candidate wheel and its CUDA SLIM extra in the CLI environment.
Run `make test-slim-cuda PYTHON=/path/to/cli/bin/python`.
The check verifies the backend, orientation and energy on a planar chart.
It exits with a nonzero code if the CUDA solve cannot finish.
See [SLIM settings and L4 measurements](docs/migration/slim.md).

</details>

## Contribute

See [CONTRIBUTING.md](CONTRIBUTING.md) for the build, the checks, the documentation rules and CI.
Before changing an interface, check its [contract and acceptance criteria](docs/specification.md).
The [documentation map](docs/README.md) lists every guide by purpose.
Record notable changes in the [changelog](CHANGELOG.md).

## Access and license

Keep the repository and its artifacts private. The repository has an [MIT license](LICENSE).
[Core](components/core/LICENSE) and the [integrated CLI](components/cli/LICENSE) keep their own MIT licenses.
Preserve [third-party notices](components/cli/THIRD_PARTY.md). Report vulnerabilities as described in [SECURITY.md](SECURITY.md).
[Scan data and illustrations](components/core/DATA.md) have separate terms.
Historical publishing scripts do not authorize a release.
