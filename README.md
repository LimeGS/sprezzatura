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
| `$surface/meta.json` | The output voxel size and origin for [conversion to micrometres](docs/native-render.md) |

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
| A local CT volume | [Create a recipe](docs/native-workflow.md#a-recipe-is-a-reproducible-input) and [check the array format](docs/native-arrays.md). |
| A large volume that needs disk storage | [Run the disk-based workflow](docs/native-volume.md) or [plan overlapping tiles](docs/native-scroll.md). |
| Surface predictions or fibre traces | [Import a Winding Surface archive](docs/native-winding-import.md), [load prediction maps](docs/native-prediction.md) or [read AFV data](docs/native-afv.md). |
| A field that the solver has already computed | [Extract several sheets](docs/native-sheets.md), [extract a spiral turn](docs/native-turn.md) or [verify the global residual](docs/native-stream-verify.md). |
| A field and a known scroll axis | [Extract a range, join ranges or cut a mesh into pieces](docs/native-range.md). |
| A triangle mesh or adjacent turns | [Prepare UV coordinates](docs/native-disk.md) or [join turn patches](docs/native-splice.md). |
| Traced curves or prepared prediction maps | [Export AFV or Lasagna OME-Zarr](docs/native-product-export.md). |
| A rendered surface | [Check its geometry and CT samples](docs/native-surface-audit.md) or [check spiral continuity](docs/native-spiral-quality.md). |
| A stopped historical block solve | [Recover the field and observation mask](docs/native-recovery.md). Use them to start a new solve. |
| A small real CT example | [Replay the PHerc0139 crop](docs/native-real-crop.md) on CPU or CUDA. |
| A mesh or surface grid | [Flatten a mesh](docs/native-mesh.md), [sample the CT volume](docs/native-ct.md) or [export TIFXYZ](docs/native-render.md). |
| A model and local weights | Use the optional [PyTorch provider](providers/pytorch/README.md) for [one window](docs/native-infer.md) or [resumable tiles](docs/native-infer-tiles.md). |
| A uint8 CT scan, Qual V2 weights and a GPU | [Predict presence and trace fibres in one stream](docs/native-fibres.md) with the [ridge-graph tracer](docs/native-ridge.md). |

**Check the calibration before you run the solver.** Use XYZ for physical coordinates and ZYX for array indices.
Use micrometres for spacing and offsets in a native recipe.
If the inputs use different grids, [align the maps](docs/native-resample.md) first.
The demo settings apply only to the synthetic scan.
Check the [size and algorithm limits](docs/native-workflow.md#scope-and-remaining-work) before you process a complete scroll.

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
| [C++ command and SDK](docs/native-workflow.md) | Reconstruct, verify or export a sheet. [Build a standalone package](docs/native-package.md) for another machine. | C++20. The CPU workflow can use existing predictions without Python. |
| [Prepared solver](docs/native.md) | Solve an assembled `WFROWS1` problem. Use `sprezzatura-native` or `sprezzatura wfrows`. | CPU. Use a matching executable for recovery. |
| Native field analysis | [Calibrate a spiral](docs/native-calibration.md), [correct a field](docs/native-correction.md), [export crossings](docs/native-crossings.md) or [export UVW images](docs/native-uvw.md). | C++20 CPU. Use the CLI or SDK. |
| [Python SDK](docs/sdk.md) | Call the solver from Python or use a notebook. | Install the [pilot package](python/sprezzatura/README.md) and its matching native runtime. |
| [Integrated CLI](docs/field-pipeline.md) | Run an existing `winding-field` workflow. | Python. Select `--field-kernel native` to use the C++ block solver. |
| [Local worker](docs/native-worker.md) or [Model Context Protocol server](docs/native-mcp.md) | Process queued jobs or call local tools from an agent. | The standalone C++ executable. |
| [Studio Web UI](studio/docs/RUNBOOK.md) | Manage jobs through the web application. | Separate services and a verified contract from the [integrated image](docs/migration/image.md). |

For interactive examples, try the [CPU solver notebook](notebooks/prepared_cpu.ipynb)
or the [mesh notebook](notebooks/prepared_mesh.ipynb).
The [SDK example](docs/sdk.md#from-a-verified-field-to-ct-and-tifxyz) connects a verified field to a CT scan and a surface export.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| The command rejects `demo`. | Use `build/cpp/sprezzatura` from the repository root. Check the executable with `build/cpp/sprezzatura doctor`. |
| The output directory already exists. | Choose a new path. To continue the same job, follow the [resume procedure](docs/native-workflow.md#solve-stop-and-resume). |
| Workflow verification exits with code 3. | The workflow is paused. Read `reason` and `last_stage` in the JSON result. |
| Prepared solver verification exits with code 2. | The solver has not converged. Check the iteration budget and [session settings](docs/native.md). |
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
casefile=fixtures/oracle/coupled.rows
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
See [managed recovery](docs/recovery.md), [the CPU oracle](docs/oracle.md) and [remote CPU checks](docs/remote-cpu.md).

</details>

<details>
<summary>Select a field solver or a GPU backend</summary>

The integrated CLI uses Python kernels by default.
Its [C++ block solver](docs/field-dispatch.md) processes overlapping blocks, solves local and coarse systems,
checks energy, writes checkpoints and verifies the stored field.
Python supplies observations, geometry, callbacks and file formats.

Build `wf_solver`. Set `WF_SOLVER_LIBRARY` to the matching library path.

- For [CPU](docs/field-cpu.md), select Jacobi or algebraic multigrid (AMG).
- For [CUDA](docs/field-cuda.md) Jacobi, also build `wf_cuda`. Set `WF_CUDA_LIBRARY` to its path.

The default precision is FP64. Use `--field-dtype float32` for mixed precision with native Jacobi.
Both modes check the true residual in FP64.

The prepared solver supports Jacobi and bounded AMG preconditioning for the conjugate gradient method.
The in-memory SDK also supports nonlinear solves and absolute error bounds.
It also supports paged ordered Schwarz.
See the [in-process binding](docs/sdk.md#in-process-cpu-solve), [in-memory field solver](docs/field-sdk.md),
[spectral preconditioner](docs/field-preconditioners.md), [error certificates](docs/certificate.md) and [tile initialization](docs/tiles.md).

For [scientific NPY recipes](docs/sdk.md#scientific-npy-recipes), use `winding-field prepared build --engine native` with the matching SDK.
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

Read the [repository rules](AGENTS.md), [component guide](docs/imports.md) and [glossary](docs/glossary.md).
Before changing an interface, check its [contract and acceptance criteria](docs/specification.md).
Use Python 3.12 for the repository checks.
Run `make spec-check` to validate the register. Run `make spec-trace` to inspect the requirement matrix.
The [specification audit](docs/spec-audit.md) records the original review.
To replay the evidence, use the [snapshot that includes the results](https://github.com/LimeGS/sprezzatura/tree/a1634952c60286c4e749bb408f80328902929dae).

Before you replace a scientific function, check the [Python and C++ inventory](docs/migration/science-inventory.md).
For an interface change, [compare the operation routes](docs/migration/operation-replay.md) and [test the Web UI on localhost](docs/migration/studio-loopback.md).

### Run the native CPU tests

For the CPU tests, install LP64 LAPACK, SQLite 3, Blosc and Zstandard.
On Debian 13, use `sudo apt-get install liblapack3 libsqlite3-0 libblosc1 libzstd1`.
Use the build directory from the quick start.

```sh
cmake --build build/cpp --parallel 2
ctest --test-dir build/cpp --output-on-failure --no-tests=error
```

### Reproduction

For source verification, use a full Git checkout with the [pinned P02 tree](provenance/import.json).
Use Python 3.12, Bash, Git, Make, a C++20 compiler and OpenSSL 3 development files for repository checks.
On Linux, install `flock` and `unzip` for the native and local SSH tests.

| Command | Scope |
| --- | --- |
| `make doctor` | List available tools. This command does not test them. |
| `make affected BASE=<commit>` | Select pilot checks for your changes. |
| `make check-fast` | Check specifications, sources, root unit tests and historical metadata. |
| `make verify-pilot BINARY=build/cpp/sprezzatura-native` | Add native tests, the catalog and numerical comparisons. Run this after the full CPU build. |
| `make qualify PLAN=1` | Inspect the release plan without running it. |

The pilot needs no external CT data, model, CUDA, scientific Python libraries or running services.
It does not run the original component suites.
Read the [qualification guide](docs/migration/qualification.md) before running `make verify` or `make qualify`.

<details>
<summary>Build Python packages and check installed products</summary>

In a dedicated Python 3.12 environment, install `build==1.6.1`, `setuptools==84.2.1`, `wheel==0.48.0` and their prerequisites.
Run `make test-packages OUT=/new/build/path` with an unused path.
The build pins the local Core distribution in the staged CLI metadata.
It includes the spiral notebook in the CLI source distribution. The original trees stay unchanged.

Follow the [isolated installation guide](docs/migration/isolated-products.md).
From the output directory, run `python -m pip install --no-index --no-deps --require-hashes -r science.txt` in the science environment.
Use `control.txt` in the separate control environment. Install external dependencies beforehand.

For the historical Studio B test only, run `sha256sum -c SHA256SUMS` inside `studio-reference-B`.
Set `STUDIO_CONTRACT_PATH` to the absolute path of its `cli-contract.snapshot.json`.
Run Alembic from that directory against a disposable database.
The wheel requires external contract and migration files. Keep this test separate from the candidate.

</details>

<details>
<summary>Check source identity, compare results and review CI</summary>

- Run `make sources-check` to verify the frozen map, import trees, files, modes and reviewed path changes.
  Add `SOURCES=/absolute/path` to check six original Git identities in clean sibling clones.
  See [active sources](provenance/active.lock.json), [historical sources](provenance/sources.lock.json),
  [reviewed changes](provenance/import.json) and [rollback](docs/migration/rollback.md).
- Run `make deps-audit` to check the [static catalog](docs/migration/catalog.md).
  Run `make history-check HOST=1` to compare the installed scientific parser with the historical snapshot.
  Verify the deployed image separately.
- With a frozen external Core checkout and CPU dependencies, run `make parity CORE=/path/to/winding-field CAMPAIGN=/new/external/path`.
  Omit `CORE` to compare against the rational oracle alone.
  Use `make baseline CORE=/path/to/winding-field CAMPAIGN=/different/new/path` to record the original API.
  Never overwrite an earlier campaign. See the [measurement protocol](docs/migration/benchmarks.md) and [ramp fixture](benchmarks/ramp.md).
- To compare the stage throughput of two machines, run the [stage benchmark](docs/benchmark.md) on each.
- Review [migration checks](.github/workflows/migration.yml), [Lean proofs](.github/workflows/lean-pilot.yml) and [GPU checks](.github/workflows/gpu-qualification.yml).
  Follow the [private runner guide](docs/migration/ci-runner.md) to enable CI.
  Merge a pull request after its fast checks pass. Check the nightly Linux and Lean results before a release.
  Run GPU and Apple Silicon checks separately. Skipped jobs supply no evidence.
  Require independent review for fixtures, thresholds, manifests, workflows and verifiers.
  The Studio web job alone cannot qualify the service image.

For the historical P05 bundle only, run `git clone -b migration/p05-recovery Sprezzatura.bundle sprezzatura` from the unpacked delivery directory.
Enter `sprezzatura` before running the checks.

</details>

## Access and license

Keep the repository and its artifacts private. The combined project has no declared license.
[Core](components/core/LICENSE) and the [integrated CLI](components/cli/LICENSE) each have an MIT license.
Studio has no declared root license. Preserve [third-party notices](components/cli/THIRD_PARTY.md).
[Scan data and illustrations](components/core/DATA.md) have separate terms.
Historical publishing scripts do not authorize a release.
