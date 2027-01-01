# Install Sprezzatura and reconstruct a sheet on CPU

The demo creates a synthetic scan, reconstructs one sheet and exports three CT layers.
It needs no external data, trained weights, Python or GPU.
For a full installation with the SDK and model worker, see the
[standalone build](native-workflow.md#build-and-try-a-complete-run).

Use Linux with Bash and a local filesystem.
Install Git, Make, a C++20 compiler and CMake 3.20 or later.
Install the development files for OpenSSL 3.x and zlib.

On Debian 13, install the build dependencies with these commands.

```sh
sudo apt-get update
sudo apt-get install git build-essential cmake libssl-dev zlib1g-dev
```

## 1. Get the source

If you already have a checkout, open its root directory and go to step 2.
Otherwise, use a GitHub account with access to this repository.

```sh
git clone https://github.com/LimeGS/sprezzatura.git
cd sprezzatura
```

## 2. Build the C++ command

```sh
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CT=ON -DBUILD_TESTING=OFF
cmake --build build/cpp --target sprezzatura --parallel 2
```

The executable is `build/cpp/sprezzatura`. Use this path to select the [C++ command](native-workflow.md).
The optional Python package installs `sprezzatura-sdk`.

Passing `-DBUILD_TESTING=OFF` disables the CTest suite. The standalone C++ executable needs no Python, while running CTest on a full checkout requires Python 3. To run `ctest --test-dir build/cpp` later, install Python 3 and reconfigure with `-DBUILD_TESTING=ON`.

## 3. Reconstruct and verify a sheet

Run the following commands in the same shell. Each run creates a new temporary directory.

```sh
exe="$PWD/build/cpp/sprezzatura"
work=$(mktemp -d)
"$exe" demo --output "$work/scan"
"$exe" verify --output "$work/scan/run"
surface="$work/scan/run/render/data/tifxyz"
"$exe" verify-tifxyz --source "$surface"
printf 'Image path %s\n' "$surface/layers/0001.tif"
```

**Examine the result.** The `demo` and `verify` commands report `"status":"COMPLETE"`.
The `verify-tifxyz` command reports `"status":"PASS"`. All three commands exit with code 0.

Open the printed path in a TIFF viewer that supports 32-bit floating-point images.
The demo image is 21 pixels wide and 20 pixels high. Zoom in to examine it.
The middle image samples the surface itself.
The other two images sample the scan 1.5 µm to either side.
If you must keep the files, copy the temporary directory to permanent storage.

| File in the demo | What it contains |
| --- | --- |
| `$work/scan/ct.npy` | The synthetic 3D scan |
| `$work/scan/recipe.json` | The grid, calibration, solver settings and selected surface |
| `$surface/layers/0001.tif` | The flat CT image at zero offset |
| `$surface/mask.tif` | Valid geometry (255) and holes (0) |
| `$surface/x.tif`, `y.tif`, `z.tif` | The 3D coordinates of each mapped pixel in output voxels |
| `$surface/meta.json` | The output voxel size and origin for [conversion to micrometres](../ref/native-render.md) |

## Replay the reconstruction

To test a recipe before you change it, reuse the demo files in the same shell.
The `plan` command lists the stages. The `run` command writes a separate result.

```sh
"$exe" plan --config "$work/scan/recipe.json"
"$exe" run --config "$work/scan/recipe.json" --output "$work/replay"
"$exe" verify --output "$work/replay"
```

For a new scan, use a separate recipe and an unused output path.
Keep the inputs and recipe unchanged during the run.
Compare the geometry against the source CT data before you interpret a flat image.

## Use your own scan

Examine the calibration before you run the solver. Use XYZ for physical coordinates and ZYX for array indices.
Use micrometres for spacing and offsets in a native recipe.
If the inputs use different grids, [align the maps](../guides/models/native-resample.md) first.
The demo settings apply only to the synthetic scan.
Examine the [size and algorithm limits](native-workflow.md#scope-and-remaining-work) before you process a complete scroll.

For a complete example, follow [From a calibrated CT to a verified sheet](native-volume.md).
For the fastest GPU single-command workflow, use [flag-driven `reconstruct`](../guides/field/native-reconstruct.md) with `--solver-device cuda:0` and `turn-slim`. For full 21 cm scrolls, use [multi-GPU `scroll whole-solve` and `scroll whole-extract`](../guides/field/native-whole-scroll-cuda.md).
For a small real scan, [replay the PHerc0139 crop](native-real-crop.md).

## Troubleshooting

| Symptom | Action |
| --- | --- |
| The command rejects `demo`. | Use `build/cpp/sprezzatura` from the repository root. Examine the executable with `build/cpp/sprezzatura doctor`. |
| The output directory already exists. | Select a new path. To continue the same job, use the [resume procedure](native-workflow.md#solve-stop-and-resume). |
| Workflow verification exits with code 3. | The workflow is paused. Read `reason` and `last_stage` in the JSON result. |
| Prepared solver verification exits with code 2. | The solver has not converged. Examine the iteration budget and [session settings](../ref/native.md). |
| The result says `"physical_review":"unassessed"`. | Compare the surface with the scan. File and numerical checks cannot establish physical sheet identity. |

For general help, [open an issue](https://github.com/LimeGS/sprezzatura/issues/new).
Include the Git revision, command, platform, exit code and a redacted diagnostic.
Keep scans, coordinates, credentials, model weights and bulk results out of Git.
Obey the [security policy](https://github.com/LimeGS/sprezzatura/blob/main/SECURITY.md).
